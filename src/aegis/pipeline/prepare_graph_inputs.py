"""Prepares BigVul functions for batch Joern CPG generation.

Joern's GraphML export (see aegis.graphs.heterodata_builder) only works on
a whole CPG at once, not on an individual method within a larger CPG — so
the correct unit of work for per-function graphs is one function per source
file, each becoming its own small CPG. This module leak-free-splits a list
of FunctionRecord records and writes each one to its own file, organized
into train/val/test directories, with a manifest.json per split linking
each written file back to its label and metadata for the batch CPG step
and later training.
"""
import hashlib
import json
import re
from pathlib import Path

from aegis.dataset.bigvul_loader import FunctionRecord, regroup_oversized_projects
from aegis.dataset.leak_free_split import assert_no_leakage, group_aware_split
from aegis.evaluation.studies import fix_lines
from aegis.parsing.function_extractor import to_standalone

CVE_YEAR = re.compile(r"CVE-(\d{4})-")


def cve_year(fn: FunctionRecord) -> int | None:
    match = CVE_YEAR.search(fn.cve_id or "")
    return int(match.group(1)) if match else None


def time_split(functions: list[FunctionRecord], train_frac: float = 0.7, val_frac: float = 0.15):
    """Splits by CVE year: the oldest years train, later years validate, the
    newest years test, so the model is scored only on vulnerabilities
    disclosed after everything it learned from (a zero-day setting). Years
    are never cut in two, so the fractions are approximate."""
    dated = [fn for fn in functions if cve_year(fn) is not None]
    if not dated:
        raise ValueError("A time split needs CVE IDs with years (BigVul); this dataset has none.")
    years = sorted({cve_year(fn) for fn in dated})
    counts = {y: sum(cve_year(fn) == y for fn in dated) for y in years}
    train_years, val_years, seen = set(), set(), 0
    for y in years:
        share = seen / len(dated)
        if share < train_frac:
            train_years.add(y)
        elif share < train_frac + val_frac:
            val_years.add(y)
        seen += counts[y]
    train = [fn for fn in dated if cve_year(fn) in train_years]
    val = [fn for fn in dated if cve_year(fn) in val_years]
    test = [fn for fn in dated if cve_year(fn) not in train_years | val_years]
    return train, val, test

# Always .cpp: BigVul labels real C++ (e.g. Chrome's `Class::Method` code)
# as "C", and Joern's C frontend emits a single UNKNOWN node for C++ it can't
# parse. Joern's C++ frontend handles plain C too.
# Java (Juliet) methods are written as .java, wrapped in a class.
# Python (CVEfixes) functions are written as .py, dedented to stand alone.
LANGUAGE_EXTENSIONS = {"C": ".cpp", "CPP": ".cpp", "C++": ".cpp", "JAVA": ".java", "python": ".py"}
# Which to_standalone wrapper each written extension needs.
_STANDALONE_LANGUAGE = {".cpp": "cpp", ".java": "java", ".py": "python"}


def language_extension(language: str) -> str:
    return LANGUAGE_EXTENSIONS[language]


def write_split_sources(split_name: str, functions: list[FunctionRecord], output_dir: Path) -> list[dict]:
    """Writes each function's pre-fix source to its own file under
    output_dir/split_name/{sample_id}{ext}. Returns a manifest (list of
    dicts) describing every written file."""
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for fn in functions:
        ext = language_extension(fn.language)
        file_path = split_dir / f"{fn.sample_id}{ext}"
        source = to_standalone(fn.source_before, _STANDALONE_LANGUAGE[ext])
        file_path.write_text(source, encoding="utf-8")
        manifest.append({
            "sample_id": fn.sample_id,
            "source_path": f"{split_name}/{file_path.name}",
            "label": fn.label,
            "language": fn.language,
            "project": fn.function_id.split("::")[0],
            "group": fn.function_id,
            "cve_id": fn.cve_id,
            "cwe_id": fn.cwe_id,
            "commit_id": fn.commit_id,
            # Lines the real fix changed, for checking line explanations (BigVul only).
            "fix_lines": fix_lines(fn.source_before, fn.source_after)
            if fn.label == 1 and fn.source_after and fn.source_after != fn.source_before else [],
        })
    return manifest


def _check_or_record_split(output_dir: Path, splits: dict[str, list[FunctionRecord]], settings: dict) -> None:
    """Records which sample went to which split in output_dir/split.json, and
    refuses an output_dir that was built with a different split. Re-runs skip
    graphs that already exist, so reusing a directory with a changed split
    would leave old graphs in one split while the same functions also land
    in another — a leak."""
    assignment = {name: sorted(fn.sample_id for fn in fns) for name, fns in splits.items()}
    fingerprint = hashlib.sha256(json.dumps(assignment).encode()).hexdigest()
    record_path = output_dir / "split.json"
    if record_path.exists():
        recorded = json.loads(record_path.read_text())
        if recorded["fingerprint"] != fingerprint:
            raise ValueError(
                f"{output_dir} was built with a different split (recorded settings: {recorded['settings']}, "
                f"now: {settings}). Use a fresh output directory, or delete this one to rebuild from scratch."
            )
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps({"fingerprint": fingerprint, "settings": settings,
                                       "counts": {name: len(ids) for name, ids in assignment.items()}}, indent=2))


def prepare_dataset(functions: list[FunctionRecord], output_dir: Path,
                     train_frac: float = 0.7, val_frac: float = 0.15,
                     seed: int = 42, max_project_frac: float = 0.10,
                     split_mode: str = "group") -> dict[str, list[dict]]:
    """Leak-free splits functions (grouped by project, or by project+file for
    projects above max_project_frac of the dataset) and writes each split to
    output_dir/{train,val,test}/, each with its own manifest.json. Returns the
    same manifests as an in-memory dict keyed by split name."""
    if split_mode == "time":
        train, val, test = time_split(functions, train_frac=train_frac, val_frac=val_frac)
    else:
        functions = regroup_oversized_projects(functions, max_project_frac=max_project_frac)
        train, val, test = group_aware_split(functions, train_frac=train_frac, val_frac=val_frac, seed=seed)
        assert_no_leakage(train, val, test)
    _check_or_record_split(output_dir, {"train": train, "val": val, "test": test},
                           {"train_frac": train_frac, "val_frac": val_frac, "seed": seed,
                            "max_project_frac": max_project_frac, "split_mode": split_mode})

    manifests = {}
    for split_name, split_functions in [("train", train), ("val", val), ("test", test)]:
        manifest = write_split_sources(split_name, split_functions, output_dir)
        (output_dir / split_name / "manifest.json").write_text(json.dumps(manifest, indent=2))
        manifests[split_name] = manifest

    return manifests
