"""Loads functions for one language from the CVEfixes SQLite database.

CVEfixes records, for every vulnerability-fixing commit, each method the
commit changed, once as it was before the fix and once after. The version
before the fix is labelled vulnerable (1) and the version after it safe (0),
the same convention BigVul uses. Records group by repository, so the
leak-free splitter never puts the two versions of a function, or two
functions from one project, on different sides of the split.
"""
import gzip
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from aegis.dataset.bigvul_loader import FunctionRecord

# file_change.programming_language values for the languages Aegis targets.
CVEFIXES_LANGUAGES = {"python": "Python", "javascript": "JavaScript", "go": "Go", "php": "PHP"}

# The only tables load_cvefixes reads; the release's other tables (commits,
# repository, cve, cwe, ...) are skipped when building the database.
NEEDED_TABLES = ("fixes", "file_change", "method_change", "cwe_classification")
# Indexes on the columns load_cvefixes joins and filters on. Without them SQLite
# builds large temporary indexes over the whole method_change table (every
# language) at query time, which failed with "disk I/O error" on Kaggle.
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_method_change_file ON method_change(file_change_id)",
    "CREATE INDEX IF NOT EXISTS idx_file_change_language ON file_change(programming_language)",
    "CREATE INDEX IF NOT EXISTS idx_fixes_hash ON fixes(hash)",
    "CREATE INDEX IF NOT EXISTS idx_cwe_classification_cve ON cwe_classification(cve_id)",
)
_TABLE_OF = re.compile(r'^\s*(?:CREATE TABLE|INSERT INTO)\s+(?:IF NOT EXISTS\s+)?["`\[]?(\w+)', re.IGNORECASE)


def build_database(dump_path: Path, db_path: Path, tables=NEEDED_TABLES,
                   batch_bytes: int = 64 << 20) -> None:
    """Builds a SQLite database from the release's SQL dump (plain or .gz),
    keeping only `tables`. The dump is far larger than memory, so it is read
    line by line and executed in batches of whole statements."""
    keep = {t.lower() for t in tables}
    opener = gzip.open if str(dump_path).endswith(".gz") else open
    with opener(dump_path, "rt", encoding="utf-8", errors="replace") as dump, \
            sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        statement, batch, size = [], [], 0
        for line in dump:
            statement.append(line)
            if not line.rstrip().endswith(";"):
                continue
            text = "".join(statement)
            if not sqlite3.complete_statement(text):
                continue  # the ";" was inside a string value
            statement = []
            match = _TABLE_OF.match(text)
            if match is None or match.group(1).lower() not in keep:
                continue  # other tables, transactions, pragmas, indexes
            batch.append(text)
            size += len(text)
            if size >= batch_bytes:
                conn.executescript("".join(batch))
                batch, size = [], 0
        if batch:
            conn.executescript("".join(batch))
        for index in _INDEXES:
            conn.execute(index)
        conn.commit()


def export_languages(db_path: Path, out_path: Path, languages=tuple(CVEFIXES_LANGUAGES)) -> None:
    """Writes a smaller copy of the database holding only the rows load_cvefixes
    needs for `languages`, so it can be cached (for example as a Kaggle dataset)
    instead of re-downloading and rebuilding the full release every run."""
    unknown = set(languages) - set(CVEFIXES_LANGUAGES)
    if unknown:
        raise ValueError(f"Unsupported languages {sorted(unknown)}; expected some of {sorted(CVEFIXES_LANGUAGES)}")
    names = [CVEFIXES_LANGUAGES[lang] for lang in languages]
    Path(out_path).unlink(missing_ok=True)
    with closing(sqlite3.connect(out_path)) as conn:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("ATTACH DATABASE ? AS src", (f"file:{db_path}?mode=ro",))
        for table in NEEDED_TABLES:  # same column layout as the source
            (create,) = conn.execute("SELECT sql FROM src.sqlite_master WHERE type='table' AND name=?",
                                     (table,)).fetchone()
            conn.execute(create)
        marks = ",".join("?" * len(names))
        conn.execute(f"INSERT INTO file_change SELECT * FROM src.file_change "
                     f"WHERE programming_language IN ({marks})", names)
        conn.execute("INSERT INTO method_change SELECT * FROM src.method_change "
                     "WHERE file_change_id IN (SELECT file_change_id FROM file_change)")
        conn.execute("INSERT INTO fixes SELECT * FROM src.fixes WHERE hash IN (SELECT hash FROM file_change)")
        conn.execute("INSERT INTO cwe_classification SELECT * FROM src.cwe_classification "
                     "WHERE cve_id IN (SELECT cve_id FROM fixes)")
        conn.commit()
        conn.execute("DETACH DATABASE src")
        for index in _INDEXES:
            conn.execute(index)
        conn.commit()

_QUERY = """
SELECT m.file_change_id, m.signature, m.before_change, m.code,
       f.filename, f.hash, fx.repo_url, fx.cve_id,
       COALESCE((SELECT c.cwe_id FROM cwe_classification c
                 WHERE c.cve_id = fx.cve_id ORDER BY c.cwe_id LIMIT 1), '') AS cwe_id
FROM method_change m
JOIN file_change f ON f.file_change_id = m.file_change_id
JOIN (SELECT hash, MIN(repo_url) AS repo_url, MIN(cve_id) AS cve_id
      FROM fixes GROUP BY hash) fx ON fx.hash = f.hash
WHERE f.programming_language = ?
ORDER BY m.file_change_id, m.signature, m.before_change DESC
"""


def load_cvefixes(db_path: Path, language: str) -> list[FunctionRecord]:
    """Returns one record per changed method of `language` ("python",
    "javascript", "go" or "php"). A vulnerable record carries the fixed code
    in source_after, so the lines the fix touched can be located later.
    Methods whose code did not change between the two versions (CVEfixes
    lists some whose only change was elsewhere in the file) are dropped,
    since they would appear once as vulnerable and once as safe."""
    if language not in CVEFIXES_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; expected one of {sorted(CVEFIXES_LANGUAGES)}")
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA temp_store=MEMORY")  # no temporary files on disk while sorting
        rows = conn.execute(_QUERY, (CVEFIXES_LANGUAGES[language],)).fetchall()

    # Pair each method's two versions: key = (file change, signature).
    versions: dict[tuple, dict] = {}
    for file_change_id, signature, before_change, code, filename, commit, repo, cve, cwe in rows:
        entry = versions.setdefault((file_change_id, signature), {"meta": (filename, commit, repo, cve, cwe)})
        entry["before" if str(before_change) == "True" else "after"] = code or ""

    records = []
    for entry in versions.values():
        before, after = entry.get("before"), entry.get("after")
        if before is not None and after is not None and before.strip() == after.strip():
            continue
        filename, commit, repo, cve, cwe = entry["meta"]
        common = dict(function_id=repo, language=language, cve_id=cve, cwe_id=cwe,
                      commit_id=commit, file_name=filename)
        if before:
            records.append(FunctionRecord(sample_id=len(records), label=1, source_before=before,
                                          source_after=after or "", **common))
        if after:
            records.append(FunctionRecord(sample_id=len(records), label=0, source_before=after,
                                          source_after="", **common))
    return records
