"""CVEfixes loader, tested against a tiny database built with CVEfixes' table layout."""
import gzip
import sqlite3

import pytest

from aegis.dataset.cvefixes_loader import build_database, export_languages, load_cvefixes
from aegis.dataset.leak_free_split import assert_no_leakage, group_aware_split

VULN = "def run(host):\n    os.system('ping ' + host)\n"
FIXED = "def run(host):\n    subprocess.run(['ping', host])\n"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "CVEfixes.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE fixes (cve_id TEXT, hash TEXT, repo_url TEXT);
        CREATE TABLE file_change (file_change_id TEXT, hash TEXT, filename TEXT, programming_language TEXT);
        CREATE TABLE method_change (method_change_id TEXT, file_change_id TEXT, name TEXT, signature TEXT,
                                    before_change TEXT, code TEXT);
        CREATE TABLE cwe_classification (cve_id TEXT, cwe_id TEXT);
    """)
    conn.executemany("INSERT INTO fixes VALUES (?,?,?)", [
        ("CVE-2024-0001", "c1", "https://github.com/a/proj"),
        ("CVE-2024-0002", "c2", "https://github.com/b/other"),
        ("CVE-2024-0003", "c3", "https://github.com/c/cproj"),
    ])
    conn.executemany("INSERT INTO file_change VALUES (?,?,?,?)", [
        ("f1", "c1", "net.py", "Python"),
        ("f2", "c2", "util.py", "Python"),
        ("f3", "c3", "buf.c", "C"),
    ])
    conn.executemany("INSERT INTO method_change VALUES (?,?,?,?,?,?)", [
        ("m1", "f1", "run", "run(host)", "True", VULN),
        ("m2", "f1", "run", "run(host)", "False", FIXED),
        ("m3", "f2", "same", "same(x)", "True", "def same(x):\n    return x\n"),   # code unchanged
        ("m4", "f2", "same", "same(x)", "False", "def same(x):\n    return x\n"),
        ("m5", "f2", "new", "new(y)", "False", "def new(y):\n    return y\n"),     # added by the fix
        ("m6", "f3", "copy", "copy(s)", "True", "void copy(char *s) {}"),
    ])
    conn.execute("INSERT INTO cwe_classification VALUES ('CVE-2024-0001', 'CWE-78')")
    conn.commit()
    conn.close()
    return path


def test_database_rebuilt_from_a_gzipped_dump_keeps_only_needed_tables(db, tmp_path):
    src = sqlite3.connect(db)
    src.execute("CREATE TABLE commits (hash TEXT, msg TEXT)")
    src.execute("INSERT INTO commits VALUES ('c1', 'fix; with a semicolon\nand a newline')")
    src.commit()
    dump = tmp_path / "CVEfixes.sql.gz"
    with gzip.open(dump, "wt", encoding="utf-8") as f:
        f.write("\n".join(src.iterdump()) + "\n")
    src.close()

    rebuilt = tmp_path / "rebuilt.db"
    build_database(dump, rebuilt, batch_bytes=1)  # tiny batches exercise the batching path
    tables = {r[0] for r in sqlite3.connect(rebuilt).execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"fixes", "file_change", "method_change", "cwe_classification"}
    assert load_cvefixes(rebuilt, "python") == load_cvefixes(db, "python")


def test_rebuilt_database_indexes_the_joined_columns(db, tmp_path):
    """Without indexes the load query builds huge temporary indexes over every
    language's methods, which failed with a disk I/O error on Kaggle."""
    dump = tmp_path / "CVEfixes.sql"
    src = sqlite3.connect(db)
    dump.write_text("\n".join(src.iterdump()) + "\n", encoding="utf-8")
    src.close()

    rebuilt = tmp_path / "rebuilt.db"
    build_database(dump, rebuilt)
    conn = sqlite3.connect(rebuilt)
    indexed = {(r[0], r[1]) for r in conn.execute(
        "SELECT tbl_name, name FROM sqlite_master WHERE type='index'")}
    plan = " ".join(r[3] for r in conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM method_change WHERE file_change_id = 'f1'"))
    conn.close()
    assert {t for t, _ in indexed} == {"method_change", "file_change", "fixes", "cwe_classification"}
    assert "idx_method_change_file" in plan


def test_before_fix_is_vulnerable_and_after_is_safe(db):
    run = [r for r in load_cvefixes(db, "python") if "run" in r.source_before]
    vuln = [r for r in run if r.label == 1]
    safe = [r for r in run if r.label == 0]
    assert len(vuln) == 1 and vuln[0].source_before == VULN and vuln[0].source_after == FIXED
    assert len(safe) == 1 and safe[0].source_before == FIXED and safe[0].source_after == ""


def test_metadata_comes_from_the_fix(db):
    r = next(r for r in load_cvefixes(db, "python") if r.label == 1)
    assert (r.function_id, r.cve_id, r.cwe_id, r.commit_id, r.file_name) == \
        ("https://github.com/a/proj", "CVE-2024-0001", "CWE-78", "c1", "net.py")


def test_unchanged_methods_are_dropped(db):
    assert not any("def same" in r.source_before for r in load_cvefixes(db, "python"))


def test_method_added_by_the_fix_is_kept_as_safe(db):
    new = [r for r in load_cvefixes(db, "python") if "def new" in r.source_before]
    assert [r.label for r in new] == [0]


def test_other_languages_are_excluded(db):
    assert not any("void copy" in r.source_before for r in load_cvefixes(db, "python"))


def test_unknown_language_is_rejected(db):
    with pytest.raises(ValueError):
        load_cvefixes(db, "cobol")


def test_both_versions_of_a_function_stay_on_one_side_of_the_split(db):
    records = load_cvefixes(db, "python")
    train, val, test = group_aware_split(records, train_frac=0.5, val_frac=0.0)
    assert_no_leakage(train, val, test)
    run_sides = {name for name, part in (("train", train), ("val", val), ("test", test))
                 for r in part if "def run" in r.source_before}
    assert len(run_sides) == 1


def test_training_pipeline_loads_cvefixes_by_dataset_name(db):
    from aegis.pipeline.build_training_graphs import load_dataset

    assert load_dataset("cvefixes-python", db) == load_cvefixes(db, "python")


def test_exported_copy_keeps_only_the_chosen_languages(db, tmp_path):
    small = tmp_path / "small.db"
    export_languages(db, small, ["python"])

    assert load_cvefixes(small, "python") == load_cvefixes(db, "python")
    conn = sqlite3.connect(small)
    languages = {r[0] for r in conn.execute("SELECT programming_language FROM file_change")}
    repos = {r[0] for r in conn.execute("SELECT repo_url FROM fixes")}
    conn.close()
    assert languages == {"Python"}
    assert "https://github.com/c/cproj" not in repos  # the C fix is left out


def test_export_rejects_an_unknown_language(db, tmp_path):
    with pytest.raises(ValueError):
        export_languages(db, tmp_path / "small.db", ["cobol"])
