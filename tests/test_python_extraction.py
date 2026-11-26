"""Python function extraction: what must be found, and what must be ignored."""
import ast

from aegis.parsing.function_extractor import extract_functions, to_standalone

SOURCE = '''import os

TIMEOUT = 5
square = lambda x: x * x


def plain(host):
    os.system("ping " + host)


async def fetch(url):
    return await get(url)


@app.route("/run")
@login_required
def decorated(cmd):
    return eval(cmd)


class Service:
    def __init__(self, db):
        self.db = db

    @staticmethod
    def helper(q):
        def inner(x):
            return x + q
        return inner


if __name__ == "__main__":
    plain("localhost")
'''


def _by_name():
    return {f.name: f for f in extract_functions(SOURCE, "python")}


def test_finds_every_named_function_with_its_line():
    found = {name: f.start_line for name, f in _by_name().items()}
    assert found == {"plain": 7, "fetch": 11, "decorated": 17, "__init__": 22, "helper": 26, "inner": 27}


def test_ignores_lambdas_and_module_level_code():
    sources = [f.source for f in extract_functions(SOURCE, "python")]
    assert not any("lambda" in s or "__main__" in s or "TIMEOUT" in s for s in sources)


def test_async_function_keeps_its_async_keyword():
    assert _by_name()["fetch"].source.startswith("async def fetch")


def test_decorators_are_not_part_of_the_function_source():
    # The model scores the function body; decorators sit outside it in the file.
    assert _by_name()["decorated"].source.startswith("def decorated(cmd):")


def test_every_function_becomes_valid_standalone_python():
    for f in extract_functions(SOURCE, "python"):
        ast.parse(to_standalone(f.source, "python"))  # raises SyntaxError if not


def test_nested_function_appears_both_inside_its_parent_and_on_its_own():
    by_name = _by_name()
    assert "def inner" in by_name["helper"].source
    assert by_name["inner"].source.startswith("def inner(x):")


def test_file_with_no_functions_gives_nothing():
    assert extract_functions("x = 1\nprint(x)\n", "python") == []


def test_broken_file_still_yields_the_intact_function():
    broken = "def good(a):\n    return a\n\ndef bad(:\n"
    assert "good" in [f.name for f in extract_functions(broken, "python")]
