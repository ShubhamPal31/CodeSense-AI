import pytest

from app.analysis.graph import CallEdge, SymbolRef, Trace, TraceStep
from app.analysis.render import render_call_trace
from app.cli import main

FILES = {
    "shop/auth.py": (
        "import hashlib\n"
        "\n"
        "def verify_token(token):\n"  # 3
        "    return decode_token(token)\n"
        "\n"
        "def decode_token(token):\n"
        "    return hashlib.md5(token)\n"
    ),
    "shop/api.py": (
        "from shop.auth import verify_token, decode_token\n"  # 1
        "\n"
        "def handle(req):\n"  # 3
        "    verify_token(req.token)\n"  # 4
        "    return render(req)\n"
        "\n"
        "def render(req):\n"  # 7
        "    return handle(req)\n"  # 8   cycle: handle <-> render
        "\n"
        "def other():\n"
        '    verify_token("x")\n'  # 11
        '    verify_token("y")\n'  # 12
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",
    "shop/models.py": "class Base:\n    pass\n\nclass Child(Base):\n    pass\n",
    "one/util.py": "def helper():\n    pass\n",
    "two/util.py": "def helper():\n    pass\n",
    "tests/test_api.py": "from shop.api import handle\n\ndef test_handle():\n    handle(1)\n",
}


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def repo(tmp_path, capsys):
    root = tmp_path / "shop_repo"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    assert main(["index", str(root), "--no-embed"]) == 0
    capsys.readouterr()
    return root


def run(capsys, *argv) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- callers / callees --------------------------------------------------------------------


def test_callers_lists_each_caller_with_its_call_sites(repo, capsys) -> None:
    code, out, _ = run(capsys, "callers", str(repo), "verify_token")
    assert code == 0
    assert out.splitlines()[0] == "Callers of shop.auth.verify_token (shop/auth.py:3-4)"
    assert "  shop.api.handle  (shop/api.py:4)" in out
    assert "  shop.api.other  (shop/api.py:11, 12)" in out  # two sites of one caller: one line
    assert "note: only links of high and medium confidence are shown." in out
    assert "Python is dynamic" in out


def test_module_level_callers_and_tests_are_labelled_and_filterable(repo, capsys) -> None:
    _, out, _ = run(capsys, "callers", str(repo), "handle")
    assert "<module level of shop/cli.py>  (shop/cli.py:3)" in out
    assert "tests.test_api.test_handle  (tests/test_api.py:4)" in out
    _, out, _ = run(capsys, "callers", str(repo), "handle", "--no-tests")
    assert "test_handle" not in out and "shop.api.render" in out


def test_callers_of_callers_form_an_indented_tree(repo, capsys) -> None:
    _, out, _ = run(capsys, "callers", str(repo), "decode_token", "--depth", "3", "--no-tests")
    lines = out.splitlines()
    assert "  shop.auth.verify_token  (shop/auth.py:4)" in lines
    assert "    shop.api.handle  (shop/api.py:4)" in lines
    assert "    shop.api.other  (shop/api.py:11, 12)" in lines
    assert "      shop.api.render  (shop/api.py:8)" in lines  # a caller of handle, one level deeper


def test_cycles_are_marked_not_repeated(repo, capsys) -> None:
    _, out, _ = run(capsys, "flow", str(repo), "handle", "--depth", "5")
    assert out.count("shop.api.handle") >= 2 and "(already shown above)" in out
    assert len(out.splitlines()) < 20


def test_flow_defaults_to_three_levels_of_callees(repo, capsys) -> None:
    _, out, _ = run(capsys, "flow", str(repo), "handle")
    lines = out.splitlines()
    assert lines[0].startswith("Calls made by shop.api.handle")
    assert "  shop.auth.verify_token  (shop/api.py:4)" in lines
    assert "    shop.auth.decode_token  (shop/auth.py:4)" in lines


def test_callees_stop_at_depth_one(repo, capsys) -> None:
    _, out, _ = run(capsys, "callees", str(repo), "handle")
    assert "shop.auth.verify_token" in out and "decode_token" not in out


def test_a_function_without_callers_says_so(repo, capsys) -> None:
    _, out, _ = run(capsys, "callers", str(repo), "other")
    assert "No callers found." in out and "Python is dynamic" in out


def test_inheritance_is_reached_with_kind(repo, capsys) -> None:
    _, out, _ = run(capsys, "callers", str(repo), "Base", "--kind", "inherit")
    assert "[inherit]" in out and "shop/models.py:4" in out


# --- errors -------------------------------------------------------------------------------


def test_an_ambiguous_symbol_lists_the_candidates(repo, capsys) -> None:
    code, out, err = run(capsys, "callers", str(repo), "helper")
    assert code == 2 and out == ""
    assert "ambiguous" in err and "one.util.helper" in err and "two.util.helper" in err
    assert run(capsys, "callers", str(repo), "two.util.helper")[0] == 0  # a longer name works


def test_unknown_symbol_and_bad_depth_are_clear_errors(repo, capsys) -> None:
    code, _, err = run(capsys, "callers", str(repo), "no_such_thing")
    assert code == 2 and "no function, method or class named 'no_such_thing'" in err
    code, _, err = run(capsys, "callers", str(repo), "handle", "--depth", "0")
    assert code == 2 and "--depth" in err


def test_graph_commands_before_indexing_are_errors(tmp_path, capsys) -> None:
    root = tmp_path / "bare"
    root.mkdir()
    (root / "a.py").write_bytes(b"def f():\n    pass\n")
    code, _, err = run(capsys, "callers", str(root), "f")
    assert code == 2 and "run `index` first" in err
    main(["scan", str(root)])  # scanned but not chunked
    capsys.readouterr()
    assert run(capsys, "callers", str(root), "f")[0] == 2


# --- imports / dependents -----------------------------------------------------------------


def test_imports_lists_files_with_names_and_deduplicated_lines(repo, capsys) -> None:
    code, out, _ = run(capsys, "imports", str(repo), "shop/api.py")
    assert code == 0
    assert "  shop/auth.py  verify_token, decode_token  (line 1)" in out  # one line, two names
    assert "External" not in out


def test_imports_can_list_external_modules_once_each(repo, capsys) -> None:
    _, out, _ = run(capsys, "imports", str(repo), "shop.auth", "--external")
    assert "External modules (not in the repository):" in out
    assert out.count("hashlib") == 1 and "  hashlib  (line 1)" in out


def test_dependents_show_what_a_change_would_reach(repo, capsys) -> None:
    _, out, _ = run(capsys, "dependents", str(repo), "shop/auth.py", "--no-tests")
    lines = out.splitlines()
    assert "  shop/api.py  verify_token, decode_token  (line 1)" in lines
    assert "    shop/cli.py  handle  (line 1)" in lines  # depth 2 by default
    assert not any("tests/" in line for line in lines)


def test_dependents_depth_one_and_tests(repo, capsys) -> None:
    _, out, _ = run(capsys, "dependents", str(repo), "shop/api.py", "--depth", "1")
    assert "tests/test_api.py" in out and "shop/cli.py" in out


def test_file_errors(repo, capsys) -> None:
    code, _, err = run(capsys, "imports", str(repo), "nope.py")
    assert code == 2 and "no file matching 'nope.py'" in err
    code, _, err = run(capsys, "imports", str(repo), "util.py")
    assert code == 2 and "ambiguous" in err and "one/util.py" in err and "two/util.py" in err


# --- rendering details that are hard to produce from real code ---------------------------


def sym(i: int, name: str) -> SymbolRef:
    return SymbolRef(i, name, "function", "m.py", i, i + 1)


def test_weaker_confidence_and_other_kinds_are_flagged_in_the_output() -> None:
    root, caller = sym(1, "m.target"), sym(2, "m.caller")
    edge = CallEdge(caller, root, "target", "decorate", "m.py", 9, "medium")
    result = Trace(root, "callers", [TraceStep(1, edge, caller, False)])
    out = render_call_trace(result, min_confidence="low")
    assert "m.caller  (m.py:9)  [medium] [decorate]" in out
    assert "high, medium and low" in out


def test_a_truncated_trace_says_so() -> None:
    result = Trace(sym(1, "m.f"), "callees", [], truncated=True)
    assert "cut off" in render_call_trace(result)
