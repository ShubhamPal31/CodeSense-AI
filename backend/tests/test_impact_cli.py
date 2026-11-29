import pytest

from app.analysis.impact import AffectedItem, Impact
from app.analysis.impact_render import MAX_TESTS_SHOWN, render_impact
from app.cli import main

FILES = {
    "shop/auth.py": (
        "def verify_token(token):\n"
        "    return decode_token(token)\n"
        "\n"
        "def decode_token(token):\n"
        "    return token.strip()\n"
    ),
    "shop/api.py": (
        "from shop.auth import verify_token\n"
        "\n"
        "def handle(req):\n"
        "    verify_token(req.token)\n"
        "\n"
        "def other():\n"
        '    verify_token("x")\n'
        '    verify_token("y")\n'
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",
    "shop/lonely.py": "def lonely():\n    return 1\n",
    "tests/test_auth.py": "from shop.auth import verify_token\n\ndef test_verify():\n    verify_token('t')\n",
    "tests/test_api.py": "from shop.api import handle\n\ndef test_handle():\n    handle(1)\n",
    "tests/test_misc.py": "from shop.auth import decode_token\n\nx = 1\n",
    "one/util.py": "def helper():\n    pass\n",
    "two/util.py": "def helper():\n    pass\n",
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


def test_symbol_impact_report_groups_by_distance_and_lists_tests(repo, capsys) -> None:
    code, out, _ = run(capsys, "impact", str(repo), "decode_token")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "Impact of changing function or class shop.auth.decode_token (shop/auth.py:4-5)"
    assert "  4 functions or scripts in 3 files depend on it (up to 3 steps away)." in lines
    assert "Directly (call or use it):" in lines and "  shop.auth.verify_token  (shop/auth.py:2)" in lines
    assert "Through one other:" in lines
    assert "  shop.api.handle  via verify_token  (shop/api.py:4)" in lines
    assert "  shop.api.other  via verify_token  (shop/api.py:7, 8)" in lines  # sites sorted, merged
    assert "Through 2 others:" in lines and "  <module level of shop/cli.py>  via handle  (shop/cli.py:3)" in lines
    assert "note: only links of high and medium confidence are followed." in out
    assert "Python is dynamic" in out


def test_tests_are_split_into_in_the_chain_and_import_only(repo, capsys) -> None:
    _, out, _ = run(capsys, "impact", str(repo), "verify_token", "--depth", "2")
    assert "Tests to run (3):" in out
    chain, rest = out.split("only import an affected file")
    assert "tests/test_auth.py" in chain and "tests/test_api.py" in chain
    assert "tests/test_misc.py" in rest and "tests/test_misc.py" not in chain


def test_file_impact_report(repo, capsys) -> None:
    code, out, _ = run(capsys, "impact", str(repo), "shop/auth.py")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "Impact of changing file shop/auth.py (shop/auth.py)"
    assert "  2 files import it, directly or through others (up to 3 steps away)." in lines
    assert "Directly (import it):" in lines and "  shop/api.py  (line 1)" in lines
    assert "  shop/cli.py  via shop/api.py  (line 1)" in lines
    assert "dynamic imports (importlib) are not seen" in out
    assert "Python is dynamic" not in out  # that note is about calls


def test_a_dotted_module_name_means_the_file(repo, capsys) -> None:
    _, out, _ = run(capsys, "impact", str(repo), "shop.auth")
    assert out.startswith("Impact of changing file shop/auth.py")


def test_depth_limits_the_report(repo, capsys) -> None:
    _, out, _ = run(capsys, "impact", str(repo), "decode_token", "--depth", "1")
    assert "Through one other" not in out and "1 function or script in 1 file" in out


def test_nothing_depends_on_it_and_it_may_be_untested(repo, capsys) -> None:
    _, out, _ = run(capsys, "impact", str(repo), "lonely")
    assert "No callers, subclasses or decorator uses were found in the analysed code (outside tests)." in out
    assert "Tests: none found that call or import the affected code, so this change may be untested." in out


def test_an_ambiguous_name_lists_function_candidates(repo, capsys) -> None:
    code, out, err = run(capsys, "impact", str(repo), "helper")
    assert code == 2 and out == ""
    assert "ambiguous" in err and "one.util.helper" in err and "two.util.helper" in err
    code, _, err = run(capsys, "impact", str(repo), "util.py")  # files are listed as paths
    assert code == 2 and "one/util.py" in err and "two/util.py" in err


def test_errors(repo, capsys) -> None:
    code, _, err = run(capsys, "impact", str(repo), "no_such_thing")
    assert code == 2 and "no function, class or file matching 'no_such_thing'" in err
    code, _, err = run(capsys, "impact", str(repo), "handle", "--depth", "0")
    assert code == 2 and "--depth" in err


def test_impact_before_indexing_is_an_error(tmp_path, capsys) -> None:
    root = tmp_path / "bare"
    root.mkdir()
    (root / "a.py").write_bytes(b"def f():\n    pass\n")
    assert run(capsys, "impact", str(root), "f")[0] == 2


# --- rendering details that are awkward to build from real code ---------------------------


def make_impact(**overrides) -> Impact:
    values = {
        "kind": "symbol",
        "target": "m.f",
        "location": "m.py:1-2",
        "depth": 3,
        "min_confidence": "medium",
        "items": [AffectedItem("m.g", "m.py", 1, "m.f", ("m.py:9",), False)],
    }
    values.update(overrides)
    return Impact(**values)


def test_long_test_lists_are_cut_with_a_count() -> None:
    tests = [AffectedItem(f"t.test_{i}", f"tests/test_{i:03}.py", 1, "m.f", (f"tests/test_{i:03}.py:2",), True)
             for i in range(MAX_TESTS_SHOWN + 7)]
    out = render_impact(make_impact(items=make_impact().items + tests))
    assert f"Tests to run ({MAX_TESTS_SHOWN + 7}):" in out
    assert out.count("tests/test_") == MAX_TESTS_SHOWN
    assert "... and 7 more" in out


def test_truncation_and_confidence_wording_are_reported() -> None:
    out = render_impact(make_impact(truncated=True, min_confidence="low"))
    assert "cut off at its size limit" in out and "high, medium and low confidence" in out


def test_singular_wording() -> None:
    out = render_impact(make_impact(depth=1))
    assert "1 function or script in 1 file depend on it (up to 1 step away)." in out


def test_tests_are_listed_closest_first_with_their_distance(repo, capsys) -> None:
    _, out, _ = run(capsys, "impact", str(repo), "verify_token", "--depth", "2")
    lines = out.splitlines()
    assert "  in the chain, closest first (they call or import the changed code):" in lines
    assert "    tests/test_auth.py  directly" in lines  # calls verify_token itself
    assert "    tests/test_api.py  via 1 other" in lines  # reaches it through handle
    assert lines.index("    tests/test_auth.py  directly") < lines.index("    tests/test_api.py  via 1 other")
    assert "    tests/test_misc.py" in lines  # import-only tests carry no distance label


def test_distance_labels_for_longer_chains() -> None:
    from app.analysis.impact_render import _distance_label

    assert [_distance_label(d) for d in (1, 2, 3, 4)] == ["directly", "via 1 other", "via 2 others", "via 3 others"]


def test_max_tests_caps_the_named_tests_but_keeps_the_total_and_the_closest() -> None:
    tests = [
        AffectedItem(f"t.test_{i}", f"tests/test_{i:02}.py", 1 + i // 5, "m.f", (f"tests/test_{i:02}.py:2",), True)
        for i in range(20)
    ]
    out = render_impact(make_impact(items=make_impact().items + tests), max_tests=5)
    assert "Tests to run (20):" in out
    assert out.count("tests/test_") == 5 and "... and 15 more" in out
    assert "tests/test_00.py  directly" in out  # the closest come first
    assert "tests/test_19.py" not in out
