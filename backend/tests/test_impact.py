import pytest

from app.analysis.dependencies import find_files
from app.analysis.graph import find_symbols
from app.analysis.impact import file_impact, find_targets, symbol_impact
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository

FILES = {
    "shop/auth.py": (
        "def verify_token(token):\n"  # 1
        "    return decode_token(token)\n"
        "\n"
        "def decode_token(token):\n"  # 4
        "    return token.strip()\n"
    ),
    "shop/api.py": (
        "from shop.auth import verify_token\n"  # 1
        "\n"
        "def handle(req):\n"  # 3
        "    verify_token(req.token)\n"  # 4
        "\n"
        "def other():\n"  # 6
        '    verify_token("x")\n'  # 7
        '    verify_token("y")\n'  # 8
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",  # module-level call, line 3
    "shop/models.py": "class Base:\n    pass\n\nclass Child(Base):\n    pass\n",
    "tests/test_auth.py": (
        "from shop.auth import verify_token\n\ndef test_verify():\n    verify_token('t')\n"  # line 4
    ),
    "tests/test_api.py": "from shop.api import handle\n\ndef test_handle():\n    handle(1)\n",  # line 4
    "tests/test_misc.py": "from shop.auth import decode_token\n\nx = 1\n",  # imports, calls nothing
}


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_id(session, tmp_path):
    root = tmp_path / "shop_repo"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    return rid


def sym(session, repo_id, name):
    (s,) = find_symbols(session, repo_id, name)
    return s


def file(session, repo_id, name):
    (f,) = find_files(session, repo_id, name)
    return f


def by_name(impact):
    return {i.name: i for i in impact.items}


# --- symbol impact ------------------------------------------------------------------------


def test_symbol_impact_follows_callers_outward_with_depth_and_sites(session, repo_id) -> None:
    impact = symbol_impact(session, repo_id, sym(session, repo_id, "decode_token"), depth=3)
    assert (impact.kind, impact.target, impact.location) == (
        "symbol", "shop.auth.decode_token", "shop/auth.py:4-5"
    )
    items = by_name(impact)
    assert items["shop.auth.verify_token"].depth == 1
    assert items["shop.auth.verify_token"].via == "shop.auth.decode_token"
    assert items["shop.auth.verify_token"].sites == ("shop/auth.py:2",)
    assert items["shop.api.handle"].depth == 2 and items["shop.api.handle"].via == "shop.auth.verify_token"
    assert items["shop.api.other"].depth == 2
    assert items["shop.api.other"].sites == ("shop/api.py:7", "shop/api.py:8")  # both call sites
    assert items["<module level of shop/cli.py>"].depth == 3  # script code is a dead end


def test_depth_limits_the_reach(session, repo_id) -> None:
    near = symbol_impact(session, repo_id, sym(session, repo_id, "decode_token"), depth=1)
    assert [i.name for i in near.items] == ["shop.auth.verify_token"]


def test_production_and_tests_are_separated(session, repo_id) -> None:
    impact = symbol_impact(session, repo_id, sym(session, repo_id, "verify_token"), depth=2)
    assert sorted(i.name for i in impact.production) == [
        "<module level of shop/cli.py>", "shop.api.handle", "shop.api.other",
    ]  # fmt: skip
    assert impact.production_files == ["shop/api.py", "shop/cli.py"]
    # closest first: test_auth calls verify_token itself, test_api reaches it through handle
    assert impact.chain_tests == ["tests/test_auth.py", "tests/test_api.py"]
    assert impact.chain_test_depths == {"tests/test_auth.py": 1, "tests/test_api.py": 2}
    assert impact.direct_tests == ["tests/test_auth.py"]
    tests = [i for i in impact.items if i.is_test]
    assert {i.name for i in tests} == {"tests.test_auth.test_verify", "tests.test_api.test_handle"}


def test_tests_that_only_import_an_affected_file_are_listed_apart(session, repo_id) -> None:
    impact = symbol_impact(session, repo_id, sym(session, repo_id, "verify_token"), depth=2)
    assert impact.import_tests == ["tests/test_misc.py"]  # imports shop/auth.py but calls nothing
    assert impact.tests_to_run == ["tests/test_auth.py", "tests/test_api.py", "tests/test_misc.py"]


def test_a_symbol_nobody_depends_on_has_no_impact(session, repo_id) -> None:
    impact = symbol_impact(session, repo_id, sym(session, repo_id, "other"))
    assert impact.items == [] and impact.production == [] and impact.chain_tests == []


def test_subclasses_count_as_impact(session, repo_id) -> None:
    impact = symbol_impact(session, repo_id, sym(session, repo_id, "Base"))
    assert any("shop/models.py" in i.sites[0] for i in impact.items), "Child inherits from Base"
    assert impact.production_files == ["shop/models.py"]


def test_confidence_is_recorded_and_validated(session, repo_id) -> None:
    impact = symbol_impact(session, repo_id, sym(session, repo_id, "verify_token"), min_confidence="high")
    assert impact.min_confidence == "high"
    with pytest.raises(ValueError, match="min_confidence"):
        symbol_impact(session, repo_id, sym(session, repo_id, "verify_token"), min_confidence="sure")


def test_depth_must_be_positive(session, repo_id) -> None:
    with pytest.raises(ValueError, match="depth"):
        symbol_impact(session, repo_id, sym(session, repo_id, "verify_token"), depth=0)


# --- file impact --------------------------------------------------------------------------


def test_file_impact_lists_dependents_through_other_files(session, repo_id) -> None:
    impact = file_impact(session, repo_id, file(session, repo_id, "shop/auth.py"), depth=3)
    assert (impact.kind, impact.target) == ("file", "shop/auth.py")
    items = by_name(impact)
    assert items["shop/api.py"].depth == 1 and items["shop/api.py"].sites == ("shop/api.py:1",)
    assert items["shop/cli.py"].depth == 2 and items["shop/cli.py"].via == "shop/api.py"
    assert impact.production_files == ["shop/api.py", "shop/cli.py"]


def test_file_impact_collects_the_tests_that_import_it_directly_or_not(session, repo_id) -> None:
    impact = file_impact(session, repo_id, file(session, repo_id, "shop/auth.py"), depth=3)
    # importing auth.py directly (distance 1) comes before importing it through api.py (2)
    assert impact.chain_tests == ["tests/test_auth.py", "tests/test_misc.py", "tests/test_api.py"]
    assert impact.direct_tests == ["tests/test_auth.py", "tests/test_misc.py"]
    assert impact.tests_to_run == impact.chain_tests and impact.import_tests == []
    shallow = file_impact(session, repo_id, file(session, repo_id, "shop/auth.py"), depth=1)
    assert shallow.chain_tests == ["tests/test_auth.py", "tests/test_misc.py"]  # test_api is 2 away


def test_a_file_nobody_imports_has_no_impact(session, repo_id) -> None:
    assert file_impact(session, repo_id, file(session, repo_id, "shop/cli.py")).items == []


def test_a_small_impact_is_not_marked_truncated(session, repo_id) -> None:
    assert file_impact(session, repo_id, file(session, repo_id, "shop/auth.py")).truncated is False


# --- naming the target --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("verify_token", ["shop.auth.verify_token"]),  # a symbol
        ("shop.auth.verify_token", ["shop.auth.verify_token"]),
        ("shop/auth.py", ["shop/auth.py"]),  # a path
        ("auth.py", ["shop/auth.py"]),  # a file extension means a file
        ("shop.auth", ["shop/auth.py"]),  # no symbol has this name: a dotted module
        ("nope", []),
        ("  ", []),
    ],
)
def test_find_targets(session, repo_id, name, expected) -> None:
    found = find_targets(session, repo_id, name)
    assert [getattr(t, "qualified_name", None) or t.path for t in found] == expected


def test_an_ambiguous_target_returns_every_candidate(session, repo_id, tmp_path) -> None:
    extra = tmp_path / "extra"
    (extra / "a").mkdir(parents=True)
    (extra / "b").mkdir()
    (extra / "a" / "util.py").write_bytes(b"def helper():\n    pass\n")
    (extra / "b" / "util.py").write_bytes(b"def helper():\n    pass\n")
    rid = scan_and_store(session, extra).repo_id
    analyse_repository(session, rid)
    assert len(find_targets(session, rid, "helper")) == 2
    assert len(find_targets(session, rid, "util.py")) == 2
