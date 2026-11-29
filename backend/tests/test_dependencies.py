import pytest

from app.analysis.dependencies import (
    find_files,
    group_by_file,
    imports_of,
    trace_files,
)
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository

FILES = {
    "shop/auth.py": "import hashlib\n\ndef verify(token):\n    return hashlib.md5(token)\n",
    "shop/cart.py": "from shop.auth import verify\n\ndef add_item(cart, item):\n    verify(item)\n",
    "shop/api.py": (
        "from shop.auth import verify, decode\n"  # line 1 and 2 import the same file twice
        "from shop.cart import add_item\n"
        "import shop.auth\n"
        "\n"
        "def handle(req):\n    verify(req)\n    add_item(req, req)\n"
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",
    "shop/rel.py": "from .auth import verify\n\ndef again(t):\n    return verify(t)\n",
    "shop/pkg/__init__.py": "from shop.pkg.inner import f\n",
    "shop/pkg/inner.py": "def f():\n    return 1\n",
    "shop/a.py": "from shop.b import y\n\nx = 1\n",
    "shop/b.py": "from shop.a import x\n\ny = 2\n",
    "tests/test_api.py": "from shop.api import handle\n\ndef test_it():\n    handle(1)\n",
    "one/util.py": "def helper():\n    pass\n",
    "two/util.py": "def helper():\n    pass\n",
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


def one(session, repo_id, name):
    (ref,) = find_files(session, repo_id, name)
    return ref


# --- finding files ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["shop/auth.py", "auth.py", "shop.auth", "/shop/auth.py"])
def test_a_file_can_be_named_by_path_suffix_or_dotted_module(session, repo_id, name) -> None:
    assert [r.path for r in find_files(session, repo_id, name)] == ["shop/auth.py"]


def test_a_dotted_name_also_finds_a_package(session, repo_id) -> None:
    assert [r.path for r in find_files(session, repo_id, "shop.pkg")] == ["shop/pkg/__init__.py"]


def test_an_ambiguous_name_lists_every_candidate(session, repo_id) -> None:
    assert [r.path for r in find_files(session, repo_id, "util.py")] == ["one/util.py", "two/util.py"]
    assert [r.path for r in find_files(session, repo_id, "two/util.py")] == ["two/util.py"]


def test_unknown_blank_and_partial_names_find_nothing(session, repo_id) -> None:
    for name in ("nope.py", "  ", "uth.py", "%.py", "shop/au_h.py"):
        assert find_files(session, repo_id, name) == []


# --- direct edges -------------------------------------------------------------------------


def test_imports_lists_what_a_file_pulls_in_with_lines_and_names(session, repo_id) -> None:
    api = one(session, repo_id, "shop/api.py")
    edges = imports_of(session, repo_id, api.id, "imports")
    assert [(e.imported.path, e.line, e.imported_name) for e in edges] == [
        ("shop/auth.py", 1, "verify"),
        ("shop/auth.py", 1, "decode"),
        ("shop/cart.py", 2, "add_item"),
        ("shop/auth.py", 3, None),  # plain `import shop.auth`
    ]
    assert all(e.importer == api for e in edges)


def test_external_imports_are_hidden_unless_asked_for(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    assert imports_of(session, repo_id, auth.id, "imports") == []
    (edge,) = imports_of(session, repo_id, auth.id, "imports", include_external=True)
    assert edge.imported is None and edge.module == "hashlib" and edge.line == 1


def test_imported_by_lists_the_files_that_depend_on_this_one(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    edges = imports_of(session, repo_id, auth.id, "imported_by")
    assert sorted({e.importer.path for e in edges}) == ["shop/api.py", "shop/cart.py", "shop/rel.py"]
    assert all(e.imported == auth for e in edges)


def test_relative_imports_are_resolved(session, repo_id) -> None:
    (edge,) = imports_of(session, repo_id, one(session, repo_id, "shop/rel.py").id, "imports")
    assert edge.imported.path == "shop/auth.py" and edge.level == 1


def test_tests_can_be_left_out_of_the_dependents(session, repo_id) -> None:
    api = one(session, repo_id, "shop/api.py")
    both = imports_of(session, repo_id, api.id, "imported_by")
    assert {e.importer.path for e in both} == {"shop/cli.py", "tests/test_api.py"}
    source_only = imports_of(session, repo_id, api.id, "imported_by", include_tests=False)
    assert {e.importer.path for e in source_only} == {"shop/cli.py"}


def test_a_file_nobody_imports_has_no_dependents(session, repo_id) -> None:
    assert imports_of(session, repo_id, one(session, repo_id, "shop/cli.py").id, "imported_by") == []


def test_dependents_are_scoped_to_one_repository(session, repo_id, tmp_path) -> None:
    other = tmp_path / "other"
    (other / "shop").mkdir(parents=True)
    (other / "shop" / "auth.py").write_bytes(b"def verify(t):\n    pass\n")
    (other / "shop" / "use.py").write_bytes(b"from shop.auth import verify\n")
    other_id = scan_and_store(session, other).repo_id
    analyse_repository(session, other_id)
    auth = one(session, other_id, "shop/auth.py")
    assert {e.importer.path for e in imports_of(session, other_id, auth.id, "imported_by")} == {"shop/use.py"}


# --- grouping -----------------------------------------------------------------------------


def test_group_by_file_merges_lines_and_names_per_file(session, repo_id) -> None:
    api = one(session, repo_id, "shop/api.py")
    groups = group_by_file(imports_of(session, repo_id, api.id, "imports"), "imports")
    assert [(g.file.path, g.lines, g.names) for g in groups] == [
        ("shop/auth.py", [1, 1, 3], ["verify", "decode"]),
        ("shop/cart.py", [2], ["add_item"]),
    ]


def test_group_by_file_for_dependents_groups_by_importer(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    groups = group_by_file(imports_of(session, repo_id, auth.id, "imported_by"), "imported_by")
    assert [g.file.path for g in groups] == ["shop/api.py", "shop/cart.py", "shop/rel.py"]
    assert groups[0].names == ["verify", "decode"]


def test_group_by_file_keeps_external_modules_apart(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    groups = group_by_file(imports_of(session, repo_id, auth.id, "imports", include_external=True), "imports")
    assert [(g.file, g.module) for g in groups] == [(None, "hashlib")]


# --- tracing ------------------------------------------------------------------------------


def shape(result):
    return [
        (s.depth, s.reached.path if s.reached else None, s.repeat) for s in result.steps
    ]


def test_dependents_trace_is_the_blast_radius_of_a_change(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    result = trace_files(session, repo_id, auth, "imported_by", depth=3, include_tests=False)
    assert result.root == auth and not result.truncated
    assert shape(result) == [
        (1, "shop/api.py", False),
        (1, "shop/api.py", True),  # imports auth twice: second line, not expanded again
        (1, "shop/api.py", True),
        (1, "shop/cart.py", False),
        (1, "shop/rel.py", False),
        (2, "shop/cli.py", False),  # api.py is imported by cli.py
        (2, "shop/api.py", True),  # cart.py is imported by api.py
    ]


def test_depth_limits_how_far_the_trace_goes(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    result = trace_files(session, repo_id, auth, "imported_by", depth=1, include_tests=False)
    assert {s.depth for s in result.steps} == {1}


def test_imports_trace_follows_dependencies_downward(session, repo_id) -> None:
    result = trace_files(session, repo_id, one(session, repo_id, "shop/cli.py"), "imports", depth=3)
    paths = [s.reached.path for s in result.steps if not s.repeat]
    assert paths[:3] == ["shop/api.py", "shop/auth.py", "shop/cart.py"]


def test_import_cycles_terminate(session, repo_id) -> None:
    result = trace_files(session, repo_id, one(session, repo_id, "shop/a.py"), "imports", depth=10)
    assert shape(result) == [(1, "shop/b.py", False), (2, "shop/a.py", True)]


def test_a_large_trace_is_cut_off_and_says_so(session, repo_id) -> None:
    auth = one(session, repo_id, "shop/auth.py")
    assert trace_files(session, repo_id, auth, "imported_by", depth=5, max_nodes=2).truncated is True


def test_depth_must_be_positive(session, repo_id) -> None:
    with pytest.raises(ValueError, match="depth"):
        trace_files(session, repo_id, one(session, repo_id, "shop/a.py"), "imports", depth=0)
