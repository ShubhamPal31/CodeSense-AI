"""End to end: a src-layout package that re-exports through __init__.py, like Flask does.

Regression for dropping `src/` from module names: relative imports must still resolve, or the
re-export is not followed and calls fall back to a weaker "medium" match.
"""

import pytest

from app.analysis.dependencies import find_files, imports_of
from app.analysis.graph import edges_of, find_symbols
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository

FILES = {
    "src/shop/__init__.py": "from .cart import add as add\n",
    "src/shop/cart.py": "def add(cart, item):\n    cart.append(item)\n",
    "src/shop/views.py": "from . import cart\n\ndef show(c):\n    cart.add(c, 1)\n",
    "examples/run.py": "from shop import add\n\ndef run():\n    add([], 1)\n",
    "tests/test_shop.py": "from shop import add\n\ndef test_add():\n    add([], 1)\n",
}


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_id(session, tmp_path):
    root = tmp_path / "project"
    for rel, content in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    return rid


def test_symbols_are_named_without_src(session, repo_id) -> None:
    (add,) = find_symbols(session, repo_id, "shop.cart.add")
    assert add.qualified_name == "shop.cart.add" and add.path == "src/shop/cart.py"


def test_a_call_through_a_reexport_is_a_high_confidence_link(session, repo_id) -> None:
    (add,) = find_symbols(session, repo_id, "shop.cart.add")
    edges = edges_of(session, repo_id, add.id, "callers", min_confidence="high", include_tests=False)
    by_caller = {e.caller.qualified_name: e for e in edges}
    assert set(by_caller) == {"examples.run.run", "shop.views.show"}
    assert all(e.confidence == "high" for e in edges)  # not the weaker "medium" fallback


def test_the_relative_import_in_init_is_resolved(session, repo_id) -> None:
    (init,) = find_files(session, repo_id, "src/shop/__init__.py")
    (edge,) = imports_of(session, repo_id, init.id, "imports")
    assert edge.imported.path == "src/shop/cart.py" and edge.level == 1
