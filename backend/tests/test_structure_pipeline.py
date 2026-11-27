import pytest
from sqlalchemy import select
from sqlalchemy.orm import aliased

from app.db.models import File, Import, Reference, Symbol
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


def write(root, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())


def run(session, root):
    scan = scan_and_store(session, root)
    return scan, analyse_repository(session, scan.repo_id)


def symbols(session, repo_id) -> set[str]:
    return set(
        session.scalars(
            select(Symbol.qualified_name).join(File).where(File.repo_id == repo_id)
        )
    )


def refs(session, repo_id) -> dict[tuple[str, str], tuple[str | None, str]]:
    """(file, to_name) -> (resolved qualified name, confidence)"""
    target = aliased(Symbol)
    rows = session.execute(
        select(File.path, Reference.to_name, target.qualified_name, Reference.confidence)
        .join(File, Reference.file_id == File.id)
        .outerjoin(target, Reference.to_symbol_id == target.id)
        .where(File.repo_id == repo_id)
    )
    return {(p, n): (t, c) for p, n, t, c in rows}


SHOP = {
    "shop/__init__.py": "",
    "shop/cart.py": (
        "class Cart:\n"
        "    def add(self, item):\n"
        "        self.check(item)\n"
        "        helper(item)\n"
        "\n"
        "    def check(self, item): ...\n"
        "\n"
        "def helper(x): return x\n"
    ),
    "shop/main.py": (
        "from shop.cart import Cart, helper\n"
        "import os\n"
        "\n"
        "def run():\n"
        "    c = Cart()\n"
        "    helper(1)\n"
        "    os.getcwd()\n"
    ),
    "README.md": "# not python\n",
    "broken.py": "def ok():\n    pass\n\ndef broken(:\n    pass\n",
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "shop_repo"
    write(root, SHOP)
    return root


def test_first_analysis_stores_structure_and_links(session, repo) -> None:
    scan, summary = run(session, repo)
    assert (summary.files_parsed, summary.files_unchanged, summary.files_failed) == (4, 0, 0)
    assert {"shop.cart.Cart", "shop.cart.Cart.add", "shop.cart.helper", "shop.main.run"} <= symbols(
        session, scan.repo_id
    )
    assert "broken.ok" in symbols(session, scan.repo_id)  # a broken file keeps its valid parts

    r = refs(session, scan.repo_id)
    assert r[("shop/cart.py", "self.check")] == ("shop.cart.Cart.check", "high")
    assert r[("shop/cart.py", "helper")] == ("shop.cart.helper", "high")
    assert r[("shop/main.py", "Cart")] == ("shop.cart.Cart", "high")
    assert r[("shop/main.py", "helper")] == ("shop.cart.helper", "high")
    assert r[("shop/main.py", "os.getcwd")] == (None, "unresolved")
    assert summary.by_confidence["high"] >= 4
    assert summary.symbols == len(symbols(session, scan.repo_id))


def test_imports_get_resolved_file_ids(session, repo) -> None:
    scan, _ = run(session, repo)
    cart_id = session.scalar(select(File.id).where(File.repo_id == scan.repo_id, File.path == "shop/cart.py"))
    resolved = {
        (i.module, i.imported_name): i.resolved_file_id
        for i in session.execute(
            select(Import.module, Import.imported_name, Import.resolved_file_id)
            .join(File, Import.file_id == File.id)
            .where(File.repo_id == scan.repo_id)
        )
    }
    assert resolved[("shop.cart", "Cart")] == cart_id
    assert resolved[("os", None)] is None


def test_second_run_parses_nothing(session, repo) -> None:
    run(session, repo)
    _, summary = run(session, repo)
    assert (summary.files_parsed, summary.files_unchanged) == (0, 4)


def test_new_analysis_version_reparses_unchanged_files(session, repo, monkeypatch) -> None:
    run(session, repo)
    monkeypatch.setattr("app.ingestion.structure.ANALYSIS_VERSION", 999)
    _, summary = run(session, repo)
    assert (summary.files_parsed, summary.files_unchanged) == (4, 0)
    _, summary = run(session, repo)  # and it settles again under the new version
    assert (summary.files_parsed, summary.files_unchanged) == (0, 4)


def test_changed_file_is_reparsed_and_links_to_it_are_restored(session, repo) -> None:
    scan, _ = run(session, repo)
    write(repo, {"shop/cart.py": SHOP["shop/cart.py"] + "\ndef extra(): ...\n"})
    scan, summary = run(session, repo)

    assert summary.files_parsed == 1  # only cart.py
    assert "shop.cart.extra" in symbols(session, scan.repo_id)
    r = refs(session, scan.repo_id)
    # main.py was NOT re-parsed, but its links must point at cart.py's new symbol rows
    assert r[("shop/main.py", "helper")] == ("shop.cart.helper", "high")
    assert r[("shop/main.py", "Cart")] == ("shop.cart.Cart", "high")
    assert session.query(Symbol).filter_by(qualified_name="shop.cart.helper").count() == 1


def test_adding_a_file_relinks_unchanged_files(session, tmp_path) -> None:
    root = tmp_path / "r"
    write(root, {"a.py": "def run():\n    shared()\n", "b.py": "def shared(): ...\n"})
    scan, _ = run(session, root)
    assert refs(session, scan.repo_id)[("a.py", "shared")] == ("b.shared", "medium")

    write(root, {"c.py": "def shared(): ...\n"})  # now ambiguous; a.py itself did not change
    scan, summary = run(session, root)
    assert summary.files_parsed == 1
    assert refs(session, scan.repo_id)[("a.py", "shared")] == (None, "unresolved")


def test_deleting_a_file_removes_its_rows_and_unlinks_callers(session, tmp_path) -> None:
    root = tmp_path / "r"
    write(root, {"a.py": "def run():\n    shared()\n", "b.py": "def shared(): ...\n"})
    scan, _ = run(session, root)
    (root / "b.py").unlink()
    scan, summary = run(session, root)

    assert "b.shared" not in symbols(session, scan.repo_id)
    assert refs(session, scan.repo_id)[("a.py", "shared")] == (None, "unresolved")
    assert summary.files_parsed == 0


def test_non_python_files_are_not_parsed(session, tmp_path) -> None:
    root = tmp_path / "r"
    write(root, {"app.ts": "export function f() {}\n", "notes.md": "# hi\n"})
    _, summary = run(session, root)
    assert (summary.files_parsed, summary.symbols) == (0, 0)


def test_inheritance_links_survive_the_database_roundtrip(session, tmp_path) -> None:
    root = tmp_path / "r"
    write(
        root,
        {
            "base.py": "class Base:\n    def hello(self): ...\n    def extra(self): ...\n",
            "child.py": (
                "from base import Base\n\n"
                "class Child(Base):\n"
                "    def hello(self):\n"
                "        super().hello()\n"
                "    def other(self):\n"
                "        self.extra()\n"
            ),
        },
    )
    scan, _ = run(session, root)
    r = refs(session, scan.repo_id)
    assert r[("child.py", "super().hello")] == ("base.Base.hello", "high")
    assert r[("child.py", "self.extra")] == ("base.Base.extra", "high")


def test_unknown_repository_id_raises(session) -> None:
    with pytest.raises(ValueError):
        analyse_repository(session, 999)
