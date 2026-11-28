import pytest
from sqlalchemy import select

from app.db.models import Chunk, File, Symbol
from app.db.session import create_db_engine, init_db, make_session_factory
from app.indexing.service import index_repository
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.retrieval.lexical import lexical_search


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


def run(session, root, *, analyse: bool = True):
    scan = scan_and_store(session, root)
    if analyse:
        analyse_repository(session, scan.repo_id)
    return scan.repo_id, index_repository(session, scan.repo_id)


SHOP = {
    "shop/cart.py": (
        "class Cart:\n"
        '    """A shopping cart."""\n'
        "\n"
        "    def add(self, item):\n"
        "        self.items.append(item)\n"
        "\n"
        "def checkout(cart):\n"
        "    return len(cart.items)\n"
    ),
    "shop/auth.py": "def verify_token(token):\n    return decode(token)\n",
    "README.md": "# Shop\n\nA small demo shop.\n\n## Usage\n\nRun it.\n",
    "web/app.ts": "export const x = 1;\n",
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "shop_repo"
    write(root, SHOP)
    return root


def chunks(session, repo_id):
    return session.execute(
        select(Chunk.path, Chunk.kind, Chunk.label, Chunk.start_line, Chunk.end_line)
        .join(File, Chunk.file_id == File.id)
        .where(File.repo_id == repo_id)
        .order_by(Chunk.path, Chunk.start_line, Chunk.id)
    ).all()


def test_all_scanned_file_types_get_chunks(session, repo) -> None:
    repo_id, summary = run(session, repo)
    got = {(c.path, c.kind, c.label) for c in chunks(session, repo_id)}
    assert ("shop/cart.py", "class", "shop.cart.Cart") in got
    assert ("shop/cart.py", "method", "shop.cart.Cart.add") in got
    assert ("shop/cart.py", "function", "shop.cart.checkout") in got
    assert ("shop/auth.py", "function", "shop.auth.verify_token") in got
    assert ("README.md", "doc", "Shop > Usage") in got
    assert ("web/app.ts", "module", "web/app.ts") in got
    assert (summary.files_chunked, summary.files_unchanged, summary.files_skipped) == (4, 0, 0)
    assert summary.chunks == len(chunks(session, repo_id))
    assert summary.by_kind["method"] == 1


def test_chunks_are_linked_to_their_symbols(session, repo) -> None:
    repo_id, _ = run(session, repo)
    rows = session.execute(
        select(Chunk.label, Symbol.qualified_name, Symbol.start_line, Chunk.start_line)
        .join(Symbol, Chunk.symbol_id == Symbol.id)
        .join(File, Chunk.file_id == File.id)
        .where(File.repo_id == repo_id)
    ).all()
    assert len(rows) == 4  # Cart, Cart.add, checkout, verify_token
    for label, qualified, symbol_start, chunk_start in rows:
        assert label == qualified and symbol_start == chunk_start
    module_or_doc = session.scalars(
        select(Chunk).where(Chunk.kind.in_(["doc", "module"]))
    ).all()
    assert module_or_doc and all(c.symbol_id is None for c in module_or_doc)


def test_chunks_are_keyword_searchable(session, repo) -> None:
    repo_id, _ = run(session, repo)
    top = lexical_search(session, repo_id, "where is the token verified")[0]
    assert top.label == "shop.auth.verify_token"


def test_second_run_changes_nothing(session, repo) -> None:
    repo_id, _ = run(session, repo)
    before = chunks(session, repo_id)
    _, second = run(session, repo)
    assert (second.files_chunked, second.files_unchanged) == (0, 4)
    assert chunks(session, repo_id) == before


def test_changed_file_is_rechunked_and_the_index_follows(session, repo) -> None:
    repo_id, _ = run(session, repo)
    write(repo, {"shop/auth.py": "def issue_session(user):\n    return make_cookie(user)\n"})
    _, summary = run(session, repo)

    assert (summary.files_chunked, summary.files_unchanged) == (1, 3)
    assert lexical_search(session, repo_id, "verify token") == []  # old text left the index
    assert lexical_search(session, repo_id, "issue session")[0].label == "shop.auth.issue_session"


def test_embedding_key_is_cleared_when_a_file_is_rechunked(session, repo) -> None:
    repo_id, _ = run(session, repo)
    for f in session.scalars(select(File).where(File.repo_id == repo_id)):
        f.embedded_key = "model:key"
    session.commit()
    write(repo, {"shop/auth.py": "def other(): ...\n"})
    run(session, repo)
    keys = dict(
        session.execute(select(File.path, File.embedded_key).where(File.repo_id == repo_id)).all()
    )
    assert keys["shop/auth.py"] is None
    assert keys["shop/cart.py"] == "model:key"  # untouched file keeps its embeddings


def test_deleted_file_loses_its_chunks(session, repo) -> None:
    repo_id, _ = run(session, repo)
    (repo / "shop" / "auth.py").unlink()
    run(session, repo)
    assert not any(c.path == "shop/auth.py" for c in chunks(session, repo_id))
    assert lexical_search(session, repo_id, "verify token") == []


def test_new_analysis_version_relinks_symbols_by_rechunking(session, repo, monkeypatch) -> None:
    """Re-parsing recreates symbol rows (their old ids vanish); chunks must be rebuilt to point
    at the new ones, even though no file content changed."""
    repo_id, _ = run(session, repo)
    monkeypatch.setattr("app.ingestion.structure.ANALYSIS_VERSION", 999)
    scan = scan_and_store(session, repo)
    analyse_repository(session, scan.repo_id)

    orphaned = session.scalars(select(Chunk).where(Chunk.kind == "function")).all()
    session.expire_all()
    assert all(c.symbol_id is None for c in orphaned)  # the cascade cleared the links

    summary = index_repository(session, repo_id)
    assert summary.files_chunked == 2  # the two Python files
    linked = session.scalars(select(Chunk).where(Chunk.kind == "function")).all()
    assert linked and all(c.symbol_id is not None for c in linked)


def test_new_chunker_version_rebuilds_everything(session, repo, monkeypatch) -> None:
    run(session, repo)
    monkeypatch.setattr("app.indexing.service.CHUNKER_VERSION", 999)
    _, summary = run(session, repo)
    assert (summary.files_chunked, summary.files_unchanged) == (4, 0)


def test_python_file_without_analysis_is_skipped_not_guessed(session, repo) -> None:
    repo_id, summary = run(session, repo, analyse=False)
    assert summary.files_skipped == 2  # the two .py files
    assert summary.files_chunked == 2  # README and web/app.ts do not need analysis
    assert not any(c.path.endswith(".py") for c in chunks(session, repo_id))


def test_file_changed_since_the_scan_is_skipped(session, repo) -> None:
    scan = scan_and_store(session, repo)
    analyse_repository(session, scan.repo_id)
    write(repo, {"shop/auth.py": "def sneaky(): ...\n"})  # edited after the scan
    summary = index_repository(session, scan.repo_id)
    assert summary.files_skipped == 1
    assert not any(c.path == "shop/auth.py" for c in chunks(session, scan.repo_id))


def test_unknown_repository_id_raises(session) -> None:
    with pytest.raises(ValueError):
        index_repository(session, 999)
