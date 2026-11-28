import pytest
from sqlalchemy import text

from app.db.models import Chunk, File, Repository, Symbol
from app.db.session import create_db_engine, init_db, make_session_factory


@pytest.fixture
def engine():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    return engine


@pytest.fixture
def session(engine):
    with make_session_factory(engine)() as s:
        yield s


def _file(path: str) -> File:
    return File(path=path, language="python", size=1, line_count=1, content_hash="h" * 64)


def _chunk(file: File, label: str, body: str, start: int = 1, symbol_id: int | None = None) -> Chunk:
    return Chunk(
        file=file, path=file.path, kind="function", label=label,
        start_line=start, end_line=start + 2, text=body, text_hash="t" * 64, symbol_id=symbol_id,
    )  # fmt: skip


def search(session, query: str) -> list[str]:
    rows = session.execute(
        text(
            "SELECT c.label FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "WHERE chunks_fts MATCH :q ORDER BY bm25(chunks_fts)"
        ),
        {"q": query},
    )
    return [r[0] for r in rows]


@pytest.fixture
def repo(session):
    a, b = _file("auth.py"), _file("cart.py")
    r = Repository(name="demo", root_path="/demo", files=[a, b])
    session.add(r)
    session.add_all(
        [
            _chunk(a, "auth.verify_token", "def verify_token(token):\n    return decode(token)\n"),
            _chunk(a, "auth.login", "def login(user, password):\n    check_password(user)\n", 5),
            _chunk(b, "cart.add_item", "def add_item(cart, item):\n    cart.append(item)\n"),
        ]
    )
    session.commit()
    return r


def test_init_db_is_repeatable(engine) -> None:
    init_db(engine)  # triggers and FTS table already exist: must not fail
    init_db(engine)


def test_fts5_table_exists(engine) -> None:
    with engine.connect() as conn:
        names = {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master"))}
    assert {"chunks", "chunks_fts"} <= names


def test_keyword_search_finds_chunks_and_ranks_them(session, repo) -> None:
    assert search(session, "password")[0] == "auth.login"
    assert search(session, "cart") == ["cart.add_item"]


def test_snake_case_identifiers_are_searchable_by_their_words(session, repo) -> None:
    assert search(session, "token")[0] == "auth.verify_token"  # from 'verify_token'
    assert search(session, "add item")[0] == "cart.add_item"


def test_search_matches_path_and_label_columns(session, repo) -> None:
    assert search(session, "path:cart")  # the 'path' column
    assert search(session, "label:login") == ["auth.login"]


def test_deleting_a_chunk_removes_it_from_the_index(session, repo) -> None:
    chunk = session.query(Chunk).filter_by(label="auth.login").one()
    session.delete(chunk)
    session.commit()
    assert search(session, "password") == []


def test_updating_a_chunk_updates_the_index(session, repo) -> None:
    chunk = session.query(Chunk).filter_by(label="auth.login").one()
    chunk.text = "def login(user):\n    issue_session(user)\n"
    session.commit()
    assert search(session, "password") == []
    assert search(session, "issue session") == ["auth.login"]


def test_removing_a_file_cascades_to_chunks_and_index(session, repo) -> None:
    auth = next(f for f in repo.files if f.path == "auth.py")
    repo.files.remove(auth)
    session.commit()
    assert session.query(Chunk).count() == 1
    assert search(session, "token") == []  # cascaded delete fired the FTS trigger
    assert search(session, "cart") == ["cart.add_item"]


def test_deleting_repository_clears_chunks_and_index(session, repo) -> None:
    session.delete(repo)
    session.commit()
    assert session.query(Chunk).count() == 0
    assert search(session, "token") == []


def test_deleting_a_symbol_keeps_the_chunk_but_clears_the_link(session) -> None:
    f = _file("m.py")
    session.add(Repository(name="r", root_path="/r", files=[f]))
    session.flush()
    sym = Symbol(file_id=f.id, name="f", qualified_name="m.f", kind="function", start_line=1, end_line=2)
    session.add(sym)
    session.flush()
    session.add(_chunk(f, "m.f", "def f(): ...", symbol_id=sym.id))
    session.commit()

    session.query(Symbol).filter_by(id=sym.id).delete()
    session.commit()
    session.expire_all()
    chunk = session.query(Chunk).one()
    assert chunk.symbol_id is None and chunk.label == "m.f"
