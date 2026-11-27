import pytest

from app.db.models import File, Import, Reference, Repository, Symbol
from app.db.session import create_db_engine, init_db, make_session_factory


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


def _file(path: str) -> File:
    return File(path=path, language="python", size=1, line_count=1, content_hash="h" * 64)


def _sym(name: str, kind: str = "function", start: int = 1, end: int = 2) -> Symbol:
    return Symbol(name=name, qualified_name=name, kind=kind, start_line=start, end_line=end)


@pytest.fixture
def repo(session):
    """a.py defines class Cart with method add, plus function helper.
    b.py imports a.py and calls Cart.add and helper."""
    a, b = _file("a.py"), _file("b.py")
    r = Repository(name="demo", root_path="/demo", files=[a, b])
    session.add(r)
    session.flush()

    cart = _sym("Cart", "class")
    a.symbols.append(cart)
    session.flush()
    add = _sym("add", "method")
    add.parent_symbol_id = cart.id
    helper = _sym("helper")
    a.symbols.extend([add, helper])
    session.flush()

    use = _sym("use")
    b.symbols.append(use)
    session.flush()
    b.imports.append(Import(module="a", imported_name="Cart", line=1, resolved_file_id=a.id))
    b.references.append(
        Reference(from_symbol_id=use.id, to_name="Cart.add", to_symbol_id=add.id,
                  kind="call", line=5, confidence="high")
    )  # fmt: skip
    b.references.append(Reference(from_symbol_id=None, to_name="print", kind="call", line=9))
    session.commit()
    return r


def test_structure_roundtrip(session, repo) -> None:
    a = next(f for f in repo.files if f.path == "a.py")
    names = {s.name: s for s in a.symbols}
    assert set(names) == {"Cart", "add", "helper"}
    assert names["add"].parent_symbol_id == names["Cart"].id
    ref = session.query(Reference).filter_by(to_name="Cart.add").one()
    assert ref.to_symbol_id == names["add"].id and ref.confidence == "high"
    assert session.query(Reference).filter_by(to_name="print").one().confidence == "unresolved"
    assert session.query(Import).one().resolved_file_id == a.id


def test_removing_file_cascades_its_facts(session, repo) -> None:
    b = next(f for f in repo.files if f.path == "b.py")
    repo.files.remove(b)  # same operation the scanner service uses
    session.commit()
    assert session.query(Symbol).filter_by(name="use").count() == 0
    assert session.query(Import).count() == 0
    assert session.query(Reference).count() == 0
    assert session.query(Symbol).count() == 3  # a.py symbols untouched


def test_removing_target_file_keeps_references_but_clears_link(session, repo) -> None:
    a = next(f for f in repo.files if f.path == "a.py")
    repo.files.remove(a)
    session.commit()
    session.expire_all()  # the DB nulled the links; drop stale in-memory copies to see that
    ref =session.query(Reference).filter_by(to_name="Cart.add").one()
    assert ref.to_symbol_id is None  # target gone, the call site is still recorded
    assert session.query(Import).one().resolved_file_id is None


def test_deleting_repository_deletes_everything(session, repo) -> None:
    session.delete(repo)
    session.commit()
    for model in (File, Symbol, Import, Reference):
        assert session.query(model).count() == 0
