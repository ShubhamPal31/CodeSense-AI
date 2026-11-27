import pytest
from sqlalchemy.exc import IntegrityError

from app.db.models import File, Repository
from app.db.session import create_db_engine, init_db, make_session_factory


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


def _file(path: str = "a.py") -> File:
    return File(path=path, language="python", size=10, line_count=1, content_hash="x" * 64)


def test_repository_with_files_roundtrip(session) -> None:
    repo = Repository(name="demo", root_path="/tmp/demo", files=[_file("a.py"), _file("b.py")])
    session.add(repo)
    session.commit()
    assert {f.path for f in session.get(Repository, repo.id).files} == {"a.py", "b.py"}


def test_duplicate_path_in_same_repo_rejected(session) -> None:
    session.add(Repository(name="demo", root_path="/tmp/demo", files=[_file("a.py"), _file("a.py")]))
    with pytest.raises(IntegrityError):
        session.commit()


def test_deleting_repository_deletes_files(session) -> None:
    repo = Repository(name="demo", root_path="/tmp/demo", files=[_file()])
    session.add(repo)
    session.commit()
    session.delete(repo)
    session.commit()
    assert session.query(File).count() == 0
