import pytest
from sqlalchemy import select

from app.core.paths import PathSecurityError
from app.db.models import File, Repository
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.scanner import ScanLimitError
from app.ingestion.service import scan_and_store


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_dir(tmp_path):
    root = tmp_path / "demo"
    (root / "pkg").mkdir(parents=True)
    (root / "a.py").write_bytes(b"a = 1\n")
    (root / "pkg" / "b.py").write_bytes(b"b = 2\n")
    return root


def _paths(session, repo_id):
    return set(session.scalars(select(File.path).where(File.repo_id == repo_id)))


def test_first_scan_adds_everything(session, repo_dir) -> None:
    s = scan_and_store(session, repo_dir)
    assert (s.added, s.changed, s.removed, s.unchanged) == (2, 0, 0, 0)
    assert _paths(session, s.repo_id) == {"a.py", "pkg/b.py"}
    repo = session.get(Repository, s.repo_id)
    assert repo.name == "demo" and repo.status == "scanned" and repo.last_indexed_at


def test_rescan_without_changes_is_all_unchanged(session, repo_dir) -> None:
    scan_and_store(session, repo_dir)
    s = scan_and_store(session, repo_dir)
    assert (s.added, s.changed, s.removed, s.unchanged) == (0, 0, 0, 2)


def test_rescan_detects_add_change_and_remove(session, repo_dir) -> None:
    first = scan_and_store(session, repo_dir)
    old_hash = session.scalar(
        select(File.content_hash).where(File.repo_id == first.repo_id, File.path == "a.py")
    )

    (repo_dir / "a.py").write_bytes(b"a = 100\n")  # changed
    (repo_dir / "pkg" / "b.py").unlink()  # removed
    (repo_dir / "c.py").write_bytes(b"c = 3\n")  # added

    s = scan_and_store(session, repo_dir)
    assert (s.added, s.changed, s.removed, s.unchanged) == (1, 1, 1, 0)
    assert s.repo_id == first.repo_id  # same repository row reused
    assert _paths(session, s.repo_id) == {"a.py", "c.py"}
    new_hash = session.scalar(
        select(File.content_hash).where(File.repo_id == s.repo_id, File.path == "a.py")
    )
    assert new_hash != old_hash


def test_scanning_same_repo_twice_keeps_one_repository(session, repo_dir) -> None:
    scan_and_store(session, repo_dir)
    scan_and_store(session, repo_dir)
    assert session.query(Repository).count() == 1


def test_invalid_root_rejected_and_db_untouched(session, tmp_path) -> None:
    with pytest.raises(PathSecurityError):
        scan_and_store(session, tmp_path / "missing")
    assert session.query(Repository).count() == 0


def test_failed_scan_does_not_create_repository(session, repo_dir, monkeypatch) -> None:
    def boom(*_a, **_k):
        raise ScanLimitError("too many")

    monkeypatch.setattr("app.ingestion.service.scan_repository", boom)
    with pytest.raises(ScanLimitError):
        scan_and_store(session, repo_dir)
    assert session.query(Repository).count() == 0
