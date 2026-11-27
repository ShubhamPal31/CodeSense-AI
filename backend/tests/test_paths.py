import pytest

from app.core.paths import (
    PathSecurityError,
    resolve_repo_root,
    resolve_within,
    to_relative_posix,
)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "repo" / "src").mkdir(parents=True)
    (tmp_path / "repo" / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "secret.txt").write_text("outside\n")
    return resolve_repo_root(tmp_path / "repo")


def test_root_must_be_existing_directory(tmp_path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_repo_root(tmp_path / "missing")
    (tmp_path / "f.txt").write_text("x")
    with pytest.raises(PathSecurityError):
        resolve_repo_root(tmp_path / "f.txt")


def test_valid_relative_path_resolves(root) -> None:
    assert resolve_within(root, "src/a.py") == root / "src" / "a.py"


def test_dotdot_inside_root_is_allowed(root) -> None:
    assert resolve_within(root, "src/../src/a.py") == root / "src" / "a.py"


def test_dotdot_escape_rejected(root) -> None:
    with pytest.raises(PathSecurityError):
        resolve_within(root, "../secret.txt")


def test_absolute_path_rejected(root, tmp_path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_within(root, str(tmp_path / "secret.txt"))


def test_null_byte_rejected(root) -> None:
    with pytest.raises(PathSecurityError):
        resolve_within(root, "src/a.py\x00.txt")


def test_symlink_escaping_root_rejected(root, tmp_path) -> None:
    link = root / "link.txt"
    try:
        link.symlink_to(tmp_path / "secret.txt")
    except OSError:
        pytest.skip("symlinks not permitted on this system")
    with pytest.raises(PathSecurityError):
        resolve_within(root, "link.txt")


def test_symlink_inside_root_allowed(root) -> None:
    link = root / "alias.py"
    try:
        link.symlink_to(root / "src" / "a.py")
    except OSError:
        pytest.skip("symlinks not permitted on this system")
    assert resolve_within(root, "alias.py") == root / "src" / "a.py"


def test_to_relative_posix(root) -> None:
    assert to_relative_posix(root, root / "src" / "a.py") == "src/a.py"
