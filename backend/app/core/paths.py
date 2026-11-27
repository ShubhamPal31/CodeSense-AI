"""Path validation. Every file read from a user-supplied repository goes through here.

Rule: after resolving symlinks and '..', a path must still be inside the repository root.
"""

from pathlib import Path


class PathSecurityError(ValueError):
    """Raised when a path is invalid or would escape the repository root."""


def resolve_repo_root(path: str | Path) -> Path:
    """Return the absolute, symlink-resolved repo root, which must be an existing directory."""
    if "\x00" in str(path):
        raise PathSecurityError("Path contains a null byte")
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise PathSecurityError(f"Not a directory: {root}")
    return root


def resolve_within(root: Path, relative: str | Path) -> Path:
    """Resolve `relative` against `root`, refusing anything that ends up outside it.

    `root` must already be resolved (use resolve_repo_root).
    """
    rel = Path(relative)
    if "\x00" in str(relative):
        raise PathSecurityError("Path contains a null byte")
    if rel.is_absolute() or rel.drive:
        raise PathSecurityError(f"Absolute paths are not allowed: {relative}")
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root):
        raise PathSecurityError(f"Path escapes repository root: {relative}")
    return candidate


def to_relative_posix(root: Path, path: Path) -> str:
    """Repo-relative path with '/' separators, the form stored in the database."""
    return path.relative_to(root).as_posix()
