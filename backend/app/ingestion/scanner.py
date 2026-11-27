"""Walk a repository and describe every file worth indexing.

The scanner only reads files; it never executes anything from the repository.
"""

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from pathspec import GitIgnoreSpec

from app.core.paths import PathSecurityError, resolve_repo_root, resolve_within, to_relative_posix

logger = logging.getLogger(__name__)

# Only these extensions are indexed. Everything else (images, data dumps, etc.) is skipped.
LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
}

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env", "__pycache__",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", ".tox", "dist", "build",
    ".idea", ".vscode", ".next", "site-packages",
}  # fmt: skip

IGNORED_SUFFIXES = (".min.js", ".min.css", ".map", ".lock")
IGNORED_NAMES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock"}

DEFAULT_MAX_FILE_SIZE = 1_000_000  # bytes
DEFAULT_MAX_FILES = 20_000
_CHUNK = 64 * 1024


class ScanLimitError(RuntimeError):
    """Raised when a repository has more files than the configured limit."""


@dataclass(frozen=True)
class ScannedFile:
    path: str  # relative to repo root, '/' separators
    language: str
    size: int
    line_count: int
    content_hash: str  # SHA-256 hex


def _load_gitignore(root: Path) -> GitIgnoreSpec | None:
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return None
    try:
        return GitIgnoreSpec.from_lines(gitignore.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        logger.warning("Could not read %s; ignoring it", gitignore)
        return None


def _hash_and_count(path: Path) -> tuple[str, int, bool]:
    """Return (sha256, line_count, looks_binary) reading the file once."""
    digest = hashlib.sha256()
    newlines = 0
    last = b""
    first = True
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            if first and b"\x00" in chunk[:8192]:
                return "", 0, True
            first = False
            digest.update(chunk)
            newlines += chunk.count(b"\n")
            last = chunk[-1:]
    lines = newlines + (1 if last and last != b"\n" else 0)
    return digest.hexdigest(), lines, False


def scan_repository(
    root_path: str | Path,
    *,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    max_files: int = DEFAULT_MAX_FILES,
) -> list[ScannedFile]:
    root = resolve_repo_root(root_path)
    spec = _load_gitignore(root)
    results: list[ScannedFile] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        rel_dir = to_relative_posix(root, current) if current != root else ""

        def ignored(name: str, is_dir: bool, rel_dir: str = rel_dir) -> bool:
            if spec is None:
                return False
            rel = f"{rel_dir}/{name}" if rel_dir else name
            return spec.match_file(rel + "/" if is_dir else rel)

        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not ignored(d, is_dir=True)
        )

        for name in sorted(filenames):
            if name in IGNORED_NAMES or name.endswith(IGNORED_SUFFIXES) or ignored(name, False):
                continue
            language = LANGUAGE_BY_EXTENSION.get(Path(name).suffix.lower())
            if language is None:
                continue

            rel = f"{rel_dir}/{name}" if rel_dir else name
            try:
                full = resolve_within(root, rel)  # rejects links pointing outside the repo
                if not full.is_file():
                    continue
                size = full.stat().st_size
                if size > max_file_size:
                    logger.info("Skipping %s: %d bytes exceeds limit", rel, size)
                    continue
                content_hash, line_count, binary = _hash_and_count(full)
            except PathSecurityError:
                logger.warning("Skipping %s: resolves outside repository root", rel)
                continue
            except OSError as exc:
                logger.warning("Skipping %s: %s", rel, exc)
                continue
            if binary:
                continue

            results.append(ScannedFile(rel, language, size, line_count, content_hash))
            if len(results) > max_files:
                raise ScanLimitError(f"Repository exceeds {max_files} files")

    return results
