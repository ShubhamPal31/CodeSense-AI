"""Scan a repository and sync the result into the database (incrementally)."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.paths import resolve_repo_root
from app.db.models import File, Repository
from app.ingestion.scanner import ScannedFile, scan_repository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScanSummary:
    repo_id: int
    added: int
    changed: int
    removed: int
    unchanged: int

    def __str__(self) -> str:
        return (
            f"{self.added} added, {self.changed} changed, "
            f"{self.removed} removed, {self.unchanged} unchanged"
        )


def _apply(file: File, scanned: ScannedFile, now: datetime) -> None:
    file.language = scanned.language
    file.size = scanned.size
    file.line_count = scanned.line_count
    file.content_hash = scanned.content_hash
    file.indexed_at = now


def scan_and_store(session: Session, root_path: str | Path) -> ScanSummary:
    """Scan `root_path`, then add/update/remove File rows so the DB matches the disk.

    The scan runs before any DB write, so a failed scan leaves the database untouched.
    """
    root = resolve_repo_root(root_path)
    scanned = {f.path: f for f in scan_repository(root)}
    now = datetime.now(UTC)

    repo = session.scalar(select(Repository).where(Repository.root_path == str(root)))
    if repo is None:
        repo = Repository(name=root.name, root_path=str(root))
        session.add(repo)
        session.flush()  # assigns repo.id

    existing = {f.path: f for f in repo.files}
    added = changed = unchanged = 0

    for path, item in scanned.items():
        row = existing.get(path)
        if row is None:
            new = File(repo_id=repo.id)
            new.path = path
            _apply(new, item, now)
            repo.files.append(new)
            added += 1
        elif row.content_hash != item.content_hash:
            _apply(row, item, now)
            changed += 1
        else:
            unchanged += 1

    removed_paths = existing.keys() - scanned.keys()
    for path in removed_paths:
        repo.files.remove(existing[path])  # delete-orphan cascade deletes the row

    repo.status = "scanned"
    repo.last_indexed_at = now
    session.commit()

    summary = ScanSummary(repo.id, added, changed, len(removed_paths), unchanged)
    logger.info("Scanned %s: %s", root, summary)
    return summary
