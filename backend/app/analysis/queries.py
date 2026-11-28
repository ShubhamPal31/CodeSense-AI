"""Read-only queries over the structural data."""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, File, Repository, Symbol


@dataclass(frozen=True)
class SymbolRow:
    path: str
    start_line: int
    end_line: int
    kind: str
    qualified_name: str
    signature: str | None


def find_repository(session: Session, root_path: str) -> Repository | None:
    return session.scalar(select(Repository).where(Repository.root_path == root_path))


def count_chunks(session: Session, repo_id: int) -> int:
    return (
        session.scalar(
            select(func.count())
            .select_from(Chunk)
            .join(File, Chunk.file_id == File.id)
            .where(File.repo_id == repo_id)
        )
        or 0
    )


def list_symbols(
    session: Session, repo_id: int, *, path_contains: str | None = None, limit: int = 200
) -> list[SymbolRow]:
    query = (
        select(
            File.path, Symbol.start_line, Symbol.end_line, Symbol.kind,
            Symbol.qualified_name, Symbol.signature,
        )
        .join(File, Symbol.file_id == File.id)
        .where(File.repo_id == repo_id)
        .order_by(File.path, Symbol.start_line, Symbol.id)
        .limit(limit)
    )  # fmt: skip
    if path_contains:
        query = query.where(File.path.contains(path_contains))
    return [SymbolRow(*row) for row in session.execute(query)]
