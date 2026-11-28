"""Chunk every scanned file and store the chunks (the keyword index follows via triggers).

Incremental: a file is re-chunked only when its chunk key changed. For Python the key includes
the parse key, because re-parsing a file recreates its symbol rows, which would otherwise leave
its chunks pointing at nothing.
"""

import hashlib
import logging
from dataclasses import dataclass, field

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.paths import PathSecurityError, resolve_repo_root, resolve_within
from app.db.models import Chunk, File, Repository, Symbol
from app.indexing.chunker import CHUNKER_VERSION, chunk_file
from app.ingestion.structure import parse_key
from app.parsing.symbols import ExtractedSymbol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexSummary:
    files_chunked: int
    files_unchanged: int
    files_skipped: int
    chunks: int  # total chunks now stored for the repository
    by_kind: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(self.by_kind.items())) or "none"
        return (
            f"{self.files_chunked} chunked, {self.files_unchanged} unchanged, "
            f"{self.files_skipped} skipped; {self.chunks} chunks ({kinds})"
        )


def chunk_key(file: File) -> str | None:
    """What a file's chunks were built from; None if they cannot be built yet (Python file
    whose structural analysis is missing or out of date)."""
    if file.language == "python":
        if file.parsed_hash != parse_key(file.content_hash):
            return None
        return f"c{CHUNKER_VERSION}:{file.parsed_hash}"
    return f"c{CHUNKER_VERSION}:{file.content_hash}"


def _load_symbols(session: Session, file_id: int) -> tuple[list[ExtractedSymbol], list[int]]:
    """The file's symbols in extraction order (ids ascend in that order), with their ids."""
    rows = session.execute(
        select(
            Symbol.id, Symbol.name, Symbol.qualified_name, Symbol.kind, Symbol.start_line,
            Symbol.end_line, Symbol.signature, Symbol.docstring, Symbol.parent_symbol_id,
        )
        .where(Symbol.file_id == file_id)
        .order_by(Symbol.id)
    ).all()  # fmt: skip
    position = {row.id: i for i, row in enumerate(rows)}
    symbols = [
        ExtractedSymbol(
            name=r.name,
            qualified_name=r.qualified_name,
            kind=r.kind,
            start_line=r.start_line,
            end_line=r.end_line,
            signature=r.signature or "",
            docstring=r.docstring,
            parent_index=position.get(r.parent_symbol_id),
        )
        for r in rows
    ]
    return symbols, [r.id for r in rows]


def _store_chunks(session: Session, file: File, data: bytes) -> None:
    symbols, symbol_ids = _load_symbols(session, file.id) if file.language == "python" else ([], [])
    specs = chunk_file(file.path, file.language or "", data, symbols)

    session.execute(delete(Chunk).where(Chunk.file_id == file.id))  # FTS triggers clean the index
    session.add_all(
        Chunk(
            file_id=file.id,
            symbol_id=symbol_ids[s.symbol_index] if s.symbol_index is not None else None,
            path=file.path,
            kind=s.kind,
            label=s.label,
            start_line=s.start_line,
            end_line=s.end_line,
            text=s.text,
            text_hash=s.text_hash,
        )
        for s in specs
    )


def index_repository(session: Session, repo_id: int) -> IndexSummary:
    """Chunk the repository's changed files. Run analyse_repository() first. Commits."""
    repo = session.get(Repository, repo_id)
    if repo is None:
        raise ValueError(f"Unknown repository id: {repo_id}")
    root = resolve_repo_root(repo.root_path)

    chunked = unchanged = skipped = 0
    files = session.scalars(select(File).where(File.repo_id == repo_id).order_by(File.path)).all()
    for file in files:
        key = chunk_key(file)
        if key is None:
            logger.warning("Skipping %s: run the structural analysis first", file.path)
            skipped += 1
            continue
        if file.chunked_hash == key:
            unchanged += 1
            continue
        try:
            data = resolve_within(root, file.path).read_bytes()
        except (OSError, PathSecurityError) as exc:
            logger.warning("Skipping %s: %s", file.path, exc)
            skipped += 1
            continue
        if hashlib.sha256(data).hexdigest() != file.content_hash:
            # Line numbers would no longer match the symbols from the scan.
            logger.warning("Skipping %s: changed on disk since the scan; scan again", file.path)
            skipped += 1
            continue

        _store_chunks(session, file, data)
        file.chunked_hash = key
        file.embedded_key = None  # new chunks need new embeddings
        chunked += 1

    repo.status = "indexed" if not skipped else repo.status
    session.commit()

    by_kind = dict(
        session.execute(
            select(Chunk.kind, func.count())
            .join(File, Chunk.file_id == File.id)
            .where(File.repo_id == repo_id)
            .group_by(Chunk.kind)
        ).all()
    )
    summary = IndexSummary(chunked, unchanged, skipped, sum(by_kind.values()), by_kind)
    logger.info("Indexed repository %d: %s", repo_id, summary)
    return summary
