"""Embed chunks and keep the vector store in step with the database.

Embedding is the slow step on a CPU-only laptop, so it is incremental: a file is embedded
again only when its chunks changed or the embedding model did. The finished-file marker is
`File.embedded_key` ("<model>:<chunk key>"), saved after each file so an interrupted run
resumes where it stopped.

Before embedding, the store is reconciled with the database, which repairs three things:
vectors of deleted chunks (pruned), vectors that belong to a different file than the chunk
now does (SQLite may reuse chunk ids), and files marked embedded whose vectors are gone
(for example the Chroma folder was deleted).
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.models import Chunk, File, Repository
from app.indexing.chunker import ChunkSpec, embedding_text
from app.indexing.embeddings import Embedder
from app.indexing.vector_store import RepoVectors, VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbedSummary:
    files_embedded: int
    files_unchanged: int
    chunks_embedded: int
    vectors: int  # total vectors now stored for the repository
    pruned: int  # stale vectors removed
    repaired: int  # files whose vectors were missing and are embedded again
    reset: bool  # the embedding model changed: everything was embedded again

    def __str__(self) -> str:
        extra = []
        if self.reset:
            extra.append("model changed: re-embedded everything")
        if self.pruned:
            extra.append(f"{self.pruned} stale vectors removed")
        if self.repaired:
            extra.append(f"{self.repaired} files repaired")
        note = f" ({'; '.join(extra)})" if extra else ""
        return (
            f"{self.files_embedded} embedded, {self.files_unchanged} unchanged; "
            f"{self.chunks_embedded} chunks embedded, {self.vectors} vectors stored{note}"
        )


def embed_key(model: str, file: File) -> str | None:
    return f"{model}:{file.chunked_hash}" if file.chunked_hash else None


def _reconcile(session: Session, repo_id: int, model: str, vectors: RepoVectors) -> tuple[int, int]:
    """Returns (stale vectors removed, files that must be embedded again)."""
    owner_in_db = {
        chunk_id: file_id
        for chunk_id, file_id in session.execute(
            select(Chunk.id, Chunk.file_id).join(File, Chunk.file_id == File.id)
            .where(File.repo_id == repo_id)
        ).all()
    }  # fmt: skip
    stored = vectors.owners()

    stale = [cid for cid, fid in stored.items() if owner_in_db.get(cid) != fid]
    if stale:
        vectors.delete_ids(stale)
        for cid in stale:
            del stored[cid]

    chunks_of: dict[int, set[int]] = {}
    for chunk_id, file_id in owner_in_db.items():
        chunks_of.setdefault(file_id, set()).add(chunk_id)

    repaired = 0
    for file in session.scalars(select(File).where(File.repo_id == repo_id)):
        if file.embedded_key is None or file.embedded_key != embed_key(model, file):
            continue  # it will be embedded anyway
        if not chunks_of.get(file.id, set()) <= stored.keys():
            file.embedded_key = None
            repaired += 1
    session.flush()
    return len(stale), repaired


def embed_repository(
    session: Session,
    repo_id: int,
    embedder: Embedder,
    store: VectorStore,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> EmbedSummary:
    """Embed the repository's changed chunks. Run index_repository() first."""
    repo = session.get(Repository, repo_id)
    if repo is None:
        raise ValueError(f"Unknown repository id: {repo_id}")

    embedder.ensure_ready()  # fail early, before touching anything
    vectors, reset = store.open_repository(repo_id, embedder.model)
    if reset:
        session.execute(update(File).where(File.repo_id == repo_id).values(embedded_key=None))
        session.commit()
    pruned, repaired = _reconcile(session, repo_id, embedder.model, vectors)
    session.commit()

    files = session.scalars(select(File).where(File.repo_id == repo_id).order_by(File.path)).all()
    todo = [f for f in files if f.chunked_hash and f.embedded_key != embed_key(embedder.model, f)]
    unchanged = sum(1 for f in files if f.chunked_hash) - len(todo)

    chunks_embedded = 0
    for done, file in enumerate(todo, 1):
        rows = session.execute(
            select(Chunk.id, Chunk.path, Chunk.kind, Chunk.label, Chunk.start_line,
                   Chunk.end_line, Chunk.text)
            .where(Chunk.file_id == file.id)
            .order_by(Chunk.id)
        ).all()  # fmt: skip
        texts = [
            embedding_text(r.path, ChunkSpec(r.kind, r.label, r.start_line, r.end_line, r.text))
            for r in rows
        ]
        vectors.replace_file(file.id, [r.id for r in rows], embedder.embed_documents(texts))
        file.embedded_key = embed_key(embedder.model, file)
        session.commit()  # progress survives an interruption
        chunks_embedded += len(rows)
        if progress:
            progress(done, len(todo))

    summary = EmbedSummary(
        files_embedded=len(todo),
        files_unchanged=unchanged,
        chunks_embedded=chunks_embedded,
        vectors=vectors.count(),
        pruned=pruned,
        repaired=repaired,
        reset=reset,
    )
    logger.info("Embedded repository %d: %s", repo_id, summary)
    return summary
