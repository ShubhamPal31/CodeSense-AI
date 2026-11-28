"""The vector database (ChromaDB), one collection per repository.

This is the only module that imports ChromaDB. Everything else deals in plain chunk ids:
Chroma stores `str(chunk id) -> vector` plus the owning file id, and the text always comes
from SQLite. Chroma never computes embeddings here (we always pass our own), so it never
downloads a model, and its anonymous telemetry is switched off.
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import InvalidArgumentError

logger = logging.getLogger(__name__)

_WRITE_BATCH = 1000  # Chroma limits how many rows one call may carry


class VectorStoreError(RuntimeError):
    """The vector database refused an operation (for example, vectors of the wrong size)."""


@dataclass(frozen=True)
class VectorHit:
    chunk_id: int
    similarity: float  # cosine similarity: 1.0 identical, 0.0 unrelated


class RepoVectors:
    """The vectors of one repository."""

    def __init__(self, collection: chromadb.Collection) -> None:
        self._collection = collection

    def count(self) -> int:
        return self._collection.count()

    def owners(self) -> dict[int, int]:
        """chunk id -> id of the file the vector was stored for."""
        found = self._collection.get(include=["metadatas"])
        return {int(i): int(m["file_id"]) for i, m in zip(found["ids"], found["metadatas"] or [])}

    def replace_file(
        self, file_id: int, chunk_ids: Sequence[int], vectors: Sequence[Sequence[float]]
    ) -> None:
        """Make the file's vectors exactly these (an empty list removes them all)."""
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must have the same length")
        try:
            self._collection.delete(where={"file_id": file_id})
            for start in range(0, len(chunk_ids), _WRITE_BATCH):
                end = start + _WRITE_BATCH
                self._collection.upsert(
                    ids=[str(i) for i in chunk_ids[start:end]],
                    embeddings=[list(v) for v in vectors[start:end]],
                    metadatas=[{"file_id": file_id}] * len(chunk_ids[start:end]),
                )
        except InvalidArgumentError as exc:
            raise VectorStoreError(_size_message(exc)) from exc

    def delete_ids(self, chunk_ids: Iterable[int]) -> None:
        ids = [str(i) for i in chunk_ids]
        for start in range(0, len(ids), _WRITE_BATCH):
            self._collection.delete(ids=ids[start : start + _WRITE_BATCH])

    def query(self, vector: Sequence[float], k: int) -> list[VectorHit]:
        """The k chunks closest to `vector`, best first."""
        if k < 1:
            return []
        try:
            found = self._collection.query(query_embeddings=[list(vector)], n_results=k)
        except InvalidArgumentError as exc:
            raise VectorStoreError(_size_message(exc)) from exc
        return [
            VectorHit(int(chunk_id), 1.0 - distance)
            for chunk_id, distance in zip(found["ids"][0], found["distances"][0], strict=True)
        ]


class VectorStore:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(directory), settings=ChromaSettings(anonymized_telemetry=False)
        )

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def _name(repo_id: int) -> str:
        return f"codesense_repo_{repo_id}"

    def open_repository(self, repo_id: int, model: str) -> tuple[RepoVectors, bool]:
        """Open (or create) the repository's collection for embedding model `model`.

        Vectors from different models are not comparable, so if the collection was built
        with another model it is discarded and recreated empty. The flag says whether that
        happened, so the caller knows everything must be embedded again.
        """
        name = self._name(repo_id)
        existing = {c.name: c for c in self._client.list_collections()}.get(name)
        reset = False
        if existing is not None and (existing.metadata or {}).get("model") != model:
            logger.warning("Embedding model changed to %s: discarding old vectors", model)
            self._client.delete_collection(name)
            reset = True
        collection = self._client.get_or_create_collection(
            name,
            metadata={"hnsw:space": "cosine", "model": model},
            embedding_function=None,  # we always supply vectors: Chroma must never embed
        )
        return RepoVectors(collection), reset

    def find_repository(self, repo_id: int, model: str) -> RepoVectors | None:
        """The repository's vectors if they exist and were built with `model`; else None.

        Unlike `open_repository` this never creates, resets or deletes anything, so searching
        can't destroy an index just because the configured model differs.
        """
        existing = {c.name: c for c in self._client.list_collections()}.get(self._name(repo_id))
        if existing is None or (existing.metadata or {}).get("model") != model:
            return None
        collection = self._client.get_collection(existing.name, embedding_function=None)
        return RepoVectors(collection)

    def drop_repository(self, repo_id: int) -> None:
        name = self._name(repo_id)
        if name in {c.name for c in self._client.list_collections()}:
            self._client.delete_collection(name)


def _size_message(exc: Exception) -> str:
    return (
        f"The vector index rejected the vectors ({exc}). It was probably built with a model "
        "that produces vectors of a different size; re-index to rebuild it."
    )
