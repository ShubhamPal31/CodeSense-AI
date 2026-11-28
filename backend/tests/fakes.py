"""Test doubles. No model runs on the development machine, so tests use these instead."""

import hashlib
import math
import re
from collections.abc import Sequence


class FakeEmbedder:
    """A deterministic stand-in for a real embedding model.

    It hashes each word into a slot of a small vector ("bag of words"), so texts that share
    words get similar vectors and unrelated texts do not. That is crude, but enough to test
    everything around the model: batching, storage, incremental re-embedding and ranking.
    Every call is recorded so tests can assert what was (not) embedded.
    """

    def __init__(self, model: str = "fake-embed", dimension: int = 64) -> None:
        self.model = model
        self.dimension = dimension
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def documents_embedded(self) -> int:
        return sum(len(batch) for batch in self.document_calls)

    def ensure_ready(self) -> None:
        return None

    def close(self) -> None:
        return None

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vector[slot] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]
