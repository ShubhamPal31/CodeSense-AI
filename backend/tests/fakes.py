"""Test doubles. No model runs on the development machine, so tests use these instead."""

import hashlib
import math
import re
from collections.abc import Sequence

from app.llm.client import Completion


class FakeLLM:
    """A scripted stand-in for the chat model: replies come from a list (the last one repeats).

    A reply is a string, a `(text, finish_reason)` pair, or an exception to raise. Every
    prompt it receives is recorded so tests can assert what was (not) sent.
    """

    model = "fake-llm"

    def __init__(self, *replies) -> None:
        self.replies = list(replies) or ["An answer [1]."]
        self.calls: list[list[dict[str, str]]] = []
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def complete(self, messages, *, max_tokens=None, temperature=None) -> Completion:
        self.calls.append(list(messages))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        text, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        return Completion(text, "served-model", finish)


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
