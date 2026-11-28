"""Turn text into vectors by asking a local Ollama server.

Only chunk text and search questions are sent, and only to `ollama_base_url` (localhost by
default). Nothing here knows about the database or Chroma.

Two kinds of text are embedded differently: chunks ("documents") and the user's question
("query"). nomic-embed-text expects a different prefix on each; they are configuration so
that switching models is a settings change, not a code change.
"""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Protocol, Self

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

_RETRY_DELAY_SECONDS = 0.5  # doubles each retry: 0.5 s, 1 s, ...


class EmbeddingError(RuntimeError):
    """Base class for everything that can go wrong while embedding."""


class OllamaUnavailableError(EmbeddingError):
    """Ollama could not be reached, timed out, or kept failing on its side."""


class EmbeddingModelMissingError(EmbeddingError):
    """Ollama is running but the embedding model has not been pulled."""


class EmbeddingResponseError(EmbeddingError):
    """Ollama answered, but not with something usable."""


class Embedder(Protocol):
    """What the rest of the app needs from an embedding provider."""

    model: str

    def close(self) -> None: ...

    def ensure_ready(self) -> None: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        document_prefix: str = "",
        query_prefix: str = "",
        batch_size: int = 16,
        num_ctx: int = 0,
        timeout: float = 120.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,  # tests plug a fake server in here
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model = model
        self.dimension: int | None = None  # learned from the first response
        self._base_url = base_url.rstrip("/")
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        self._num_ctx = num_ctx
        self._max_retries = max(1, max_retries)
        self._sleep = sleep
        self._client = httpx.Client(base_url=self._base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ---------------------------------------------------------------- public

    def ensure_ready(self) -> None:
        """Fail early, with advice, if Ollama is down or the model is not installed."""
        response = self._request("GET", "/api/tags")
        try:
            installed = [m["name"] for m in response.json()["models"]]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingResponseError("Ollama returned an unexpected model list") from exc
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in installed:
            raise self._missing_model_error()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [self._document_prefix + t for t in texts[start : start + self._batch_size]]
            vectors += self._embed(batch)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]

    # ---------------------------------------------------------------- internals

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        body: dict[str, object] = {"model": self.model, "input": inputs}
        if self._num_ctx:
            body["options"] = {"num_ctx": self._num_ctx}
        response = self._request("POST", "/api/embed", json=body)
        try:
            vectors = response.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingResponseError("Ollama's reply had no 'embeddings' field") from exc

        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise EmbeddingResponseError(
                f"Asked for {len(inputs)} embeddings, got "
                f"{len(vectors) if isinstance(vectors, list) else 'none'}"
            )
        for vector in vectors:
            if (
                not isinstance(vector, list)
                or not vector
                or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in vector)
            ):
                raise EmbeddingResponseError("Ollama returned a malformed embedding")
            if self.dimension is None:
                self.dimension = len(vector)
            elif len(vector) != self.dimension:
                raise EmbeddingResponseError(
                    f"Embedding size changed from {self.dimension} to {len(vector)}; "
                    "an index must be built with one model"
                )
        return vectors

    def _request(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        """One call with retries for problems that may pass (no connection, timeouts, 5xx,
        429). Anything else is final: 404 for a missing model, other 4xx for a bad request."""
        last_problem = "no attempt made"
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._client.request(method, path, **kwargs)  # type: ignore[arg-type]
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                last_problem = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status < 400:
                    return response
                reply = response.text.lower()
                if status == 404 and "model" in reply and "not found" in reply:
                    raise self._missing_model_error()
                if status == 404:
                    raise EmbeddingResponseError(
                        f"Ollama has no {path} endpoint; update Ollama (embeddings need 0.3.4+)"
                    )
                if status < 500 and status != 429:
                    raise EmbeddingResponseError(
                        f"Ollama rejected the request ({status}): {response.text[:200]}"
                    )
                last_problem = f"HTTP {status}: {response.text[:200]}"

            if attempt < self._max_retries:
                delay = _RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
                logger.warning("Ollama request failed (%s); retrying in %.1fs", last_problem, delay)
                self._sleep(delay)

        raise OllamaUnavailableError(
            f"Could not get a reply from Ollama at {self._base_url} after "
            f"{self._max_retries} attempts ({last_problem}). Is it running? Start it with "
            "`ollama serve`."
        )

    def _missing_model_error(self) -> EmbeddingModelMissingError:
        return EmbeddingModelMissingError(
            f"The embedding model '{self.model}' is not installed in Ollama. "
            f"Install it with: ollama pull {self.model}"
        )


def create_embedder(settings: Settings) -> OllamaEmbedder:
    return OllamaEmbedder(
        settings.ollama_base_url,
        settings.embedding_model,
        document_prefix=settings.embedding_document_prefix,
        query_prefix=settings.embedding_query_prefix,
        batch_size=settings.embedding_batch_size,
        num_ctx=settings.embedding_num_ctx,
        timeout=settings.ollama_timeout_seconds,
    )
