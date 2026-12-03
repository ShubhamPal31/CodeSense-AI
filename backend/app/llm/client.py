"""Ask a chat model a question, through any OpenAI-compatible `/chat/completions` endpoint.

Groq's free tier is the default (see ADR 0002); a local Ollama (`.../v1`) or any other
compatible server works by changing settings. This module knows nothing about code search:
it takes messages and returns text.

What it guarantees:
- The API key is sent only in the Authorization header. It is never logged and is scrubbed
  from any error text that quotes a server reply.
- Messages (which hold source code) are never logged, only sizes and status codes.
- Temporary problems (no connection, timeouts, 5xx, a short rate limit) are retried with
  backoff. A rate limit that asks us to wait a long time fails at once, with the wait time.
- Permanent problems (bad key, unknown model, prompt too large) fail immediately with advice.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self
from urllib.parse import urlparse

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

_RETRY_DELAY_SECONDS = 1.0  # doubles each retry: 1 s, 2 s, 4 s, ...
_MAX_RETRY_AFTER_SECONDS = 20.0  # a rate limit asking for more than this is not worth waiting for
_ERROR_BODY_CHARS = 300
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMError(RuntimeError):
    """Base class for everything that can go wrong while asking the model."""


class LLMConfigError(LLMError):
    """The settings cannot work (for example, a hosted endpoint with no API key)."""


class LLMAuthError(LLMError):
    """The provider rejected the API key."""


class LLMModelNotFoundError(LLMError):
    """The provider does not know the configured model name."""


class LLMBadRequestError(LLMError):
    """The provider rejected the request itself (not a temporary problem)."""


class LLMContextTooLongError(LLMBadRequestError):
    """The prompt does not fit the model's context window or the provider's size limit."""


class LLMUnavailableError(LLMError):
    """No usable reply after retrying: unreachable, timing out, or failing on its side."""


class LLMRateLimitedError(LLMUnavailableError):
    """Still rate limited after retrying, or the wait was too long to be worth it."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMResponseError(LLMError):
    """The provider answered, but not with something usable."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    finish_reason: str | None  # "stop" normally; "length" means the answer was cut off
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class LLMClient(Protocol):
    """What the rest of the app needs from a language model."""

    model: str

    def close(self) -> None: ...

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Completion: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 800,
        transport: httpx.BaseTransport | None = None,  # tests plug a fake server in here
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or None
        self._max_retries = max(0, max_retries)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._sleep = sleep
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=self._base_url, timeout=timeout, headers=headers, transport=transport
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:  # never show the key, even by accident
        return f"OpenAICompatibleClient(base_url={self._base_url!r}, model={self.model!r})"

    # ---------------------------------------------------------------- public

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Completion:
        if not messages:
            raise ValueError("at least one message is required")
        body = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self._temperature if temperature is None else temperature,
            "max_tokens": self._max_tokens if max_tokens is None else max_tokens,
        }
        response = self._post("/chat/completions", body)
        completion = self._parse(response)
        logger.info(
            "LLM answered (%s): %s prompt tokens, %s completion tokens, finish=%s",
            self.model,
            completion.prompt_tokens,
            completion.completion_tokens,
            completion.finish_reason,
        )
        return completion

    # ---------------------------------------------------------------- internals

    def _parse(self, response: httpx.Response) -> Completion:
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("The model's reply had no choices[0].message.content") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMResponseError(
                f"The model returned an empty answer (finish reason: {choice.get('finish_reason')})"
            )
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return Completion(
            text=text.strip(),
            model=str(data.get("model") or self.model),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    def _post(self, path: str, body: dict[str, object]) -> httpx.Response:
        attempts = self._max_retries + 1
        last_problem = "no attempt made"
        retry_after: float | None = None
        rate_limited = False
        for attempt in range(1, attempts + 1):
            retry_after = None
            try:
                response = self._client.post(path, json=body)
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                last_problem = f"{type(exc).__name__}: {exc}"
                rate_limited = False
            else:
                status = response.status_code
                if status < 400:
                    return response
                self._raise_if_final(status, response)
                last_problem = f"HTTP {status}: {self._safe_body(response)}"
                rate_limited = status == 429
                if rate_limited:
                    retry_after = _retry_after(response)
                    if retry_after is not None and retry_after > _MAX_RETRY_AFTER_SECONDS:
                        raise LLMRateLimitedError(
                            f"Rate limited by the provider; it asks to wait {retry_after:.0f} s. "
                            "Try again later (free tiers have per-minute and daily limits) or "
                            "switch to another model.",
                            retry_after,
                        )

            if attempt < attempts:
                delay = (
                    retry_after
                    if retry_after is not None
                    else _RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
                )
                logger.warning("LLM request failed (%s); retrying in %.1fs", last_problem, delay)
                self._sleep(delay)

        if rate_limited:
            raise LLMRateLimitedError(
                f"Still rate limited after {attempts} attempts ({last_problem}). Wait a minute "
                "and try again.",
                retry_after,
            )
        raise LLMUnavailableError(
            f"Could not get a reply from {self._base_url} after {attempts} attempts "
            f"({last_problem})."
        )

    def _raise_if_final(self, status: int, response: httpx.Response) -> None:
        """Raise for errors that retrying cannot fix; return for ones that might pass."""
        if status == 429 or status >= 500:
            return
        reply = response.text.lower()
        body = self._safe_body(response)
        if status in (401, 403):
            hint = (
                "no API key is configured"
                if self._api_key is None
                else "the key may be wrong, expired or lack access"
            )
            raise LLMAuthError(
                f"The provider rejected the credentials ({status}): {hint}. Set "
                "CODESENSE_LLM_API_KEY in backend/.env."
            )
        if status == 404 and "model" in reply:
            raise LLMModelNotFoundError(
                f"The provider does not know the model '{self.model}'. Set CODESENSE_LLM_MODEL "
                "to a name from the provider's current model list."
            )
        if status == 413 or (
            "context" in reply and any(w in reply for w in ("length", "too long", "exceed"))
        ):
            raise LLMContextTooLongError(
                f"The prompt is too large for the model or provider ({status}): {body}"
            )
        raise LLMBadRequestError(f"The provider rejected the request ({status}): {body}")

    def _safe_body(self, response: httpx.Response) -> str:
        """Start of an error reply, with the API key removed if the server echoed it."""
        text = response.text[:_ERROR_BODY_CHARS]
        return text.replace(self._api_key, "[key]") if self._api_key else text


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:  # an HTTP date: not worth parsing, fall back to backoff
        return None


def create_llm_client(settings: Settings) -> OpenAICompatibleClient:
    """Build the client from settings, failing before any network call if it cannot work."""
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    host = urlparse(settings.llm_base_url).hostname or ""
    if not key and host not in _LOCAL_HOSTS:
        env_file = Path.cwd() / ".env"  # pydantic-settings reads .env from the folder you run in
        where = "found" if env_file.is_file() else "not found"
        raise LLMConfigError(
            f"No API key for {host}. Set CODESENSE_LLM_API_KEY, after the = sign, in a file named "
            f".env in the folder you run the command from. Looked for {env_file} ({where}). "
            "Run commands from the backend/ folder; see backend/.env.example."
        )
    return OpenAICompatibleClient(
        settings.llm_base_url,
        settings.llm_model,
        api_key=key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_answer_tokens,
    )
