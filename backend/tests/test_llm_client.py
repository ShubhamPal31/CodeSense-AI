import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm.client import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConfigError,
    LLMContextTooLongError,
    LLMModelNotFoundError,
    LLMRateLimitedError,
    LLMResponseError,
    LLMUnavailableError,
    OpenAICompatibleClient,
    create_llm_client,
)

KEY = "gsk_test_key_123"
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "SECRET-CODE-TEXT?"}]


def ok(text: str = "An answer.", **extra) -> httpx.Response:
    body = {
        "model": "served-model",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5},
    }
    body.update(extra)
    return httpx.Response(200, json=body)


class Server:
    """A fake provider: replies come from a script, every request is recorded."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def make(server: Server, *, api_key: str | None = KEY, **kwargs) -> tuple[OpenAICompatibleClient, list[float]]:
    sleeps: list[float] = []
    client = OpenAICompatibleClient(
        "https://llm.example/openai/v1/",
        "my-model",
        api_key=api_key,
        transport=httpx.MockTransport(server),
        sleep=sleeps.append,
        **kwargs,
    )
    return client, sleeps


def test_a_successful_call_sends_the_right_request_and_parses_the_answer() -> None:
    server = Server(ok("  Hello.  "))
    client, _ = make(server, temperature=0.2, max_tokens=300)
    result = client.complete(MESSAGES)

    (request,) = server.requests
    assert str(request.url) == "https://llm.example/openai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body == {"model": "my-model", "messages": MESSAGES, "temperature": 0.2, "max_tokens": 300}

    assert result.text == "Hello."
    assert (result.model, result.finish_reason) == ("served-model", "stop")
    assert (result.prompt_tokens, result.completion_tokens) == (12, 5)
    assert result.truncated is False


def test_per_call_settings_override_the_defaults() -> None:
    server = Server(ok())
    client, _ = make(server)
    client.complete(MESSAGES, max_tokens=50, temperature=0.0)
    body = json.loads(server.requests[0].content)
    assert (body["max_tokens"], body["temperature"]) == (50, 0.0)


def test_no_key_means_no_authorization_header() -> None:
    server = Server(ok())
    client, _ = make(server, api_key=None)
    client.complete(MESSAGES)
    assert "authorization" not in server.requests[0].headers


def test_a_cut_off_answer_is_flagged() -> None:
    reply = ok()
    data = reply.json()
    data["choices"][0]["finish_reason"] = "length"
    client, _ = make(Server(httpx.Response(200, json=data)))
    assert client.complete(MESSAGES).truncated is True


def test_missing_usage_is_fine() -> None:
    data = ok().json()
    del data["usage"]
    client, _ = make(Server(httpx.Response(200, json=data)))
    result = client.complete(MESSAGES)
    assert result.prompt_tokens is None and result.text == "An answer."


def test_empty_message_list_is_rejected() -> None:
    client, _ = make(Server(ok()))
    with pytest.raises(ValueError):
        client.complete([])


# --- retries ------------------------------------------------------------------------------


def test_a_short_rate_limit_waits_for_retry_after_then_succeeds() -> None:
    server = Server(httpx.Response(429, headers={"retry-after": "3"}, text="slow down"), ok())
    client, sleeps = make(server)
    assert client.complete(MESSAGES).text == "An answer."
    assert sleeps == [3.0] and len(server.requests) == 2


def test_rate_limit_without_retry_after_backs_off_exponentially() -> None:
    server = Server(httpx.Response(429), httpx.Response(429), ok())
    client, sleeps = make(server)
    client.complete(MESSAGES)
    assert sleeps == [1.0, 2.0]


def test_a_long_rate_limit_fails_at_once_with_the_wait_time() -> None:
    server = Server(httpx.Response(429, headers={"retry-after": "3600"}, text="daily limit"))
    client, sleeps = make(server)
    with pytest.raises(LLMRateLimitedError, match="3600") as info:
        client.complete(MESSAGES)
    assert info.value.retry_after == 3600.0
    assert sleeps == [] and len(server.requests) == 1


def test_rate_limit_that_never_clears_gives_up_after_the_retries() -> None:
    server = Server(httpx.Response(429, text="busy"))
    client, sleeps = make(server, max_retries=2)
    with pytest.raises(LLMRateLimitedError, match="3 attempts"):
        client.complete(MESSAGES)
    assert len(server.requests) == 3 and len(sleeps) == 2


def test_server_errors_are_retried() -> None:
    server = Server(httpx.Response(503, text="overloaded"), httpx.Response(500), ok())
    client, sleeps = make(server)
    assert client.complete(MESSAGES).text == "An answer."
    assert sleeps == [1.0, 2.0]


def test_server_errors_that_persist_become_unavailable() -> None:
    server = Server(httpx.Response(502, text="bad gateway"))
    client, _ = make(server, max_retries=1)
    with pytest.raises(LLMUnavailableError, match="502"):
        client.complete(MESSAGES)
    assert len(server.requests) == 2


@pytest.mark.parametrize("problem", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
def test_connection_problems_are_retried_then_reported(problem) -> None:
    server = Server(problem)
    client, sleeps = make(server, max_retries=2)
    with pytest.raises(LLMUnavailableError, match="3 attempts"):
        client.complete(MESSAGES)
    assert len(sleeps) == 2


def test_zero_retries_means_one_attempt() -> None:
    server = Server(httpx.Response(500))
    client, sleeps = make(server, max_retries=0)
    with pytest.raises(LLMUnavailableError):
        client.complete(MESSAGES)
    assert len(server.requests) == 1 and sleeps == []


# --- errors that retrying cannot fix ------------------------------------------------------


@pytest.mark.parametrize("status", [401, 403])
def test_a_rejected_key_fails_immediately_with_advice(status) -> None:
    server = Server(httpx.Response(status, json={"error": {"message": "Invalid API Key"}}))
    client, sleeps = make(server)
    with pytest.raises(LLMAuthError, match="CODESENSE_LLM_API_KEY") as info:
        client.complete(MESSAGES)
    assert len(server.requests) == 1 and sleeps == []
    assert KEY not in str(info.value)


def test_auth_error_without_a_key_says_so() -> None:
    client, _ = make(Server(httpx.Response(401)), api_key=None)
    with pytest.raises(LLMAuthError, match="no API key is configured"):
        client.complete(MESSAGES)


def test_unknown_model_is_a_clear_error() -> None:
    reply = httpx.Response(404, json={"error": {"code": "model_not_found", "message": "model x does not exist"}})
    client, sleeps = make(Server(reply))
    with pytest.raises(LLMModelNotFoundError, match="my-model") as info:
        client.complete(MESSAGES)
    assert "CODESENSE_LLM_MODEL" in str(info.value) and sleeps == []


def test_a_404_that_is_not_about_the_model_is_a_bad_request() -> None:
    client, _ = make(Server(httpx.Response(404, text="no such route")))
    with pytest.raises(LLMBadRequestError, match="404"):
        client.complete(MESSAGES)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(413, text="Request too large"),
        httpx.Response(400, json={"error": {"message": "Please reduce the length: context length exceeded"}}),
    ],
)
def test_an_oversized_prompt_is_recognised(reply) -> None:
    client, sleeps = make(Server(reply))
    with pytest.raises(LLMContextTooLongError):
        client.complete(MESSAGES)
    assert sleeps == []


def test_other_client_errors_are_not_retried() -> None:
    server = Server(httpx.Response(422, text="bad field"))
    client, sleeps = make(server)
    with pytest.raises(LLMBadRequestError, match="422"):
        client.complete(MESSAGES)
    assert len(server.requests) == 1 and sleeps == []


def test_a_key_echoed_by_the_server_is_removed_from_error_text() -> None:
    client, _ = make(Server(httpx.Response(400, text=f"bad request for key {KEY}")))
    with pytest.raises(LLMBadRequestError) as info:
        client.complete(MESSAGES)
    assert KEY not in str(info.value) and "[key]" in str(info.value)


# --- unusable replies ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]}),
        httpx.Response(200, json=[1, 2]),
    ],
)
def test_unusable_replies_raise_a_response_error(reply) -> None:
    client, _ = make(Server(reply))
    with pytest.raises(LLMResponseError):
        client.complete(MESSAGES)


# --- secrets and privacy ------------------------------------------------------------------


def test_repr_never_contains_the_key() -> None:
    client, _ = make(Server(ok()))
    assert KEY not in repr(client) and "my-model" in repr(client)


def test_neither_the_key_nor_the_prompt_is_logged(caplog) -> None:
    server = Server(httpx.Response(429, text=f"echo {KEY}"), ok())
    client, _ = make(server)
    with caplog.at_level(logging.DEBUG):
        client.complete(MESSAGES)
    assert KEY not in caplog.text and "SECRET-CODE-TEXT" not in caplog.text
    assert "prompt tokens" in caplog.text


# --- building a client from settings ------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no stray .env
    import os

    for name in list(os.environ):
        if name.startswith("CODESENSE_"):
            monkeypatch.delenv(name)


def test_hosted_endpoint_without_a_key_fails_before_any_request() -> None:
    with pytest.raises(LLMConfigError, match="CODESENSE_LLM_API_KEY"):
        create_llm_client(Settings())


def test_local_endpoint_needs_no_key() -> None:
    client = create_llm_client(Settings(llm_base_url="http://localhost:11434/v1", llm_model="qwen"))
    assert client.model == "qwen"
    client.close()


def test_settings_flow_into_the_client() -> None:
    settings = Settings(llm_api_key=SecretStr(KEY), llm_model="m", llm_max_retries=5)
    client = create_llm_client(settings)
    assert client.model == "m" and client._max_retries == 5 and KEY not in repr(client)
    client.close()


def test_the_missing_key_error_lists_every_env_file_it_looked_in(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(LLMConfigError) as info:
        create_llm_client(Settings())
    message = str(info.value)
    assert str(tmp_path / ".env") in message  # the folder you ran from
    assert "absent.env" in message  # backend/.env (a stand-in path in tests)
    assert message.count("(not found)") == 2
    assert "backend/.env" in message


def test_the_error_says_found_when_the_env_file_exists_but_has_no_key(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("CODESENSE_LLM_API_KEY=\n", encoding="utf-8")
    with pytest.raises(LLMConfigError, match=r"\(found\)"):
        create_llm_client(Settings())
