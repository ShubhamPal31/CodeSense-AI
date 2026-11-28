import json
import math

import httpx
import pytest
from fakes import FakeEmbedder

from app.config import Settings
from app.indexing.embeddings import (
    EmbeddingModelMissingError,
    EmbeddingResponseError,
    OllamaEmbedder,
    OllamaUnavailableError,
    create_embedder,
)

URL = "http://ollama.test:11434"


def ok_embeddings(request: httpx.Request) -> httpx.Response:
    """A well-behaved server: one 3-number vector per input, the first number = text length."""
    inputs = json.loads(request.content)["input"]
    return httpx.Response(200, json={"embeddings": [[float(len(t)), 1.0, 0.5] for t in inputs]})


def make(handler=ok_embeddings, **kwargs):
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def recording(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    kwargs.setdefault("document_prefix", "")
    kwargs.setdefault("query_prefix", "")
    embedder = OllamaEmbedder(
        URL, "nomic-embed-text", transport=httpx.MockTransport(recording), sleep=sleeps.append,
        **kwargs,
    )  # fmt: skip
    return embedder, requests, sleeps


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


# ---------------------------------------------------------------- the happy path


def test_documents_get_the_document_prefix_and_keep_their_order() -> None:
    embedder, requests, _ = make(document_prefix="search_document: ")
    vectors = embedder.embed_documents(["aa", "bbbb", "c"])
    assert [v[0] for v in vectors] == [len("search_document: " + t) for t in ("aa", "bbbb", "c")]
    assert len(requests) == 1
    assert requests[0].url == f"{URL}/api/embed"
    assert body(requests[0])["model"] == "nomic-embed-text"
    assert body(requests[0])["input"][0] == "search_document: aa"


def test_query_gets_the_query_prefix() -> None:
    embedder, requests, _ = make(document_prefix="search_document: ", query_prefix="search_query: ")
    vector = embedder.embed_query("where is login")
    assert body(requests[0])["input"] == ["search_query: where is login"]
    assert vector[0] == len("search_query: where is login")


def test_large_inputs_are_sent_in_batches_in_order() -> None:
    embedder, requests, _ = make(batch_size=4)
    texts = [f"text-{i}" for i in range(10)]
    vectors = embedder.embed_documents(texts)
    assert [len(body(r)["input"]) for r in requests] == [4, 4, 2]
    assert [v[0] for v in vectors] == [float(len(t)) for t in texts]


def test_nothing_to_embed_sends_nothing() -> None:
    embedder, requests, _ = make()
    assert embedder.embed_documents([]) == []
    assert requests == []


def test_num_ctx_option_is_sent_only_when_set() -> None:
    embedder, requests, _ = make(num_ctx=4096)
    embedder.embed_query("x")
    assert body(requests[0])["options"] == {"num_ctx": 4096}
    embedder, requests, _ = make(num_ctx=0)
    embedder.embed_query("x")
    assert "options" not in body(requests[0])


def test_dimension_is_learned_from_the_first_response() -> None:
    embedder, _, _ = make()
    assert embedder.dimension is None
    embedder.embed_query("x")
    assert embedder.dimension == 3


def test_batch_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        make(batch_size=0)


# ---------------------------------------------------------------- bad answers


def test_embedding_size_must_not_change_between_calls() -> None:
    sizes = iter([3, 4])

    def handler(request):
        n = next(sizes)
        return httpx.Response(200, json={"embeddings": [[1.0] * n]})

    embedder, _, _ = make(handler)
    embedder.embed_query("a")
    with pytest.raises(EmbeddingResponseError, match="size changed"):
        embedder.embed_query("b")


@pytest.mark.parametrize(
    "reply",
    [
        {"embeddings": [[1.0, 2.0]]},  # one vector for two inputs
        {"nothing": []},
        {"embeddings": "oops"},
        {"embeddings": [[], []]},
        {"embeddings": [["a", "b"], [1.0, 2.0]]},
        {"embeddings": [[True, False], [1.0, 2.0]]},
        {"embeddings": [None, [1.0]]},
    ],
)
def test_malformed_replies_are_rejected(reply) -> None:
    embedder, _, _ = make(lambda request: httpx.Response(200, json=reply))
    with pytest.raises(EmbeddingResponseError):
        embedder.embed_documents(["one", "two"])


def test_non_json_reply_is_rejected() -> None:
    embedder, _, _ = make(lambda request: httpx.Response(200, text="<html>proxy page</html>"))
    with pytest.raises(EmbeddingResponseError):
        embedder.embed_query("x")


# ---------------------------------------------------------------- failures and retries


def test_missing_model_is_reported_with_the_fix_and_not_retried() -> None:
    reply = {"error": 'model "nomic-embed-text" not found, try pulling it first'}
    embedder, requests, sleeps = make(lambda r: httpx.Response(404, json=reply))
    with pytest.raises(EmbeddingModelMissingError, match="ollama pull nomic-embed-text"):
        embedder.embed_query("x")
    assert len(requests) == 1 and sleeps == []


def test_old_ollama_without_the_endpoint_gets_a_clear_message() -> None:
    embedder, requests, _ = make(lambda r: httpx.Response(404, text="404 page not found"))
    with pytest.raises(EmbeddingResponseError, match="update Ollama"):
        embedder.embed_query("x")
    assert len(requests) == 1


def test_bad_request_is_final() -> None:
    embedder, requests, _ = make(lambda r: httpx.Response(400, json={"error": "bad input"}))
    with pytest.raises(EmbeddingResponseError, match="400"):
        embedder.embed_query("x")
    assert len(requests) == 1


def test_ollama_not_running_gives_actionable_advice_after_retries() -> None:
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    embedder, requests, sleeps = make(refuse)
    with pytest.raises(OllamaUnavailableError) as info:
        embedder.embed_query("x")
    message = str(info.value)
    assert URL in message and "ollama serve" in message and "3 attempts" in message
    assert len(requests) == 3
    assert sleeps == [0.5, 1.0]  # backs off between attempts, no pointless wait after the last


def test_a_temporary_failure_is_retried_and_then_succeeds() -> None:
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("model still loading", request=request)
        if calls["n"] == 2:
            return httpx.Response(503, text="busy")
        return ok_embeddings(request)

    embedder, requests, sleeps = make(flaky)
    assert embedder.embed_query("hello")[0] == 5.0
    assert len(requests) == 3 and sleeps == [0.5, 1.0]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_server_side_errors_are_retried_then_reported(status) -> None:
    embedder, requests, _ = make(lambda r: httpx.Response(status, text="try later"), max_retries=2)
    with pytest.raises(OllamaUnavailableError, match=f"HTTP {status}"):
        embedder.embed_query("x")
    assert len(requests) == 2


# ---------------------------------------------------------------- readiness check


def tags(*names: str):
    return lambda request: httpx.Response(200, json={"models": [{"name": n} for n in names]})


def test_ensure_ready_accepts_an_installed_model_with_implicit_latest_tag() -> None:
    embedder, requests, _ = make(tags("llama3:8b", "nomic-embed-text:latest"))
    embedder.ensure_ready()
    assert requests[0].url == f"{URL}/api/tags"


def test_ensure_ready_matches_an_explicit_tag_exactly() -> None:
    embedder, _, _ = make(tags("nomic-embed-text:v1.5"))
    embedder.model = "nomic-embed-text:v1.5"
    embedder.ensure_ready()
    embedder.model = "nomic-embed-text:v2"
    with pytest.raises(EmbeddingModelMissingError):
        embedder.ensure_ready()


def test_ensure_ready_reports_a_missing_model() -> None:
    embedder, _, _ = make(tags("llama3:8b"))
    with pytest.raises(EmbeddingModelMissingError, match="ollama pull nomic-embed-text"):
        embedder.ensure_ready()


def test_ensure_ready_reports_ollama_down() -> None:
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    embedder, _, _ = make(refuse)
    with pytest.raises(OllamaUnavailableError):
        embedder.ensure_ready()


def test_ensure_ready_rejects_an_unexpected_model_list() -> None:
    embedder, _, _ = make(lambda r: httpx.Response(200, json={"surprise": 1}))
    with pytest.raises(EmbeddingResponseError):
        embedder.ensure_ready()


# ---------------------------------------------------------------- configuration and the fake


def test_create_embedder_uses_the_settings() -> None:
    settings = Settings(
        ollama_base_url="http://example:1/",
        embedding_model="other-model",
        embedding_batch_size=3,
        embedding_document_prefix="doc: ",
        embedding_query_prefix="q: ",
        embedding_num_ctx=0,
    )
    embedder = create_embedder(settings)
    assert embedder.model == "other-model"
    assert (embedder._base_url, embedder._batch_size) == ("http://example:1", 3)
    assert (embedder._document_prefix, embedder._query_prefix) == ("doc: ", "q: ")
    embedder.close()


def test_default_settings_match_what_nomic_embed_text_expects() -> None:
    settings = Settings()
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.embedding_document_prefix == "search_document: "
    assert settings.embedding_query_prefix == "search_query: "


def test_the_fake_embedder_is_deterministic_normalised_and_roughly_semantic() -> None:
    fake = FakeEmbedder()
    a, b, c = fake.embed_documents(
        ["verify the login token", "verify token for login", "render the shopping cart"]
    )
    assert a == fake.embed_documents(["verify the login token"])[0]
    assert math.isclose(sum(x * x for x in a), 1.0)

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v, strict=True))

    assert dot(a, b) > dot(a, c)
    assert fake.documents_embedded == 4 and fake.document_calls[0][2].startswith("render")
    fake.embed_query("q")
    assert fake.query_calls == ["q"]
