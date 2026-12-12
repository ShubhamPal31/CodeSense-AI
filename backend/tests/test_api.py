import json
from types import SimpleNamespace

import pytest
from fakes import FakeEmbedder, FakeLLM
from fastapi.testclient import TestClient

from app.llm.client import LLMAuthError, create_llm_client
from app.main import create_app

FILES = {
    "shop/auth.py": (
        "def verify_token(token):\n    return decode_token(token)\n\n"
        "def decode_token(token):\n    return token.strip()\n"
    ),
    "shop/api.py": (
        "from shop.auth import verify_token\n\n"
        "def handle(req):\n    verify_token(req.token)\n"
    ),
    "tests/test_auth.py": "from shop.auth import verify_token\n\ndef test_it():\n    verify_token('t')\n",
    "shop/cart.py": "import os\n\ndef cwd():\n    return os.getcwd()\n",
    "one/util.py": "def helper():\n    pass\n",
    "two/util.py": "def helper():\n    pass\n",
}


@pytest.fixture(autouse=True)
def fakes(tmp_path, monkeypatch):
    """No test reaches Ollama or a hosted model. Tests script `fakes.llm.replies` as needed."""
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CODESENSE_API_ALLOWED_ROOTS", json.dumps([str(tmp_path / "shop")]))
    embedder, llm = FakeEmbedder(), FakeLLM()
    monkeypatch.setattr("app.cli.create_embedder", lambda settings: embedder)
    monkeypatch.setattr("app.api.routes.create_embedder", lambda settings: embedder)
    monkeypatch.setattr("app.api.routes.create_llm_client", lambda settings: llm)
    return SimpleNamespace(embedder=embedder, llm=llm)


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "shop"
    for rel, content in FILES.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())
    return folder


def index(client, root, embed=False):
    response = client.post("/index", json={"root": str(root), "embed": embed})
    assert response.status_code == 200, response.text
    return response.json()


def test_health_still_answers(client) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_index_reports_each_step(client, root) -> None:
    body = index(client, root)
    assert body["repository_id"] == 1
    assert "parsed" in body["analysis"] and "chunked" in body["index"]
    assert body["embeddings"] is None  # not asked for


def test_index_with_embed_builds_the_vector_index(client, root) -> None:
    body = index(client, root, embed=True)
    assert "chunks embedded" in body["embeddings"]


def test_a_missing_folder_is_a_400_not_a_crash(client, tmp_path) -> None:
    response = client.post("/index", json={"root": str(tmp_path / "nope")})
    assert response.status_code == 400


def test_a_root_with_a_null_byte_is_refused(client) -> None:
    response = client.get("/search", params={"root": "bad\x00path", "q": "x"})
    assert response.status_code == 400


def test_search_before_indexing_is_404_with_advice(client, root) -> None:
    response = client.get("/search", params={"root": str(root), "q": "token"})
    assert response.status_code == 404 and "POST /index" in response.json()["detail"]


def test_keyword_search_without_embeddings(client, root) -> None:
    index(client, root)
    body = client.get("/search", params={"root": str(root), "q": "verify_token"}).json()
    assert body["mode"] == "lexical"
    assert body["results"][0]["label"] == "shop.auth.verify_token"
    assert body["results"][0]["found_by"] and body["results"][0]["start_line"] == 1


def test_hybrid_search_once_embeddings_exist(client, root) -> None:
    index(client, root, embed=True)
    body = client.get("/search", params={"root": str(root), "q": "check the token"}).json()
    assert body["mode"] == "hybrid"


def test_empty_or_oversized_search_text_is_rejected(client, root) -> None:
    index(client, root)
    assert client.get("/search", params={"root": str(root), "q": "   "}).status_code == 400
    too_long = client.get("/search", params={"root": str(root), "q": "x" * 2001})
    assert too_long.status_code == 422
    too_many = client.get("/search", params={"root": str(root), "q": "x", "limit": 500})
    assert too_many.status_code == 422


def test_callers_returns_the_same_report_as_the_command(client, root) -> None:
    index(client, root)
    body = client.get("/callers", params={"root": str(root), "name": "verify_token"}).json()
    assert body["target"] == "shop.auth.verify_token" and body["location"] == "shop/auth.py:1-2"
    assert "Callers of shop.auth.verify_token" in body["report"]
    assert "shop.api.handle  (shop/api.py:4)" in body["report"]


def test_ambiguous_and_unknown_names_are_409_and_404(client, root) -> None:
    index(client, root)
    ambiguous = client.get("/impact", params={"root": str(root), "name": "helper"})
    assert ambiguous.status_code == 409
    assert "one.util.helper" in str(ambiguous.json()["detail"]["candidates"])
    missing = client.get("/callers", params={"root": str(root), "name": "nope_nothing"})
    assert missing.status_code == 404


def test_impact_for_a_function_and_for_a_file(client, root) -> None:
    index(client, root)
    by_symbol = client.get("/impact", params={"root": str(root), "name": "verify_token"}).json()
    assert by_symbol["kind"] == "symbol" and "shop/api.py" in by_symbol["affected_files"]
    assert by_symbol["direct_tests"] == ["tests/test_auth.py"]
    assert "Tests to run" in by_symbol["report"]
    by_file = client.get("/impact", params={"root": str(root), "name": "shop/auth.py"}).json()
    assert by_file["kind"] == "file" and by_file["affected_files"] == ["shop/api.py"]


def test_depth_out_of_range_is_422(client, root) -> None:
    index(client, root)
    response = client.get("/callers", params={"root": str(root), "name": "handle", "depth": 99})
    assert response.status_code == 422


def test_ask_returns_the_answer_with_citations(client, root, fakes) -> None:
    index(client, root)
    fakes.llm.replies = ["Tokens are checked in verify_token [1]."]
    body = client.post("/ask", json={"root": str(root), "question": "What checks the token?"}).json()
    assert body["text"] == "Tokens are checked in verify_token [1]."
    assert body["citations"] and body["citations"][0]["location"].startswith("shop/auth.py")
    assert body["warnings"] == [] and body["model"] == "served-model"


def test_ask_about_a_graph_question_cites_the_exact_result(client, root, fakes) -> None:
    index(client, root)
    fakes.llm.replies = ["verify_token is called from handle [1]."]
    body = client.post("/ask", json={"root": str(root), "question": "Who calls verify_token?"}).json()
    assert body["citations"][0]["kind"] == "call-graph"


def test_a_missing_key_is_a_503_that_never_contains_a_key(client, root, monkeypatch, tmp_path) -> None:
    index(client, root)
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("CODESENSE_LLM_API_KEY", raising=False)
    monkeypatch.setattr("app.api.routes.create_llm_client", create_llm_client)
    response = client.post("/ask", json={"root": str(root), "question": "What checks the token?"})
    assert response.status_code == 503
    assert "CODESENSE_LLM_API_KEY" in response.json()["detail"]
    assert "gsk_" not in response.text


def test_a_model_error_is_a_502_with_its_own_message(client, root, fakes) -> None:
    index(client, root)
    fakes.llm.replies = [LLMAuthError("The provider rejected the credentials (401).")]
    response = client.post("/ask", json={"root": str(root), "question": "What checks the token?"})
    assert response.status_code == 502 and "rejected the credentials" in response.json()["detail"]


def test_an_empty_or_oversized_question_is_rejected(client, root) -> None:
    index(client, root)
    empty = client.post("/ask", json={"root": str(root), "question": "   "})
    assert empty.status_code == 400
    long = client.post("/ask", json={"root": str(root), "question": "q" * 2001})
    assert long.status_code == 422


def test_ask_before_indexing_is_404(client, root) -> None:
    response = client.post("/ask", json={"root": str(root), "question": "anything"})
    assert response.status_code == 404



# --- what the API may touch ---------------------------------------------------------------


def test_a_folder_outside_the_allowed_list_is_refused_everywhere(client, tmp_path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "a.py").write_bytes(b"def f():\n    pass\n")
    assert client.post("/index", json={"root": str(outside)}).status_code == 403
    search = client.get("/search", params={"root": str(outside), "q": "f"})
    assert search.status_code == 403 and "allowed list" in search.json()["detail"]
    assert client.get("/callers", params={"root": str(outside), "name": "f"}).status_code == 403


def test_the_allowed_folder_itself_and_its_subfolders_are_fine(client, root) -> None:
    assert client.post("/index", json={"root": str(root)}).status_code == 200
    sub = root / "sub"
    sub.mkdir()
    (sub / "a.py").write_bytes(b"def g():\n    pass\n")
    assert client.post("/index", json={"root": str(sub)}).status_code == 200


def test_a_symlink_pointing_out_of_the_allowed_folder_is_refused(client, root, tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_bytes(b"def secret():\n    pass\n")
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this system does not allow creating symlinks")
    response = client.post("/index", json={"root": str(link)})
    assert response.status_code == 403


def test_an_empty_allowed_list_refuses_every_folder(client, root, monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_API_ALLOWED_ROOTS", "[]")
    assert client.post("/index", json={"root": str(root)}).status_code == 403


def test_an_oversized_request_is_refused_before_it_is_read(client, root) -> None:
    body = b'{"root": "' + b"x" * (70 * 1024) + b'"}'
    response = client.post("/index", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 413 and "larger than" in response.json()["detail"]


def test_a_normal_sized_request_is_not_affected_by_the_limit(client, root) -> None:
    assert client.post("/index", json={"root": str(root)}).status_code == 200


def test_a_malformed_allowed_list_is_a_503_and_does_not_stop_the_app(client, root, monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_API_ALLOWED_ROOTS", "not a list")
    response = client.post("/index", json={"root": str(root)})
    assert response.status_code == 503 and "JSON list" in response.json()["detail"]
    assert client.get("/health").json() == {"status": "ok"}  # the rest of the app still answers


# --- callees, flow, imports, dependents ---------------------------------------------------


def test_callees_returns_what_a_function_calls(client, root) -> None:
    index(client, root)
    body = client.get("/callees", params={"root": str(root), "name": "handle"}).json()
    assert body["target"] == "shop.api.handle"
    assert "Calls made by shop.api.handle" in body["report"]
    assert "shop.auth.verify_token" in body["report"] and "decode_token" not in body["report"]


def test_flow_follows_the_calls_three_levels_by_default(client, root) -> None:
    index(client, root)
    body = client.get("/flow", params={"root": str(root), "name": "handle"}).json()
    assert "shop.auth.decode_token" in body["report"]  # handle -> verify_token -> decode_token
    shallow = client.get("/flow", params={"root": str(root), "name": "handle", "depth": 1}).json()
    assert "decode_token" not in shallow["report"]


def test_imports_lists_a_files_project_imports_and_optionally_the_external_ones(client, root) -> None:
    index(client, root)
    api = client.get("/imports", params={"root": str(root), "name": "shop/api.py"}).json()
    assert api["target"] == "shop/api.py" and "shop/auth.py" in api["report"]
    plain = client.get("/imports", params={"root": str(root), "name": "shop/cart.py"}).json()
    assert "External modules" not in plain["report"]
    with_external = client.get(
        "/imports", params={"root": str(root), "name": "shop/cart.py", "external": "true"}
    ).json()
    assert "External modules (not in the repository):" in with_external["report"]
    assert "os  (line 1)" in with_external["report"]


def test_dependents_lists_the_files_that_import_a_file(client, root) -> None:
    index(client, root)
    body = client.get("/dependents", params={"root": str(root), "name": "shop/auth.py"}).json()
    assert body["target"] == "shop/auth.py"
    assert "shop/api.py" in body["report"] and "tests/test_auth.py" in body["report"]
    no_tests = client.get(
        "/dependents", params={"root": str(root), "name": "shop/auth.py", "include_tests": "false"}
    ).json()
    assert "tests/test_auth.py" not in no_tests["report"]


def test_the_new_endpoints_report_unknown_and_ambiguous_names(client, root) -> None:
    index(client, root)
    for path in ("/callees", "/flow"):
        missing = client.get(path, params={"root": str(root), "name": "nope_nothing"})
        assert missing.status_code == 404, path
    for path in ("/imports", "/dependents"):
        assert client.get(path, params={"root": str(root), "name": "nope.py"}).status_code == 404, path
        ambiguous = client.get(path, params={"root": str(root), "name": "util.py"})
        assert ambiguous.status_code == 409, path
        assert set(ambiguous.json()["detail"]["candidates"]) == {"one/util.py", "two/util.py"}


def test_the_new_endpoints_limit_depth_and_respect_the_allowed_folders(client, root, tmp_path) -> None:
    index(client, root)
    for path in ("/callees", "/flow", "/imports", "/dependents"):
        too_deep = client.get(path, params={"root": str(root), "name": "handle", "depth": 99})
        assert too_deep.status_code == 422, path
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    for path in ("/callees", "/flow", "/imports", "/dependents"):
        refused = client.get(path, params={"root": str(outside), "name": "f"})
        assert refused.status_code == 403, path


# --- the optional API token ---------------------------------------------------------------

TOKEN = "t0ken-for-tests-1234567890"


def every_endpoint(root):
    folder = str(root)
    return [
        ("post", "/index", {"json": {"root": folder}}),
        ("post", "/ask", {"json": {"root": folder, "question": "What checks the token?"}}),
        ("get", "/search", {"params": {"root": folder, "q": "token"}}),
        ("get", "/callers", {"params": {"root": folder, "name": "handle"}}),
        ("get", "/callees", {"params": {"root": folder, "name": "handle"}}),
        ("get", "/flow", {"params": {"root": folder, "name": "handle"}}),
        ("get", "/imports", {"params": {"root": folder, "name": "shop/api.py"}}),
        ("get", "/dependents", {"params": {"root": folder, "name": "shop/auth.py"}}),
        ("get", "/impact", {"params": {"root": folder, "name": "handle"}}),
    ]


def test_with_a_token_set_every_endpoint_refuses_calls_without_it(client, root, monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_API_TOKEN", TOKEN)
    for method, path, kwargs in every_endpoint(root):
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 401, path
        assert response.headers["www-authenticate"] == "Bearer"
        assert TOKEN not in response.text


@pytest.mark.parametrize(
    "header",
    ["Bearer wrong-token", "Bearer ", "Basic dXNlcjpwYXNz", TOKEN, "Bearer " + TOKEN + "x", "Bearer " + TOKEN[:-1]],
)
def test_a_wrong_or_malformed_token_is_refused(client, root, monkeypatch, header) -> None:
    monkeypatch.setenv("CODESENSE_API_TOKEN", TOKEN)
    response = client.get(
        "/search", params={"root": str(root), "q": "token"}, headers={"Authorization": header}
    )
    assert response.status_code == 401 and TOKEN not in response.text


def test_the_right_token_lets_calls_through(client, root, monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_API_TOKEN", TOKEN)
    auth = {"Authorization": f"Bearer {TOKEN}"}
    assert client.post("/index", json={"root": str(root)}, headers=auth).status_code == 200
    found = client.get("/search", params={"root": str(root), "q": "verify_token"}, headers=auth)
    assert found.status_code == 200 and found.json()["results"]
    assert TOKEN not in found.text


def test_the_page_health_and_docs_stay_public_even_with_a_token(client, monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_API_TOKEN", TOKEN)
    for path in ("/", "/health", "/static/app.js", "/static/style.css", "/docs"):
        assert client.get(path).status_code == 200, path


def test_no_token_or_an_empty_one_means_the_api_is_open(client, root, monkeypatch) -> None:
    assert client.post("/index", json={"root": str(root)}).status_code == 200  # none configured
    monkeypatch.setenv("CODESENSE_API_TOKEN", "")
    assert client.get("/search", params={"root": str(root), "q": "token"}).status_code == 200


def test_the_token_is_not_printed_in_the_settings(monkeypatch) -> None:
    from app.config import Settings

    monkeypatch.setenv("CODESENSE_API_TOKEN", TOKEN)
    settings = Settings()
    assert TOKEN not in repr(settings) and TOKEN not in str(settings) and TOKEN not in settings.model_dump_json()
