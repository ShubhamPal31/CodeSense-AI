import pytest
from fakes import FakeEmbedder, FakeLLM

from app.cli import main
from app.indexing.embeddings import OllamaUnavailableError
from app.llm.client import LLMAuthError, LLMConfigError, LLMRateLimitedError


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """No test may talk to a real Ollama."""
    embedder = FakeEmbedder()
    monkeypatch.setattr("app.cli.create_embedder", lambda settings: embedder)
    return embedder


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    """No test may talk to a real model provider. Tests change `fake_llm.replies` as needed."""
    llm = FakeLLM()
    monkeypatch.setattr("app.cli.create_llm_client", lambda settings: llm)
    return llm


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_bytes(b"def a():\n    b()\n\ndef b(): ...\n")
    return root


def test_scan_prints_file_and_analysis_summary(repo, capsys) -> None:
    assert main(["scan", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "1 added, 0 changed, 0 removed, 0 unchanged" in out
    assert "Analysis: 1 parsed, 0 unchanged, 0 failed; 2 symbols" in out


def test_second_scan_reports_unchanged(repo, capsys) -> None:
    main(["scan", str(repo)])
    capsys.readouterr()
    assert main(["scan", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "0 added, 0 changed, 0 removed, 1 unchanged" in out
    assert "Analysis: 0 parsed, 1 unchanged" in out


def test_missing_path_returns_error_code(tmp_path, capsys) -> None:
    assert main(["scan", str(tmp_path / "nope")]) == 2
    assert "error:" in capsys.readouterr().err


def test_symbols_lists_what_was_found(repo, capsys) -> None:
    main(["scan", str(repo)])
    capsys.readouterr()
    assert main(["symbols", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "a.py:1-2  function a.a" in out
    assert "a.py:4-4  function a.b" in out


def test_symbols_before_scan_is_an_error(repo, capsys) -> None:
    assert main(["symbols", str(repo)]) == 2
    assert "run `index` first" in capsys.readouterr().err


def test_index_prints_scan_analysis_and_index_summaries(repo, capsys) -> None:
    assert main(["index", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "Analysis: 1 parsed" in out
    assert "Index: 1 chunked, 0 unchanged, 0 skipped; 2 chunks (function=2)" in out


def test_index_embeds_by_default_and_resumes_cheaply(repo, capsys, fake_embedder) -> None:
    assert main(["index", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "Embeddings: 1 embedded, 0 unchanged; 2 chunks embedded, 2 vectors stored" in out
    assert fake_embedder.documents_embedded == 2

    assert main(["index", str(repo)]) == 0
    assert "Embeddings: 0 embedded, 1 unchanged" in capsys.readouterr().out
    assert fake_embedder.documents_embedded == 2  # nothing was sent to the model again


def test_no_embed_builds_only_the_keyword_index(repo, capsys, fake_embedder, tmp_path) -> None:
    assert main(["index", str(repo), "--no-embed"]) == 0
    assert "Embeddings:" not in capsys.readouterr().out
    assert fake_embedder.documents_embedded == 0
    assert not (tmp_path / "data" / "chroma").exists()


def test_embedding_failure_keeps_the_keyword_index_usable(repo, capsys, monkeypatch) -> None:
    class OllamaDown(FakeEmbedder):
        def ensure_ready(self) -> None:
            raise OllamaUnavailableError("Could not get a reply from Ollama. Is it running?")

    monkeypatch.setattr("app.cli.create_embedder", lambda settings: OllamaDown())
    assert main(["index", str(repo)]) == 2
    err = capsys.readouterr().err
    assert "embedding failed" in err and "Is it running?" in err and "--no-embed" in err

    assert main(["search", str(repo), "who calls b"]) == 0  # keyword search still works


def test_search_prints_ranked_hits_with_line_ranges(tmp_path, capsys) -> None:
    root = tmp_path / "auth_repo"
    root.mkdir()
    (root / "auth.py").write_bytes(
        b"def login(user):\n    pass\n\ndef verify_token(token):\n    return decode(token)\n"
    )
    main(["index", str(root)])
    capsys.readouterr()
    assert main(["search", str(root), "where is the token verified?"]) == 0
    out = capsys.readouterr().out
    assert " 1. auth.py:4-5  function  auth.verify_token" in out
    assert "def verify_token(token):" in out


def test_search_uses_embeddings_when_they_exist(repo, capsys) -> None:
    main(["index", str(repo)])
    capsys.readouterr()
    assert main(["search", str(repo), "who calls b"]) == 0
    captured = capsys.readouterr()
    assert "keyword search only" not in captured.err
    assert "[" in captured.out and "vector" in captured.out


def test_search_falls_back_to_keywords_without_embeddings(repo, capsys) -> None:
    main(["index", str(repo), "--no-embed"])
    capsys.readouterr()
    assert main(["search", str(repo), "who calls b()"]) == 0
    captured = capsys.readouterr()
    assert "keyword search only" in captured.err
    assert "vector" not in captured.out


def test_explicit_vector_mode_without_embeddings_is_an_error(repo, capsys) -> None:
    main(["index", str(repo), "--no-embed"])
    capsys.readouterr()
    assert main(["search", str(repo), "x", "--mode", "vector"]) == 2
    assert "no embeddings" in capsys.readouterr().err


def test_search_does_not_create_or_wipe_the_vector_store(repo, capsys, monkeypatch, tmp_path) -> None:
    main(["index", str(repo), "--no-embed"])
    main(["search", str(repo), "b"])
    assert not (tmp_path / "data" / "chroma").exists()

    main(["index", str(repo)])  # embed with the fake model
    monkeypatch.setattr("app.cli.create_embedder", lambda settings: FakeEmbedder(model="other-model"))
    capsys.readouterr()
    assert main(["search", str(repo), "b", "--mode", "hybrid"]) == 2  # different model: no vectors
    monkeypatch.setattr("app.cli.create_embedder", lambda settings: FakeEmbedder())
    assert main(["search", str(repo), "b", "--mode", "hybrid"]) == 0  # the index is still there


def test_search_graph_option_adds_neighbours(tmp_path, capsys) -> None:
    root = tmp_path / "graph_repo"
    root.mkdir()
    (root / "m.py").write_bytes(b"def alpha():\n    beta()\n\ndef beta(): ...\n")
    main(["index", str(root)])
    capsys.readouterr()
    assert main(["search", str(root), "alpha", "--mode", "lexical", "--limit", "1", "--graph", "3"]) == 0
    out = capsys.readouterr().out
    assert "m.alpha  [lexical]" in out and "m.beta  [graph]" in out


def test_include_tests_flag_is_accepted_by_search_and_eval(repo, tmp_path, capsys) -> None:
    main(["index", str(repo)])
    capsys.readouterr()
    assert main(["search", str(repo), "who calls b", "--include-tests"]) == 0
    golden = tmp_path / "g.json"
    golden.write_text('[{"question": "who calls b", "expected": ["a.a"]}]', encoding="utf-8")
    assert main(["eval", str(repo), "--golden", str(golden), "--include-tests"]) == 0


def test_search_with_no_match(repo, capsys) -> None:
    main(["index", str(repo)])
    capsys.readouterr()
    assert main(["search", str(repo), "zebra", "--mode", "lexical"]) == 0
    assert "No matches." in capsys.readouterr().out


def test_vector_search_always_returns_the_nearest_chunks(repo, capsys) -> None:
    """Unlike keywords, vectors have no concept of 'no match': there is always a nearest chunk."""
    main(["index", str(repo)])
    capsys.readouterr()
    assert main(["search", str(repo), "zebra"]) == 0
    assert "[vector]" in capsys.readouterr().out


def test_search_before_indexing_is_an_error(repo, capsys) -> None:
    main(["scan", str(repo)])  # scanned, but no chunks yet
    capsys.readouterr()
    assert main(["search", str(repo), "anything"]) == 2
    assert "run `index` first" in capsys.readouterr().err


# --- ask ----------------------------------------------------------------------------------


@pytest.fixture
def auth_repo(tmp_path):
    root = tmp_path / "auth_repo"
    root.mkdir()
    (root / "auth.py").write_bytes(
        b"def login(user):\n    pass\n\ndef verify_token(token):\n    return decode(token)\n"
    )
    return root


def test_ask_prints_the_answer_and_the_sources_it_cited(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = ["Tokens are checked in verify_token [1]."]
    main(["index", str(auth_repo)])
    capsys.readouterr()

    assert main(["ask", str(auth_repo), "where is the token verified?"]) == 0
    out = capsys.readouterr().out
    assert "Tokens are checked in verify_token [1]." in out
    assert "Sources cited:" in out and "auth.py:" in out and "auth.verify_token (function)" in out
    assert "warning" not in out
    assert fake_llm.closed
    assert "def verify_token(token):" in fake_llm.calls[0][1]["content"]


def test_show_sources_prints_what_the_model_was_given(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = ["See [1]."]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "token verified login", "--show-sources"]) == 0
    out = capsys.readouterr().out
    assert out.index("Sources given to the model") < out.index("See [1].")
    assert "not cited" in out and "def login(user):" in out  # an offered source it did not cite


def test_ask_warns_when_the_answer_cites_nothing(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = ["It probably works somehow."]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "token verified"]) == 0
    out = capsys.readouterr().out
    assert "warning: the answer cites no sources" in out and "Sources cited" not in out


def test_ask_warns_about_invented_citations_and_removes_them(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = ["Verified here [1] [77]."]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    main(["ask", str(auth_repo), "token verified"])
    out = capsys.readouterr().out
    assert "[77]" in out.split("warning")[1] and out.startswith("Verified here [1].")
    assert "[77]" not in out.split("warning")[0]


def test_ask_warns_about_a_cut_off_answer(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = [("Starts well [1]", "length")]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    main(["ask", str(auth_repo), "token verified"])
    assert "cut off" in capsys.readouterr().out


def test_ask_without_a_match_does_not_call_the_model(auth_repo, capsys, fake_llm) -> None:
    main(["index", str(auth_repo), "--no-embed"])  # keyword search only: "zebra" matches nothing
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "zebra giraffe"]) == 0
    captured = capsys.readouterr()
    assert "could not find anything" in captured.out and "warning" not in captured.out
    assert fake_llm.calls == []


def test_ask_works_with_keyword_search_only_and_says_so(auth_repo, capsys, fake_llm) -> None:
    main(["index", str(auth_repo), "--no-embed"])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "token verified"]) == 0
    captured = capsys.readouterr()
    assert "keyword search only" in captured.err and "Sources cited:" in captured.out


def test_ask_falls_back_to_keywords_if_the_question_cannot_be_embedded(
    auth_repo, capsys, fake_llm, monkeypatch
) -> None:
    main(["index", str(auth_repo)])
    capsys.readouterr()

    class Down(FakeEmbedder):
        def embed_query(self, text):
            raise OllamaUnavailableError("connection refused")

    monkeypatch.setattr("app.cli.create_embedder", lambda settings: Down())
    assert main(["ask", str(auth_repo), "token verified"]) == 0
    captured = capsys.readouterr()
    assert "vector search failed" in captured.err and "connection refused" in captured.err
    assert "Sources cited:" in captured.out and len(fake_llm.calls) == 1


@pytest.mark.parametrize(
    ("error", "fragment"),
    [
        (LLMAuthError("The provider rejected the credentials (401)."), "rejected the credentials"),
        (LLMRateLimitedError("Rate limited; it asks to wait 3600 s."), "3600"),
    ],
)
def test_model_problems_are_one_line_errors_not_stack_traces(
    auth_repo, capsys, fake_llm, error, fragment
) -> None:
    fake_llm.replies = [error]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "token verified"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and fragment in err and "Traceback" not in err


def test_a_missing_api_key_stops_before_any_search_or_request(auth_repo, capsys, monkeypatch) -> None:
    main(["index", str(auth_repo)])
    capsys.readouterr()

    def no_key(settings):
        raise LLMConfigError("No API key for api.groq.com. Set CODESENSE_LLM_API_KEY.")

    monkeypatch.setattr("app.cli.create_llm_client", no_key)
    assert main(["ask", str(auth_repo), "token verified"]) == 2
    assert "CODESENSE_LLM_API_KEY" in capsys.readouterr().err


def test_ask_before_indexing_is_an_error(auth_repo, capsys) -> None:
    main(["scan", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "anything"]) == 2
    assert "run `index` first" in capsys.readouterr().err


def test_ask_understands_the_fullwidth_citation_style_some_models_use(auth_repo, capsys, fake_llm) -> None:
    """gpt-oss writes 【1†L2-L3】 instead of [1]; that must count as a citation, not 'none'."""
    fake_llm.replies = ["Tokens are checked in verify_token【1†L2-L3】."]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "token verified"]) == 0
    out = capsys.readouterr().out
    assert "verify_token[1]." in out and "【" not in out
    assert "Sources cited:" in out and "auth.py:" in out and "warning" not in out


def test_ask_a_graph_question_cites_the_exact_result(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = ["Nothing in the analysed code calls it [1]."]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "Who calls verify_token?", "--show-sources"]) == 0
    out = capsys.readouterr().out
    assert "[1] (call-graph result)  Callers of auth.verify_token" in out
    assert "No callers found." in out and "warning" not in out


def test_ask_an_impact_question_cites_the_impact_report(auth_repo, capsys, fake_llm) -> None:
    fake_llm.replies = ["Nothing in the analysed code depends on it [1]."]
    main(["index", str(auth_repo)])
    capsys.readouterr()
    assert main(["ask", str(auth_repo), "What would break if I change verify_token?"]) == 0
    out = capsys.readouterr().out
    assert "[1] (impact-report result)  Impact of changing auth.verify_token" in out and "warning" not in out
