import pytest
from fakes import FakeEmbedder

from app.cli import main
from app.indexing.embeddings import OllamaUnavailableError


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """No test may talk to a real Ollama."""
    embedder = FakeEmbedder()
    monkeypatch.setattr("app.cli.create_embedder", lambda settings: embedder)
    return embedder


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
