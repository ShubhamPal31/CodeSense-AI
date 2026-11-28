import json
from pathlib import Path

import pytest
from fakes import FakeEmbedder

from app.cli import DEFAULT_GOLDEN, main
from app.db.session import create_db_engine, init_db, make_session_factory
from app.evaluation.harness import (
    GoldenQuestion,
    GoldenSetError,
    evaluate_system,
    format_misses,
    format_report,
    load_golden,
    score_question,
    unknown_expected,
)
from app.indexing.service import index_repository
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.retrieval.lexical import SearchHit


def hit(label: str, path: str = "x.py") -> SearchHit:
    return SearchHit(1, path, "function", label, 1, 2, "", None, 1.0)


Q = GoldenQuestion("q", ("a.f", "a.g"))


def test_score_finds_each_expected_chunks_first_rank() -> None:
    s = score_question(Q, [hit("a.z"), hit("a.g"), hit("a.f"), hit("a.g")])
    assert s.found_ranks == {"a.f": 3, "a.g": 2}
    assert s.first_rank == 2 and s.reciprocal_rank == 0.5
    assert (s.recall_at(1), s.recall_at(2), s.recall_at(3)) == (0.0, 0.5, 1.0)


def test_score_with_nothing_found() -> None:
    s = score_question(Q, [hit("other")])
    assert s.found_ranks == {"a.f": None, "a.g": None}
    assert s.first_rank is None and s.reciprocal_rank == 0.0 and s.recall_at(10) == 0.0


def test_a_file_path_can_be_expected_instead_of_a_label() -> None:
    s = score_question(GoldenQuestion("q", ("README.md",)), [hit("Intro", path="README.md")])
    assert s.found_ranks == {"README.md": 1}


def test_evaluate_system_averages_over_questions_and_asks_for_the_deepest_k() -> None:
    questions = [GoldenQuestion("one", ("a.f",)), GoldenQuestion("two", ("b.g",))]
    asked: list[int] = []

    def search(q: str, n: int):
        asked.append(n)
        return [hit("a.f")] if q == "one" else [hit("zzz"), hit("b.g")]

    report = evaluate_system("sys", search, questions, ks=(1, 2))
    assert asked == [2, 2]
    assert report.recall == {1: 0.5, 2: 1.0}
    assert report.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert [s.question for s in report.missed(1)] == ["two"]
    assert report.missed(2) == []


def test_results_beyond_the_deepest_k_are_ignored() -> None:
    report = evaluate_system("s", lambda q, n: [hit("x")] * 5 + [hit("a.f")], [GoldenQuestion("q", ("a.f",))], ks=(3,))
    assert report.recall == {3: 0.0} and report.mrr == 0.0


def test_evaluating_nothing_is_an_error() -> None:
    with pytest.raises(ValueError):
        evaluate_system("s", lambda q, n: [], [])


def test_report_formatting() -> None:
    report = evaluate_system("kw", lambda q, n: [hit("a.f")], [GoldenQuestion("q", ("a.f",))], ks=(1, 5))
    text = format_report([report], (1, 5), 1)
    assert "1 questions" in text and "R@1" in text and "kw" in text and "1.000" in text
    assert "nothing missed" in format_misses(report, 1)
    bad = evaluate_system("kw", lambda q, n: [], [GoldenQuestion("why?", ("a.f",))], ks=(1,))
    assert "why?" in format_misses(bad, 1) and "missing: a.f" in format_misses(bad, 1)


# --- the golden file ----------------------------------------------------------------------


def write_json(tmp_path: Path, data) -> Path:
    p = tmp_path / "g.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_load_golden_reads_questions(tmp_path) -> None:
    path = write_json(tmp_path, [{"question": " Where? ", "expected": ["a.f", "a.f", "a.g"]}])
    assert load_golden(path) == [GoldenQuestion("Where?", ("a.f", "a.g"))]


@pytest.mark.parametrize(
    "data",
    [[], {}, [{"question": "q"}], [{"expected": ["a"]}], [{"question": "q", "expected": []}],
     [{"question": "q", "expected": [1]}], [{"question": " ", "expected": ["a"]}], ["text"]],
)
def test_load_golden_rejects_malformed_files(tmp_path, data) -> None:
    with pytest.raises(GoldenSetError):
        load_golden(write_json(tmp_path, data))


def test_load_golden_reports_missing_and_broken_files(tmp_path) -> None:
    with pytest.raises(GoldenSetError, match="cannot read"):
        load_golden(tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="not valid JSON"):
        load_golden(tmp_path / "bad.json")


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


def index(session, root: Path) -> int:
    repo_id = scan_and_store(session, root).repo_id
    analyse_repository(session, repo_id)
    index_repository(session, repo_id)
    return repo_id


def test_unknown_expected_names_catch_typos(session, tmp_path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    (root / "m.py").write_bytes(b"def alpha():\n    return 1\n")
    (root / "README.md").write_bytes(b"# Hi\n\ntext\n")
    repo_id = index(session, root)
    questions = [GoldenQuestion("q", ("m.alpha", "m.alpah", "README.md")), GoldenQuestion("r", ("m.alpha",))]
    assert unknown_expected(session, repo_id, questions) == ["m.alpah"]


def test_the_real_golden_file_matches_this_projects_own_code(session) -> None:
    """If code is renamed, the golden set must be updated: this fails instead of the eval lying."""
    backend = Path(__file__).resolve().parents[1]
    repo_id = index(session, backend)
    questions = load_golden(DEFAULT_GOLDEN)
    assert len(questions) >= 25
    assert unknown_expected(session, repo_id, questions) == []


# --- the command --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))
    embedder = FakeEmbedder()
    monkeypatch.setattr("app.cli.create_embedder", lambda settings: embedder)


@pytest.fixture
def small_repo(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "auth.py").write_bytes(
        b"def verify_token(token):\n    return decode_token(token)\n\ndef decode_token(token):\n    return token\n"
    )
    (root / "cart.py").write_bytes(b"def add_item(cart, item):\n    cart.append(item)\n")
    return root


@pytest.fixture
def golden(tmp_path):
    return write_json(
        tmp_path,
        [
            {"question": "where is the token verified", "expected": ["auth.verify_token"]},
            {"question": "add an item to the cart", "expected": ["cart.add_item"]},
        ],
    )


def test_eval_command_prints_a_table_for_every_available_system(small_repo, golden, capsys) -> None:
    main(["index", str(small_repo)])
    capsys.readouterr()
    assert main(["eval", str(small_repo), "--golden", str(golden), "--k", "1", "5"]) == 0
    out = capsys.readouterr().out
    for name in ("keyword (FTS)", "keyword+symbol", "vector", "hybrid", "hybrid+graph(3)"):
        assert name in out
    assert "2 questions" in out


def test_eval_without_embeddings_skips_vector_systems(small_repo, golden, capsys) -> None:
    main(["index", str(small_repo), "--no-embed"])
    capsys.readouterr()
    assert main(["eval", str(small_repo), "--golden", str(golden), "--misses", "1"]) == 0
    out = capsys.readouterr().out
    assert "vector and hybrid systems skipped" in out
    assert "keyword (FTS)" in out and "hybrid " not in out.split("(no embeddings")[0]


def test_eval_refuses_a_golden_set_that_does_not_fit_the_index(small_repo, tmp_path, capsys) -> None:
    main(["index", str(small_repo), "--no-embed"])
    capsys.readouterr()
    wrong = write_json(tmp_path / ".." / "wrong_dir" if False else tmp_path, [{"question": "q", "expected": ["nope.nothing"]}])
    assert main(["eval", str(small_repo), "--golden", str(wrong)]) == 2
    assert "nope.nothing" in capsys.readouterr().err


def test_eval_before_indexing_is_an_error(small_repo, golden, capsys) -> None:
    main(["scan", str(small_repo)])
    capsys.readouterr()
    assert main(["eval", str(small_repo), "--golden", str(golden)]) == 2
    assert "run `index` first" in capsys.readouterr().err
