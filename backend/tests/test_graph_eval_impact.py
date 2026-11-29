import json
from pathlib import Path

import pytest

from app.db.session import create_db_engine, init_db, make_session_factory
from app.evaluation.graph_eval import (
    GraphGolden,
    evaluate_graph,
    format_graph_report,
    load_graph_golden,
    score_graph_question,
    unknown_graph_names,
)
from app.evaluation.harness import GoldenSetError
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository

FILES = {
    "shop/auth.py": "def verify_token(token):\n    return token\n",
    "shop/api.py": (
        "from shop.auth import verify_token\n\ndef handle(req):\n    verify_token(req.token)\n"
    ),
    "tests/test_auth.py": "from shop.auth import verify_token\n\ndef test_it():\n    verify_token('t')\n",
    "tests/test_api.py": "from shop.api import handle\n\ndef test_handle():\n    handle(1)\n",
}
QUESTION = "What would break if I change verify_token?"
IMPACT = GraphGolden(QUESTION, "impact-report", ("shop.api.handle",), ("tests/test_auth.py",))


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_id(session, tmp_path):
    root = tmp_path / "shop_repo"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    return rid


def write_json(tmp_path: Path, data) -> Path:
    p = tmp_path / "g.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


# --- loading ------------------------------------------------------------------------------


def test_expected_direct_tests_are_loaded_for_impact_questions(tmp_path) -> None:
    path = write_json(
        tmp_path,
        [{"question": "q", "kind": "impact-report", "expected": ["a.f"], "expected_direct_tests": ["tests/t.py", "tests/t.py"]}],
    )
    assert load_graph_golden(path) == [GraphGolden("q", "impact-report", ("a.f",), ("tests/t.py",))]


def test_direct_tests_are_optional(tmp_path) -> None:
    path = write_json(tmp_path, [{"question": "q", "kind": "impact-report", "expected": ["a.f"]}])
    assert load_graph_golden(path)[0].expected_direct_tests == ()


@pytest.mark.parametrize(
    "entry",
    [
        {"question": "q", "kind": "call-graph", "expected": ["a"], "expected_direct_tests": ["t.py"]},  # wrong kind
        {"question": "q", "kind": "impact-report", "expected": ["a"], "expected_direct_tests": "t.py"},
        {"question": "q", "kind": "impact-report", "expected": ["a"], "expected_direct_tests": [1]},
    ],
)
def test_bad_direct_tests_are_rejected(tmp_path, entry) -> None:
    with pytest.raises(GoldenSetError, match="expected_direct_tests"):
        load_graph_golden(write_json(tmp_path, [entry]))


def test_unknown_direct_test_files_are_caught(session, repo_id) -> None:
    entries = [GraphGolden(QUESTION, "impact-report", ("shop.api.handle",), ("tests/test_auth.py", "tests/test_nope.py"))]
    assert unknown_graph_names(session, repo_id, entries) == ["tests/test_nope.py"]


# --- scoring ------------------------------------------------------------------------------


def test_a_correct_impact_answer_scores_exact(session, repo_id) -> None:
    score = score_graph_question(session, repo_id, IMPACT)
    assert score.ok and score.produced == "Impact of changing shop.auth.verify_token"
    assert score.tests_missing == () and score.tests_extra == ()


def test_the_wrong_direct_tests_fail_even_when_the_affected_set_is_right(session, repo_id) -> None:
    golden = GraphGolden(QUESTION, "impact-report", ("shop.api.handle",), ("tests/test_api.py",))
    score = score_graph_question(session, repo_id, golden)
    assert not score.ok
    assert score.tests_missing == ("tests/test_api.py",) and score.tests_extra == ("tests/test_auth.py",)
    assert (score.recall, score.precision) == (1.0, 1.0)  # the production set itself was right
    assert score.missing == () and score.extra == ()


def test_direct_tests_are_not_checked_when_not_given(session, repo_id) -> None:
    golden = GraphGolden(QUESTION, "impact-report", ("shop.api.handle",))
    assert score_graph_question(session, repo_id, golden).ok


def test_a_wrong_affected_set_fails_regardless_of_tests(session, repo_id) -> None:
    golden = GraphGolden(QUESTION, "impact-report", ("shop.api.handle", "shop.api.ghost"), ("tests/test_auth.py",))
    score = score_graph_question(session, repo_id, golden)
    assert not score.ok and score.missing == ("shop.api.ghost",) and score.recall == 0.5


def test_an_impact_question_must_produce_an_impact_report(session, repo_id) -> None:
    asked_as_callers = GraphGolden(QUESTION, "call-graph", ("shop.api.handle",))
    assert not score_graph_question(session, repo_id, asked_as_callers).ok  # wrong kind of fact


def test_the_report_names_the_test_mismatches(session, repo_id) -> None:
    golden = GraphGolden(QUESTION, "impact-report", ("shop.api.handle",), ("tests/test_api.py",))
    text = format_graph_report(evaluate_graph(session, repo_id, [golden]))
    assert "FAIL  What would break if I change verify_token?" in text
    assert "direct tests missing: tests/test_api.py" in text
    assert "direct tests extra:   tests/test_auth.py" in text


def test_the_real_key_has_impact_questions_with_direct_tests() -> None:
    from app.cli import DEFAULT_GRAPH_GOLDEN

    impact = [e for e in load_graph_golden(DEFAULT_GRAPH_GOLDEN) if e.kind == "impact-report"]
    assert len(impact) >= 5
    assert sum(bool(e.expected_direct_tests) for e in impact) >= 4
