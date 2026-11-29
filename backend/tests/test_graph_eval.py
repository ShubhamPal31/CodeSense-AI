import json
from pathlib import Path

import pytest

from app.cli import DEFAULT_GRAPH_GOLDEN, main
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
        "from shop.auth import verify_token\n"
        "\n"
        "def handle(req):\n"
        "    verify_token(req.token)\n"
        "\n"
        "def other():\n"
        "    verify_token(1)\n"
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",
}
CALLERS = GraphGolden(
    "Who calls verify_token?", "call-graph", ("shop.api.handle", "shop.api.other")
)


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


# --- the golden file ----------------------------------------------------------------------


def write_json(tmp_path: Path, data) -> Path:
    p = tmp_path / "g.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_load_graph_golden(tmp_path) -> None:
    path = write_json(
        tmp_path,
        [
            {"question": " Who calls f? ", "kind": "call-graph", "expected": ["a.f", "a.f", "a.g"]},
            {"question": "Explain it", "kind": "none", "expected": []},
        ],
    )
    assert load_graph_golden(path) == [
        GraphGolden("Who calls f?", "call-graph", ("a.f", "a.g")),
        GraphGolden("Explain it", "none", ()),
    ]


@pytest.mark.parametrize(
    "entry",
    [
        {"question": "q", "kind": "call-graph", "expected": []},  # a graph answer needs content
        {"question": "q", "kind": "none", "expected": ["a.f"]},  # a decoy expects nothing
        {"question": "q", "kind": "sideways", "expected": ["a"]},
        {"question": "q", "expected": ["a"]},
        {"kind": "call-graph", "expected": ["a"]},
        {"question": " ", "kind": "call-graph", "expected": ["a"]},
        {"question": "q", "kind": "call-graph", "expected": [1]},
        "text",
    ],
)
def test_load_graph_golden_rejects_bad_entries(tmp_path, entry) -> None:
    with pytest.raises(GoldenSetError):
        load_graph_golden(write_json(tmp_path, [entry]))


def test_load_graph_golden_reports_missing_and_broken_files(tmp_path) -> None:
    with pytest.raises(GoldenSetError, match="cannot read"):
        load_graph_golden(tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("[oops", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="not valid JSON"):
        load_graph_golden(tmp_path / "bad.json")
    with pytest.raises(GoldenSetError, match="non-empty"):
        load_graph_golden(write_json(tmp_path, []))


def test_unknown_names_catch_typos_but_accept_files_and_module_level_callers(session, repo_id) -> None:
    entries = [
        GraphGolden("q1", "call-graph", ("shop.api.handle", "shop.api.hanlde")),
        GraphGolden("q2", "import-graph", ("shop/cli.py", "shop/nope.py")),
        GraphGolden("q3", "call-graph", ("<module level of shop/cli.py>", "<module level of x/y.py>")),
    ]
    assert unknown_graph_names(session, repo_id, entries) == [
        "shop.api.hanlde",
        "shop/nope.py",
        "<module level of x/y.py>",
    ]


# --- scoring ------------------------------------------------------------------------------


def test_a_correct_answer_scores_exact(session, repo_id) -> None:
    score = score_graph_question(session, repo_id, CALLERS)
    assert score.ok and (score.recall, score.precision) == (1.0, 1.0)
    assert score.missing == () and score.extra == ()
    assert score.produced == "Callers of shop.auth.verify_token"


def test_missing_and_extra_items_are_reported_separately(session, repo_id) -> None:
    wrong = GraphGolden("Who calls verify_token?", "call-graph", ("shop.api.handle", "shop.api.ghost"))
    score = score_graph_question(session, repo_id, wrong)
    assert not score.ok
    assert score.missing == ("shop.api.ghost",) and score.extra == ("shop.api.other",)
    assert score.recall == 0.5 and score.precision == 0.5


def test_a_question_that_gets_no_graph_answer_scores_zero(session, repo_id) -> None:
    score = score_graph_question(
        session, repo_id, GraphGolden("Explain verify_token", "call-graph", ("shop.api.handle",))
    )
    assert not score.ok and score.produced is None
    assert (score.recall, score.precision) == (0.0, 0.0) and score.missing == ("shop.api.handle",)


def test_an_answer_of_the_wrong_kind_does_not_count(session, repo_id) -> None:
    asked_for_imports = GraphGolden("Who calls verify_token?", "import-graph", ("shop/api.py",))
    assert not score_graph_question(session, repo_id, asked_for_imports).ok


def test_module_level_callers_are_items_too(session, repo_id) -> None:
    golden = GraphGolden("Who calls handle?", "call-graph", ("<module level of shop/cli.py>",))
    assert score_graph_question(session, repo_id, golden).ok


def test_import_graph_questions_are_scored_on_file_paths(session, repo_id) -> None:
    golden = GraphGolden("What depends on shop/auth.py?", "import-graph", ("shop/api.py", "shop/cli.py"))
    score = score_graph_question(session, repo_id, golden)
    assert score.ok and score.produced == "Files that depend on shop/auth.py"


def test_decoys_pass_only_when_no_graph_answer_is_produced(session, repo_id) -> None:
    quiet = score_graph_question(session, repo_id, GraphGolden("How does login work?", "none", ()))
    assert quiet.ok and quiet.produced is None
    alarm = score_graph_question(session, repo_id, GraphGolden("Who calls verify_token?", "none", ()))
    assert not alarm.ok and alarm.produced == "Callers of shop.auth.verify_token"
    assert "shop.api.handle" in alarm.extra


def test_report_totals_and_text(session, repo_id) -> None:
    entries = [
        CALLERS,
        GraphGolden("Who calls verify_token?", "call-graph", ("shop.api.handle", "shop.api.ghost")),
        GraphGolden("Explain verify_token", "call-graph", ("shop.api.handle",)),
        GraphGolden("How does login work?", "none", ()),
        GraphGolden("Who calls handle?", "none", ()),
    ]
    report = evaluate_graph(session, repo_id, entries)
    assert (report.exact, report.detected, report.false_alarms) == (1, 2, 1)
    assert report.mean_recall == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert report.mean_precision == pytest.approx((1.0 + 0.5 + 0.0) / 3)

    text = format_graph_report(report)
    assert "graph questions: 1/3 exactly right; a graph answer was produced for 2/3" in text
    assert "ordinary questions wrongly given a graph answer: 1/2" in text
    assert "missing: shop.api.ghost" in text and "extra:   shop.api.other" in text
    assert "no graph answer was produced for this question" in text
    assert "false alarm: produced 'Callers of shop.api.handle'" in text


def test_evaluating_nothing_is_an_error(session, repo_id) -> None:
    with pytest.raises(ValueError):
        evaluate_graph(session, repo_id, [])


# --- the command --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def indexed(tmp_path, capsys):
    root = tmp_path / "cli_shop"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    assert main(["index", str(root), "--no-embed"]) == 0
    capsys.readouterr()
    return root


def test_eval_graph_command_prints_per_question_results_and_totals(indexed, tmp_path, capsys) -> None:
    golden = write_json(
        tmp_path,
        [
            {"question": "Who calls verify_token?", "kind": "call-graph", "expected": ["shop.api.handle", "shop.api.other"]},
            {"question": "How does login work?", "kind": "none", "expected": []},
        ],
    )
    assert main(["eval-graph", str(indexed), "--golden", str(golden)]) == 0
    out = capsys.readouterr().out
    assert "ok    Who calls verify_token?" in out and "ok    How does login work?" in out
    assert "graph questions: 1/1 exactly right" in out


def test_eval_graph_refuses_a_golden_set_that_does_not_fit_the_index(indexed, tmp_path, capsys) -> None:
    golden = write_json(
        tmp_path, [{"question": "Who calls f?", "kind": "call-graph", "expected": ["nope.nothing"]}]
    )
    assert main(["eval-graph", str(indexed), "--golden", str(golden)]) == 2
    assert "nope.nothing" in capsys.readouterr().err


def test_eval_graph_before_indexing_is_an_error(tmp_path, capsys) -> None:
    root = tmp_path / "bare"
    root.mkdir()
    (root / "a.py").write_bytes(b"def f():\n    pass\n")
    assert main(["eval-graph", str(root)]) == 2
    assert "run `index` first" in capsys.readouterr().err


def test_the_real_graph_golden_file_names_things_that_exist_in_this_project(session) -> None:
    """If code is renamed, the ground truth must be updated: this fails instead of the eval lying."""
    backend = Path(__file__).resolve().parents[1]
    repo = scan_and_store(session, backend).repo_id
    analyse_repository(session, repo)
    entries = load_graph_golden(DEFAULT_GRAPH_GOLDEN)
    assert len(entries) >= 12
    assert {e.kind for e in entries} == {"call-graph", "import-graph", "impact-report", "none"}
    assert unknown_graph_names(session, repo, entries) == []
