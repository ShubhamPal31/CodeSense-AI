"""Evaluate the graph answers against hand-verified ground truth.

Retrieval quality is a matter of ranking, so it is measured with recall@k. Graph questions
("who calls X?") have exactly one right answer, a set, so they are scored as a set:

- recall: how much of the true set the answer lists (what it missed)
- precision: how much of what it lists is true (what it made up or wrongly linked)
- exact: the lists are identical

`kind: "none"` entries are ordinary questions that must *not* trigger a graph answer; they
measure false alarms of the question detector.

The ground truth comes from reading the code with plain text search, never from the graph
itself, so a wrong link in the analysis shows up here as an error instead of agreeing with
itself. It describes one specific version of the code and must be updated when the code
changes (the check for unknown names below catches renames).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import File, Symbol
from app.evaluation.harness import GoldenSetError
from app.qa.graph_facts import GraphFact, graph_facts

KINDS = ("call-graph", "import-graph", "impact-report", "none")


@dataclass(frozen=True)
class GraphGolden:
    question: str
    kind: str  # call-graph | import-graph | impact-report | none
    expected: tuple[str, ...]  # symbols or files the answer must list (empty for "none")
    # impact-report only: the test files that call or import the target themselves. Checked as
    # a set, but only when given (the full list of tests in the chain changes with every new
    # test that reaches the code, so it is not part of the ground truth).
    expected_direct_tests: tuple[str, ...] = ()


def load_graph_golden(path: Path) -> list[GraphGolden]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GoldenSetError(f"cannot read graph golden file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise GoldenSetError(f"graph golden file {path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise GoldenSetError("the graph golden file must be a non-empty JSON list")

    entries: list[GraphGolden] = []
    for i, item in enumerate(raw, 1):
        item = item if isinstance(item, dict) else {}
        question, kind, expected = item.get("question"), item.get("kind"), item.get("expected")
        direct = item.get("expected_direct_tests", [])
        valid = (
            isinstance(question, str)
            and question.strip()
            and kind in KINDS
            and isinstance(expected, list)
            and all(isinstance(e, str) and e for e in expected)
            and bool(expected) == (kind != "none")
        )
        if not valid:
            raise GoldenSetError(
                f"entry {i}: needs a 'question', a 'kind' of {KINDS}, and 'expected' (a "
                "non-empty list of names, or an empty list for kind 'none')"
            )
        if not isinstance(direct, list) or not all(isinstance(t, str) and t for t in direct) or (
            direct and kind != "impact-report"
        ):
            raise GoldenSetError(
                f"entry {i}: 'expected_direct_tests' must be a list of test file paths, and is "
                "only allowed for kind 'impact-report'"
            )
        entries.append(
            GraphGolden(
                question.strip(), kind, tuple(dict.fromkeys(expected)), tuple(dict.fromkeys(direct))
            )
        )
    return entries


def unknown_graph_names(
    session: Session, repo_id: int, entries: Sequence[GraphGolden]
) -> list[str]:
    """Expected names that are neither a symbol nor a file of the repository.

    (Module-level callers, written `<module level of path>`, are accepted if the path exists.)
    """
    symbols = set(
        session.scalars(
            select(Symbol.qualified_name).join(File, Symbol.file_id == File.id).where(File.repo_id == repo_id)
        )
    )
    paths = set(session.scalars(select(File.path).where(File.repo_id == repo_id)))
    unknown = []
    wanted = (n for g in entries for n in (*g.expected, *g.expected_direct_tests))
    for name in dict.fromkeys(wanted):
        module_level = name.removeprefix("<module level of ").removesuffix(">")
        if name not in symbols and name not in paths and module_level not in paths:
            unknown.append(name)
    return unknown


@dataclass(frozen=True)
class GraphScore:
    question: str
    kind: str
    produced: str | None  # title of the fact the system produced, if any
    missing: tuple[str, ...]  # expected but not listed
    extra: tuple[str, ...]  # listed but not expected
    ok: bool
    recall: float
    precision: float
    tests_missing: tuple[str, ...] = ()  # expected direct tests the report did not mark direct
    tests_extra: tuple[str, ...] = ()  # direct tests the report named that were not expected


def score_graph_question(session: Session, repo_id: int, golden: GraphGolden) -> GraphScore:
    facts = graph_facts(session, repo_id, golden.question)
    if golden.kind == "none":
        return GraphScore(
            golden.question, "none", facts[0].title if facts else None,
            (), tuple(i for f in facts for i in f.items),
            ok=not facts, recall=1.0, precision=1.0 if not facts else 0.0,
        )  # fmt: skip

    fact: GraphFact | None = next((f for f in facts if f.kind == golden.kind), None)
    if fact is None:
        return GraphScore(
            golden.question, golden.kind, None, golden.expected, (),
            ok=False, recall=0.0, precision=0.0,
        )  # fmt: skip
    expected, listed = set(golden.expected), set(fact.items)
    hit = expected & listed
    tests_missing = tests_extra = ()
    if golden.expected_direct_tests:
        wanted, found = set(golden.expected_direct_tests), set(fact.direct_tests)
        tests_missing, tests_extra = tuple(sorted(wanted - found)), tuple(sorted(found - wanted))
    return GraphScore(
        golden.question, golden.kind, fact.title,
        tuple(sorted(expected - listed)), tuple(sorted(listed - expected)),
        ok=expected == listed and not tests_missing and not tests_extra,
        recall=len(hit) / len(expected),
        precision=len(hit) / len(listed) if listed else 0.0,
        tests_missing=tests_missing, tests_extra=tests_extra,
    )  # fmt: skip


@dataclass(frozen=True)
class GraphReport:
    scores: list[GraphScore]

    @property
    def asked(self) -> list[GraphScore]:
        return [s for s in self.scores if s.kind != "none"]

    @property
    def decoys(self) -> list[GraphScore]:
        return [s for s in self.scores if s.kind == "none"]

    @property
    def exact(self) -> int:
        return sum(s.ok for s in self.asked)

    @property
    def detected(self) -> int:
        return sum(s.produced is not None for s in self.asked)

    @property
    def false_alarms(self) -> int:
        return sum(not s.ok for s in self.decoys)

    @property
    def mean_recall(self) -> float:
        return sum(s.recall for s in self.asked) / len(self.asked) if self.asked else 0.0

    @property
    def mean_precision(self) -> float:
        return sum(s.precision for s in self.asked) / len(self.asked) if self.asked else 0.0


def evaluate_graph(
    session: Session, repo_id: int, entries: Sequence[GraphGolden]
) -> GraphReport:
    if not entries:
        raise ValueError("no graph questions to evaluate")
    return GraphReport([score_graph_question(session, repo_id, g) for g in entries])


def format_graph_report(report: GraphReport) -> str:
    lines = []
    for s in report.scores:
        lines.append(f"{'ok  ' if s.ok else 'FAIL'}  {s.question}")
        if s.kind == "none" and not s.ok:
            lines.append(f"        false alarm: produced '{s.produced}'")
        elif not s.ok and s.produced is None:
            lines.append("        no graph answer was produced for this question")
        elif not s.ok:
            if s.missing:
                lines.append(f"        missing: {', '.join(s.missing)}")
            if s.extra:
                lines.append(f"        extra:   {', '.join(s.extra)}")
            if s.tests_missing:
                lines.append(f"        direct tests missing: {', '.join(s.tests_missing)}")
            if s.tests_extra:
                lines.append(f"        direct tests extra:   {', '.join(s.tests_extra)}")
    asked, decoys = len(report.asked), len(report.decoys)
    lines += [
        "",
        (
            f"graph questions: {report.exact}/{asked} exactly right; "
            f"a graph answer was produced for {report.detected}/{asked}"
        ),
        f"mean recall {report.mean_recall:.2f}, mean precision {report.mean_precision:.2f}",
        f"ordinary questions wrongly given a graph answer: {report.false_alarms}/{decoys}",
    ]
    return "\n".join(lines)
