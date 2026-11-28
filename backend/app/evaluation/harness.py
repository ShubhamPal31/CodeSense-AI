"""Retrieval evaluation: does a search put the right chunks near the top?

A golden set is a list of questions, each with the chunks a good answer must be built from.
A chunk is named by its label (`app.core.paths.resolve_within`) or, for documents, by its file
path. For every search system we measure:

- recall@k: of the chunks a question needs, the share found in the top k results (averaged)
- MRR: 1 / the rank of the first needed chunk (0 if none is in the results), averaged

Retrieval changes are judged by these numbers rather than by trying a few queries by hand.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, File
from app.retrieval.lexical import SearchHit

DEFAULT_KS = (1, 3, 5, 10)

# A search system: (question, how many results) -> ranked hits, best first.
SearchFn = Callable[[str, int], Sequence[SearchHit]]


class GoldenSetError(ValueError):
    """The golden file is missing, malformed or names chunks that do not exist."""


@dataclass(frozen=True)
class GoldenQuestion:
    question: str
    expected: tuple[str, ...]  # chunk labels or file paths; finding any one satisfies that item


def load_golden(path: Path) -> list[GoldenQuestion]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GoldenSetError(f"cannot read golden file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise GoldenSetError(f"golden file {path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise GoldenSetError("the golden file must be a non-empty JSON list")

    questions: list[GoldenQuestion] = []
    for i, item in enumerate(raw, 1):
        text = item.get("question") if isinstance(item, dict) else None
        expected = item.get("expected") if isinstance(item, dict) else None
        if (
            not isinstance(text, str)
            or not text.strip()
            or not isinstance(expected, list)
            or not expected
            or not all(isinstance(e, str) and e for e in expected)
        ):
            raise GoldenSetError(
                f"entry {i}: needs a 'question' string and a non-empty 'expected' list of strings"
            )
        questions.append(GoldenQuestion(text.strip(), tuple(dict.fromkeys(expected))))
    return questions


def unknown_expected(
    session: Session, repo_id: int, questions: Sequence[GoldenQuestion]
) -> list[str]:
    """Expected names that match no chunk of the repository (a stale or misspelt golden set).

    Without this check a typo would silently count as a retrieval failure.
    """
    rows = session.execute(
        select(Chunk.label, Chunk.path)
        .join(File, Chunk.file_id == File.id)
        .where(File.repo_id == repo_id)
    ).all()
    known = {r[0] for r in rows} | {r[1] for r in rows}
    wanted = dict.fromkeys(e for q in questions for e in q.expected)
    return [e for e in wanted if e not in known]


def is_relevant(hit: SearchHit, expected: str) -> bool:
    return hit.label == expected or hit.path == expected


@dataclass(frozen=True)
class QuestionScore:
    question: str
    found_ranks: dict[str, int | None]  # expected name -> rank of its first hit (None = missed)

    def recall_at(self, k: int) -> float:
        found = sum(1 for r in self.found_ranks.values() if r is not None and r <= k)
        return found / len(self.found_ranks)

    @property
    def first_rank(self) -> int | None:
        ranks = [r for r in self.found_ranks.values() if r is not None]
        return min(ranks) if ranks else None

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_rank if self.first_rank else 0.0


def score_question(question: GoldenQuestion, hits: Sequence[SearchHit]) -> QuestionScore:
    ranks: dict[str, int | None] = {}
    for expected in question.expected:
        ranks[expected] = next(
            (rank for rank, hit in enumerate(hits, 1) if is_relevant(hit, expected)), None
        )
    return QuestionScore(question.question, ranks)


@dataclass(frozen=True)
class SystemReport:
    name: str
    recall: dict[int, float]  # k -> mean recall@k
    mrr: float
    scores: list[QuestionScore] = field(repr=False)

    def missed(self, k: int) -> list[QuestionScore]:
        """Questions where something needed was not in the top k."""
        return [s for s in self.scores if s.recall_at(k) < 1.0]


def evaluate_system(
    name: str,
    search: SearchFn,
    questions: Sequence[GoldenQuestion],
    *,
    ks: Sequence[int] = DEFAULT_KS,
) -> SystemReport:
    if not questions:
        raise ValueError("no questions to evaluate")
    depth = max(ks)
    scores = [score_question(q, search(q.question, depth)[:depth]) for q in questions]
    n = len(scores)
    return SystemReport(
        name=name,
        recall={k: sum(s.recall_at(k) for s in scores) / n for k in ks},
        mrr=sum(s.reciprocal_rank for s in scores) / n,
        scores=scores,
    )


def format_report(reports: Sequence[SystemReport], ks: Sequence[int], question_count: int) -> str:
    width = max(len(r.name) for r in reports)
    header = f"{'system':<{width}}  " + "  ".join(f"R@{k:<3}" for k in ks) + "  MRR"
    lines = [f"{question_count} questions", header, "-" * len(header)]
    for r in reports:
        cells = "  ".join(f"{r.recall[k]:<5.2f}" for k in ks)
        lines.append(f"{r.name:<{width}}  {cells}  {r.mrr:.3f}")
    return "\n".join(lines)


def format_misses(report: SystemReport, k: int) -> str:
    lines = [f"{report.name}: not fully found in the top {k}"]
    for s in report.missed(k):
        gone = [e for e, r in s.found_ranks.items() if r is None or r > k]
        lines.append(f"  - {s.question}")
        lines.append(f"      missing: {', '.join(gone)}")
    return "\n".join(lines) if len(lines) > 1 else f"{report.name}: nothing missed in the top {k}"
