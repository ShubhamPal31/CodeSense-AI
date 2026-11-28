"""Hybrid retrieval: vector + keyword + symbol-name search, merged with Reciprocal Rank Fusion.

Each search returns its own ranked list of chunks. RRF scores a chunk by summing
1 / (K + rank) over the lists it appears in, so it needs no score tuning (BM25 scores and
cosine similarities live on different scales and can't be added directly). A chunk that
several searches agree on rises to the top.

Optionally the best results are expanded one step along the call graph (callers and callees
resolved with high/medium confidence). Those extra chunks are appended after the fused
results and marked "graph", so an evaluation can tell whether they help.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, File, Reference, Symbol
from app.indexing.vector_store import RepoVectors
from app.retrieval.lexical import _STOPWORDS, SearchHit, lexical_search

RRF_K = 60  # the constant from the original RRF paper; larger flattens rank differences
_POOL_FACTOR = 3  # each search contributes this many times `limit` candidates
_MIN_POOL = 30
_GRAPH_SEEDS = 5  # how many top results are expanded
_TRUSTED = ("high", "medium")  # reference confidence worth following

TEST_PENALTY = 0.5  # test chunks keep this share of their fused score
_TEST_DIRS = frozenset({"test", "tests", "__tests__", "spec", "specs"})

Mode = Literal["hybrid", "lexical", "vector"]


def is_test_path(path: str) -> bool:
    """Whether a repo-relative path ('/' separators) is a test file, by naming convention."""
    *folders, name = path.lower().split("/")
    return (
        any(part in _TEST_DIRS for part in folders)
        or name == "conftest.py"
        or name.startswith("test_")
        or name.rsplit(".", 1)[0].endswith(("_test", ".test", ".spec"))
    )


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class HybridHit:
    hit: SearchHit
    score: float  # RRF score (0 for graph neighbours)
    sources: tuple[str, ...]  # which searches found it: vector, lexical, symbol, graph


def reciprocal_rank_fusion(
    rankings: dict[str, Sequence[int]], *, k: int = RRF_K
) -> list[tuple[int, float, tuple[str, ...]]]:
    """Merge best-first lists of ids. Returns (id, score, sources), best first.

    Ties are broken by the order the searches were given, then by id, so results are stable.
    """
    scores: dict[int, float] = {}
    sources: dict[int, list[str]] = {}
    for name, ids in rankings.items():
        for rank, chunk_id in enumerate(ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            sources.setdefault(chunk_id, []).append(name)
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return [(i, scores[i], tuple(sources[i])) for i in order]


def _load_hits(
    session: Session, repo_id: int, scored: dict[int, float]
) -> dict[int, SearchHit]:
    """SearchHit objects for chunk ids that exist in this repository (stale ids vanish)."""
    if not scored:
        return {}
    rows = session.execute(
        select(
            Chunk.id, Chunk.path, Chunk.kind, Chunk.label, Chunk.start_line, Chunk.end_line,
            Chunk.text, Chunk.symbol_id,
        )
        .join(File, Chunk.file_id == File.id)
        .where(File.repo_id == repo_id, Chunk.id.in_(list(scored)))
    )
    return {row[0]: SearchHit(*row, score=scored[row[0]]) for row in rows}


def vector_search(
    session: Session,
    repo_id: int,
    question: str,
    embedder: QueryEmbedder,
    vectors: RepoVectors,
    *,
    limit: int = 10,
) -> list[SearchHit]:
    """Chunks whose meaning is closest to the question (score = cosine similarity)."""
    found = vectors.query(embedder.embed_query(question), limit)
    hits = _load_hits(session, repo_id, {h.chunk_id: h.similarity for h in found})
    return [hits[h.chunk_id] for h in found if h.chunk_id in hits]


_BACKTICKED = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_HUMP = re.compile(r"[a-z0-9][A-Z]")  # a lower-case letter followed by a capital: camelCase


def identifier_words(question: str) -> list[str]:
    """Lower-cased words of the question that look like code names, in order, without repeats.

    A word counts when it has an underscore (`verify_token`), a camelCase or PascalCase hump
    (`verifyToken`, `ReferenceResolver`), or the user put it in backticks (`` `repo` ``).
    Dunder names (`__init__`) are skipped: dozens of methods share them, so they identify nothing.
    """
    found: list[str] = []
    candidates = [(m.start(), m.group(1)) for m in _BACKTICKED.finditer(question)]
    candidates += [
        (m.start(), m.group()) for m in _WORD.finditer(question) if "_" in m.group() or _HUMP.search(m.group())
    ]
    for _, word in sorted(candidates):
        lowered = word.lower()
        is_dunder = lowered.startswith("__") and lowered.endswith("__")  # __init__ names everyone
        if len(word) > 1 and lowered not in _STOPWORDS and not is_dunder and lowered not in found:
            found.append(lowered)
    return found


def symbol_search(
    session: Session, repo_id: int, question: str, *, limit: int = 10
) -> list[SearchHit]:
    """Chunks of symbols the question names outright (`verify_token`, `Cart`, `add_item`).

    Only words that look like identifiers are tried (see `identifier_words`): a plain word such
    as "repo" or "path" is just as likely to be English as a name, and matching it floods the
    results with test fixtures called `repo`. A word matches a symbol when it equals the
    symbol's name (case-insensitive). Symbols are ordered by where the word appears in the
    question, then by position in the file.
    """
    words = identifier_words(question)
    if not words:
        return []
    rows = session.execute(
        select(
            Chunk.id, Chunk.path, Chunk.kind, Chunk.label, Chunk.start_line, Chunk.end_line,
            Chunk.text, Chunk.symbol_id, Symbol.name,
        )
        .join(Symbol, Chunk.symbol_id == Symbol.id)
        .join(File, Chunk.file_id == File.id)
        .where(File.repo_id == repo_id)
        .where(func.lower(Symbol.name).in_(words))
    ).all()
    rows.sort(key=lambda r: (words.index(r[8].lower()), r[1], r[4]))
    return [SearchHit(*r[:8], score=1.0) for r in rows[:limit]]


def graph_neighbours(
    session: Session, repo_id: int, seeds: Sequence[SearchHit], *, limit: int
) -> list[SearchHit]:
    """Chunks of functions that call, or are called by, the seeds (trusted links only)."""
    seed_symbols = [s.symbol_id for s in seeds if s.symbol_id is not None]
    if not seed_symbols or limit < 1:
        return []
    edges = session.execute(
        select(Reference.from_symbol_id, Reference.to_symbol_id)
        .join(File, Reference.file_id == File.id)
        .where(
            File.repo_id == repo_id,
            Reference.kind == "call",
            Reference.confidence.in_(_TRUSTED),
            Reference.from_symbol_id.is_not(None),
            Reference.to_symbol_id.is_not(None),
            or_(
                Reference.from_symbol_id.in_(seed_symbols),
                Reference.to_symbol_id.in_(seed_symbols),
            ),
        )
    ).all()
    # neighbour symbol -> best (lowest) seed position that links to it
    seed_pos = {sym: i for i, sym in reversed(list(enumerate(seed_symbols)))}
    best: dict[int, int] = {}
    for src, dst in edges:
        for here, other in ((src, dst), (dst, src)):
            if here in seed_pos and other not in seed_pos:
                best[other] = min(best.get(other, seed_pos[here]), seed_pos[here])
    if not best:
        return []
    chunks = session.execute(
        select(
            Chunk.id, Chunk.path, Chunk.kind, Chunk.label, Chunk.start_line, Chunk.end_line,
            Chunk.text, Chunk.symbol_id,
        )
        .join(File, Chunk.file_id == File.id)
        .where(File.repo_id == repo_id, Chunk.symbol_id.in_(list(best)), Chunk.kind != "part")
    ).all()
    chunks.sort(key=lambda r: (best[r[7]], r[1], r[4]))
    return [SearchHit(*r, score=0.0) for r in chunks[:limit]]


def hybrid_search(
    session: Session,
    repo_id: int,
    question: str,
    *,
    mode: Mode = "hybrid",
    embedder: QueryEmbedder | None = None,
    vectors: RepoVectors | None = None,
    limit: int = 10,
    graph: int = 0,
    include_tests: bool = False,
) -> list[HybridHit]:
    """Search a repository.

    mode "lexical" is keyword + symbol-name only (needs no embeddings); "vector" is the
    embedding search alone; "hybrid" fuses all three. Hybrid and vector need `embedder` and
    `vectors`; without them hybrid quietly becomes lexical, vector raises ValueError.
    `graph` is the number of call-graph neighbours to append (0 = off). Chunks of test files
    are ranked below source files unless `include_tests` is true.
    """
    have_vectors = embedder is not None and vectors is not None
    if mode == "vector" and not have_vectors:
        raise ValueError("vector search needs an embedder and a vector index")
    pool = max(limit * _POOL_FACTOR, _MIN_POOL)

    rankings: dict[str, list[int]] = {}
    by_id: dict[int, SearchHit] = {}

    def add(name: str, hits: list[SearchHit]) -> None:
        rankings[name] = [h.chunk_id for h in hits]
        for h in hits:
            by_id.setdefault(h.chunk_id, h)

    if embedder is not None and vectors is not None and mode in ("hybrid", "vector"):
        add("vector", vector_search(session, repo_id, question, embedder, vectors, limit=pool))
    if mode in ("hybrid", "lexical"):
        add("lexical", lexical_search(session, repo_id, question, limit=pool))
        add("symbol", symbol_search(session, repo_id, question, limit=pool))

    fused = reciprocal_rank_fusion(rankings)
    if not include_tests:
        # Tests repeat the words of the code they test, so they crowd out the real answer.
        # Scale their score down and re-sort (ties keep the fused order: sort is stable).
        fused = sorted(
            (
                (i, score * (TEST_PENALTY if is_test_path(by_id[i].path) else 1.0), srcs)
                for i, score, srcs in fused
            ),
            key=lambda item: -item[1],
        )
    results = [HybridHit(by_id[i], score, srcs) for i, score, srcs in fused[:limit]]

    if graph > 0 and results:
        seen = {r.hit.chunk_id for r in results}
        seeds = [r.hit for r in results[:_GRAPH_SEEDS]]
        results += [
            HybridHit(h, 0.0, ("graph",))
            for h in graph_neighbours(session, repo_id, seeds, limit=graph + len(seen))
            if h.chunk_id not in seen
        ][:graph]
    return results
