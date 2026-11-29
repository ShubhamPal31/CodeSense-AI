"""Answer a question about a repository: retrieve, ask the model, check its citations.

The model is told to cite sources as `[n]`. Nothing it says is trusted blindly: every number
is checked against the sources that were actually offered, numbers that were not offered are
removed from the answer text and reported, and the numbers that remain are turned into real
`path:start-end` locations.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.indexing.vector_store import RepoVectors
from app.llm.client import Completion, LLMClient, LLMContextTooLongError
from app.qa.graph_facts import GraphFact, graph_facts
from app.qa.prompt import Prompt, Source, build_prompt
from app.retrieval.hybrid import QueryEmbedder, hybrid_search
from app.retrieval.lexical import SearchHit

logger = logging.getLogger(__name__)

FACT_CODE_SOURCES = 3  # code chunks kept alongside an exact graph fact
NOTHING_FOUND ="I could not find anything in the indexed code that relates to that question."

# Text in code (```fences``` or `inline`) is left alone: `items[1]` is code, not a citation.
_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
# What a model writes inside a citation: numbers, ranges and lists, e.g. "1", "6-8", "1, 3".
# Ranges may use any dash (hyphen, non-breaking hyphen, en/em dash); lists may use a
# fullwidth comma.
_DASH = r"[-‐‑‒–—]"
_ITEM = rf"\d{{1,3}}(?:\s*{_DASH}\s*\d{{1,3}})?"
_ITEMS = rf"{_ITEM}(?:\s*[,，]\s*{_ITEM})*"
# Two spellings are accepted:
#   [1], [1, 3], [6-8]  not directly after a word or ')' (that is indexing: `arr[1]`)
#   【1】, 【7†L98-L108】  the form some models (gpt-oss) are trained to emit; the "†..." part
#                        is a line reference into the source and is dropped
# The optional space in front goes with the marker when it is removed.
_CITATION = re.compile(
    rf"( ?)(?:(?<![\w)])\[({_ITEMS})\]|【\s*({_ITEMS})\s*(?:†[^】]*)?】)"
)
_RANGE_OR_NUMBER = re.compile(rf"(\d{{1,3}})(?:\s*{_DASH}\s*(\d{{1,3}}))?")
_MAX_RANGE = 20  # "[1-500]" is not a citation of 500 sources


def _numbers_in(group: str) -> list[int]:
    """The source numbers named by "1, 3-5" (ranges expanded)."""
    numbers: list[int] = []
    for first, last in _RANGE_OR_NUMBER.findall(group):
        low = int(first)
        high = int(last) if last else low
        span = range(low, high + 1) if 0 <= high - low <= _MAX_RANGE else [low, high]
        numbers.extend(span)
    return numbers


@dataclass(frozen=True)
class Answer:
    question: str
    text: str  # the model's answer, with invalid citation markers removed
    citations: list[Source]  # sources actually cited, in order of first appearance
    sources: list[Source]  # everything the model was shown
    invalid_citations: list[int] = field(default_factory=list)  # numbers it cited but were not offered
    model: str | None = None
    truncated: bool = False  # the answer hit the length limit and was cut off
    no_context: bool = False  # retrieval found nothing, so the model was not asked
    dropped_sources: int = 0  # retrieved chunks that did not fit the prompt

    @property
    def has_citations(self) -> bool:
        return bool(self.citations)


def link_citations(text: str, sources: Sequence[Source]) -> tuple[str, list[int], list[int]]:
    """Check the citation markers in `text` against `sources`.

    Returns (cleaned text, cited numbers in order of first appearance, invalid numbers).
    Every accepted spelling (`[1]`, `[1, 3]`, `[6-8]`, `【1†L9-L12】`) is rewritten as plain
    `[1]` / `[1, 3]`; markers naming a source that was not offered are removed.
    """
    offered = {s.number for s in sources}
    cited: list[int] = []
    invalid: list[int] = []

    def fix(match: re.Match[str]) -> str:
        space, group = match.group(1), match.group(2) or match.group(3)
        numbers = _numbers_in(group)
        good = [n for n in numbers if n in offered]
        for n in numbers:
            bucket = cited if n in offered else invalid
            if n not in bucket:
                bucket.append(n)
        return f"{space}[{', '.join(map(str, dict.fromkeys(good)))}]" if good else ""

    parts = _CODE.split(text)
    for i in range(0, len(parts), 2):  # even parts are prose; odd parts are code
        parts[i] = _CITATION.sub(fix, parts[i])
    return "".join(parts), cited, invalid


def ask(
    session: Session,
    repo_id: int,
    question: str,
    llm: LLMClient,
    *,
    embedder: QueryEmbedder | None = None,
    vectors: RepoVectors | None = None,
    max_sources: int = 8,
    max_context_chars: int = 12000,
    graph: int = 3,
    include_tests: bool = False,
) -> Answer:
    """Answer `question` from the repository's indexed code.

    Retrieval is hybrid when `embedder` and `vectors` are given, keyword-only otherwise.
    `graph` call-graph neighbours are part of the `max_sources` sources, not extra.
    """
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")

    facts = graph_facts(session, repo_id, question)  # exact "who calls X" answers, if asked
    if facts:
        # The fact is the answer; a few code chunks to explain it are enough. More only add
        # noise and tokens (a graph question matched nine mostly irrelevant chunks before).
        max_sources, graph = min(max_sources, FACT_CODE_SOURCES), 0
    graph = max(0, min(graph, max_sources - 1))
    found = hybrid_search(
        session,
        repo_id,
        question,
        mode="hybrid" if embedder is not None and vectors is not None else "lexical",
        embedder=embedder,
        vectors=vectors,
        limit=max_sources - graph,
        graph=graph,
        include_tests=include_tests,
    )
    hits = [h.hit for h in found]
    if not hits and not facts:
        return Answer(question, NOTHING_FOUND, citations=[], sources=[], no_context=True)

    completion, used = _ask_model(llm, question, hits, facts, max_context_chars, max_sources)
    text, cited, invalid = link_citations(completion.text, used.sources)
    if invalid:
        logger.warning("The model cited sources that were not offered: %s", invalid)
    by_number = {s.number: s for s in used.sources}
    return Answer(
        question=question,
        text=text.strip(),
        citations=[by_number[n] for n in cited],
        sources=used.sources,
        invalid_citations=invalid,
        model=completion.model,
        truncated=completion.truncated,
        dropped_sources=used.dropped,
    )


def _ask_model(
    llm: LLMClient,
    question: str,
    hits: Sequence[SearchHit],
    facts: Sequence[GraphFact],
    max_chars: int,
    max_sources: int,
) -> tuple[Completion, Prompt]:
    """Call the model; if the prompt is too large for it, retry once with half the context."""
    prompt = build_prompt(
        question, hits, facts=facts, max_context_chars=max_chars, max_sources=max_sources
    )
    try:
        return llm.complete(prompt.messages), prompt
    except LLMContextTooLongError:
        # Halve what was actually sent, not the configured limits (which may be far larger)
        # (graph facts are kept whole: they are small, exact, and the point of the question)
        code = [s for s in prompt.sources if not s.is_fact]
        max_chars = max(min(max_chars, sum(len(s.text) for s in code)) // 2, 1)
        max_sources = max(len(code) // 2, 1)
        logger.warning(
            "Prompt too large for the model; retrying with %d characters, %d sources",
            max_chars,
            max_sources,
        )
        prompt = build_prompt(
            question, hits, facts=facts, max_context_chars=max_chars, max_sources=max_sources
        )
        return llm.complete(prompt.messages), prompt
