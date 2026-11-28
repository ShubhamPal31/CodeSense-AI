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
from app.qa.prompt import Prompt, Source, build_prompt
from app.retrieval.hybrid import QueryEmbedder, hybrid_search
from app.retrieval.lexical import SearchHit

logger = logging.getLogger(__name__)

NOTHING_FOUND = "I could not find anything in the indexed code that relates to that question."

# Text in code (```fences``` or `inline`) is left alone: `items[1]` is code, not a citation.
_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
# [1], [1, 3]; not directly after a word or ')' (that is indexing: `arr[1]`). The optional
# space in front goes with the marker when it is removed.
_CITATION = re.compile(r"( ?)(?<![\w)])\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")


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
    """Check the `[n]` markers in `text` against `sources`.

    Returns (cleaned text, cited numbers in order of first appearance, invalid numbers).
    Markers naming a source that was not offered are removed from the text.
    """
    offered = {s.number for s in sources}
    cited: list[int] = []
    invalid: list[int] = []

    def fix(match: re.Match[str]) -> str:
        space, group = match.group(1), match.group(2)
        numbers = [int(n) for n in re.split(r"\s*,\s*", group.strip())]
        good = [n for n in numbers if n in offered]
        for n in numbers:
            bucket = cited if n in offered else invalid
            if n not in bucket:
                bucket.append(n)
        return f"{space}[{', '.join(map(str, good))}]" if good else ""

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
    if not hits:
        return Answer(question, NOTHING_FOUND, citations=[], sources=[], no_context=True)

    completion, used = _ask_model(llm, question, hits, max_context_chars, max_sources)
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
    llm: LLMClient, question: str, hits: Sequence[SearchHit], max_chars: int, max_sources: int
) -> tuple[Completion, Prompt]:
    """Call the model; if the prompt is too large for it, retry once with half the context."""
    prompt = build_prompt(question, hits, max_context_chars=max_chars, max_sources=max_sources)
    try:
        return llm.complete(prompt.messages), prompt
    except LLMContextTooLongError:
        # Halve what was actually sent, not the configured limits (which may be far larger)
        sent_chars = sum(len(s.text) for s in prompt.sources)
        max_chars = max(min(max_chars, sent_chars) // 2, 1)
        max_sources = max(len(prompt.sources) // 2, 1)
        logger.warning(
            "Prompt too large for the model; retrying with %d characters, %d sources",
            max_chars,
            max_sources,
        )
        prompt = build_prompt(question, hits, max_context_chars=max_chars, max_sources=max_sources)
        return llm.complete(prompt.messages), prompt
