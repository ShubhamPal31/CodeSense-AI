"""Keyword search over chunks (SQLite FTS5, BM25 ranking).

Good at exact identifiers and rare words; blind to meaning, which is what the vector search
adds later. The question is turned into a list of OR-ed, quoted words, so user text can never
be read as FTS query syntax.
"""

import re
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

# Question filler, plus words that appear in nearly every chunk of a code base.
_STOPWORD_TEXT = """
    a an and are as at be been but by can could did do does done for from had has have how i
    if in into is it its me my of on or our should so than that the their them then there these
    they this to us was we were what when where which who why will with would you your
    about all any code file files function functions method methods class classes
    implemented implement implementation work works explain show find tell
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())

_MAX_TERMS = 30
_CAMEL_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    path: str
    kind: str
    label: str
    start_line: int
    end_line: int
    text: str
    symbol_id: int | None
    score: float  # higher is better


def query_terms(question: str) -> list[str]:
    """Search words from a question: lower-cased, stop words removed, identifiers split.

    `verifyToken` gives `verifytoken`, `verify`, `token`; `verify_token` gives `verify`, `token`
    (the index already splits snake_case, camelCase it does not).
    """
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9_]+", question):
        for word in token.split("_"):
            if not word:
                continue
            candidates = [word, *_CAMEL_PARTS.findall(word)] if not word.islower() else [word]
            for candidate in candidates:
                term = candidate.lower()
                if len(term) > 1 and term not in _STOPWORDS and term not in terms:
                    terms.append(term)
    return terms[:_MAX_TERMS]


def lexical_search(
    session: Session, repo_id: int, question: str, *, limit: int = 10
) -> list[SearchHit]:
    terms = query_terms(question)
    if not terms:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)  # terms are [a-z0-9] only: safe to quote
    rows = session.execute(
        text(
            """
            SELECT c.id, c.path, c.kind, c.label, c.start_line, c.end_line, c.text, c.symbol_id,
                   bm25(chunks_fts, 10.0, 2.0, 1.0) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN files f ON f.id = c.file_id
            WHERE chunks_fts MATCH :match AND f.repo_id = :repo_id
            ORDER BY rank
            LIMIT :limit
            """
        ),
        {"match": match, "repo_id": repo_id, "limit": limit},
    )
    # bm25() is lower-is-better (negative); label matches weigh most, then path, then text
    return [SearchHit(*row[:8], score=-row.rank) for row in rows]
