"""Full-text search (SQLite FTS5) over chunks.

`chunks_fts` is an *external content* table: it stores only the search index and reads text
from `chunks`, so nothing is stored twice. Triggers keep it in step with `chunks`, including
rows removed by foreign-key cascades (a deleted file takes its chunks and index entries along).

Tokenizer: unicode61 treats '_' as a separator, so `verify_token` is indexed as the words
`verify` and `token`, and a question containing "token" can find it. camelCase is not split.
The porter stemmer on top makes "resolved", "resolves" and "resolve" match each other.
"""

from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

_STATEMENTS = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        label, path, text,
        content='chunks', content_rowid='id',
        tokenize='porter unicode61 remove_diacritics 0'
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts(rowid, label, path, text)
        VALUES (new.id, new.label, new.path, new.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, label, path, text)
        VALUES ('delete', old.id, old.label, old.path, old.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, label, path, text)
        VALUES ('delete', old.id, old.label, old.path, old.text);
        INSERT INTO chunks_fts(rowid, label, path, text)
        VALUES (new.id, new.label, new.path, new.text);
    END
    """,
)


class FullTextSearchUnavailableError(RuntimeError):
    """Raised when this Python's SQLite was built without FTS5."""


def init_fts(engine: Engine) -> None:
    """Create the FTS5 table and its triggers (safe to call repeatedly)."""
    try:
        with engine.begin() as conn:
            for statement in _STATEMENTS:
                conn.exec_driver_sql(statement)
    except OperationalError as exc:
        if "fts5" in str(exc).lower():
            raise FullTextSearchUnavailableError(
                "This Python's SQLite does not include FTS5, which CodeSense AI needs "
                "for keyword search. Use a Python build with FTS5 (python.org builds have it)."
            ) from exc
        raise
