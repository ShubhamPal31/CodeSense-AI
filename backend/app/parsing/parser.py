"""Thin wrapper around Tree-sitter: source bytes in, syntax tree out.

Tree-sitter is error tolerant: broken code still yields a tree (check `root_node.has_error`),
so one bad file never stops a repository scan.
"""

from functools import cache

import tree_sitter_python
from tree_sitter import Language, Parser, Tree


class UnsupportedLanguageError(ValueError):
    """Raised when there is no grammar for the requested language."""


@cache
def _language(name: str) -> Language:
    if name == "python":
        return Language(tree_sitter_python.language())
    raise UnsupportedLanguageError(f"No Tree-sitter grammar for language: {name}")


def is_supported(language: str) -> bool:
    try:
        _language(language)
    except UnsupportedLanguageError:
        return False
    return True


def parse(language: str, source: bytes) -> Tree:
    """Parse `source` (raw bytes, so node offsets match the file on disk)."""
    return Parser(_language(language)).parse(source)
