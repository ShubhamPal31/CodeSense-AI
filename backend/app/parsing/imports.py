"""Extract Python imports, and resolve them to files inside the repository.

Resolution is deliberately conservative: when a target is stdlib, third-party or
ambiguous, we return None rather than guess.
"""

import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

from tree_sitter import Node, Tree

from app.parsing.symbols import module_name_from_path


@dataclass(frozen=True)
class ExtractedImport:
    module: str  # 'a.b' for `import a.b` / `from a.b import c`; '' for `from . import c`
    imported_name: str | None  # 'c' for `from a import c`; '*' for wildcard; None for `import a`
    alias: str | None
    level: int  # number of leading dots in a relative import (0 = absolute)
    line: int  # 1-based


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _name_and_alias(node: Node, source: bytes) -> tuple[str, str | None]:
    if node.type == "aliased_import":
        name = node.child_by_field_name("name")
        alias = node.child_by_field_name("alias")
        return _text(name, source), _text(alias, source) if alias else None
    return _text(node, source), None


def extract_imports(tree: Tree, source: bytes) -> list[ExtractedImport]:
    """All imports in source order, including ones nested in functions and try/if blocks."""
    out: list[ExtractedImport] = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        line = node.start_point.row + 1

        if node.type == "import_statement":
            for target in node.children_by_field_name("name"):
                module, alias = _name_and_alias(target, source)
                out.append(ExtractedImport(module, None, alias, 0, line))
        elif node.type == "import_from_statement":
            module, level = "", 0
            module_node = node.child_by_field_name("module_name")
            if module_node is not None:
                if module_node.type == "relative_import":
                    for part in module_node.children:
                        if part.type == "import_prefix":
                            level = _text(part, source).count(".")
                        elif part.type == "dotted_name":
                            module = _text(part, source)
                else:
                    module = _text(module_node, source)
            if any(c.type == "wildcard_import" for c in node.children):
                out.append(ExtractedImport(module, "*", None, level, line))
            for target in node.children_by_field_name("name"):
                name, alias = _name_and_alias(target, source)
                out.append(ExtractedImport(module, name, alias, level, line))
        else:
            stack.extend(reversed(node.children))  # reversed so we pop in source order
    return out


def _package_parts(importer_path: str) -> list[str]:
    """The package a file sits in, as path parts, named the way module names are.

    Module names drop a leading `src/` folder (see `module_name_from_path`), so a relative
    import written in `src/flask/__init__.py` must start from `flask`, not `src.flask`, or it
    would look up names that do not exist. A file `src/__init__.py` is the package `src` itself.
    """
    path = PurePosixPath(importer_path)
    parts = list(path.parent.parts)
    if parts and parts[0] == "src" and (len(parts) > 1 or path.name != "__init__.py"):
        parts = parts[1:]
    return parts


class ModuleIndex:
    """Maps dotted module names to the repository files that define them."""

    def __init__(self, paths: Iterable[str]) -> None:
        self._exact: dict[str, str] = {}
        for path in paths:
            if not path.endswith(".py"):
                continue
            name = module_name_from_path(path)
            if not name:
                continue
            current = self._exact.get(name)
            # `pkg/__init__.py` and `pkg.py` collide; Python prefers the package.
            if current is None or path.endswith("__init__.py"):
                self._exact[name] = path

        # For every dotted suffix of a module name ('src.flask.app' -> 'flask.app', 'app'),
        # remember which files it could mean and how many leading directories it skips.
        # This is what lets `import flask` find `src/flask/__init__.py` in a `src/` layout.
        # A suffix that starts with a standard-library name is never offered: `import logging`
        # means the standard library, not `app/core/logging.py`. (A file at the repository root,
        # skipped == 0, is still found by exact name: there it really would shadow the stdlib.)
        candidates: dict[str, dict[str, int]] = defaultdict(dict)
        for name, path in self._exact.items():
            parts = name.split(".")
            for skipped in range(len(parts)):
                if skipped and parts[skipped] in sys.stdlib_module_names:
                    continue
                candidates[".".join(parts[skipped:])][path] = skipped
        self._unique_suffix = {
            suffix: pick for suffix, found in candidates.items() if (pick := self._pick(found))
        }

    @staticmethod
    def _pick(found: dict[str, int]) -> str | None:
        """The file a suffix means: the only candidate, or the one sitting strictly closest to
        the repository root when that is at most one directory down (a `src/`-style root).
        Anything else is a real ambiguity, and we do not guess."""
        if len(found) == 1:
            return next(iter(found))
        nearest = min(found.values())
        winners = [path for path, skipped in found.items() if skipped == nearest]
        return winners[0] if len(winners) == 1 and nearest <= 1 else None

    def _lookup(self, name: str, *, allow_suffix: bool) -> str | None:
        if name in self._exact:
            return self._exact[name]
        return self._unique_suffix.get(name) if allow_suffix else None

    def resolve(
        self, importer_path: str, module: str, imported_name: str | None, level: int
    ) -> str | None:
        """Return the repo file an import refers to, or None (stdlib/third-party/ambiguous)."""
        return self.resolve_with_kind(importer_path, module, imported_name, level)[0]

    def resolve_with_kind(
        self, importer_path: str, module: str, imported_name: str | None, level: int
    ) -> tuple[str | None, bool]:
        """Like resolve(), plus whether `from m import name` matched a submodule m.name
        (True) rather than a name defined inside module m (False)."""
        if imported_name is None:  # `import a.b.c` -> a.b.c, else the packages above it
            parts = module.split(".")
            candidates = [".".join(parts[:i]) for i in range(len(parts), 0, -1)]
        else:  # `from a import b` -> submodule a.b, else a itself
            candidates = []
            if imported_name != "*":
                candidates.append(f"{module}.{imported_name}" if module else imported_name)
            if module or level:
                candidates.append(module)

        base = ""
        if level:
            package = _package_parts(importer_path)
            if level - 1 > len(package):
                return None, False  # climbs above the repository root
            base = ".".join(package[: len(package) - (level - 1)])

        for i, cand in enumerate(candidates):
            name = ".".join(p for p in (base, cand) if p)
            if not name:
                continue
            target = self._lookup(name, allow_suffix=level == 0)
            if target is not None:
                if target == importer_path:
                    return None, False
                is_submodule = imported_name not in (None, "*") and i == 0
                return target, is_submodule
        return None, False
