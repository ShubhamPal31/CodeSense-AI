"""Link reference names (`foo`, `self.save`, `cart.Cart.create`) to symbols, with a confidence.

Python is dynamic and Tree-sitter has no type information, so this is *approximate by design*.
Every answer carries a label saying how much to trust it:

  high        resolved exactly through scope, an import or the class hierarchy (a name defined
              in this file, `from m import f`, `module.f`, `self.method` / `super().method`
              found in the enclosing class or its repository base classes)
  medium      the name is unique across the repository but we couldn't prove the path
              (e.g. a re-exported name, or `self.method` defined elsewhere)
  low         only the attribute name matched (`something.save()` with one `save` in the repo)
  unresolved  no match, several equally good matches, or a third-party/stdlib target

We prefer "unresolved" to a wrong link. In particular a name that comes from a third-party
import is never matched against a same-named symbol in the repository.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from app.parsing.imports import ExtractedImport, ModuleIndex

Resolution = tuple[int | None, str]  # (symbol id, confidence)
UNRESOLVED: Resolution = (None, "unresolved")


@dataclass(frozen=True)
class SymbolInfo:
    """What the resolver needs to know about a symbol."""

    id: int
    file_path: str
    name: str  # simple name, e.g. 'add'
    kind: str  # function | class | method
    parent_id: int | None


@dataclass(frozen=True)
class Binding:
    """What a local name in a file refers to, via an import."""

    target_file: str | None  # repo file, or None for stdlib/third-party/ambiguous
    symbol_name: str | None  # name inside target_file; None means the module itself


def build_bindings(
    importer_path: str, imports: Iterable[ExtractedImport], index: ModuleIndex
) -> dict[str, Binding]:
    """local name -> Binding for one file. Wildcard imports bind nothing we can name."""
    bindings: dict[str, Binding] = {}
    for imp in imports:
        if imp.imported_name == "*":
            continue
        target, is_submodule = index.resolve_with_kind(
            importer_path, imp.module, imp.imported_name, imp.level
        )
        if imp.imported_name is None:  # `import a.b` / `import a.b as x`
            bindings[imp.alias or imp.module] = Binding(target, None)
        elif is_submodule:  # `from pkg import module`
            bindings[imp.alias or imp.imported_name] = Binding(target, None)
        else:  # `from module import name`
            bindings[imp.alias or imp.imported_name] = Binding(target, imp.imported_name)
    return bindings


def make_resolver(
    symbols: Iterable[SymbolInfo],
    bindings: Mapping[str, Mapping[str, Binding]],
    inherits: Iterable[tuple[str, int, str]],
) -> "ReferenceResolver":
    """Build a resolver that knows the class hierarchy.

    `inherits` lists (file path, class id, base name as written) in source order. Base names
    are resolved first, with a resolver that knows nothing about hierarchies, because a
    base class is found by import or scope, not by inheritance.
    """
    syms = list(symbols)
    first = ReferenceResolver(syms, bindings)
    kinds = {s.id: s.kind for s in syms}
    bases: dict[int, list[int]] = defaultdict(list)
    for file_path, class_id, to_name in inherits:
        target, _ = first.resolve(file_path, class_id, to_name)
        if target is not None and target != class_id and kinds.get(target) == "class":
            bases[class_id].append(target)
    return ReferenceResolver(syms, bindings, bases)


class ReferenceResolver:
    def __init__(
        self,
        symbols: Iterable[SymbolInfo],
        bindings: Mapping[str, Mapping[str, Binding]],
        bases: Mapping[int, Sequence[int]] | None = None,
    ) -> None:
        """`bindings` maps file path -> (local name -> Binding).
        `bases` maps a class id -> ids of its base classes found in the repo, in source order
        (see make_resolver)."""
        syms = list(symbols)
        self._bindings = bindings
        self._bases = bases or {}
        self._by_id = {s.id: s for s in syms}
        self._file_symbols: dict[str, list[SymbolInfo]] = defaultdict(list)
        self._top_level: dict[tuple[str, str], SymbolInfo] = {}
        self._global_top: dict[str, list[SymbolInfo]] = defaultdict(list)
        self._members: dict[tuple[int, str], SymbolInfo] = {}
        self._methods_by_name: dict[str, list[SymbolInfo]] = defaultdict(list)

        for s in syms:
            self._file_symbols[s.file_path].append(s)
            if s.parent_id is None and s.kind in ("function", "class"):
                self._top_level.setdefault((s.file_path, s.name), s)
                self._global_top[s.name].append(s)
            parent = self._by_id.get(s.parent_id) if s.parent_id is not None else None
            if parent is not None and parent.kind == "class":
                self._members[(parent.id, s.name)] = s
                if s.kind == "method":
                    self._methods_by_name[s.name].append(s)

    # ---- public ----

    def resolve(self, file_path: str, from_id: int | None, to_name: str) -> Resolution:
        if to_name.startswith("super()."):
            return self._super_method(from_id, to_name[len("super().") :])
        if to_name.startswith("."):  # receiver was an expression: only the method name is known
            return self._by_method_name(to_name[1:])
        parts = to_name.split(".")
        if len(parts) == 1:
            return self._bare(file_path, from_id, parts[0])
        if parts[0] in ("self", "cls") and len(parts) == 2:
            return self._self_method(file_path, from_id, parts[1])

        file_bindings = self._bindings.get(file_path, {})
        for k in range(len(parts) - 1, 0, -1):  # longest imported prefix wins: a.b.c.f -> a.b.c
            binding = file_bindings.get(".".join(parts[:k]))
            if binding is not None:
                return self._via_binding(binding, parts[k:])

        head = self._visible(file_path, from_id, parts[0])  # `Cart.create` with Cart in this file
        if head is not None and head.kind == "class":
            return self._member(head, parts[1:], "high")
        return self._by_method_name(parts[-1])

    # ---- helpers ----

    def _ancestors(self, symbol_id: int | None) -> list[SymbolInfo]:
        chain: list[SymbolInfo] = []
        while symbol_id is not None and (sym := self._by_id.get(symbol_id)) is not None:
            chain.append(sym)
            symbol_id = sym.parent_id
        return chain

    def _visible(self, file_path: str, from_id: int | None, name: str) -> SymbolInfo | None:
        """A function/class called `name` that is in scope at `from_id` within this file."""
        scope_ids = {a.id for a in self._ancestors(from_id) if a.kind != "class"}
        found = [
            s
            for s in self._file_symbols.get(file_path, ())
            if s.name == name
            and s.kind in ("function", "class")
            and (s.parent_id is None or s.parent_id in scope_ids)
        ]
        found.sort(key=lambda s: s.parent_id is None)  # innermost definition first
        return found[0] if found else None

    def _global_unique(self, name: str) -> SymbolInfo | None:
        found = self._global_top.get(name, [])
        return found[0] if len(found) == 1 else None

    def _find_member(
        self, cls: SymbolInfo, name: str, seen: set[int] | None = None
    ) -> SymbolInfo | None:
        """Look for method `name` in `cls`, then in its base classes (depth first, in order)."""
        seen = set() if seen is None else seen
        if cls.id in seen:  # guards against inheritance cycles in odd or broken code
            return None
        seen.add(cls.id)
        member = self._members.get((cls.id, name))
        if member is not None:
            return member
        for base_id in self._bases.get(cls.id, ()):
            base = self._by_id.get(base_id)
            if base is not None and (found := self._find_member(base, name, seen)) is not None:
                return found
        return None

    def _super_method(self, from_id: int | None, name: str) -> Resolution:
        """`super().name()`: search the base classes only, never the class itself.
        If the parent is outside the repo (a library class) this stays unresolved."""
        cls = next((a for a in self._ancestors(from_id) if a.kind == "class"), None)
        if cls is None:
            return UNRESOLVED
        seen = {cls.id}
        for base_id in self._bases.get(cls.id, ()):
            base = self._by_id.get(base_id)
            if base is not None and (found := self._find_member(base, name, seen)) is not None:
                return found.id, "high"
        return UNRESOLVED

    def _lookup_exported(
        self, file_path: str, name: str, seen: set[tuple[str, str]] | None = None
    ) -> SymbolInfo | None:
        """A top-level function/class `name` that `file_path` defines or re-exports.

        Follows `from .impl import name [as name]` chains through package `__init__` files,
        so `from flask import Flask` reaches the class defined in `flask/app.py`.
        """
        defined = self._top_level.get((file_path, name))
        if defined is not None:
            return defined
        seen = set() if seen is None else seen
        if (file_path, name) in seen:  # import cycle
            return None
        seen.add((file_path, name))
        binding = self._bindings.get(file_path, {}).get(name)
        if binding is None or binding.target_file is None or binding.symbol_name is None:
            return None
        return self._lookup_exported(binding.target_file, binding.symbol_name, seen)

    def _via_module(self, module_file: str, rest: list[str], depth: int = 0) -> Resolution:
        """`module.name`, `module.Class.method` and `module.submodule.name`, where `module` is
        the file `module_file`. Names the module re-exports are followed."""
        if not rest or depth > 5:
            return UNRESOLVED
        first = rest[0]
        sym = self._lookup_exported(module_file, first)
        if sym is not None:
            if len(rest) == 1:
                return sym.id, "high"
            if sym.kind == "class" and len(rest) == 2:
                return self._member(sym, rest[1:], "high")
            return UNRESOLVED
        sub = self._bindings.get(module_file, {}).get(first)  # a submodule this file imports
        if sub is not None and sub.symbol_name is None and sub.target_file is not None:
            return self._via_module(sub.target_file, rest[1:], depth + 1)
        if len(rest) == 1:  # star-import or other dynamic export: settle for a unique match
            unique = self._global_unique(first)
            return (unique.id, "medium") if unique else UNRESOLVED
        return UNRESOLVED

    def _by_method_name(self, name: str) -> Resolution:
        found = self._methods_by_name.get(name, [])
        return (found[0].id, "low") if len(found) == 1 else UNRESOLVED

    def _member(self, cls: SymbolInfo, rest: list[str], confidence: str) -> Resolution:
        if len(rest) != 1:
            return UNRESOLVED
        member = self._find_member(cls, rest[0])
        if member is not None:
            return member.id, confidence
        return self._by_method_name(rest[0])  # maybe inherited from a library base class

    def _bare(self, file_path: str, from_id: int | None, name: str) -> Resolution:
        local = self._visible(file_path, from_id, name)
        if local is not None:
            return local.id, "high"
        binding = self._bindings.get(file_path, {}).get(name)
        if binding is not None:
            return self._via_binding(binding, [])
        unique = self._global_unique(name)
        return (unique.id, "medium") if unique else UNRESOLVED

    def _self_method(self, file_path: str, from_id: int | None, name: str) -> Resolution:
        cls = next((a for a in self._ancestors(from_id) if a.kind == "class"), None)
        if cls is None:
            return self._by_method_name(name)
        member = self._find_member(cls, name)
        if member is not None:
            return member.id, "high"
        candidates = self._methods_by_name.get(name, [])  # mixin or library base: look wider
        in_file = [m for m in candidates if m.file_path == file_path]
        for pool in (in_file, candidates):
            if len(pool) == 1:
                return pool[0].id, "medium"
        return UNRESOLVED

    def _via_binding(self, binding: Binding, rest: list[str]) -> Resolution:
        target = binding.target_file
        if target is None:
            return UNRESOLVED  # stdlib / third party: never guess a same-named repo symbol

        if binding.symbol_name is None:  # the name is a module
            return self._via_module(target, rest)

        sym = self._lookup_exported(target, binding.symbol_name)
        confidence = "high"
        if sym is None:  # star-import or other dynamic export: settle for a unique match
            sym = self._global_unique(binding.symbol_name)
            confidence = "medium"
            if sym is None:
                return UNRESOLVED
        if not rest:
            return sym.id, confidence
        if sym.kind == "class" and len(rest) == 1:
            return self._member(sym, rest, confidence)
        return UNRESOLVED
