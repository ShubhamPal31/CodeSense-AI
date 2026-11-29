"""Change impact: what is affected if a function, class or file changes.

Built from the call graph and the import graph, so every answer is exact about what the
analysis found and honest about what it cannot see (calls made dynamically, code outside the
repository). For a *symbol* the impact is its callers, their callers, and so on to a depth,
including subclasses and decorator uses. For a *file* it is the files that import it, directly
or through others. Either way the test files in the affected chain are collected: they are the
tests to run after the change.

Two lists of tests are kept apart because they mean different things:
- `chain_tests`: tests that sit *in* the chain (they call the changed code, or import the
  changed file). A failure there is a direct signal.
- `import_tests`: tests that merely import a file the change reaches. They may or may not
  exercise the change; worth running, weaker evidence.
"""

from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy.orm import Session

from app.analysis.dependencies import FileRef, find_files, imports_of, trace_files
from app.analysis.graph import SymbolRef, find_symbols, trace
from app.core.paths import is_test_path

IMPACT_KINDS = ("call", "inherit", "decorate")  # all the ways code depends on a symbol
DEFAULT_DEPTH = 3
_FILE_LIKE_SUFFIXES = (".py", ".md", ".js", ".ts", ".tsx", ".jsx", ".toml", ".yaml", ".yml")


@dataclass(frozen=True)
class AffectedItem:
    """One function or file that depends on the changed thing."""

    name: str  # qualified name, file path, or "<module level of path>"
    path: str  # the file it lives in
    depth: int  # 1 = depends on it directly, 2 = through one other, ...
    via: str  # what it depends on one step closer to the change (the nearest route)
    sites: tuple[str, ...]  # "path:line" of each call or import on that route only
    is_test: bool
    # Other routes to the change: (via, sites) pairs, for items that depend on it in several
    # ways (e.g. a function that calls two different callers of the changed function).
    # Their sites are kept with their own route, never mixed into `sites`.
    also: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class Impact:
    kind: Literal["symbol", "file"]
    target: str  # qualified name or file path
    location: str
    depth: int
    min_confidence: str
    items: list[AffectedItem] = field(default_factory=list)
    import_tests: list[str] = field(default_factory=list)  # test files importing affected files
    truncated: bool = False

    @property
    def production(self) -> list[AffectedItem]:
        return [i for i in self.items if not i.is_test]

    @property
    def chain_test_depths(self) -> dict[str, int]:
        """Test file -> how many steps from the change its nearest test is (1 = directly)."""
        depths: dict[str, int] = {}
        for item in self.items:
            if item.is_test:
                depths[item.path] = min(item.depth, depths.get(item.path, item.depth))
        return depths

    @property
    def chain_tests(self) -> list[str]:
        """Tests in the chain, closest to the change first (ties in alphabetical order)."""
        depths = self.chain_test_depths
        return sorted(depths, key=lambda path: (depths[path], path))

    @property
    def direct_tests(self) -> list[str]:
        """Tests that call the changed function (or import the changed file) themselves."""
        return sorted(path for path, depth in self.chain_test_depths.items() if depth == 1)

    @property
    def production_files(self) -> list[str]:
        return sorted({i.path for i in self.production})

    @property
    def tests_to_run(self) -> list[str]:
        return self.chain_tests + [t for t in self.import_tests if t not in self.chain_tests]


def _merge(items: list[tuple[str, str, int, str, str, bool]]) -> list[AffectedItem]:
    """Merge (name, path, depth, via, site, is_test) rows into one item per name.

    An item can be reached by several routes (it depends on the change through different
    intermediaries). The nearest route (first seen on ties) becomes the item's `via`/`depth`
    and carries only its own sites; the others go to `also` with their own sites, so a call
    site is never shown under a route it does not belong to.
    """
    merged: dict[str, dict] = {}
    for name, path, depth, via, site, is_test in items:
        entry = merged.setdefault(name, {"path": path, "is_test": is_test, "routes": {}})
        route = entry["routes"].setdefault(via, {"depth": depth, "sites": []})
        route["depth"] = min(route["depth"], depth)
        if site not in route["sites"]:
            route["sites"].append(site)

    result = []
    for name, entry in merged.items():
        routes = sorted(entry["routes"].items(), key=lambda kv: kv[1]["depth"])  # stable
        (via, nearest), *others = routes
        result.append(
            AffectedItem(
                name,
                entry["path"],
                nearest["depth"],
                via,
                tuple(nearest["sites"]),
                entry["is_test"],
                tuple((v, tuple(r["sites"])) for v, r in others),
            )
        )
    return result


def _importing_tests(session: Session, repo_id: int, paths: set[str], skip: set[str]) -> list[str]:
    """Test files that import any of `paths` directly (and are not already in `skip`)."""
    found: set[str] = set()
    for path in sorted(paths):
        (file, *_) = find_files(session, repo_id, path) or [None]
        if file is None:
            continue
        for edge in imports_of(session, repo_id, file.id, "imported_by", include_tests=True):
            if is_test_path(edge.importer.path):
                found.add(edge.importer.path)
    return sorted(found - skip)


def symbol_impact(
    session: Session,
    repo_id: int,
    start: SymbolRef,
    *,
    depth: int = DEFAULT_DEPTH,
    min_confidence: str = "medium",
) -> Impact:
    """Everything that calls, subclasses or decorates-with `start`, to `depth` steps."""
    result = trace(
        session, repo_id, start, "callers", depth=depth, min_confidence=min_confidence,
        kinds=IMPACT_KINDS, include_tests=True,
    )  # fmt: skip
    rows = []
    for step in result.steps:
        edge = step.edge
        caller = step.reached
        name = caller.qualified_name if caller else f"<module level of {edge.path}>"
        via = edge.callee.qualified_name if edge.callee else start.qualified_name
        rows.append((name, edge.path, step.depth, via, edge.site, is_test_path(edge.path)))
    items = _merge(rows)

    chain = {i.path for i in items if i.is_test}
    production = {start.path} | {i.path for i in items if not i.is_test}
    return Impact(
        kind="symbol", target=start.qualified_name, location=start.location, depth=depth,
        min_confidence=min_confidence, items=items,
        import_tests=_importing_tests(session, repo_id, production, skip=chain),
        truncated=result.truncated,
    )  # fmt: skip


def file_impact(
    session: Session, repo_id: int, start: FileRef, *, depth: int = DEFAULT_DEPTH
) -> Impact:
    """Every file that imports `start`, directly or through other files, to `depth` steps."""
    result = trace_files(session, repo_id, start, "imported_by", depth=depth, include_tests=True)
    rows = []
    for step in result.steps:
        importer = step.edge.importer
        via = step.edge.imported.path if step.edge.imported else start.path
        rows.append(
            (importer.path, importer.path, step.depth, via,
             f"{importer.path}:{step.edge.line}", is_test_path(importer.path))
        )  # fmt: skip
    return Impact(
        kind="file", target=start.path, location=start.path, depth=depth,
        min_confidence="resolved imports", items=_merge(rows), truncated=result.truncated,
    )  # fmt: skip


Target = SymbolRef | FileRef


def find_targets(session: Session, repo_id: int, name: str, *, limit: int = 20) -> list[Target]:
    """What a user's name may mean: files for path-like names, otherwise symbols, else files.

    A name with a '/' or a file extension is a file. Anything else is looked up as a symbol
    first (`resolve_within`, `ModuleIndex.resolve`) and, if no symbol matches, as a dotted
    module or file name (`shop.auth`, `auth.py`).
    """
    name = name.strip()
    if not name:
        return []
    if "/" in name or name.lower().endswith(_FILE_LIKE_SUFFIXES):
        return list(find_files(session, repo_id, name, limit=limit))
    symbols = find_symbols(session, repo_id, name, limit=limit)
    return list(symbols or find_files(session, repo_id, name, limit=limit))
