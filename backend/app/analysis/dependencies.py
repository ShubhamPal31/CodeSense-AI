"""File-level dependencies: which files import which, from the `imports` table.

The counterpart of `graph.py` one level up: that module follows function calls, this one
follows `import` statements between files of the repository. "What depends on this file" is
the transitive set of files that import it; it is the first thing to look at before changing
a module.

Only imports the analysis could resolve to a file inside the repository are links.
Imports of the standard library and third-party packages have no target file; they can be
listed with `include_external` but are never followed.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, aliased

from app.core.paths import is_test_path
from app.db.models import File, Import

Direction = Literal["imports", "imported_by"]

MAX_NODES = 200


@dataclass(frozen=True)
class FileRef:
    id: int
    path: str


@dataclass(frozen=True)
class ImportEdge:
    importer: FileRef
    imported: FileRef | None  # None: a module outside the repository (stdlib, third-party)
    module: str  # as written: 'shop.auth', or '' for `from . import x`
    imported_name: str | None  # the name taken from the module, None for `import shop.auth`
    line: int  # 1-based line of the import statement
    level: int = 0  # leading dots of a relative import


@dataclass(frozen=True)
class FileDependency:
    """All imports between the start file and one other file, merged."""

    file: FileRef | None  # None: the external module named by `module`
    module: str
    lines: list[int]
    names: list[str]  # names imported (empty for plain `import x`)


@dataclass(frozen=True)
class FileTraceStep:
    depth: int
    edge: ImportEdge
    reached: FileRef | None
    repeat: bool  # already seen earlier in the trace, so not expanded again


@dataclass(frozen=True)
class FileTrace:
    root: FileRef
    direction: Direction
    steps: list[FileTraceStep] = field(default_factory=list)
    truncated: bool = False


def find_files(session: Session, repo_id: int, name: str, *, limit: int = 20) -> list[FileRef]:
    """Files a user's name may mean.

    `name` can be a repo-relative path (`shop/auth.py`), the end of one (`auth.py`,
    `shop/auth.py`), or a dotted module name (`shop.auth`, which also finds the package
    `shop/auth/__init__.py`). An exact path match wins outright.
    """
    name = name.strip().replace("\\", "/").strip("/")
    if not name:
        return []
    candidates = {name}
    if "/" not in name and "." in name:
        dotted = name.replace(".", "/")
        candidates |= {f"{dotted}.py", f"{dotted}/__init__.py"}

    clauses = []
    for candidate in sorted(candidates):
        clauses.append(File.path == candidate)
        clauses.append(File.path.endswith("/" + candidate, autoescape=True))
    rows = session.execute(
        select(File.id, File.path).where(File.repo_id == repo_id, or_(*clauses)).order_by(File.path)
    ).all()
    refs = [FileRef(*row) for row in rows]
    exact = [r for r in refs if r.path in candidates]
    return (exact or refs)[:limit]


def imports_of(
    session: Session,
    repo_id: int,
    file_id: int,
    direction: Direction,
    *,
    include_tests: bool = True,
    include_external: bool = False,
) -> list[ImportEdge]:
    """Direct import edges of one file, sorted by the importing file and line.

    "imports": what this file imports. "imported_by": which files import this one.
    """
    importer, target = aliased(File), aliased(File)
    query = (
        select(
            importer.id, importer.path, target.id, target.path, Import.module,
            Import.imported_name, Import.line, Import.level,
        )
        .select_from(Import)
        .join(importer, Import.file_id == importer.id)
        .join(target, Import.resolved_file_id == target.id, isouter=True)
        .where(importer.repo_id == repo_id)
        .order_by(importer.path, Import.line, Import.id)
    )  # fmt: skip
    if direction == "imports":
        query = query.where(Import.file_id == file_id)
        if not include_external:
            query = query.where(Import.resolved_file_id.is_not(None))
    else:
        query = query.where(Import.resolved_file_id == file_id)

    edges = [
        ImportEdge(
            importer=FileRef(r[0], r[1]),
            imported=FileRef(r[2], r[3]) if r[2] is not None else None,
            module=r[4], imported_name=r[5], line=r[6], level=r[7],
        )
        for r in session.execute(query)
    ]  # fmt: skip
    if not include_tests:
        edges = [e for e in edges if not is_test_path(e.importer.path)]
    return edges


def group_by_file(edges: Sequence[ImportEdge], direction: Direction) -> list[FileDependency]:
    """Merge edges so each other file appears once, with every line and name involved.

    The "other file" is the imported file for `imports`, the importing file for `imported_by`.
    Order follows first appearance, which is path order.
    """
    grouped: dict[tuple[str, str], FileDependency] = {}
    for e in edges:
        other = e.imported if direction == "imports" else e.importer
        key = (other.path if other else "", "" if other else e.module)
        item = grouped.setdefault(key, FileDependency(other, e.module, [], []))
        item.lines.append(e.line)
        if e.imported_name and e.imported_name not in item.names:
            item.names.append(e.imported_name)
    return list(grouped.values())


def trace_files(
    session: Session,
    repo_id: int,
    start: FileRef,
    direction: Direction,
    *,
    depth: int = 2,
    include_tests: bool = True,
    max_nodes: int = MAX_NODES,
) -> FileTrace:
    """Follow imports (or importers) outward from `start`, breadth first, up to `depth` hops.

    With "imported_by" this is the set of files affected by a change to `start`. A file is
    expanded once; reaching it again (a cycle, or a second import line) is marked `repeat`.
    """
    if depth < 1:
        raise ValueError("depth must be at least 1")
    result = FileTrace(start, direction)
    visited = {start.id}
    queue: deque[tuple[FileRef, int]] = deque([(start, 1)])

    while queue:
        node, level = queue.popleft()
        for edge in imports_of(session, repo_id, node.id, direction, include_tests=include_tests):
            reached = edge.imported if direction == "imports" else edge.importer
            repeat = reached is not None and reached.id in visited
            result.steps.append(FileTraceStep(level, edge, reached, repeat))
            if reached is None or repeat:
                continue
            if len(visited) >= max_nodes:
                return FileTrace(start, direction, result.steps, truncated=True)
            visited.add(reached.id)
            if level < depth:
                queue.append((reached, level + 1))
    return result
