"""The call graph: who calls whom, answered from the `references` table.

Everything here is read-only SQL over facts extracted in Phase 2, so an answer is exact
about what the analysis found, with two honest limits that callers must pass on to users:

- Python is dynamic. A call is linked to its target only when the resolver could prove it, so
  each edge carries a confidence (`high` / `medium` / `low`); a call through a variable or
  `getattr` may not be linked at all. "No callers found" means "none the analysis could see".
- By default only `high` and `medium` links are followed (`low` ones are guesses).
"""

from collections import deque
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.paths import is_test_path
from app.db.models import File, Reference, Symbol

Direction = Literal["callers", "callees"]

_CONFIDENCE_ORDER = ("high", "medium", "low")  # best first; "unresolved" has no target
DEFAULT_KINDS = ("call",)  # other kinds: "inherit", "decorate"
MAX_NODES = 200  # a trace stops growing past this many symbols


@dataclass(frozen=True)
class SymbolRef:
    id: int
    qualified_name: str
    kind: str  # function | method | class
    path: str
    start_line: int
    end_line: int

    @property
    def location(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class CallEdge:
    """One place where `caller` mentions `callee`."""

    caller: SymbolRef | None  # None: module-level code (not inside any function or class)
    callee: SymbolRef | None  # None: the analysis could not tell what it refers to
    to_name: str  # the name as written at the call site, e.g. 'self.save'
    kind: str  # call | inherit | decorate
    path: str  # file containing the call site
    line: int  # 1-based line of the call site
    confidence: str

    @property
    def site(self) -> str:
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class TraceStep:
    depth: int  # 1 = direct neighbour of the start symbol
    edge: CallEdge
    reached: SymbolRef | None  # the symbol on the far side of the edge (None: unresolved/module)
    # `reached` was already seen earlier in the trace (another path, a cycle, or a second call
    # site from the same function), so it is listed but not expanded again.
    repeat: bool


@dataclass(frozen=True)
class Trace:
    root: SymbolRef
    direction: Direction
    steps: list[TraceStep] = field(default_factory=list)
    truncated: bool = False  # stopped at MAX_NODES


def _allowed_confidence(minimum: str) -> list[str]:
    if minimum not in _CONFIDENCE_ORDER:
        raise ValueError(f"min_confidence must be one of {_CONFIDENCE_ORDER}, not {minimum!r}")
    return list(_CONFIDENCE_ORDER[: _CONFIDENCE_ORDER.index(minimum) + 1])


def _symbol_refs(session: Session, ids: Iterable[int]) -> dict[int, SymbolRef]:
    wanted = sorted(set(ids))
    if not wanted:
        return {}
    rows = session.execute(
        select(
            Symbol.id, Symbol.qualified_name, Symbol.kind, File.path,
            Symbol.start_line, Symbol.end_line,
        )
        .join(File, Symbol.file_id == File.id)
        .where(Symbol.id.in_(wanted))
    )  # fmt: skip
    return {row[0]: SymbolRef(*row) for row in rows}


def find_symbols(session: Session, repo_id: int, name: str, *, limit: int = 20) -> list[SymbolRef]:
    """Symbols a user's name may mean.

    `name` can be a full qualified name (`app.core.paths.resolve_within`), or any trailing part
    of one (`paths.resolve_within`, `resolve_within`, `ModuleIndex.resolve`). An exact
    qualified-name match wins outright; otherwise every symbol ending in `.name` is returned,
    so the caller can show the candidates when the name is ambiguous.
    """
    name = name.strip()
    if not name:
        return []
    rows = session.execute(
        select(Symbol.id)
        .join(File, Symbol.file_id == File.id)
        .where(
            File.repo_id == repo_id,
            or_(
                Symbol.qualified_name == name,
                Symbol.qualified_name.endswith("." + name, autoescape=True),
            ),
        )
        .order_by(File.path, Symbol.start_line, Symbol.id)
    ).scalars().all()
    refs = _symbol_refs(session, rows)
    found = [refs[i] for i in rows]
    exact = [s for s in found if s.qualified_name == name]
    return (exact or found)[:limit]


def edges_of(
    session: Session,
    repo_id: int,
    symbol_id: int,
    direction: Direction,
    *,
    min_confidence: str = "medium",
    kinds: Collection[str] = DEFAULT_KINDS,
    include_tests: bool = True,
    include_unresolved: bool = False,
) -> list[CallEdge]:
    """Direct neighbours of one symbol, sorted by call-site location.

    "callers": edges whose target is `symbol_id`. "callees": edges starting inside it.
    `include_unresolved` also returns callee edges whose target could not be determined
    (calls into the standard library, third-party code or dynamic calls).
    """
    allowed = _allowed_confidence(min_confidence)
    near = Reference.to_symbol_id if direction == "callers" else Reference.from_symbol_id
    confidence_ok = Reference.confidence.in_(allowed)
    if direction == "callees" and include_unresolved:
        confidence_ok = or_(confidence_ok, Reference.confidence == "unresolved")

    rows = session.execute(
        select(
            Reference.from_symbol_id, Reference.to_symbol_id, Reference.to_name,
            Reference.kind, File.path, Reference.line, Reference.confidence,
        )
        .join(File, Reference.file_id == File.id)
        .where(File.repo_id == repo_id, near == symbol_id, Reference.kind.in_(list(kinds)), confidence_ok)
        .order_by(File.path, Reference.line, Reference.id)
    ).all()  # fmt: skip
    if not include_tests:
        rows = [r for r in rows if not is_test_path(r[4])]

    refs = _symbol_refs(session, (i for r in rows for i in (r[0], r[1]) if i is not None))
    return [
        CallEdge(
            caller=refs.get(r[0]) if r[0] is not None else None,
            callee=refs.get(r[1]) if r[1] is not None else None,
            to_name=r[2], kind=r[3], path=r[4], line=r[5], confidence=r[6],
        )
        for r in rows
    ]  # fmt: skip


def trace(
    session: Session,
    repo_id: int,
    start: SymbolRef,
    direction: Direction,
    *,
    depth: int = 2,
    min_confidence: str = "medium",
    kinds: Collection[str] = DEFAULT_KINDS,
    include_tests: bool = True,
    max_nodes: int = MAX_NODES,
) -> Trace:
    """Follow callers (or callees) outward from `start`, breadth first, up to `depth` hops.

    A symbol is expanded once: reaching it again (a diamond or a cycle such as recursion)
    is reported with `repeat=True` but not followed, so cycles cannot loop.
    """
    if depth < 1:
        raise ValueError("depth must be at least 1")
    result = Trace(start, direction)
    visited = {start.id}
    queue: deque[tuple[SymbolRef, int]] = deque([(start, 1)])

    while queue:
        node, level = queue.popleft()
        for edge in edges_of(
            session, repo_id, node.id, direction,
            min_confidence=min_confidence, kinds=kinds, include_tests=include_tests,
        ):  # fmt: skip
            reached = edge.caller if direction == "callers" else edge.callee
            repeat = reached is not None and reached.id in visited
            result.steps.append(TraceStep(level, edge, reached, repeat))
            if reached is None or repeat:
                continue
            if len(visited) >= max_nodes:
                return Trace(start, direction, result.steps, truncated=True)
            visited.add(reached.id)
            if level < depth:
                queue.append((reached, level + 1))
    return result
