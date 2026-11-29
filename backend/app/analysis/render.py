"""Turn call-graph and import traces into readable trees for the terminal.

Both kinds of trace are lists of steps in breadth-first order. A tree needs to know each
step's parent, which is the node that was being expanded: for "callers" that is the callee of
the edge, for "callees" the caller. Several steps from the same parent to the same node (a
function that calls another twice) are merged into one line listing every call site.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from app.analysis.dependencies import FileTrace
from app.analysis.graph import CallEdge, SymbolRef, Trace

_DYNAMIC_NOTE = (
    "note: Python is dynamic. Calls made through variables, getattr or callbacks may not be "
    "linked, so this can be incomplete."
)


@dataclass
class _Row:
    parent: int | None
    key: int | None  # id of the symbol/file this row stands for; None for module-level code
    label: str
    sites: list[tuple[str, int | None]] = field(default_factory=list)  # (path, line)
    names: list[str] = field(default_factory=list)  # imported names (file traces)
    lines: list[int] = field(default_factory=list)  # where the import is written (file traces)
    flags: list[str] = field(default_factory=list)
    repeat: bool = False


def _sites_text(sites: list[tuple[str, int | None]]) -> str:
    by_path: dict[str, list[str]] = defaultdict(list)
    for path, line in sites:
        by_path[path].append("" if line is None else str(line))
    parts = []
    for path, lines in by_path.items():
        lines = [x for x in lines if x]
        parts.append(f"{path}:{', '.join(lines)}" if lines else path)
    return "; ".join(parts)


def _draw(root_key: int, rows: list[_Row], start_indent: int = 1) -> list[str]:
    children: dict[int | None, list[_Row]] = defaultdict(list)
    for row in rows:
        children[row.parent].append(row)

    lines: list[str] = []

    def visit(parent: int | None, depth: int) -> None:
        for row in children.get(parent, []):
            text = row.label
            if row.names:
                text += f"  {', '.join(row.names)}"
            detail = _sites_text(row.sites)
            if row.lines:
                detail = ("line " if len(row.lines) == 1 else "lines ") + ", ".join(map(str, row.lines))
            flags = [f"[{f}]" for f in row.flags] + (["(already shown above)"] if row.repeat else [])
            line = "  " * depth + text + (f"  ({detail})" if detail else "")
            lines.append(line + ("  " + " ".join(flags) if flags else ""))
            if row.key is not None and not row.repeat:
                visit(row.key, depth + 1)

    visit(root_key, start_indent)
    return lines


# ----------------------------------------------------------------------------- call graph


def _call_rows(trace: Trace) -> list[_Row]:
    merged: dict[tuple, _Row] = {}
    for step in trace.steps:
        edge: CallEdge = step.edge
        if trace.direction == "callers":
            parent = edge.callee.id if edge.callee else None
            reached = edge.caller
        else:
            parent = edge.caller.id if edge.caller else None
            reached = edge.callee
        label = reached.qualified_name if reached else f"<module level of {edge.path}>"
        key = (parent, reached.id if reached else None, None if reached else edge.path)
        row = merged.get(key)
        if row is None:
            row = merged[key] = _Row(parent, reached.id if reached else None, label, repeat=step.repeat)
        row.sites.append((edge.path, edge.line))
        for flag in (edge.confidence if edge.confidence != "high" else "", edge.kind if edge.kind != "call" else ""):
            if flag and flag not in row.flags:
                row.flags.append(flag)
    return list(merged.values())


def render_call_trace(trace: Trace, *, min_confidence: str = "medium") -> str:
    root: SymbolRef = trace.root
    verb = "Callers of" if trace.direction == "callers" else "Calls made by"
    lines = [f"{verb} {root.qualified_name} ({root.location})"]
    rows = _call_rows(trace)
    if rows:
        lines += _draw(root.id, rows)
    else:
        none = "No callers" if trace.direction == "callers" else "No calls"
        lines.append(f"  {none} found.")
    if trace.truncated:
        lines.append("note: the trace was cut off; it reached the size limit. Use a smaller --depth.")
    allowed = {"high": "high", "medium": "high and medium", "low": "high, medium and low"}[min_confidence]
    lines.append(f"note: only links of {allowed} confidence are shown.")
    lines.append(_DYNAMIC_NOTE)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- imports


def _file_rows(trace: FileTrace) -> list[_Row]:
    merged: dict[tuple[int | None, int], _Row] = {}
    for step in trace.steps:
        edge = step.edge
        if trace.direction == "imports":
            parent, reached = edge.importer, edge.imported
        else:
            parent, reached = edge.imported, edge.importer
        if reached is None or parent is None:
            continue  # external modules are listed separately, never followed
        row = merged.setdefault(
            (parent.id, reached.id), _Row(parent.id, reached.id, reached.path, repeat=step.repeat)
        )
        if edge.line not in row.lines:  # `from m import a, b, c` is three rows on one line
            row.lines.append(edge.line)  # always the line of the import statement
        if edge.imported_name and edge.imported_name not in row.names:
            row.names.append(edge.imported_name)
    return list(merged.values())


def render_file_trace(trace: FileTrace, external: list[tuple[str, int]] | None = None) -> str:
    root = trace.root
    if trace.direction == "imports":
        head = f"{root.path} imports  (line numbers are in the importing file)"
    else:
        head = f"Files that depend on {root.path}, i.e. import it  (line numbers are in the importing file)"
    rows = _file_rows(trace)
    out = [head, *(_draw(root.id, rows) if rows else ["  (none)"])]
    if external:
        out.append("External modules (not in the repository):")
        out += [f"  {module}  (line {line})" for module, line in external]
    if trace.truncated:
        out.append("note: the trace was cut off; it reached the size limit. Use a smaller --depth.")
    out.append(
        "note: only imports that resolve to a file in this repository are followed; "
        "dynamic imports (importlib) are not seen."
    )
    return "\n".join(out)
