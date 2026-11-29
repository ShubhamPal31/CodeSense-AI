"""Command line access to the call graph and file dependencies.

    callers <path> <name>      who calls a function/method/class (--depth N for callers of callers)
    callees <path> <name>      what a function calls
    flow <path> <name>         the call tree below a function (callees, depth 3 by default)
    imports <path> <file>      what a file imports
    dependents <path> <file>   which files import a file, directly or through others
    impact <path> <name>       what a change to a function, class or file reaches, and the
                               tests to run

All answers come from the tables built by `index`; nothing here calls a model.
"""

import argparse
import sys
from typing import Any

from sqlalchemy.orm import Session

from app.analysis.dependencies import FileRef, find_files, imports_of, trace_files
from app.analysis.graph import SymbolRef, find_symbols, trace
from app.analysis.impact import file_impact, find_targets, symbol_impact
from app.analysis.impact_render import render_impact
from app.analysis.render import render_call_trace, render_file_trace

GRAPH_COMMANDS = ("callers", "callees", "flow", "imports", "dependents", "impact")
_MAX_CANDIDATES_SHOWN = 10


def add_parsers(sub: Any) -> None:
    def common(p: argparse.ArgumentParser, name_help: str, depth: int) -> None:
        p.add_argument("path", help="Path to the (already indexed) repository root")
        p.add_argument("name", help=name_help)
        p.add_argument("--depth", type=int, default=depth, help=f"How many hops to follow (default {depth})")
        p.add_argument("--no-tests", action="store_true", help="Leave out test files")

    def confidence(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--min-confidence", choices=["high", "medium", "low"], default="medium",
            help="Weakest link to follow; 'low' includes guesses (default medium)",
        )  # fmt: skip

    symbol_help = "Function, method or class: qualified name or its end, e.g. resolve_within"
    callers = sub.add_parser("callers", help="Who calls a function, method or class")
    common(callers, symbol_help, 1)
    confidence(callers)
    callers.add_argument(
        "--kind", choices=["call", "inherit", "decorate"], default="call",
        help="Kind of reference: call (default), inherit (subclasses) or decorate",
    )  # fmt: skip

    callees = sub.add_parser("callees", help="What a function calls")
    common(callees, symbol_help, 1)
    confidence(callees)

    flow = sub.add_parser("flow", help="The call tree below a function")
    common(flow, symbol_help, 3)
    confidence(flow)

    imports = sub.add_parser("imports", help="What a file imports")
    common(imports, "File: repo path, its end, or a dotted module, e.g. app/core/paths.py", 1)
    imports.add_argument("--external", action="store_true", help="Also list stdlib/third-party imports")

    dependents = sub.add_parser("dependents", help="Which files import a file (what a change affects)")
    common(dependents, "File: repo path, its end, or a dotted module, e.g. app/core/paths.py", 2)

    impact = sub.add_parser("impact", help="What a change reaches, and which tests to run")
    impact.add_argument("path", help="Path to the (already indexed) repository root")
    impact.add_argument(
        "name", help="Function, method, class or file, e.g. resolve_within or app/core/paths.py"
    )
    impact.add_argument(
        "--depth", type=int, default=3, help="How many steps away to follow (default 3)"
    )
    confidence(impact)


def _pick_symbol(session: Session, repo_id: int, name: str) -> SymbolRef | None:
    found = find_symbols(session, repo_id, name, limit=_MAX_CANDIDATES_SHOWN + 1)
    if not found:
        print(f"error: no function, method or class named '{name}'", file=sys.stderr)
        return None
    if len(found) > 1:
        shown = found[:_MAX_CANDIDATES_SHOWN]
        lines = "\n".join(f"  {s.qualified_name}  ({s.location})" for s in shown)
        more = "\n  ..." if len(found) > _MAX_CANDIDATES_SHOWN else ""
        print(
            f"error: '{name}' is ambiguous; use a longer name, one of:\n{lines}{more}",
            file=sys.stderr,
        )
        return None
    return found[0]


def _pick_file(session: Session, repo_id: int, name: str):
    found = find_files(session, repo_id, name, limit=_MAX_CANDIDATES_SHOWN + 1)
    if not found:
        print(f"error: no file matching '{name}'", file=sys.stderr)
        return None
    if len(found) > 1:
        lines = "\n".join(f"  {f.path}" for f in found[:_MAX_CANDIDATES_SHOWN])
        more = "\n  ..." if len(found) > _MAX_CANDIDATES_SHOWN else ""
        print(f"error: '{name}' is ambiguous; use a longer path, one of:\n{lines}{more}", file=sys.stderr)
        return None
    return found[0]


def _impact(session: Session, repo_id: int, args: argparse.Namespace) -> int:
    targets = find_targets(session, repo_id, args.name, limit=_MAX_CANDIDATES_SHOWN + 1)
    if not targets:
        print(f"error: no function, class or file matching '{args.name}'", file=sys.stderr)
        return 2
    if len(targets) > 1:
        shown = targets[:_MAX_CANDIDATES_SHOWN]
        lines = "\n".join(
            f"  {t.path}" if isinstance(t, FileRef) else f"  {t.qualified_name}  ({t.location})"
            for t in shown
        )
        more = "\n  ..." if len(targets) > len(shown) else ""
        print(f"error: '{args.name}' is ambiguous; use a longer name, one of:\n{lines}{more}", file=sys.stderr)
        return 2

    (target,) = targets
    if isinstance(target, FileRef):
        result = file_impact(session, repo_id, target, depth=args.depth)
    else:
        result = symbol_impact(
            session, repo_id, target, depth=args.depth, min_confidence=args.min_confidence
        )
    print(render_impact(result))
    return 0


def handle(session: Session, repo_id: int, args: argparse.Namespace) -> int:
    if args.depth < 1:
        print("error: --depth must be at least 1", file=sys.stderr)
        return 2
    if args.command == "impact":
        return _impact(session, repo_id, args)
    include_tests = not args.no_tests

    if args.command in ("callers", "callees", "flow"):
        symbol = _pick_symbol(session, repo_id, args.name)
        if symbol is None:
            return 2
        direction = "callers" if args.command == "callers" else "callees"
        kinds = (args.kind,) if args.command == "callers" else ("call",)
        result = trace(
            session, repo_id, symbol, direction, depth=args.depth,
            min_confidence=args.min_confidence, kinds=kinds, include_tests=include_tests,
        )  # fmt: skip
        print(render_call_trace(result, min_confidence=args.min_confidence))
        return 0

    file = _pick_file(session, repo_id, args.name)
    if file is None:
        return 2
    direction = "imports" if args.command == "imports" else "imported_by"
    file_trace = trace_files(
        session, repo_id, file, direction, depth=args.depth, include_tests=include_tests
    )
    external = None
    if args.command == "imports" and args.external:
        external = list(
            dict.fromkeys(  # `from m import a, b` yields one edge per name: list the module once
                (e.module, e.line)
                for e in imports_of(session, repo_id, file.id, "imports", include_external=True)
                if e.imported is None
            )
        )
    print(render_file_trace(file_trace, external))
    return 0
