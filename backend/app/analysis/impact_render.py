"""The `impact` report: what a change reaches, and which tests to run."""

from collections import defaultdict

from app.analysis.impact import AffectedItem, Impact

MAX_TESTS_SHOWN = 25

_CONFIDENCE_WORDS = {"high": "high", "medium": "high and medium", "low": "high, medium and low"}


def _depth_heading(depth: int, kind: str) -> str:
    verb = "call or use it" if kind == "symbol" else "import it"
    if depth == 1:
        return f"Directly ({verb}):"
    return f"Through {'one other' if depth == 2 else f'{depth - 1} others'}:"


def _sites(item: AffectedItem, kind: str) -> str:
    """Call or import sites, grouped by file: 'a.py:4, 9; b.py:2'. For a file impact the
    importer is the item itself, so only the line numbers are shown."""
    by_path: dict[str, set[int]] = defaultdict(set)
    for site in item.sites:
        path, _, line = site.rpartition(":")
        by_path[path].add(int(line))
    if kind == "file":
        lines = sorted(line for group in by_path.values() for line in group)
        label = "line " if len(lines) == 1 else "lines "
        return label + ", ".join(map(str, lines))
    return "; ".join(
        f"{path}:{', '.join(map(str, sorted(lines)))}" for path, lines in by_path.items()
    )


def _short(name: str) -> str:
    return name if name.startswith("<") or "/" in name else name.rsplit(".", 1)[-1]


def _summary(impact: Impact) -> str:
    n, files = len(impact.production), len(impact.production_files)
    steps = f"up to {impact.depth} step{'s' if impact.depth != 1 else ''} away"
    if impact.kind == "file":
        return f"{n} file{'s' if n != 1 else ''} import it, directly or through others ({steps})."
    return (
        f"{n} function{'s' if n != 1 else ''} or script{'s' if n != 1 else ''} in "
        f"{files} file{'s' if files != 1 else ''} depend on it ({steps})."
    )


def _tests_section(impact: Impact) -> list[str]:
    chain, only_import = impact.chain_tests, impact.import_tests
    if not chain and not only_import:
        return [
            "",
            "Tests: none found that call or import the affected code, so this change may be untested.",
        ]
    out = ["", f"Tests to run ({len(chain) + len(only_import)}):"]
    shown = 0
    for heading, files in (
        ("in the chain (they call or import the changed code):", chain),
        ("only import an affected file (weaker evidence):", only_import),
    ):
        if not files:
            continue
        out.append(f"  {heading}")
        for path in files:
            if shown >= MAX_TESTS_SHOWN:
                break
            out.append(f"    {path}")
            shown += 1
    hidden = len(chain) + len(only_import) - shown
    if hidden > 0:
        out.append(f"    ... and {hidden} more")
    return out


def render_impact(impact: Impact) -> str:
    kind_word = "function or class" if impact.kind == "symbol" else "file"
    lines = [f"Impact of changing {kind_word} {impact.target} ({impact.location})"]
    production = impact.production
    if not production:
        found = "callers, subclasses or decorator uses" if impact.kind == "symbol" else "importers"
        lines.append(f"  No {found} were found in the analysed code (outside tests).")
    else:
        lines.append(f"  {_summary(impact)}")
        by_depth: dict[int, list[AffectedItem]] = defaultdict(list)
        for item in production:
            by_depth[item.depth].append(item)
        for depth in sorted(by_depth):
            lines += ["", _depth_heading(depth, impact.kind)]
            for item in by_depth[depth]:
                via = f"  via {_short(item.via)}" if depth > 1 and impact.kind == "symbol" else ""
                via = f"  via {item.via}" if depth > 1 and impact.kind == "file" else via
                lines.append(f"  {item.name}{via}  ({_sites(item, impact.kind)})")
    lines += _tests_section(impact)

    lines.append("")
    if impact.truncated:
        lines.append("note: the search was cut off at its size limit; use a smaller --depth.")
    if impact.kind == "symbol":
        words = _CONFIDENCE_WORDS.get(impact.min_confidence, impact.min_confidence)
        lines.append(f"note: only links of {words} confidence are followed.")
        lines.append(
            "note: Python is dynamic. Calls made through variables, getattr or callbacks may "
            "not be linked, so the real impact can be larger."
        )
    else:
        lines.append(
            "note: only imports that resolve to a file in this repository are followed; "
            "dynamic imports (importlib) are not seen."
        )
    return "\n".join(lines)
