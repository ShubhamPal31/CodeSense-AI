"""Exact answers for "who calls X", "what depends on Y" and "what breaks if I change Z" questions.

Search finds code that *mentions* a name; it cannot list every caller. The call graph can.
This module spots such questions, looks the named function or file up in the analysis tables
and returns the exact result as a `GraphFact`, which the prompt shows to the model as a
citable source ahead of the ordinary retrieved code.

Detection is deliberately simple (a few phrase patterns). A miss only means the question is
answered the ordinary way; a false alarm is harmless because a fact is only produced when the
named symbol or file really exists, and it is added to the retrieved code, not instead of it.
"""

import re
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from app.analysis.dependencies import FileRef, find_files, imports_of, trace_files
from app.analysis.graph import SymbolRef, edges_of, find_symbols, trace
from app.analysis.impact import DEFAULT_DEPTH, file_impact, find_targets, symbol_impact
from app.analysis.impact_render import render_impact
from app.analysis.render import render_call_trace, render_file_trace
from app.retrieval.lexical import _STOPWORDS

Intent = Literal["callers", "callees", "flow", "dependents", "imports", "impact"]

_W = r"(?:\w+\s+){0,3}"  # up to three filler words: "which public functions"
# Order matters: the first matching intent wins for a given phrase, so the more specific
# "what does X call" is tested before the general "what calls X".
_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (
        "callees",
        re.compile(
            # "what does X call", "what does the ask function call": up to three words of name
            rf"\b(?:what|which)\s+{_W}(?:does|do|is)\s+(?:[\w.`/-]+\s+){{1,3}}(?:call|invoke|calling)\b"
            r"|\bcalls?\s+made\s+by\b|\bcallees?\s+of\b",
            re.IGNORECASE,
        ),
    ),
    (
        "flow",
        re.compile(
            r"\b(?:call\s+)?(?:flow|chain|tree)\s+(?:of|from|for|below|under)\b"
            r"|\btrace\s+(?:the\s+)?(?:calls?|flow|execution)\b|\bwalk\s+(?:me\s+)?through\b",
            re.IGNORECASE,
        ),
    ),
    (
        "callers",
        re.compile(
            r"\bwho\s+(?:all\s+)?(?:calls?|invokes?)\b"
            rf"|\b(?:what|which)\s+{_W}(?:calls?|invokes?)\b"
            r"|\bwhere\s+is\s+[\w.`/-]+\s+(?:called|used|invoked)\b"
            r"|\bcallers?\s+of\b|\busages?\s+of\b|\bis\s+[\w.`/-]+\s+called\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imports",
        re.compile(
            rf"\bwhat\s+{_W}does\s+[\w.`/-]+\s+(?:import|depend\s+on)\b|\bimports\s+of\b"
            r"|\bdependencies\s+of\b",
            re.IGNORECASE,
        ),
    ),
    (
        "impact",
        re.compile(
            r"\b(?:what|which)\s+(?:would|will|could|might|else)\s+(?:break|fail|be\s+affected|be\s+impacted)\b"
            r"|\bwhat\s+breaks\b"
            r"|\bwhat\s+happens\s+if\s+(?:i\s+|we\s+)?(?:change|modify|edit|remove|delete|rename)\b"
            r"|\bimpact\s+of\s+(?:changing|modifying|editing|removing|deleting|renaming)\b"
            r"|\bblast\s+radius\b|\bchange\s+impact\b"
            r"|\b(?:is\s+it\s+)?safe\s+to\s+(?:change|modify|edit|remove|delete|rename)\b"
            r"|\bwhich\s+tests?\s+(?:should|do|to)\s+(?:i\s+|we\s+)?(?:run|rerun)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dependents",
        re.compile(
            rf"\b(?:what|which)\s+{_W}(?:depends?|relies|rely)\s+on\b"
            rf"|\bwho\s+imports\b|\b(?:what|which)\s+{_W}imports?\b|\bimported\s+by\b"
            r"|\bdependents?\s+of\b",
            re.IGNORECASE,
        ),
    ),
]

# Words of the phrasing itself: never a name worth looking up.
_PHRASE_WORDS = frozenset(
    {
        *("call", "calls", "called", "calling", "invoke", "invokes", "invoked"),
        *("caller", "callers", "callee", "callees", "usage", "usages", "used", "uses"),
        *("import", "imports", "imported", "depend", "depends", "dependent", "dependents"),
        *("dependencies", "flow", "chain", "tree", "trace", "walk", "through", "break"),
        *("affected", "impacted", "impact", "changing", "modifying", "editing", "removing"),
        *("module", "modules", "package", "safe", "blast", "radius", "rename", "renaming"),
        *("change", "changes", "fail", "breaks", "happens", "tests", "run", "rerun"),
    }
)
_BACKTICKED = re.compile(r"`([\w./-]+)`")
_FILE_LIKE = re.compile(r"[\w./-]+\.(?:py|md|js|ts|tsx|jsx|toml|ya?ml)\b")
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_WORD = re.compile(r"[A-Za-z_]\w*")
_HUMP = re.compile(r"[a-z0-9][A-Z]")

MAX_FACTS = 2
# Test files named in the impact report given to the model. It lists whatever it is shown, so
# showing only the closest few (plus the total) is what keeps the answer short.
FACT_TESTS_SHOWN = 8
_MAX_CANDIDATES_SHOWN = 6
_DEFAULT_DEPTH: dict[Intent, int] = {
    "callers": 1, "callees": 1, "flow": 3, "dependents": 2, "imports": 1, "impact": DEFAULT_DEPTH,
}  # fmt: skip


@dataclass(frozen=True)
class GraphFact:
    title: str  # "Callers of app.core.paths.resolve_within"
    kind: str  # "call-graph" or "import-graph"
    text: str  # what the model is shown
    # The symbols or files the result lists (not the question's own target): the same facts
    # as `text`, in a form code can compare against. Used by the graph evaluation.
    items: tuple[str, ...] = ()
    # Impact reports only: the test files that call or import the target themselves.
    direct_tests: tuple[str, ...] = ()


def detect_intents(question: str) -> list[Intent]:
    """Which graph questions the wording asks, in a fixed priority order.

    "Which functions does X call?" also fits the "callers" phrasing; when the wording is
    clearly about what X calls, the callers reading is dropped.
    """
    found = [intent for intent, pattern in _PATTERNS if pattern.search(question)]
    if "callees" in found and "callers" in found:
        found.remove("callers")
    return found


def _name_candidates(question: str, *, files: bool) -> list[str]:
    """Things in the question that could be a name, most specific first, without repeats."""
    found: list[str] = list(_BACKTICKED.findall(question))
    if files:
        found += _FILE_LIKE.findall(question)
    found += _DOTTED.findall(question)
    words = [
        w
        for w in _WORD.findall(question)
        if len(w) > 1 and w.lower() not in _STOPWORDS and w.lower() not in _PHRASE_WORDS
    ]
    # names that look like code (snake_case, camelCase) before ordinary words; the original
    # spelling is kept because symbol lookup is case-sensitive
    found += [w for w in words if "_" in w or _HUMP.search(w)]
    found += words
    return list(dict.fromkeys(c.strip("`.,") for c in found if c))


def _symbol_target(session: Session, repo_id: int, question: str) -> list[SymbolRef]:
    """The symbol(s) the first resolvable name in the question stands for."""
    for name in _name_candidates(question, files=False):
        found = find_symbols(session, repo_id, name, limit=_MAX_CANDIDATES_SHOWN + 1)
        if found:
            return found
    return []


def _file_target(session: Session, repo_id: int, question: str) -> list[FileRef]:
    for name in _name_candidates(question, files=True):
        for attempt in (name, f"{name}.py") if "." not in name and "/" not in name else (name,):
            found = find_files(session, repo_id, attempt, limit=_MAX_CANDIDATES_SHOWN + 1)
            if found:
                return found
    return []


def _ambiguous(title: str, kind: str, lines: list[str], more: bool) -> GraphFact:
    body = "\n".join(f"  {line}" for line in lines) + ("\n  ..." if more else "")
    return GraphFact(
        title,
        kind,
        f"The name in the question matches several things, so no single answer is possible. "
        f"Candidates:\n{body}\nAsk the user which one they mean.",
        tuple(line.split("  (")[0] for line in lines),  # the candidates, without their locations
    )


def _call_fact(session: Session, repo_id: int, intent: Intent, question: str) -> GraphFact | None:
    targets = _symbol_target(session, repo_id, question)
    if not targets:
        return None
    if len(targets) > 1:
        shown = targets[:_MAX_CANDIDATES_SHOWN]
        return _ambiguous(
            "Ambiguous function name", "call-graph",
            [f"{s.qualified_name}  ({s.location})" for s in shown], len(targets) > len(shown),
        )  # fmt: skip
    (symbol,) = targets
    direction = "callers" if intent == "callers" else "callees"
    result = trace(
        session, repo_id, symbol, direction, depth=_DEFAULT_DEPTH[intent],
        include_tests=False,
    )  # fmt: skip
    text = render_call_trace(result)
    items = tuple(
        dict.fromkeys(
            s.reached.qualified_name if s.reached else f"<module level of {s.edge.path}>"
            for s in result.steps
        )
    )
    with_tests = len(edges_of(session, repo_id, symbol.id, direction, include_tests=True))
    without = len(edges_of(session, repo_id, symbol.id, direction, include_tests=False))
    if with_tests > without:
        text += f"\nnote: {with_tests - without} more call site(s) in test files were left out."
    verb = "Callers of" if direction == "callers" else "Calls made by"
    return GraphFact(f"{verb} {symbol.qualified_name}", "call-graph", _exact(text), items)


def _file_fact(session: Session, repo_id: int, intent: Intent, question: str) -> GraphFact | None:
    targets = _file_target(session, repo_id, question)
    if not targets:
        return None
    if len(targets) > 1:
        shown = targets[:_MAX_CANDIDATES_SHOWN]
        return _ambiguous(
            "Ambiguous file name", "import-graph", [f.path for f in shown], len(targets) > len(shown)
        )
    (file,) = targets
    direction = "imports" if intent == "imports" else "imported_by"
    result = trace_files(
        session, repo_id, file, direction, depth=_DEFAULT_DEPTH[intent], include_tests=False
    )
    text = render_file_trace(result)
    items = tuple(dict.fromkeys(s.reached.path for s in result.steps if s.reached))
    if direction == "imported_by":
        with_tests = len(imports_of(session, repo_id, file.id, direction, include_tests=True))
        without = len(imports_of(session, repo_id, file.id, direction, include_tests=False))
        if with_tests > without:
            text += f"\nnote: {with_tests - without} direct import(s) in test files were left out."
    title = f"Imports of {file.path}" if direction == "imports" else f"Files that depend on {file.path}"
    return GraphFact(title, "import-graph", _exact(text), items)


def _impact_target(session: Session, repo_id: int, question: str):
    """The function, class or file a "what would break" question is about."""
    for name in _name_candidates(question, files=True):
        found = find_targets(session, repo_id, name, limit=_MAX_CANDIDATES_SHOWN + 1)
        if not found and "." not in name and "/" not in name:
            found = find_targets(session, repo_id, f"{name}.py", limit=_MAX_CANDIDATES_SHOWN + 1)
        if found:
            return found
    return []


def _impact_fact(session: Session, repo_id: int, question: str) -> GraphFact | None:
    targets = _impact_target(session, repo_id, question)
    if not targets:
        return None
    if len(targets) > 1:
        shown = targets[:_MAX_CANDIDATES_SHOWN]
        lines = [
            t.path if isinstance(t, FileRef) else f"{t.qualified_name}  ({t.location})" for t in shown
        ]
        return _ambiguous("Ambiguous name", "impact-report", lines, len(targets) > len(shown))
    (target,) = targets
    if isinstance(target, FileRef):
        impact = file_impact(session, repo_id, target, depth=DEFAULT_DEPTH)
    else:
        impact = symbol_impact(session, repo_id, target, depth=DEFAULT_DEPTH)
    items = tuple(dict.fromkeys(i.name for i in impact.production))
    return GraphFact(
        f"Impact of changing {impact.target}",
        "impact-report",
        _exact(render_impact(impact, max_tests=FACT_TESTS_SHOWN)),
        items,
        tuple(impact.direct_tests),
    )


def _exact(text: str) -> str:
    return (
        "EXACT RESULT of static analysis of the repository (every call or import it could find; "
        "not a guess):\n" + text
    )


def graph_facts(
    session: Session, repo_id: int, question: str, *, max_facts: int = MAX_FACTS
) -> list[GraphFact]:
    """Exact graph answers relevant to the question; empty for ordinary questions."""
    facts: list[GraphFact] = []
    for intent in detect_intents(question):
        if len(facts) >= max_facts:
            break
        if intent in ("callers", "callees", "flow"):
            fact = _call_fact(session, repo_id, intent, question)
        elif intent == "impact":
            fact = _impact_fact(session, repo_id, question)
        else:
            fact = _file_fact(session, repo_id, intent, question)
        if fact is not None and all(f.title != fact.title for f in facts):
            facts.append(fact)
    return facts
