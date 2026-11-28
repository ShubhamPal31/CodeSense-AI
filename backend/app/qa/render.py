"""Turn an Answer into text for the terminal."""

from app.qa.service import Answer


def warnings(answer: Answer) -> list[str]:
    """Reasons not to take the answer at face value."""
    notes: list[str] = []
    if not answer.no_context and not answer.has_citations:
        notes.append("the answer cites no sources, so nothing in it has been checked against the code")
    if answer.invalid_citations:
        numbers = ", ".join(f"[{n}]" for n in answer.invalid_citations)
        notes.append(f"the model cited sources that do not exist ({numbers}); those markers were removed")
    if answer.truncated:
        notes.append("the answer hit the length limit and was cut off")
    return notes


def render_sources_given(answer: Answer) -> str:
    """Exactly what the model was shown: every source with its location and text."""
    cited = {s.number for s in answer.citations}
    lines = [f"Sources given to the model ({len(answer.sources)}, {answer.dropped_sources} left out):"]
    for s in answer.sources:
        mark = "cited" if s.number in cited else "not cited"
        cut = ", cut to fit" if s.truncated else ""
        lines.append(f"[{s.number}] {s.citation}  {s.label} ({s.kind}; {mark}{cut})")
        lines.extend(f"      {line}" for line in s.text.splitlines())
    return "\n".join(lines)


def render_answer(answer: Answer) -> str:
    out = [answer.text]
    if answer.citations:
        out.append("\nSources cited:")
        out.extend(
            f"  [{s.number}] {s.citation}  {s.label} ({s.kind})" for s in answer.citations
        )
    out.extend(f"\nwarning: {note}" for note in warnings(answer))
    return "\n".join(out)
