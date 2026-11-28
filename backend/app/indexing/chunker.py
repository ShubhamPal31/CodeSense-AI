"""Split a file into chunks: the pieces that get searched and shown to the language model.

Pure functions, no database. For Python the boundaries come from the symbols Tree-sitter
found, so a chunk is a whole function or method rather than an arbitrary window of text.

What becomes a chunk (see docs/adr/0003-retrieval-design.md):
  function / method  its full source lines, decorators included
  class              a *summary*: the class source with each method replaced by its signature
                     (methods have their own chunks), so class docstring and attributes stay
  part               a contiguous window of a symbol that is too long for one chunk
  module             top-level code outside any symbol (imports, constants, `__main__` blocks)
  doc                a Markdown section; other file types are cut into plain windows

Functions nested inside functions are not chunked separately: they live in their parent's text.
Chunk `text` is raw code; `embedding_text()` adds the location header used for embeddings.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.parsing.symbols import ExtractedSymbol

# Bump when the chunking rules change, so stored chunks are rebuilt on the next index run.
CHUNKER_VERSION = 1

# Embedding models have a limited context window; this keeps a chunk safely inside it.
MAX_CHUNK_CHARS = 6000

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class ChunkSpec:
    kind: str  # function | method | class | part | module | doc
    label: str  # qualified symbol name, section title, or file path
    start_line: int  # 1-based, inclusive: the range to cite
    end_line: int
    text: str  # raw code (a class summary is condensed, so not 1:1 with the lines)
    symbol_index: int | None = None  # index into the symbols list given to chunk_file()

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def embedding_text(path: str, chunk: ChunkSpec) -> str:
    """What gets embedded: the code plus where it lives, so the model knows the context."""
    return f"{path}:{chunk.start_line}-{chunk.end_line} | {chunk.label} ({chunk.kind})\n{chunk.text}"


def chunk_file(
    path: str,
    language: str,
    source: bytes,
    symbols: Sequence[ExtractedSymbol] = (),
    *,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[ChunkSpec]:
    """Chunk one file. `symbols` (from extract_symbols) is only used for Python."""
    lines = _split_lines(source)
    if language == "python":
        return _chunk_python(path, lines, symbols, max_chars)
    if language == "markdown":
        return _chunk_markdown(path, lines, max_chars)
    return _windows_as_chunks(lines, 1, "module", path, None, max_chars)


# ---------------------------------------------------------------- helpers


def _split_lines(source: bytes) -> list[str]:
    """Lines numbered exactly like the scanner and Tree-sitter do (only '\\n' separates)."""
    lines = source.decode("utf-8", errors="replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def _windows(lines: Sequence[str], first_line: int, max_chars: int) -> list[tuple[int, int, str]]:
    """Cut consecutive lines into contiguous (start, end, text) windows of <= max_chars.
    A single line longer than max_chars is itself cut, all pieces keeping its line number."""
    out: list[tuple[int, int, str]] = []
    buf: list[str] = []
    size = 0
    start = last = first_line
    for offset, line in enumerate(lines):
        number = first_line + offset
        pieces = [line[i : i + max_chars] for i in range(0, len(line), max_chars)] or [""]
        for piece in pieces:
            if buf and size + len(piece) + 1 > max_chars:
                out.append((start, last, "\n".join(buf)))
                buf, size, start = [], 0, number
            if not buf:
                start = number
            buf.append(piece)
            size += len(piece) + 1
            last = number
    if buf:
        out.append((start, last, "\n".join(buf)))
    return [w for w in out if w[2].strip()]


def _windows_as_chunks(
    lines: Sequence[str],
    first_line: int,
    kind: str,
    label: str,
    symbol_index: int | None,
    max_chars: int,
) -> list[ChunkSpec]:
    return [
        ChunkSpec(kind, label, start, end, text, symbol_index)
        for start, end, text in _windows(lines, first_line, max_chars)
    ]


def _trim_blank_edges(lines: Sequence[str], first_line: int) -> tuple[list[str], int]:
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return list(lines[start:end]), first_line + start


# ---------------------------------------------------------------- python


def _chunk_python(
    path: str, lines: list[str], symbols: Sequence[ExtractedSymbol], max_chars: int
) -> list[ChunkSpec]:
    total = len(lines)
    # Chunked symbols: top level, or a method of a chunked class. Anything nested in a
    # function stays inside its parent's text.
    worthy: list[bool] = []
    for sym in symbols:
        parent = sym.parent_index
        worthy.append(parent is None or (symbols[parent].kind == "class" and worthy[parent]))

    chunks: list[ChunkSpec] = []
    covered = [False] * (total + 2)
    for index, sym in enumerate(symbols):
        if not worthy[index]:
            continue
        start, end = sym.start_line, min(sym.end_line, total)
        for number in range(start, end + 1):
            covered[number] = True
        if sym.kind == "class":
            children = [s for s in symbols if s.parent_index == index]
            text = _class_summary(sym, children, lines, max_chars)
            chunks.append(ChunkSpec("class", sym.qualified_name, start, end, text, index))
            continue
        body = lines[start - 1 : end]
        if sum(len(line) + 1 for line in body) <= max_chars:
            chunks.append(ChunkSpec(sym.kind, sym.qualified_name, start, end,
                                    "\n".join(body), index))  # fmt: skip
        else:
            chunks += _windows_as_chunks(body, start, "part", sym.qualified_name, index, max_chars)

    number = 1
    while number <= total:  # module-level code: each run of lines outside every chunked symbol
        if covered[number]:
            number += 1
            continue
        run_start = number
        while number <= total and not covered[number]:
            number += 1
        run, first = _trim_blank_edges(lines[run_start - 1 : number - 1], run_start)
        if run:
            chunks += _windows_as_chunks(run, first, "module", path, None, max_chars)

    return sorted(chunks, key=lambda c: (c.start_line, -c.end_line))


def _class_summary(
    cls: ExtractedSymbol, children: list[ExtractedSymbol], lines: list[str], max_chars: int
) -> str:
    """The class source with every member definition collapsed to its signature."""
    out: list[str] = []
    cursor = cls.start_line
    for child in sorted(children, key=lambda s: s.start_line):
        out += lines[cursor - 1 : child.start_line - 1]
        first = lines[child.start_line - 1]
        indent = first[: len(first) - len(first.lstrip())]
        out.append(f"{indent}{child.signature}:")
        if child.docstring:
            out.append(f'{indent}    """{child.docstring.splitlines()[0]}"""')
        out.append(f"{indent}    ...")
        cursor = child.end_line + 1
    out += lines[cursor - 1 : cls.end_line]

    kept: list[str] = []
    size = 0
    for line in out:
        if size + len(line) + 1 > max_chars:
            kept.append("... (truncated)")
            break
        kept.append(line)
        size += len(line) + 1
    return "\n".join(kept)


# ---------------------------------------------------------------- markdown


def _chunk_markdown(path: str, lines: list[str], max_chars: int) -> list[ChunkSpec]:
    # (index of heading line, level, title); '#' inside fenced code blocks is not a heading
    headings: list[tuple[int, int, str]] = []
    in_fence = False
    for i, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING.match(line)):
            headings.append((i, len(m.group(1)), m.group(2)))

    sections: list[tuple[int, int, str, bool]] = []  # (first idx, last idx, label, has heading)
    first_heading = headings[0][0] if headings else len(lines)
    sections.append((0, first_heading - 1, path, False))  # text before the first heading
    stack: list[tuple[int, str]] = []
    for n, (i, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        last = (headings[n + 1][0] - 1) if n + 1 < len(headings) else len(lines) - 1
        sections.append((i, last, " > ".join(t for _, t in stack), True))

    chunks: list[ChunkSpec] = []
    for first, last, label, has_heading in sections:
        block, start = _trim_blank_edges(lines[first : last + 1], first + 1)
        body = block[1:] if has_heading else block
        if not any(line.strip() for line in body):  # a heading with nothing under it
            continue
        chunks += _windows_as_chunks(block, start, "doc", label, None, max_chars)
    return chunks
