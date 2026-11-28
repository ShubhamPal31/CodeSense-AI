import itertools
from pathlib import Path
from textwrap import dedent

from app.indexing.chunker import MAX_CHUNK_CHARS, ChunkSpec, chunk_file, embedding_text
from app.parsing.parser import parse
from app.parsing.symbols import extract_symbols, module_name_from_path


def chunk(src: str, path: str = "m.py", language: str = "python", **kw) -> list[ChunkSpec]:
    data = dedent(src).lstrip("\n").encode("utf-8")
    symbols = []
    if language == "python":
        symbols = extract_symbols(parse("python", data), data, module_name_from_path(path))
    return chunk_file(path, language, data, symbols, **kw)


def summary(chunks: list[ChunkSpec]) -> list[tuple]:
    return [(c.kind, c.label, c.start_line, c.end_line) for c in chunks]


# ---------------------------------------------------------------- python


def test_function_and_module_chunks() -> None:
    chunks = chunk(
        """
        import os

        def greet(name):
            return name
        """
    )
    assert summary(chunks) == [("module", "m.py", 1, 1), ("function", "m.greet", 3, 4)]
    assert chunks[0].text == "import os"
    assert chunks[1].text == "def greet(name):\n    return name"
    assert chunks[1].symbol_index == 0 and chunks[0].symbol_index is None


CART = '''
class Cart:
    """A cart."""
    limit = 10

    def add(self, item):
        """Add an item.

        More.
        """
        self.items.append(item)

    @staticmethod
    def create():
        return Cart()
'''


def test_class_is_a_summary_and_methods_have_their_own_chunks() -> None:
    chunks = chunk(CART)
    assert summary(chunks) == [
        ("class", "m.Cart", 1, 14),
        ("method", "m.Cart.add", 5, 10),
        ("method", "m.Cart.create", 12, 14),  # starts at the decorator
    ]
    cls = chunks[0]
    assert cls.text == (
        "class Cart:\n"
        '    """A cart."""\n'
        "    limit = 10\n"
        "\n"
        "    def add(self, item):\n"
        '        """Add an item."""\n'
        "        ...\n"
        "\n"
        "    def create():\n"
        "        ..."
    )
    assert "self.items.append" not in cls.text  # method bodies live in their own chunks
    assert chunks[2].text == "    @staticmethod\n    def create():\n        return Cart()"


def test_nested_function_has_no_chunk_of_its_own() -> None:
    chunks = chunk(
        """
        def outer():
            def inner():
                return 1
            class Local:
                def m(self): ...
            return inner()
        """
    )
    assert [c.label for c in chunks] == ["m.outer"]
    assert "def inner" in chunks[0].text and "def m(self)" in chunks[0].text


def test_module_level_runs_between_symbols_become_module_chunks() -> None:
    chunks = chunk(
        '''
        """Doc."""
        import os

        X = 1

        def f():
            pass

        Y = 2


        if __name__ == "__main__":
            f()
        '''
    )
    assert summary(chunks) == [
        ("module", "m.py", 1, 4),
        ("function", "m.f", 6, 7),
        ("module", "m.py", 9, 13),
    ]
    assert chunks[2].text == 'Y = 2\n\n\nif __name__ == "__main__":\n    f()'


def test_file_with_no_symbols_is_all_module_code() -> None:
    chunks = chunk("import a\nimport b\n", path="pkg/__init__.py")
    assert summary(chunks) == [("module", "pkg/__init__.py", 1, 2)]


def test_empty_and_blank_files_have_no_chunks() -> None:
    assert chunk("") == []
    assert chunk("\n\n   \n") == []


def test_long_function_is_split_into_contiguous_parts() -> None:
    body = "".join(f"    x{i} = {i}\n" for i in range(30))
    src = "def big():\n" + body
    chunks = chunk(src, max_chars=100)
    assert len(chunks) > 3
    assert {c.kind for c in chunks} == {"part"}
    assert {c.label for c in chunks} == {"m.big"} and {c.symbol_index for c in chunks} == {0}
    assert all(len(c.text) <= 100 for c in chunks)
    for earlier, later in itertools.pairwise(chunks):
        assert later.start_line == earlier.end_line + 1  # nothing lost or repeated
    assert "\n".join(c.text for c in chunks) == src.rstrip("\n")


def test_single_overlong_line_is_cut_but_not_lost() -> None:
    line = "x = '" + "a" * 250 + "'"
    chunks = chunk(line + "\n", max_chars=100)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 100 and (c.start_line, c.end_line) == (1, 1) for c in chunks)
    assert "".join(c.text for c in chunks) == line


def test_huge_class_summary_is_truncated() -> None:
    src = "class Big:\n" + "".join(f"    a{i} = {i}\n" for i in range(60))
    (cls,) = chunk(src, max_chars=100)
    assert cls.text.endswith("... (truncated)")
    assert len(cls.text) <= 100 + len("\n... (truncated)")
    assert (cls.start_line, cls.end_line) == (1, 61)  # still cites the whole class


def test_windows_line_endings_do_not_shift_line_numbers() -> None:
    data = b"import os\r\n\r\ndef f():\r\n    return 1\r\n"
    syms = extract_symbols(parse("python", data), data, "m")
    chunks = chunk_file("m.py", "python", data, syms)
    assert summary(chunks) == [("module", "m.py", 1, 1), ("function", "m.f", 3, 4)]
    assert chunks[1].text == "def f():\n    return 1"


# ---------------------------------------------------------------- markdown / other


def test_markdown_sections_follow_the_heading_hierarchy() -> None:
    doc = (
        "Intro text.\n\n# Title\n\nWelcome.\n\n"
        "## Install\n\n```bash\n# not a heading\npip install x\n```\n\n"
        "## Usage\n\n### Empty\n\n## Tail\ntext"
    )
    chunks = chunk(doc, path="README.md", language="markdown")
    assert summary(chunks) == [
        ("doc", "README.md", 1, 1),
        ("doc", "Title", 3, 5),
        ("doc", "Title > Install", 7, 12),
        ("doc", "Title > Tail", 18, 19),  # headings with nothing under them are skipped
    ]
    assert "pip install x" in chunks[2].text


def test_markdown_without_headings_is_one_chunk() -> None:
    chunks = chunk("just some notes\nmore notes\n", path="NOTES.md", language="markdown")
    assert summary(chunks) == [("doc", "NOTES.md", 1, 2)]


def test_other_languages_are_cut_into_plain_windows() -> None:
    src = "".join(f"const v{i} = {i};\n" for i in range(10))
    chunks = chunk(src, path="app.ts", language="typescript", max_chars=60)
    assert len(chunks) > 1 and {c.kind for c in chunks} == {"module"}
    assert {c.label for c in chunks} == {"app.ts"}
    assert "\n".join(c.text for c in chunks) == src.rstrip("\n")


# ---------------------------------------------------------------- small contracts


def test_embedding_text_adds_the_location_header() -> None:
    c = ChunkSpec("function", "m.f", 3, 4, "def f(): ...")
    assert embedding_text("a/b.py", c) == "a/b.py:3-4 | m.f (function)\ndef f(): ..."


def test_text_hash_follows_the_text() -> None:
    a = ChunkSpec("function", "m.f", 1, 1, "same")
    b = ChunkSpec("method", "other", 9, 9, "same")
    assert a.text_hash == b.text_hash
    assert a.text_hash != ChunkSpec("function", "m.f", 1, 1, "different").text_hash


def test_chunks_come_out_in_source_order() -> None:
    chunks = chunk(CART + "\nZ = 1\n")
    assert [c.start_line for c in chunks] == sorted(c.start_line for c in chunks)


# ---------------------------------------------------------------- real code


def test_every_non_blank_line_of_this_projects_source_is_covered() -> None:
    """Run the chunker on the app's own files at the normal and at a tiny size limit: no line
    of code may fall between chunks, and no chunk may be empty, backwards or too big."""
    app_dir = Path(__file__).resolve().parents[1] / "app"
    files = sorted(app_dir.rglob("*.py"))
    assert len(files) > 20

    problems: list[str] = []
    for limit in (MAX_CHUNK_CHARS, 500):
        for file in files:
            data = file.read_bytes()
            symbols = extract_symbols(parse("python", data), data, "m")
            chunks = chunk_file(file.name, "python", data, symbols, max_chars=limit)
            lines = data.decode().split("\n")
            lines = lines[:-1] if lines and lines[-1] == "" else lines

            covered = set()
            for c in chunks:
                if not (1 <= c.start_line <= c.end_line <= len(lines)) or not c.text.strip():
                    problems.append(f"{file.name}: bad chunk {c.kind} {c.label} {c.start_line}")
                if len(c.text) > limit + 20:  # class summaries may add a truncation marker
                    problems.append(f"{file.name}: chunk {c.label} has {len(c.text)} chars")
                covered.update(range(c.start_line, c.end_line + 1))
            missing = [n for n, text in enumerate(lines, 1) if text.strip() and n not in covered]
            if missing:
                problems.append(f"{file.name} (limit {limit}): uncovered lines {missing[:5]}")
    assert not problems, "\n".join(problems[:10])
