from textwrap import dedent

from app.parsing.parser import parse
from app.parsing.symbols import ExtractedSymbol, extract_symbols, module_name_from_path


def extract(src: str, module: str = "m") -> list[ExtractedSymbol]:
    data = dedent(src).lstrip("\n").encode("utf-8")
    return extract_symbols(parse("python", data), data, module)


def by_name(symbols):
    return {s.qualified_name: s for s in symbols}


def test_module_name_from_path() -> None:
    assert module_name_from_path("shop/cart.py") == "shop.cart"
    assert module_name_from_path("src/shop/__init__.py") == "shop"  # src layout: no src. prefix
    assert module_name_from_path("src/shop/cart.py") == "shop.cart"
    assert module_name_from_path("src/__init__.py") == "src"  # a package really named src
    assert module_name_from_path("app/src/tools.py") == "app.src.tools"  # only a leading src
    assert module_name_from_path("main.py") == "main"


def test_function_basic_fields() -> None:
    (f,) = extract(
        """
        def greet(name: str) -> str:
            return name
        """
    )
    assert (f.name, f.qualified_name, f.kind) == ("greet", "m.greet", "function")
    assert (f.start_line, f.end_line) == (1, 2)
    assert f.signature == "def greet(name: str) -> str"
    assert f.docstring is None and f.parent_index is None


def test_class_with_methods_and_parent_links() -> None:
    syms = extract(
        """
        class Cart(Base):
            def add(self, item):
                pass

            async def pay(self):
                pass
        """
    )
    assert [s.qualified_name for s in syms] == ["m.Cart", "m.Cart.add", "m.Cart.pay"]
    assert [s.kind for s in syms] == ["class", "method", "method"]
    assert syms[0].signature == "class Cart(Base)"
    assert syms[1].parent_index == 0 and syms[2].parent_index == 0
    assert syms[2].signature == "async def pay(self)"
    assert (syms[0].start_line, syms[0].end_line) == (1, 6)
    assert (syms[1].start_line, syms[1].end_line) == (2, 3)


def test_nested_function_and_nested_class() -> None:
    syms = by_name(
        extract(
            """
            def outer():
                def inner():
                    pass
                class Local:
                    def m(self):
                        pass
            """
        )
    )
    assert syms["m.outer.inner"].kind == "function"  # function in function is not a method
    assert syms["m.outer.Local"].kind == "class"
    assert syms["m.outer.Local.m"].kind == "method"


def test_decorators_are_included_in_line_range() -> None:
    (f,) = extract(
        """
        import functools

        @functools.cache
        @other
        def cached():
            return 1
        """
    )
    assert f.start_line == 3  # the first decorator, so a citation shows them
    assert f.end_line == 6
    assert f.signature == "def cached()"


def test_docstrings() -> None:
    syms = by_name(
        extract(
            '''
            def one():
                """Short doc."""

            def two():
                """
                Longer doc.

                    indented detail
                """
                return 1

            def three():
                x = 1
                """not a docstring"""

            class C:
                'single quoted'
            '''
        )
    )
    assert syms["m.one"].docstring == "Short doc."
    assert syms["m.two"].docstring == "Longer doc.\n\n    indented detail"
    assert syms["m.three"].docstring is None
    assert syms["m.C"].docstring == "single quoted"


def test_multiline_signature_is_normalised() -> None:
    (f,) = extract(
        """
        def build(
            a: int,
            b: str = "x",
        ) -> dict:
            pass
        """
    )
    assert f.signature == 'def build( a: int, b: str = "x", ) -> dict'
    assert (f.start_line, f.end_line) == (1, 5)


def test_one_liner_definitions() -> None:
    syms = extract("def f(): return 1\nclass A: pass\n")
    assert [s.signature for s in syms] == ["def f()", "class A"]


def test_definitions_inside_if_and_try_blocks() -> None:
    syms = by_name(
        extract(
            """
            try:
                import fast
                def impl(): pass
            except ImportError:
                def impl(): pass

            if True:
                class Conditional:
                    pass
            """
        )
    )
    assert "m.impl" in syms and "m.Conditional" in syms


def test_lines_are_one_based_and_unicode_safe() -> None:
    syms = by_name(
        extract(
            """
            # héllo wörld ✓
            x = "日本語"

            def after_unicode():
                return "ü"
            """
        )
    )
    f = syms["m.after_unicode"]
    assert (f.start_line, f.end_line) == (4, 5)
    assert f.signature == "def after_unicode()"


def test_syntax_error_file_still_yields_valid_symbols() -> None:
    syms = by_name(
        extract(
            """
            def good():
                pass

            def broken(:
                pass

            def also_good():
                pass
            """
        )
    )
    assert {"m.good", "m.also_good"} <= set(syms)


def test_empty_file() -> None:
    assert extract("") == []
