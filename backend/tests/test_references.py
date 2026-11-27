from textwrap import dedent

from app.parsing.parser import parse
from app.parsing.references import ExtractedReference as Ref
from app.parsing.references import extract_references
from app.parsing.symbols import extract_symbols


def refs(src: str) -> list[tuple[str | None, str, str, int]]:
    """(enclosing qualified name, to_name, kind, line) for each reference."""
    data = dedent(src).lstrip("\n").encode("utf-8")
    tree = parse("python", data)
    syms = extract_symbols(tree, data, "m")
    out = []
    for r in extract_references(tree, data, syms):
        owner = syms[r.from_symbol_index].qualified_name if r.from_symbol_index is not None else None
        out.append((owner, r.to_name, r.kind, r.line))
    return sorted(out, key=lambda t: (t[3], t[1]))


def test_calls_are_attributed_to_enclosing_symbol() -> None:
    got = refs(
        """
        setup()

        def run():
            helper()
            return util.compute(1)

        class Svc:
            def go(self):
                self.save()
        """
    )
    assert got == [
        (None, "setup", "call", 1),
        ("m.run", "helper", "call", 4),
        ("m.run", "util.compute", "call", 5),
        ("m.Svc.go", "self.save", "call", 9),
    ]


def test_nested_calls_in_arguments() -> None:
    got = refs("def f():\n    outer(inner(1), key=third())\n")
    assert {g[1] for g in got} == {"outer", "inner", "third"}


def test_call_on_expression_result_keeps_only_method_name() -> None:
    got = refs("def f():\n    make().run()\n    a.b().c()\n")
    names = {g[1] for g in got}
    assert {"make", ".run", "a.b", ".c"} <= names


def test_super_calls_are_marked() -> None:
    got = refs(
        """
        class A(B):
            def m(self):
                super().m()
                super(A, self).other()
        """
    )
    names = {g[1] for g in got}
    assert {"super().m", "super().other"} <= names
    assert not any(n.startswith(".") for n in names)


def test_uncallable_names_are_skipped() -> None:
    assert refs("def f():\n    handlers[0]()\n    (lambda: 1)()\n    f()()\n") == [
        ("m.f", "f", "call", 4)
    ]


def test_line_of_a_chained_multiline_call_is_the_method_name_line() -> None:
    got = refs(
        """
        def f(q):
            return (
                q.filter(1)
                 .order(2)
            )
        """
    )
    assert ("m.f", ".order", "call", 4) in got
    assert ("m.f", "q.filter", "call", 3) in got


def test_inheritance() -> None:
    got = refs(
        """
        class A(Base, mixins.Extra, Generic[T], metaclass=Meta):
            pass
        """
    )
    assert got == [
        ("m.A", "Base", "inherit", 1),
        ("m.A", "Generic", "inherit", 1),
        ("m.A", "mixins.Extra", "inherit", 1),
    ]


def test_decorators() -> None:
    got = refs(
        """
        @cache
        @app.route("/x")
        def view():
            pass
        """
    )
    assert ("m.view", "cache", "decorate", 1) in got
    assert ("m.view", "app.route", "call", 2) in got


def test_calls_in_comprehensions_and_lambdas_belong_to_enclosing_function() -> None:
    got = refs("def f(xs):\n    return [g(x) for x in xs] + list(map(lambda y: h(y), xs))\n")
    assert {("m.f", "g"), ("m.f", "h")} <= {(g[0], g[1]) for g in got}


def test_syntax_error_file_still_yields_references() -> None:
    got = refs("def ok():\n    good()\n\ndef broken(:\n    pass\n")
    assert ("m.ok", "good", "call", 2) in got


def test_empty_file() -> None:
    assert refs("") == []


def test_dataclass_shape() -> None:
    assert Ref(None, "x", "call", 1).from_symbol_index is None
