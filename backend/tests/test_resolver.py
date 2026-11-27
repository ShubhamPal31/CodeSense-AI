"""Resolver tests run the real extractors over small in-memory repos (no database)."""

from dataclasses import dataclass
from textwrap import dedent

import pytest

from app.parsing.imports import ModuleIndex, extract_imports
from app.parsing.parser import parse
from app.parsing.references import extract_references
from app.parsing.resolver import SymbolInfo, build_bindings, make_resolver
from app.parsing.symbols import extract_symbols, module_name_from_path


@dataclass(frozen=True)
class Row:
    file: str
    owner: str | None  # qualified name of the enclosing symbol
    to_name: str
    kind: str
    target: str | None  # qualified name of the resolved symbol
    confidence: str


def analyse(files: dict[str, str]) -> list[Row]:
    index = ModuleIndex(files)
    infos: list[SymbolInfo] = []
    qual: dict[int, str] = {}
    parsed = {}
    next_id = 1
    for path, src in files.items():
        data = dedent(src).lstrip("\n").encode()
        tree = parse("python", data)
        syms = extract_symbols(tree, data, module_name_from_path(path))
        ids = [next_id + i for i in range(len(syms))]
        next_id += len(syms)
        for s, sid in zip(syms, ids, strict=True):
            parent = ids[s.parent_index] if s.parent_index is not None else None
            infos.append(SymbolInfo(sid, path, s.name, s.kind, parent))
            qual[sid] = s.qualified_name
        parsed[path] = (tree, data, syms, ids)

    bindings = {
        p: build_bindings(p, extract_imports(t, d), index) for p, (t, d, _s, _i) in parsed.items()
    }
    extracted = []  # (path, from_id, reference)
    for path, (tree, data, syms, ids) in parsed.items():
        for r in extract_references(tree, data, syms):
            from_id = ids[r.from_symbol_index] if r.from_symbol_index is not None else None
            extracted.append((path, from_id, r))

    inherits = [(p, fid, r.to_name) for p, fid, r in extracted if r.kind == "inherit"]
    resolver = make_resolver(infos, bindings, inherits)
    rows = []
    for path, from_id, r in extracted:
        target, conf = resolver.resolve(path, from_id, r.to_name)
        rows.append(Row(path, qual.get(from_id), r.to_name, r.kind, qual.get(target), conf))
    return rows


def find(rows: list[Row], to_name: str, owner: str | None = "*", file: str | None = None) -> Row:
    hits = [
        r
        for r in rows
        if r.to_name == to_name
        and (owner == "*" or r.owner == owner)
        and (file is None or r.file == file)
    ]
    assert len(hits) == 1, f"expected one reference to {to_name!r}, got {hits}"
    return hits[0]


REPO = {
    "shop/__init__.py": "",
    "shop/cart.py": """
        class Base:
            def validate(self, item): ...

        class Cart(Base):
            def add(self, item):
                self.check(item)
                self.validate(item)
                helper(item)
                self.unknown_thing()

            def check(self, item): ...

            @staticmethod
            def create():
                return Cart()

        def helper(x):
            def inner(): ...
            inner()
            return x
        """,
    "shop/auth/__init__.py": "",
    "shop/auth/login.py": """
        import os
        import json
        from shop.cart import Cart, helper
        from shop import cart
        from .session import start

        def login(user):
            c = Cart()
            Cart.create()
            cart.helper(1)
            cart.Cart.create()
            helper(2)
            start(user)
            os.getcwd()
            json.dumps({})
            c.add(1)
            print(user)
            local()

        def local(): ...
        """,
    "shop/auth/session.py": """
        def start(user): ...
        """,
}


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    return analyse(REPO)


def test_self_method_in_same_class_is_high(rows) -> None:
    r = find(rows, "self.check", "shop.cart.Cart.add")
    assert (r.target, r.confidence) == ("shop.cart.Cart.check", "high")


def test_inherited_self_method_is_found_through_the_base_class(rows) -> None:
    r = find(rows, "self.validate", "shop.cart.Cart.add")
    assert (r.target, r.confidence) == ("shop.cart.Base.validate", "high")


def test_self_method_that_exists_nowhere_is_unresolved(rows) -> None:
    r = find(rows, "self.unknown_thing")
    assert (r.target, r.confidence) == (None, "unresolved")


def test_bare_call_to_function_in_same_file_is_high(rows) -> None:
    r = find(rows, "helper", "shop.cart.Cart.add")
    assert (r.target, r.confidence) == ("shop.cart.helper", "high")
    r = find(rows, "local", "shop.auth.login.login")
    assert (r.target, r.confidence) == ("shop.auth.login.local", "high")


def test_nested_function_call_resolves_to_the_inner_one(rows) -> None:
    r = find(rows, "inner", "shop.cart.helper")
    assert (r.target, r.confidence) == ("shop.cart.helper.inner", "high")


def test_constructor_call_resolves_to_class(rows) -> None:
    assert find(rows, "Cart", "shop.cart.Cart.create").target == "shop.cart.Cart"
    r = find(rows, "Cart", "shop.auth.login.login")
    assert (r.target, r.confidence) == ("shop.cart.Cart", "high")


def test_from_import_name_resolves_through_the_import(rows) -> None:
    r = find(rows, "helper", "shop.auth.login.login")
    assert (r.target, r.confidence) == ("shop.cart.helper", "high")


def test_relative_import_resolves(rows) -> None:
    r = find(rows, "start")
    assert (r.target, r.confidence) == ("shop.auth.session.start", "high")


def test_module_attribute_call_resolves(rows) -> None:
    r = find(rows, "cart.helper")
    assert (r.target, r.confidence) == ("shop.cart.helper", "high")


def test_module_class_method_chain_resolves(rows) -> None:
    r = find(rows, "cart.Cart.create")
    assert (r.target, r.confidence) == ("shop.cart.Cart.create", "high")


def test_class_attribute_call_resolves_to_method(rows) -> None:
    r = find(rows, "Cart.create")
    assert (r.target, r.confidence) == ("shop.cart.Cart.create", "high")


def test_stdlib_and_builtin_calls_are_unresolved(rows) -> None:
    for name in ("os.getcwd", "json.dumps", "print"):
        r = find(rows, name)
        assert (r.target, r.confidence) == (None, "unresolved"), name


def test_unknown_receiver_with_unique_method_name_is_low(rows) -> None:
    r = find(rows, "c.add")
    assert (r.target, r.confidence) == ("shop.cart.Cart.add", "low")


def test_inheritance_reference_resolves_to_base_class(rows) -> None:
    r = find(rows, "Base")
    assert (r.kind, r.target, r.confidence) == ("inherit", "shop.cart.Base", "high")


INHERIT_REPO = {
    "base.py": """
        class Root:
            def setup(self): ...
            @staticmethod
            def make(): ...

        class Mid(Root):
            def run(self): ...
        """,
    "child.py": """
        from base import Mid
        import click

        class Leaf(Mid):
            def setup(self):
                super().setup()
                self.run()

            def go(self):
                Leaf.make()
                super().run()
                super().missing()

        class Cmd(click.Group):
            def list_commands(self, ctx):
                return super().list_commands(ctx)

        def not_in_a_class():
            super().anything()
        """,
}


@pytest.fixture(scope="module")
def inherit_rows() -> list[Row]:
    return analyse(INHERIT_REPO)


def test_super_call_walks_up_to_a_grandparent(inherit_rows) -> None:
    r = find(inherit_rows, "super().setup")
    assert (r.target, r.confidence) == ("base.Root.setup", "high")


def test_super_call_to_direct_parent(inherit_rows) -> None:
    r = find(inherit_rows, "super().run")
    assert (r.target, r.confidence) == ("base.Mid.run", "high")


def test_self_call_finds_method_inherited_from_repo_base(inherit_rows) -> None:
    r = find(inherit_rows, "self.run")
    assert (r.target, r.confidence) == ("base.Mid.run", "high")


def test_class_attribute_call_finds_inherited_static_method(inherit_rows) -> None:
    r = find(inherit_rows, "Leaf.make")
    assert (r.target, r.confidence) == ("base.Root.make", "high")


def test_super_call_to_library_parent_is_unresolved_not_a_self_link(inherit_rows) -> None:
    r = find(inherit_rows, "super().list_commands")
    assert (r.target, r.confidence) == (None, "unresolved")


def test_super_call_to_a_method_no_parent_has_is_unresolved(inherit_rows) -> None:
    assert find(inherit_rows, "super().missing").confidence == "unresolved"


def test_super_outside_a_class_is_unresolved(inherit_rows) -> None:
    assert find(inherit_rows, "super().anything").confidence == "unresolved"


def test_inheritance_cycle_does_not_hang() -> None:
    rows = analyse(
        {
            "cyc.py": (
                "class A(B):\n    def m(self):\n        self.x()\n        super().y()\n\n"
                "class B(A):\n    pass\n"
            )
        }
    )
    assert find(rows, "self.x").confidence == "unresolved"
    assert find(rows, "super().y").confidence == "unresolved"


def test_third_party_import_never_matches_same_named_repo_symbol() -> None:
    rows = analyse(
        {
            "app.py": "from requests import get\n\ndef run():\n    get()\n",
            "other.py": "def get(): ...\n",
        }
    )
    r = find(rows, "get", "app.run")
    assert (r.target, r.confidence) == (None, "unresolved")


def test_unique_global_name_without_import_is_medium() -> None:
    rows = analyse(
        {"a.py": "def run():\n    shared()\n", "b.py": "def shared(): ...\n"}
    )
    r = find(rows, "shared")
    assert (r.target, r.confidence) == ("b.shared", "medium")


def test_ambiguous_global_name_is_unresolved() -> None:
    rows = analyse(
        {
            "a.py": "def run():\n    shared()\n",
            "b.py": "def shared(): ...\n",
            "c.py": "def shared(): ...\n",
        }
    )
    assert find(rows, "shared").confidence == "unresolved"


REEXPORT_REPO = {
    "pkg/__init__.py": "from .core import Engine, run as run\nfrom . import util\n",
    "pkg/core.py": "class Engine:\n    def start(self): ...\n\ndef run(): ...\n",
    "pkg/util.py": "def helper(): ...\n",
    "top/__init__.py": "from .mid import Thing\n",
    "top/mid/__init__.py": "from .impl import Thing\n",
    "top/mid/impl.py": "class Thing: ...\n",
    "star/__init__.py": "from .core import *\n",
    "star/core.py": "def only_here(): ...\n",
    "app.py": (
        "import pkg\n"
        "from pkg import Engine, run\n"
        "from top import Thing\n"
        "from star import only_here\n"
        "\n"
        "def main():\n"
        "    pkg.Engine()\n"
        "    pkg.run()\n"
        "    pkg.util.helper()\n"
        "    pkg.Engine.start\n"
        "    Engine()\n"
        "    run()\n"
        "    Thing()\n"
        "    only_here()\n"
    ),
}


@pytest.fixture(scope="module")
def reexport_rows() -> list[Row]:
    return analyse(REEXPORT_REPO)


@pytest.mark.parametrize(
    ("to_name", "target"),
    [
        ("pkg.Engine", "pkg.core.Engine"),  # module attribute that the package re-exports
        ("pkg.run", "pkg.core.run"),  # `import x as x` style re-export
        ("pkg.util.helper", "pkg.util.helper"),  # a submodule re-exported by the package
        ("Engine", "pkg.core.Engine"),  # `from pkg import Engine`
        ("run", "pkg.core.run"),
        ("Thing", "top.mid.impl.Thing"),  # two hops through two __init__ files
    ],
)
def test_reexports_are_followed_to_the_definition(reexport_rows, to_name, target) -> None:
    r = find(reexport_rows, to_name, "app.main")
    assert (r.target, r.confidence) == (target, "high")


def test_star_import_reexport_is_medium(reexport_rows) -> None:
    # `from .core import *` binds no names we can see, so only a unique repo-wide match is left
    r = find(reexport_rows, "only_here", "app.main")
    assert (r.target, r.confidence) == ("star.core.only_here", "medium")


def test_reexport_import_cycle_does_not_hang() -> None:
    rows = analyse(
        {
            "c1.py": "from c2 import X\n",
            "c2.py": "from c1 import X\n",
            "app.py": "from c1 import X\n\ndef go():\n    X()\n",
        }
    )
    assert find(rows, "X", "app.go").confidence == "unresolved"


def test_aliased_import_is_resolved_by_alias() -> None:
    rows = analyse(
        {
            "util.py": "def slug(): ...\n",
            "main.py": "from util import slug as s\nimport util as u\n\ndef go():\n    s()\n    u.slug()\n",
        }
    )
    assert find(rows, "s").target == "util.slug"
    assert find(rows, "u.slug").target == "util.slug"
