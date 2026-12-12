from textwrap import dedent

from app.parsing.imports import ExtractedImport as Imp
from app.parsing.imports import ModuleIndex, extract_imports
from app.parsing.parser import parse


def extract(src: str) -> list[Imp]:
    data = dedent(src).lstrip("\n").encode("utf-8")
    return extract_imports(parse("python", data), data)


# ---------- extraction ----------


def test_plain_and_aliased_imports() -> None:
    assert extract("import os\nimport a.b as ab\nimport x, y as z\n") == [
        Imp("os", None, None, 0, 1),
        Imp("a.b", None, "ab", 0, 2),
        Imp("x", None, None, 0, 3),
        Imp("y", None, "z", 0, 3),
    ]


def test_from_imports() -> None:
    assert extract("from a.b import c\nfrom a import d as e, f\n") == [
        Imp("a.b", "c", None, 0, 1),
        Imp("a", "d", "e", 0, 2),
        Imp("a", "f", None, 0, 2),
    ]


def test_relative_import_extraction() -> None:
    assert extract("from . import x\nfrom .a import y\nfrom ..b.c import z as w\n") == [
        Imp("", "x", None, 1, 1),
        Imp("a", "y", None, 1, 2),
        Imp("b.c", "z", "w", 2, 3),
    ]


def test_wildcard_import() -> None:
    assert extract("from a import *\n") == [Imp("a", "*", None, 0, 1)]


def test_parenthesised_multiline_import() -> None:
    got = extract("from a import (\n    b,\n    c as d,\n)\n")
    assert got == [Imp("a", "b", None, 0, 1), Imp("a", "c", "d", 0, 1)]


def test_nested_and_conditional_imports_are_found() -> None:
    got = extract(
        """
        from typing import TYPE_CHECKING
        if TYPE_CHECKING:
            import heavy
        try:
            import fast
        except ImportError:
            fast = None
        def f():
            import lazy
        """
    )
    assert [i.module for i in got] == ["typing", "heavy", "fast", "lazy"]
    assert got[3].line == 9


def test_future_import_ignored_and_empty_file() -> None:
    assert extract("from __future__ import annotations\n") == []
    assert extract("") == []


# ---------- resolution ----------

PATHS = [
    "shop/__init__.py",
    "shop/cart.py",
    "shop/auth/__init__.py",
    "shop/auth/login.py",
    "shop/utils.py",
    "main.py",
    "README.md",
]


def resolve(importer: str, module: str, name: str | None = None, level: int = 0, paths=PATHS):
    return ModuleIndex(paths).resolve(importer, module, name, level)


def test_absolute_import_of_module_and_package() -> None:
    assert resolve("main.py", "shop.cart") == "shop/cart.py"
    assert resolve("main.py", "shop.auth") == "shop/auth/__init__.py"
    assert resolve("main.py", "shop") == "shop/__init__.py"


def test_plain_import_falls_back_to_parent_package() -> None:
    assert resolve("main.py", "shop.cart.Thing") == "shop/cart.py"


def test_from_import_prefers_submodule_then_module() -> None:
    assert resolve("main.py", "shop.auth", "login", 0) == "shop/auth/login.py"
    assert resolve("main.py", "shop.cart", "Cart", 0) == "shop/cart.py"  # a name, not a module
    assert resolve("main.py", "shop", "*", 0) == "shop/__init__.py"


def test_stdlib_and_third_party_are_unresolved() -> None:
    assert resolve("main.py", "os") is None
    assert resolve("main.py", "numpy.linalg", "norm", 0) is None
    assert resolve("main.py", "shopify") is None  # not a prefix match of 'shop'


def test_relative_imports() -> None:
    assert resolve("shop/cart.py", "utils", "slug", 1) == "shop/utils.py"
    assert resolve("shop/auth/login.py", "cart", "Cart", 2) == "shop/cart.py"
    assert resolve("shop/auth/login.py", "", "utils", 2) == "shop/utils.py"
    assert resolve("shop/auth/login.py", "", "something", 1) == "shop/auth/__init__.py"  # name may live in the package
    assert resolve("shop/cart.py", "", "auth", 1) == "shop/auth/__init__.py"


def test_relative_import_above_repo_root_is_unresolved() -> None:
    assert resolve("main.py", "x", "y", 3) is None
    assert resolve("shop/cart.py", "x", "y", 5) is None


def test_import_never_resolves_to_the_importing_file() -> None:
    assert resolve("shop/auth/__init__.py", "", "nothing", 1) is None


def test_src_layout_resolves_by_unique_suffix() -> None:
    paths = ["src/shop/__init__.py", "src/shop/cart.py", "tests/test_cart.py"]
    assert resolve("tests/test_cart.py", "shop.cart", "Cart", 0, paths) == "src/shop/cart.py"


def test_nearest_to_root_wins_over_a_deeply_buried_namesake() -> None:
    paths = [
        "src/flask/__init__.py",
        "tests/apps/cli/inner/flask.py",  # a fixture that merely shares the name
        "tests/test_x.py",
    ]
    assert resolve("tests/test_x.py", "flask", None, 0, paths) == "src/flask/__init__.py"
    assert resolve("tests/test_x.py", "flask", "Flask", 0, paths) == "src/flask/__init__.py"


def test_a_project_module_named_like_the_stdlib_does_not_capture_stdlib_imports() -> None:
    """`import logging` in a project that has app/core/logging.py means the standard library."""
    paths = ["app/core/logging.py", "app/core/paths.py", "app/service.py"]
    assert resolve("app/service.py", "logging", None, 0, paths) is None
    assert resolve("app/service.py", "logging", "getLogger", 0, paths) is None
    assert resolve("app/service.py", "json", None, 0, ["app/utils/json.py", "app/service.py"]) is None


def test_the_project_module_itself_is_still_reachable() -> None:
    paths = ["app/core/logging.py", "app/service.py", "app/core/__init__.py"]
    assert resolve("app/service.py", "app.core.logging", None, 0, paths) == "app/core/logging.py"
    assert resolve("app/service.py", "core.logging", None, 0, paths) == "app/core/logging.py"  # src-style
    assert resolve("app/core/other.py", "logging", None, 1, paths) == "app/core/logging.py"  # relative


def test_a_stdlib_named_file_at_the_repository_root_still_shadows_the_stdlib() -> None:
    assert resolve("main.py", "logging", None, 0, ["logging.py", "main.py"]) == "logging.py"


def test_src_layout_still_works_for_non_stdlib_names_even_with_a_stdlib_sibling() -> None:
    paths = ["src/flask/__init__.py", "src/flask/logging.py", "tests/test_x.py"]
    assert resolve("tests/test_x.py", "flask", None, 0, paths) == "src/flask/__init__.py"
    assert resolve("tests/test_x.py", "flask.logging", None, 0, paths) == "src/flask/logging.py"
    assert resolve("tests/test_x.py", "logging", None, 0, paths) is None


def test_equally_near_namesakes_stay_ambiguous() -> None:
    paths = ["pkg/util.py", "lib/util.py", "main.py"]
    assert resolve("main.py", "util", None, 0, paths) is None


def test_in_a_src_layout_src_is_the_import_root_so_its_file_is_exact() -> None:
    # `import util` with src/util.py present means src/util.py: src is where packages live
    paths = ["src/util.py", "lib/util.py", "main.py"]
    assert resolve("main.py", "util", None, 0, paths) == "src/util.py"


def test_namesakes_both_deep_stay_ambiguous() -> None:
    paths = ["a/b/util.py", "c/d/e/util.py", "main.py"]  # nearest skips 2 directories: no guess
    assert resolve("main.py", "util", None, 0, paths) is None


def test_ambiguous_suffix_is_unresolved() -> None:
    paths = ["a/util.py", "b/util.py", "main.py"]
    assert resolve("main.py", "util", None, 0, paths) is None


def test_package_preferred_over_module_with_same_name() -> None:
    paths = ["pkg.py", "pkg/__init__.py", "main.py"]
    assert resolve("main.py", "pkg", None, 0, paths) == "pkg/__init__.py"


# --- relative imports in a src layout (module names drop the leading src/) ----------------

SRC_PATHS = [
    "src/shop/__init__.py",
    "src/shop/cart.py",
    "src/shop/utils.py",
    "src/shop/auth/__init__.py",
    "src/shop/auth/login.py",
    "src/top.py",
    "src/other.py",
]


def test_relative_imports_work_inside_a_src_layout() -> None:
    assert resolve("src/shop/cart.py", "utils", "slug", 1, SRC_PATHS) == "src/shop/utils.py"
    assert resolve("src/shop/auth/login.py", "cart", "Cart", 2, SRC_PATHS) == "src/shop/cart.py"
    assert resolve("src/shop/cart.py", "", "auth", 1, SRC_PATHS) == "src/shop/auth/__init__.py"


def test_a_package_init_can_import_its_own_modules_relatively() -> None:
    """The Flask case: `from .helpers import url_for` written in src/flask/__init__.py."""
    assert resolve("src/shop/__init__.py", "cart", "Cart", 1, SRC_PATHS) == "src/shop/cart.py"
    assert resolve("src/shop/__init__.py", "", "cart", 1, SRC_PATHS) == "src/shop/cart.py"


def test_a_module_directly_in_src_resolves_its_siblings() -> None:
    assert resolve("src/top.py", "other", "f", 1, SRC_PATHS) == "src/other.py"


def test_a_relative_import_cannot_climb_out_of_the_src_root() -> None:
    assert resolve("src/shop/cart.py", "x", "y", 3, SRC_PATHS) is None
    assert resolve("src/top.py", "x", "y", 2, SRC_PATHS) is None
