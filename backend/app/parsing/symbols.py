"""Extract functions, classes and methods from a Python syntax tree.

Pure functions: tree in, plain dataclasses out. Nothing here touches the database.
"""

import ast
import inspect
from dataclasses import dataclass
from pathlib import PurePosixPath

from tree_sitter import Node, Tree


@dataclass(frozen=True)
class ExtractedSymbol:
    name: str
    qualified_name: str  # module + enclosing scopes, e.g. 'shop.cart.Cart.add'
    kind: str  # function | class | method
    start_line: int  # 1-based, inclusive; includes decorators
    end_line: int
    signature: str  # e.g. 'def add(self, item: Item) -> None'
    docstring: str | None
    parent_index: int | None  # index of the enclosing symbol in the returned list


def module_name_from_path(path: str) -> str:
    """'src/shop/cart.py' -> 'shop.cart'; 'shop/__init__.py' -> 'shop'.

    A leading 'src' folder is the "src layout" (the package sits inside it), so it is not part
    of the import name. A file named exactly 'src/__init__.py' keeps its name."""
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if len(parts) > 1 and parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts)


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _signature(defn: Node, body: Node, source: bytes) -> str:
    header = source[defn.start_byte : body.start_byte].decode("utf-8", errors="replace")
    return " ".join(header.split()).rstrip(":").rstrip()


def _docstring(body: Node, source: bytes) -> str | None:
    first = next((c for c in body.named_children if c.type != "comment"), None)
    if first is None or first.type != "expression_statement" or not first.named_children:
        return None
    literal = first.named_children[0]
    if literal.type != "string":
        return None
    try:
        value = ast.literal_eval(_text(literal, source))
    except (ValueError, SyntaxError):
        return None
    return inspect.cleandoc(value) if isinstance(value, str) else None


def extract_symbols(tree: Tree, source: bytes, module: str) -> list[ExtractedSymbol]:
    """Return every function/class/method in source order (a parent precedes its children)."""
    out: list[ExtractedSymbol] = []

    def add(defn: Node, span: Node, parent_index: int | None, in_class: bool, prefix: str) -> None:
        name_node = defn.child_by_field_name("name")
        body = defn.child_by_field_name("body")
        if name_node is None or body is None:  # damaged code: skip rather than guess
            return
        name = _text(name_node, source)
        is_class = defn.type == "class_definition"
        kind = "class" if is_class else ("method" if in_class else "function")
        qualified = f"{prefix}.{name}" if prefix else name
        index = len(out)
        out.append(
            ExtractedSymbol(
                name=name,
                qualified_name=qualified,
                kind=kind,
                start_line=span.start_point.row + 1,  # tree-sitter rows are 0-based
                end_line=span.end_point.row + 1,
                signature=_signature(defn, body, source),
                docstring=_docstring(body, source),
                parent_index=parent_index,
            )
        )
        visit(body, index, is_class, qualified)

    def visit(node: Node, parent_index: int | None, in_class: bool, prefix: str) -> None:
        for child in node.children:
            if child.type == "decorated_definition":
                defn = child.child_by_field_name("definition")
                if defn is not None:
                    add(defn, child, parent_index, in_class, prefix)  # span covers decorators
            elif child.type in ("function_definition", "class_definition"):
                add(child, child, parent_index, in_class, prefix)
            else:
                # Definitions can sit inside if/try/with blocks, so keep looking.
                visit(child, parent_index, in_class, prefix)

    visit(tree.root_node, None, False, module)
    return out
