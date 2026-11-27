"""Extract call, inheritance and decorator references from a Python syntax tree.

This only records *what the code says* (`self.save`, `os.path.join`, `Cart`); linking those
names to actual symbols is done separately in `resolver.py`.

Known limits: a function passed around as a value (`map(fn, xs)`, `target=worker`) is not
a call and is not recorded. A decorator's own line is attributed to the decorated symbol.
"""

from dataclasses import dataclass

from tree_sitter import Node, Tree

from app.parsing.symbols import ExtractedSymbol


@dataclass(frozen=True)
class ExtractedReference:
    from_symbol_index: int | None  # index into the extract_symbols() list; None = module level
    # as written: 'foo', 'self.save', 'os.path.join'; '.save' = receiver is an expression;
    # 'super().save' = call through the parent class
    to_name: str
    kind: str  # call | inherit | decorate
    line: int  # 1-based


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _dotted(node: Node, source: bytes) -> str | None:
    """'a.b.c' if the node is a plain name or attribute chain of names, else None."""
    if node.type == "identifier":
        return _text(node, source)
    if node.type == "attribute":
        obj = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        left = _dotted(obj, source) if obj is not None else None
        if left is not None and attr is not None:
            return f"{left}.{_text(attr, source)}"
    return None


def _is_super_call(node: Node | None, source: bytes) -> bool:
    if node is None or node.type != "call":
        return False
    func = node.child_by_field_name("function")
    return func is not None and func.type == "identifier" and _text(func, source) == "super"


def _callee(func: Node, source: bytes) -> tuple[str, int] | None:
    """(name, line) for the thing being called, or None if it can't be named."""
    if func.type == "identifier":
        return _text(func, source), func.start_point.row + 1
    if func.type == "attribute":
        attr = func.child_by_field_name("attribute")
        if attr is None:
            return None
        dotted = _dotted(func, source)
        if dotted is not None:
            name = dotted
        elif _is_super_call(func.child_by_field_name("object"), source):
            name = "super()." + _text(attr, source)  # resolved through the enclosing class's bases
        else:
            name = "." + _text(attr, source)  # `make().run()`: receiver is an expression
        return name, attr.start_point.row + 1  # the line of the name, right for chained calls
    return None  # f()(), handlers[k](), (lambda: 1)()


def _owner_by_line(symbols: list[ExtractedSymbol], last_line: int) -> list[int | None]:
    """For each line, the index of the innermost symbol covering it (parents paint first)."""
    owner: list[int | None] = [None] * (last_line + 2)
    for i, sym in enumerate(symbols):
        for line in range(sym.start_line, min(sym.end_line, last_line + 1) + 1):
            owner[line] = i
    return owner


def extract_references(
    tree: Tree, source: bytes, symbols: list[ExtractedSymbol]
) -> list[ExtractedReference]:
    last_line = max(tree.root_node.end_point.row + 1, *(s.end_line for s in symbols), 1)
    owner = _owner_by_line(symbols, last_line)
    out: list[ExtractedReference] = []

    def add(name: str, kind: str, line: int) -> None:
        out.append(ExtractedReference(owner[min(line, last_line + 1)], name, kind, line))

    stack = [tree.root_node]
    while stack:
        node = stack.pop()

        if node.type == "call":
            func = node.child_by_field_name("function")
            callee = _callee(func, source) if func is not None else None
            if callee:
                add(callee[0], "call", callee[1])
        elif node.type == "class_definition":
            bases = node.child_by_field_name("superclasses")
            for base in bases.named_children if bases is not None else []:
                if base.type == "subscript":  # Generic[T] -> Generic
                    base = base.child_by_field_name("value") or base
                name = _dotted(base, source)
                if name:
                    add(name, "inherit", node.start_point.row + 1)
        elif node.type == "decorator":
            expr = node.named_children[0] if node.named_children else None
            name = _dotted(expr, source) if expr is not None else None
            if name:  # `@cache`; `@app.route("/")` is a call and is found as one
                add(name, "decorate", node.start_point.row + 1)

        stack.extend(reversed(node.children))
    return out
