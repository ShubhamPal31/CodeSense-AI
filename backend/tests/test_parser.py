import pytest

from app.parsing.parser import UnsupportedLanguageError, is_supported, parse


def test_parses_function_into_tree() -> None:
    tree = parse("python", b"def greet(name):\n    return name\n")
    root = tree.root_node
    assert root.type == "module"
    assert not root.has_error
    func = root.children[0]
    assert func.type == "function_definition"
    assert func.child_by_field_name("name").text == b"greet"
    assert func.start_point.row == 0  # rows are 0-based; we add 1 when storing lines


def test_syntax_error_still_returns_usable_tree() -> None:
    tree = parse("python", b"def ok():\n    pass\n\ndef broken(:\n    pass\n")
    assert tree.root_node.has_error
    names = [
        n.child_by_field_name("name").text
        for n in tree.root_node.children
        if n.type == "function_definition"
    ]
    assert b"ok" in names


def test_unsupported_language_raises() -> None:
    with pytest.raises(UnsupportedLanguageError):
        parse("cobol", b"")


def test_is_supported() -> None:
    assert is_supported("python")
    assert not is_supported("cobol")
