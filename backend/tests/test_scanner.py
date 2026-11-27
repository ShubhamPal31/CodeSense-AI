import hashlib

import pytest

from app.ingestion.scanner import ScanLimitError, scan_repository


def _write(root, rel, content="x = 1\n"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    # write exact bytes: write_text would turn \n into \r\n on Windows
    p.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def _paths(files):
    return [f.path for f in files]


def test_finds_supported_files_with_language(tmp_path) -> None:
    _write(tmp_path, "app/main.py")
    _write(tmp_path, "web/ui.tsx")
    _write(tmp_path, "README.md", "# hi\n")
    _write(tmp_path, "logo.png", b"\x89PNG\r\n")
    _write(tmp_path, "notes.txt", "plain")
    files = {f.path: f for f in scan_repository(tmp_path)}
    assert set(files) == {"app/main.py", "web/ui.tsx", "README.md"}
    assert files["app/main.py"].language == "python"
    assert files["web/ui.tsx"].language == "typescript"


def test_hash_size_and_line_count(tmp_path) -> None:
    content = "a = 1\nb = 2\nc = 3"  # no trailing newline -> 3 lines
    _write(tmp_path, "m.py", content)
    (f,) = scan_repository(tmp_path)
    assert f.content_hash == hashlib.sha256(content.encode()).hexdigest()
    assert f.size == len(content)
    assert f.line_count == 3


def test_trailing_newline_does_not_add_a_line(tmp_path) -> None:
    _write(tmp_path, "m.py", "a = 1\nb = 2\n")
    (f,) = scan_repository(tmp_path)
    assert f.line_count == 2


def test_empty_file_has_zero_lines(tmp_path) -> None:
    _write(tmp_path, "empty.py", "")
    (f,) = scan_repository(tmp_path)
    assert f.line_count == 0


def test_ignored_directories_and_files_skipped(tmp_path) -> None:
    _write(tmp_path, "keep.py")
    _write(tmp_path, "node_modules/lib/x.js")
    _write(tmp_path, ".git/hooks/pre.py")
    _write(tmp_path, ".venv/lib/y.py")
    _write(tmp_path, "static/app.min.js")
    _write(tmp_path, "poetry.lock")
    assert _paths(scan_repository(tmp_path)) == ["keep.py"]


def test_root_gitignore_respected(tmp_path) -> None:
    _write(tmp_path, ".gitignore", "generated/\n*.tmp.py\nsecret.py\n")
    _write(tmp_path, "keep.py")
    _write(tmp_path, "generated/out.py")
    _write(tmp_path, "scratch.tmp.py")
    _write(tmp_path, "secret.py")
    assert _paths(scan_repository(tmp_path)) == ["keep.py"]


def test_binary_content_in_code_file_skipped(tmp_path) -> None:
    _write(tmp_path, "good.py")
    _write(tmp_path, "weird.py", b"abc\x00\x01\x02")
    assert _paths(scan_repository(tmp_path)) == ["good.py"]


def test_oversized_file_skipped(tmp_path) -> None:
    _write(tmp_path, "small.py", "x = 1\n")
    _write(tmp_path, "big.py", "x = 1\n" * 1000)
    assert _paths(scan_repository(tmp_path, max_file_size=100)) == ["small.py"]


def test_file_limit_raises(tmp_path) -> None:
    for i in range(5):
        _write(tmp_path, f"f{i}.py")
    with pytest.raises(ScanLimitError):
        scan_repository(tmp_path, max_files=3)


def test_results_are_sorted_and_deterministic(tmp_path) -> None:
    for name in ["b.py", "a.py", "sub/c.py"]:
        _write(tmp_path, name)
    assert _paths(scan_repository(tmp_path)) == ["a.py", "b.py", "sub/c.py"]


def test_symlink_pointing_outside_root_skipped(tmp_path) -> None:
    repo = tmp_path / "repo"
    _write(repo, "ok.py")
    _write(tmp_path, "outside.py", "secret = 1\n")
    try:
        (repo / "leak.py").symlink_to(tmp_path / "outside.py")
    except OSError:
        pytest.skip("symlinks not permitted on this system")
    assert _paths(scan_repository(repo)) == ["ok.py"]
