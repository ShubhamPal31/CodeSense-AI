import pytest

from app.cli import main


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_bytes(b"def a():\n    b()\n\ndef b(): ...\n")
    return root


def test_scan_prints_file_and_analysis_summary(repo, capsys) -> None:
    assert main(["scan", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "1 added, 0 changed, 0 removed, 0 unchanged" in out
    assert "Analysis: 1 parsed, 0 unchanged, 0 failed; 2 symbols" in out


def test_second_scan_reports_unchanged(repo, capsys) -> None:
    main(["scan", str(repo)])
    capsys.readouterr()
    assert main(["scan", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "0 added, 0 changed, 0 removed, 1 unchanged" in out
    assert "Analysis: 0 parsed, 1 unchanged" in out


def test_missing_path_returns_error_code(tmp_path, capsys) -> None:
    assert main(["scan", str(tmp_path / "nope")]) == 2
    assert "error:" in capsys.readouterr().err


def test_symbols_lists_what_was_found(repo, capsys) -> None:
    main(["scan", str(repo)])
    capsys.readouterr()
    assert main(["symbols", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "a.py:1-2  function a.a" in out
    assert "a.py:4-4  function a.b" in out


def test_symbols_before_scan_is_an_error(repo, capsys) -> None:
    assert main(["symbols", str(repo)]) == 2
    assert "run `scan` first" in capsys.readouterr().err
