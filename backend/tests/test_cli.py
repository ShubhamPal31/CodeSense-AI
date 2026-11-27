import pytest

from app.cli import main


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_bytes(b"a = 1\n")
    return root


def test_scan_prints_summary(repo, capsys) -> None:
    assert main(["scan", str(repo)]) == 0
    assert "1 added, 0 changed, 0 removed, 0 unchanged" in capsys.readouterr().out


def test_second_scan_reports_unchanged(repo, capsys) -> None:
    main(["scan", str(repo)])
    capsys.readouterr()
    assert main(["scan", str(repo)]) == 0
    assert "0 added, 0 changed, 0 removed, 1 unchanged" in capsys.readouterr().out


def test_missing_path_returns_error_code(tmp_path, capsys) -> None:
    assert main(["scan", str(tmp_path / "nope")]) == 2
    assert "error:" in capsys.readouterr().err
