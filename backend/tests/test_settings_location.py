"""The database and backend/.env are found no matter which folder a command is run from."""

from pathlib import Path

import pytest

from app import config
from app.config import BACKEND_DIR, Settings, env_file_candidates, get_settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    import os

    for name in list(os.environ):
        if name.startswith("CODESENSE_"):
            monkeypatch.delenv(name)


def test_the_default_data_folder_is_inside_backend_not_the_current_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert Settings().data_dir == BACKEND_DIR / "data"
    assert (BACKEND_DIR / "pyproject.toml").is_file()  # backend/ really is the project folder


def test_the_data_folder_can_still_be_overridden(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "elsewhere"))
    assert Settings().data_dir == tmp_path / "elsewhere"


def test_backend_env_is_read_from_any_folder(tmp_path, monkeypatch) -> None:
    pinned = tmp_path / "backend_home" / ".env"
    pinned.parent.mkdir()
    pinned.write_text("CODESENSE_LLM_API_KEY=from_backend_env\n", encoding="utf-8")
    monkeypatch.setattr(config, "BACKEND_ENV_FILE", pinned)

    run_from = tmp_path / "somewhere_else"
    run_from.mkdir()
    monkeypatch.chdir(run_from)  # no .env here
    assert get_settings().llm_api_key.get_secret_value() == "from_backend_env"


def test_an_env_file_in_the_current_folder_overrides_backend_env(tmp_path, monkeypatch) -> None:
    pinned = tmp_path / "backend_home" / ".env"
    pinned.parent.mkdir()
    pinned.write_text("CODESENSE_LLM_MODEL=from_backend\nCODESENSE_LOG_LEVEL=DEBUG\n", encoding="utf-8")
    monkeypatch.setattr(config, "BACKEND_ENV_FILE", pinned)
    local = tmp_path / "project"
    local.mkdir()
    (local / ".env").write_text("CODESENSE_LLM_MODEL=from_local\n", encoding="utf-8")
    monkeypatch.chdir(local)

    settings = get_settings()
    assert settings.llm_model == "from_local"  # the closer file wins
    assert settings.log_level == "DEBUG"  # untouched settings still come from backend/.env


def test_environment_variables_beat_both_files(tmp_path, monkeypatch) -> None:
    pinned = tmp_path / "pinned.env"
    pinned.write_text("CODESENSE_LLM_MODEL=from_file\n", encoding="utf-8")
    monkeypatch.setattr(config, "BACKEND_ENV_FILE", pinned)
    monkeypatch.setenv("CODESENSE_LLM_MODEL", "from_environment")
    assert get_settings().llm_model == "from_environment"


def test_candidates_are_listed_once_and_weakest_first(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert env_file_candidates() == [config.BACKEND_ENV_FILE, tmp_path / ".env"]
    monkeypatch.setattr(config, "BACKEND_ENV_FILE", tmp_path / ".env")  # running from backend/
    assert env_file_candidates() == [tmp_path / ".env"]  # not listed twice


def test_the_tests_never_see_the_real_backend_env_file() -> None:
    assert config.BACKEND_ENV_FILE != Path(config.BACKEND_DIR) / ".env"
    assert not config.BACKEND_ENV_FILE.exists()


def test_tests_start_in_an_empty_folder_so_a_real_env_file_cannot_leak(tmp_path_factory) -> None:
    here = Path.cwd()
    assert not (here / ".env").exists()
    assert here != BACKEND_DIR  # running pytest from backend/ must not make backend/.env visible
    assert env_file_candidates() == [config.BACKEND_ENV_FILE, here / ".env"]
