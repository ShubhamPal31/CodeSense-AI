import os
import subprocess
from pathlib import Path

import pytest

from app.config import Settings

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def clean_environment(tmp_path, monkeypatch):
    """No real .env or CODESENSE_* variable on the developer's machine may leak into a test."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("CODESENSE_"):
            monkeypatch.delenv(name)


def test_llm_defaults_point_at_groq_with_no_key() -> None:
    s = Settings()
    assert s.llm_base_url == "https://api.groq.com/openai/v1"
    assert s.llm_api_key is None
    assert s.llm_max_retries >= 1 and s.llm_timeout_seconds > 0
    assert 0 <= s.llm_temperature <= 0.3  # faithful, not creative


def test_llm_settings_come_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_LLM_API_KEY", "gsk_test_value")
    monkeypatch.setenv("CODESENSE_LLM_MODEL", "some-model")
    monkeypatch.setenv("CODESENSE_LLM_BASE_URL", "http://localhost:11434/v1")
    s = Settings()
    assert s.llm_api_key is not None and s.llm_api_key.get_secret_value() == "gsk_test_value"
    assert (s.llm_model, s.llm_base_url) == ("some-model", "http://localhost:11434/v1")


def test_llm_settings_can_come_from_a_dotenv_file(tmp_path) -> None:
    (tmp_path / ".env").write_text("CODESENSE_LLM_API_KEY=from_dotenv\n", encoding="utf-8")
    assert Settings().llm_api_key.get_secret_value() == "from_dotenv"


def test_the_key_never_shows_up_when_settings_are_printed_or_logged(monkeypatch) -> None:
    monkeypatch.setenv("CODESENSE_LLM_API_KEY", "gsk_super_secret")
    s = Settings()
    for text in (repr(s), str(s), s.model_dump_json(), str(s.model_dump())):
        assert "gsk_super_secret" not in text


def test_example_env_file_holds_no_key() -> None:
    lines = (ROOT / "backend" / ".env.example").read_text(encoding="utf-8").splitlines()
    key_lines = [ln for ln in lines if ln.startswith("CODESENSE_LLM_API_KEY")]
    assert key_lines == ["CODESENSE_LLM_API_KEY="]


def git_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=ROOT, capture_output=True, check=False
    )
    return result.returncode == 0


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout")
def test_real_env_files_are_git_ignored_but_the_example_is_not() -> None:
    assert git_ignored("backend/.env")
    assert git_ignored("backend/.env.local")
    assert not git_ignored("backend/.env.example")


def test_the_answer_limit_leaves_room_for_a_reasoning_models_hidden_thinking() -> None:
    # 800 tokens cut off real answers from gpt-oss-120b, whose reasoning counts against the limit
    assert Settings().llm_max_answer_tokens >= 2000
