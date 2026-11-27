"""Application settings, loaded from environment variables (prefix CODESENSE_) or a .env file.

No secrets live in code. Everything here has a safe local default.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODESENSE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")  # SQLite DB, Chroma store, cloned repos
    log_level: str = "INFO"
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5-coder:3b"  # small default for a 16 GB CPU-only demo
    embedding_model: str = "nomic-embed-text"


def get_settings() -> Settings:
    return Settings()
