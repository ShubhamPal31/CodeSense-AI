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
    # nomic-embed-text must be told whether text is a stored document or a search question.
    # Other models want other prefixes (or none): change these together with the model.
    embedding_document_prefix: str = "search_document: "
    embedding_query_prefix: str = "search_query: "
    embedding_batch_size: int = 16  # chunks per request to Ollama
    embedding_num_ctx: int = 4096  # context window asked of Ollama for embedding; 0 = its default
    ollama_timeout_seconds: float = 120.0  # generous: the first request loads the model


def get_settings() -> Settings:
    return Settings()
