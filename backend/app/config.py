"""Application settings, loaded from environment variables (prefix CODESENSE_) or a .env file.

No secrets live in code. Everything here has a safe local default.
"""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODESENSE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")  # SQLite DB, Chroma store, cloned repos
    log_level: str = "INFO"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    # nomic-embed-text must be told whether text is a stored document or a search question.
    # Other models want other prefixes (or none): change these together with the model.
    embedding_document_prefix: str = "search_document: "
    embedding_query_prefix: str = "search_query: "
    embedding_batch_size: int = 16  # chunks per request to Ollama
    embedding_num_ctx: int = 4096  # context window asked of Ollama for embedding; 0 = its default
    ollama_timeout_seconds: float = 120.0  # generous: the first request loads the model

    # Answer generation (ADR 0002): any OpenAI-compatible chat endpoint. The defaults point at
    # Groq's free tier. For local Ollama use base URL http://localhost:11434/v1 and no key.
    # Model names change over time: pick one from the provider's current free-tier list.
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_api_key: SecretStr | None = None  # only ever from the environment or a git-ignored .env
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3  # extra attempts after rate limits (429), 5xx and timeouts
    llm_temperature: float = 0.1  # low: we want faithful answers, not creative ones
    llm_max_answer_tokens: int = 800
    # How much retrieved code goes into one prompt. Free tiers limit tokens per minute, and a
    # smaller prompt is also faster and more focused. About 4 characters make a token.
    qa_max_context_chars: int = 12000
    qa_max_sources: int = 8
    # The HTTP API may only index folders inside these (a JSON list of paths in the environment).
    # Empty means the API refuses every folder until one is listed. The command line is not limited.
    api_allowed_roots: list[Path] = []


def get_settings() -> Settings:
    return Settings()
