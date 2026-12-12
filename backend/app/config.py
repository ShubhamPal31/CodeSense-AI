"""Application settings, loaded from environment variables (prefix CODESENSE_) or a .env file.

No secrets live in code. Everything here has a safe local default.
"""

import json
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The folder that holds pyproject.toml. The database and the main .env file are kept here, so
# every command behaves the same whichever folder it is run from. (If the code is installed
# as a plain package there is no such folder, and both fall back to the current folder.)
BACKEND_DIR = Path(__file__).resolve().parents[1]
_PINNED = (BACKEND_DIR / "pyproject.toml").is_file()
BACKEND_ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODESENSE_", env_file=".env", extra="ignore")

    # SQLite DB and Chroma store. Relative to backend/, not to where you run the command.
    data_dir: Path = BACKEND_DIR / "data" if _PINNED else Path("data")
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
    # Reasoning models (such as gpt-oss) count their hidden thinking against this limit too, so it
    # must leave room for both: 800 cut real answers short. Lower it only for non-reasoning models.
    llm_max_answer_tokens: int = 2500
    # How much retrieved code goes into one prompt. Free tiers limit tokens per minute, and a
    # smaller prompt is also faster and more focused. About 4 characters make a token.
    qa_max_context_chars: int = 12000
    qa_max_sources: int = 8
    # The HTTP API may only index folders inside these: a JSON list of paths, for example
    # ["/Users/you/Desktop/CodeSense-AI"]. Empty means the API refuses every folder. It is read as
    # text and checked only when the API is used, so a bad value never stops the command line.
    api_allowed_roots: str = ""
    # Optional shared secret for the HTTP API. When set, every API call must send it as
    # "Authorization: Bearer <token>". Empty or unset means no check (localhost use only).
    api_token: SecretStr | None = None

    def allowed_roots(self) -> list[Path]:
        raw = self.api_allowed_roots.strip()
        if not raw:
            return []
        try:
            items = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f'CODESENSE_API_ALLOWED_ROOTS must be a JSON list of folders, like ["/path"]: {exc}'
            ) from exc
        if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            raise ValueError('CODESENSE_API_ALLOWED_ROOTS must be a JSON list of folder paths, like ["/path"]')
        return [Path(i) for i in items]


def env_file_candidates() -> list[Path]:
    """The .env files read for settings, weakest first: backend/.env, then a .env in the folder
    you run from (so a local override still works). Environment variables beat both."""
    return list(dict.fromkeys([BACKEND_ENV_FILE, Path.cwd() / ".env"]))


def get_settings() -> Settings:
    return Settings(_env_file=tuple(env_file_candidates()))
