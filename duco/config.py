"""Runtime settings, read from the environment and `.env` (never from tracked files)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_prefix="DUCO_", extra="ignore"
    )

    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    model: str = "gpt-5.5"
    reasoning_effort: str | None = None
    """For reasoning models only: "minimal", "low", "medium" or "high"; unset sends none."""
    # Offline mode serves LLM calls from the cache only; tests and CI always run offline.
    offline: bool = False
    llm_cache_dir: Path = REPO_ROOT / ".llm_cache"
    runs_dir: Path = REPO_ROOT / "runs"
    inputs_dir: Path = REPO_ROOT / "inputs"
    letter_pdf: bool = True
    """False skips WeasyPrint entirely: on some machines loading its system libraries crashes
    the interpreter, which no exception handler can catch. Letters are still written as HTML."""


@lru_cache
def get_settings() -> Settings:
    return Settings()
