"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the FastAPI service and benchmark CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for the Ollama REST API.",
    )
    default_model: str = Field(
        default="llama3.2:3b-instruct-q4_K_M",
        description="Default Ollama model tag for extraction requests.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum self-correction retries after initial attempt.",
    )
    timeout: float = Field(
        default=120.0,
        gt=0,
        description="HTTP request timeout in seconds for Ollama calls.",
    )
    num_ctx: int = Field(
        default=4096,
        ge=512,
        description="Context window length passed to Ollama for all runs.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
