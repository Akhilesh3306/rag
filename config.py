"""
Configuration module for the productivity-mcp system.

Loads all required environment variables using pydantic-settings BaseSettings.
Raises ConfigurationError on missing required variables.
"""

from __future__ import annotations

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigurationError(RuntimeError):
    """Raised when required configuration variables are missing or invalid."""


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    # Required credentials — no defaults, must be provided
    ANTHROPIC_API_KEY: str
    TELEGRAM_BOT_TOKEN: str
    TELEGRAM_CHAT_ID: str

    # Optional settings with sensible defaults
    CHROMA_PERSIST_DIR: str = "./chroma_data"
    DB_PATH: str = "./productivity.db"
    LOG_PATH: str = "./logs/app.log"
    DEFAULT_MODE: str = "plan"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @field_validator("ANTHROPIC_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", mode="before")
    @classmethod
    def _require_non_empty(cls, value: str, info) -> str:
        """Ensure required string fields are non-empty after stripping whitespace."""
        if not value or not str(value).strip():
            raise ValueError(
                f"{info.field_name} must not be empty. "
                "Please set it in your environment or .env file."
            )
        return value

    @field_validator("DEFAULT_MODE", mode="before")
    @classmethod
    def _validate_default_mode(cls, value: str) -> str:
        """Ensure DEFAULT_MODE is one of the valid working modes."""
        valid_modes = {"focus", "plan", "review"}
        if value not in valid_modes:
            raise ValueError(
                f"DEFAULT_MODE must be one of {valid_modes}, got '{value}'."
            )
        return value


def _load_settings() -> Settings:
    """Load settings and convert pydantic ValidationError to ConfigurationError."""
    try:
        return Settings()
    except Exception as exc:
        # Catch pydantic ValidationError (and any other startup error) and
        # re-raise as ConfigurationError so callers get a consistent type.
        missing_fields: list[str] = []
        if hasattr(exc, "errors"):
            for error in exc.errors():
                loc = ".".join(str(l) for l in error.get("loc", []))
                msg = error.get("msg", "")
                missing_fields.append(f"{loc}: {msg}")
        detail = "; ".join(missing_fields) if missing_fields else str(exc)
        raise ConfigurationError(
            f"Configuration error — cannot start the application. {detail}"
        ) from exc


# Module-level singleton — imported by all other modules.
# Raises ConfigurationError at import time if required vars are absent.
settings = _load_settings()
