"""Configuration and environment loading for Diffy."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SUGGESTED_MODELS: tuple[str, ...] = (
    "openai/gpt-4o-mini",
    "anthropic/claude-3.5-haiku",
    "google/gemini-2.5-flash",
    "deepseek/deepseek-chat",
)

DEFAULT_MODEL = SUGGESTED_MODELS[0]


class ConfigError(RuntimeError):
    """Raised when required Diffy configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Runtime settings for Diffy.

    The API key is excluded from repr() so it cannot leak into logs or tracebacks.
    """

    openrouter_api_key: str = field(repr=False)
    openrouter_base_url: str = OPENROUTER_BASE_URL
    default_model: str = DEFAULT_MODEL


def load_settings(env_file: Path | None = None) -> Settings:
    """Load Diffy settings from environment variables (and an optional .env file).

    Existing environment variables always take precedence over values in .env.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        # Check current working directory and parent directories for a .env file.
        load_dotenv(override=False)

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "OPENROUTER_API_KEY is not set. "
            "Set it in your environment or copy .env.example to .env and add your key."
        )

    base_url = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL).strip() or OPENROUTER_BASE_URL
    default_model = os.getenv("DIFFY_DEFAULT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    return Settings(
        openrouter_api_key=api_key,
        openrouter_base_url=base_url,
        default_model=default_model,
    )
