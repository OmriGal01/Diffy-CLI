"""Configuration and environment loading for Diffy."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SUGGESTED_MODELS: tuple[str, ...] = (
    "z-ai/glm-5.3-flash",
    "deepseek/deepseek-v4.1-flash-1017",
    "openai/gpt-5-mini",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.8-flash",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
)

DEFAULT_MODEL = SUGGESTED_MODELS[0]
DEFAULT_MAX_CONTEXT_TOKENS = 12_000
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 12_000
DEFAULT_TEST_COMMAND = "python -m pytest -v --tb=short -o cache_dir=/tmp/pytest_cache"
DEFAULT_TEST_TIMEOUT_SECONDS = 30.0
DEFAULT_SANDBOX_IMAGE = "diffy-test-sandbox:latest"
DEFAULT_EMBEDDING_MODEL = "ibm-granite/granite-embedding-small-english-r2"
DEFAULT_MODEL_CACHE_DIR = Path.home() / ".cache" / "diffy" / "models"


class ConfigError(RuntimeError):
    """Raised when required Diffy configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Runtime settings for Diffy.

    API keys are excluded from repr() so they cannot leak into logs or tracebacks.
    """

    openrouter_api_key: str = field(repr=False)
    openrouter_base_url: str = OPENROUTER_BASE_URL
    default_model: str = DEFAULT_MODEL
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    max_tool_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS
    respan_api_key: str | None = field(default=None, repr=False)
    test_command: str = DEFAULT_TEST_COMMAND
    test_timeout_seconds: float = DEFAULT_TEST_TIMEOUT_SECONDS
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE
    extra_ignores: tuple[str, ...] = ()
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR


def _parse_positive_int(env_name: str, default: int) -> int:
    """Read an optional positive integer environment variable."""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{env_name} must be a positive integer, got: {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{env_name} must be greater than 0, got: {value}")
    return value


def _parse_positive_float(env_name: str, default: float) -> float:
    """Read an optional positive float environment variable."""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{env_name} must be a positive number, got: {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{env_name} must be greater than 0, got: {value}")
    return value


def load_settings(
    env_file: Path | None = None,
    *,
    require_api_key: bool = True,
) -> Settings:
    """Load Diffy settings from environment variables (and an optional .env file).

    Existing environment variables always take precedence over values in .env.
    Pass `require_api_key=False` for purely local commands (such as `search-compare`).
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        # Check current working directory and parent directories for a .env file.
        load_dotenv(override=False)

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if require_api_key and not api_key:
        raise ConfigError(
            "OPENROUTER_API_KEY is not set. "
            "Set it in your environment or copy .env.example to .env and add your key."
        )

    base_url = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL).strip() or OPENROUTER_BASE_URL
    default_model = os.getenv("DIFFY_DEFAULT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    max_context_tokens = _parse_positive_int(
        "DIFFY_MAX_CONTEXT_TOKENS", DEFAULT_MAX_CONTEXT_TOKENS
    )
    max_tool_output_chars = _parse_positive_int(
        "DIFFY_MAX_TOOL_OUTPUT_CHARS", DEFAULT_MAX_TOOL_OUTPUT_CHARS
    )
    respan_api_key = os.getenv("RESPAN_API_KEY", "").strip() or None
    test_command = os.getenv("DIFFY_TEST_COMMAND", DEFAULT_TEST_COMMAND).strip() or DEFAULT_TEST_COMMAND
    test_timeout_seconds = _parse_positive_float(
        "DIFFY_TEST_TIMEOUT", DEFAULT_TEST_TIMEOUT_SECONDS
    )
    sandbox_image = (
        os.getenv("DIFFY_SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE).strip() or DEFAULT_SANDBOX_IMAGE
    )
    raw_extra_ignores = os.getenv("DIFFY_EXTRA_IGNORES", "").strip()
    extra_ignores = tuple(
        item.strip() for item in raw_extra_ignores.split(",") if item.strip()
    )
    embedding_model = (
        os.getenv("DIFFY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )
    raw_model_cache = os.getenv("DIFFY_MODEL_CACHE_DIR", "").strip()
    model_cache_dir = (
        Path(raw_model_cache).expanduser() if raw_model_cache else DEFAULT_MODEL_CACHE_DIR
    )

    return Settings(
        openrouter_api_key=api_key,
        openrouter_base_url=base_url,
        default_model=default_model,
        max_context_tokens=max_context_tokens,
        max_tool_output_chars=max_tool_output_chars,
        respan_api_key=respan_api_key,
        test_command=test_command,
        test_timeout_seconds=test_timeout_seconds,
        sandbox_image=sandbox_image,
        extra_ignores=extra_ignores,
        embedding_model=embedding_model,
        model_cache_dir=model_cache_dir,
    )
