"""Unit tests for diffy.config."""

from pathlib import Path

import pytest

from diffy.config import ConfigError, DEFAULT_MODEL, OPENROUTER_BASE_URL, load_settings


def test_load_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret-123")
    monkeypatch.delenv("DIFFY_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    settings = load_settings(env_file=tmp_path / "nonexistent.env")

    assert settings.openrouter_api_key == "sk-or-test-secret-123"
    assert settings.openrouter_base_url == OPENROUTER_BASE_URL
    assert settings.default_model == DEFAULT_MODEL


def test_load_settings_missing_key_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        load_settings(env_file=tmp_path / "nonexistent.env")


def test_load_settings_from_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("DIFFY_DEFAULT_MODEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=sk-or-from-file\nDIFFY_DEFAULT_MODEL=google/gemini-2.5-flash\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)

    assert settings.openrouter_api_key == "sk-or-from-file"
    assert settings.default_model == "google/gemini-2.5-flash"


def test_settings_repr_hides_api_key() -> None:
    secret = "sk-or-super-secret-value"
    respan_secret = "respan-super-secret-value"
    from diffy.config import Settings

    settings = Settings(openrouter_api_key=secret, respan_api_key=respan_secret)

    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert respan_secret not in repr(settings)
    assert respan_secret not in str(settings)


def test_load_settings_parses_context_caps_and_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("DIFFY_MAX_CONTEXT_TOKENS", "6000")
    monkeypatch.setenv("DIFFY_MAX_TOOL_OUTPUT_CHARS", "4000")
    monkeypatch.setenv("DIFFY_EXTRA_IGNORES", "data, *.log , tmp_exports")
    monkeypatch.setenv("DIFFY_EMBEDDING_MODEL", "custom/code-embed")
    monkeypatch.setenv("DIFFY_MODEL_CACHE_DIR", str(tmp_path / "models"))

    settings = load_settings(env_file=tmp_path / "nonexistent.env")
    assert settings.max_context_tokens == 6000
    assert settings.max_tool_output_chars == 4000
    assert settings.extra_ignores == ("data", "*.log", "tmp_exports")
    assert settings.embedding_model == "custom/code-embed"
    assert settings.model_cache_dir == tmp_path / "models"

    monkeypatch.setenv("DIFFY_MAX_CONTEXT_TOKENS", "-10")
    with pytest.raises(ConfigError, match="DIFFY_MAX_CONTEXT_TOKENS"):
        load_settings(env_file=tmp_path / "nonexistent.env")


def test_load_settings_allows_missing_api_key_when_not_required(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("DIFFY_DEFAULT_MODEL", raising=False)

    settings = load_settings(
        env_file=tmp_path / "nonexistent.env",
        require_api_key=False,
    )
    assert settings.openrouter_api_key == ""
    assert settings.default_model == DEFAULT_MODEL
