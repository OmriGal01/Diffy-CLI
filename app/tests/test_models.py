"""Unit tests for diffy.providers.models (OpenRouter model catalog validation & CLI selection)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console

from diffy.ui.cli import resolve_valid_model_interactively
from diffy.ui.session import ChatSession
from diffy.providers.models import ModelCatalog, classify_model_api_error
from diffy.workspace import Workspace


def _fake_catalog_payload() -> dict[str, Any]:
    return {
        "data": [
            {
                "id": "z-ai/glm-5.3-flash",
                "name": "GLM 5.3 Flash",
                "supported_parameters": ["tools", "tool_choice", "reasoning"],
            },
            {
                "id": "openai/gpt-5-mini",
                "name": "GPT-5 Mini",
                "supported_parameters": ["tools", "tool_choice", "reasoning"],
            },
            {
                "id": "legacy/text-only-model",
                "name": "Text Only Model",
                "supported_parameters": ["temperature", "max_tokens"],
            },
        ]
    }


def test_catalog_validates_available_tool_capable_and_rejects_bad_models() -> None:
    fetch_count = {"calls": 0}

    def fake_fetch(_url: str) -> dict[str, Any]:
        fetch_count["calls"] += 1
        return _fake_catalog_payload()

    catalog = ModelCatalog(fetcher=fake_fetch)

    ok_res = catalog.validate("openai/gpt-5-mini", require_tools=True)
    assert ok_res.ok is True
    assert ok_res.info is not None
    assert ok_res.info.supports_tools is True
    assert ok_res.info.supports_reasoning is True

    missing_res = catalog.validate("does/not-exist", require_tools=True)
    assert missing_res.ok is False
    assert "unavailable" in (missing_res.reason or "").lower()

    no_tools_res = catalog.validate("legacy/text-only-model", require_tools=True)
    assert no_tools_res.ok is False
    assert "tool calling" in (no_tools_res.reason or "").lower()

    # Allowed when tools are not required (e.g. whole-file/diff modes).
    no_tools_ok = catalog.validate("legacy/text-only-model", require_tools=False)
    assert no_tools_ok.ok is True

    # Catalog payload was cached after the first fetch.
    assert fetch_count["calls"] == 1


def test_catalog_falls_back_gracefully_when_offline() -> None:
    def failing_fetch(_url: str) -> dict[str, Any]:
        raise OSError("network offline")

    catalog = ModelCatalog(fetcher=failing_fetch)
    res = catalog.validate("openai/gpt-5-mini", require_tools=True)
    assert res.ok is True
    assert res.catalog_checked is False
    assert "Could not verify" in (res.reason or "")


def test_interactive_model_reselection_and_slash_model_rejection(tmp_path: Path) -> None:
    catalog = ModelCatalog(fetcher=lambda _url: _fake_catalog_payload())
    console = Console(record=True, width=120)

    # First choice lacks tools, second doesn't exist, third is valid.
    choices = iter(["does/not-exist", "openai/gpt-5-mini"])
    selected = resolve_valid_model_interactively(
        initial_model="legacy/text-only-model",
        catalog=catalog,
        console=console,
        require_tools=True,
        input_fn=lambda _prompt: next(choices),
    )
    assert selected == "openai/gpt-5-mini"
    rendered = console.export_text()
    assert "does not support native tool calling" in rendered
    assert "unavailable on OpenRouter" in rendered

    # Inside ChatSession, /model rejects non-tool models and keeps the current active model.
    workspace = Workspace(tmp_path)
    session_console = Console(record=True, width=120)
    session = ChatSession(
        workspace=workspace,
        llm=object(),  # type: ignore[arg-type]
        model="z-ai/glm-5.3-flash",
        mode="agent",
        console=session_console,
        model_catalog=catalog,
    )
    assert session.handle_command("/model legacy/text-only-model") is True
    assert session.model == "z-ai/glm-5.3-flash"
    assert "Cannot switch to legacy/text-only-model" in session_console.export_text()


def test_classify_model_api_error_identifies_tool_and_availability_errors() -> None:
    tool_err = RuntimeError("Error code: 404 - No endpoints found that support tool use")
    assert "does not support tool calling" in (classify_model_api_error("foo/bar", tool_err) or "")

    missing_err = RuntimeError("Error code: 400 - foo/bar is not a valid model ID")
    assert "unavailable" in (classify_model_api_error("foo/bar", missing_err) or "")
