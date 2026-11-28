"""Unit tests for diffy.cli interactive session and slash commands."""

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from diffy.cli import ChatSession
from diffy.config import SUGGESTED_MODELS
from diffy.llm import ModelResponse
from diffy.workspace import Workspace


class FakeChatClient:
    """Mock LLM client for CLI session tests."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.models_used: list[str | None] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse:
        self.models_used.append(model)
        return ModelResponse(
            content=self._replies.pop(0),
            model=model or "openai/gpt-4o-mini",
            prompt_tokens=15,
            completion_tokens=30,
            total_tokens=45,
            cost_usd=0.00005,
            elapsed_seconds=0.12,
        )


def test_chat_session_slash_commands_and_prompt_flow(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    reply = json.dumps(
        {
            "filename": "hello.py",
            "content": "print('hello')\n",
            "summary": "Created hello.py",
        }
    )
    fake_llm = FakeChatClient([reply])
    console = Console(record=True)

    user_inputs = iter(
        [
            "/files",
            "/model 2",
            "Create a hello world script",
            "/files",
            "/unknown",
            "/exit",
        ]
    )

    session = ChatSession(
        workspace=workspace,
        llm=fake_llm,
        model=SUGGESTED_MODELS[0],
        console=console,
        input_fn=lambda _prompt: next(user_inputs),
    )
    session.run()

    output = console.export_text()
    assert "Workspace is empty." in output
    assert f"Switched model to: {SUGGESTED_MODELS[1]}" in output
    assert "Wrote hello.py" in output
    assert "hello.py" in workspace.list_files()
    assert fake_llm.models_used == [SUGGESTED_MODELS[1]]
    assert "Unknown command: /unknown" in output


def test_chat_session_switches_to_custom_model_id(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    fake_llm = FakeChatClient([])
    console = Console(record=True)

    session = ChatSession(
        workspace=workspace,
        llm=fake_llm,
        model=SUGGESTED_MODELS[0],
        console=console,
    )

    assert session.handle_command("/model meta-llama/llama-3.3-70b-instruct") is True
    assert session.model == "meta-llama/llama-3.3-70b-instruct"
    assert session.handle_command("/exit") is False
