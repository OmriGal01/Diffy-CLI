"""Unit tests for diffy.editing.whole_file using a mocked LLM client."""

import json
from pathlib import Path
from typing import Any

import pytest

from diffy.providers.llm import ModelResponse
from diffy.editing.whole_file import (
    WholeFileParseError,
    apply_whole_file_request,
    parse_whole_file_response,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError


class FakeChatClient:
    """Mock LLM client that records messages and returns canned replies."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.recorded_calls: list[tuple[list[dict[str, Any]], str | None]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse:
        self.recorded_calls.append((messages, model))
        content = self._replies.pop(0)
        return ModelResponse(
            content=content,
            model=model or "openai/gpt-4o-mini",
            prompt_tokens=20,
            completion_tokens=40,
            total_tokens=60,
            cost_usd=0.0001,
            elapsed_seconds=0.25,
        )


def test_parse_plain_and_fenced_json() -> None:
    payload = {"filename": "app.py", "content": "print(1)\n", "summary": "Initial app"}

    plain_edit = parse_whole_file_response(json.dumps(payload))
    assert plain_edit.filename == "app.py"
    assert plain_edit.content == "print(1)\n"
    assert plain_edit.summary == "Initial app"

    fenced_edit = parse_whole_file_response(f"```json\n{json.dumps(payload)}\n```")
    assert fenced_edit == plain_edit


def test_parse_rejects_invalid_responses() -> None:
    with pytest.raises(WholeFileParseError):
        parse_whole_file_response("Just some plain text without JSON.")

    with pytest.raises(WholeFileParseError):
        parse_whole_file_response(json.dumps({"filename": "   ", "content": "x = 1"}))

    with pytest.raises(WholeFileParseError):
        parse_whole_file_response(json.dumps({"filename": "a.py"}))

    with pytest.raises(WholeFileParseError):
        parse_whole_file_response(json.dumps({"filename": "a.py", "content": 123}))

    with pytest.raises(WholeFileParseError):
        parse_whole_file_response(json.dumps({"filename": "a.py", "content": "x = 1", "summary": 42}))


def test_create_and_followup_whole_file_flow(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    first_reply = json.dumps(
        {
            "filename": "calc.py",
            "content": "def add(a, b):\n    return a + b\n",
            "summary": "Created calc.py with add()",
        }
    )
    second_reply = json.dumps(
        {
            "filename": "calc.py",
            "content": "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n",
            "summary": "Added mul() to calc.py",
        }
    )
    fake_llm = FakeChatClient([first_reply, second_reply])

    first_result = apply_whole_file_request(
        workspace=workspace,
        llm=fake_llm,
        user_request="Create a calculator with add(a, b).",
        model="openai/gpt-4o-mini",
    )
    assert first_result.filename == "calc.py"
    assert workspace.read_file("calc.py") == "def add(a, b):\n    return a + b\n"

    second_result = apply_whole_file_request(
        workspace=workspace,
        llm=fake_llm,
        user_request="Add a mul(a, b) function.",
        model="openai/gpt-4o-mini",
    )
    assert second_result.filename == "calc.py"
    assert "def mul(a, b):" in workspace.read_file("calc.py")

    # Verify the follow-up prompt included the current file contents on disk.
    second_messages, _ = fake_llm.recorded_calls[1]
    assert "def add(a, b):" in second_messages[1]["content"]


def test_model_cannot_escape_workspace_via_filename(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    malicious_reply = json.dumps(
        {
            "filename": "../escaped.py",
            "content": "print('oops')\n",
            "summary": "Escaped",
        }
    )
    fake_llm = FakeChatClient([malicious_reply])

    with pytest.raises(WorkspaceBoundaryError):
        apply_whole_file_request(
            workspace=workspace,
            llm=fake_llm,
            user_request="Write a file.",
        )

    assert not (tmp_path.parent / "escaped.py").exists()
