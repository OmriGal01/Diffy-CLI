"""Unit tests for diffy.agent (tool-calling loop, call limit, and auto-compaction)."""

import json
from pathlib import Path
from typing import Any

from diffy.agent import AGENT_SYSTEM_PROMPT, run_agent_turn
from diffy.context import ContextManager
from diffy.llm import ModelResponse, ToolCall
from diffy.tools import build_default_tool_registry
from diffy.workspace import Workspace


class FakeToolChatClient:
    """Mock LLM client returning a scripted sequence of tool calls and final replies."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.recorded_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        self.recorded_messages.append(list(messages))
        return self._responses.pop(0)


def test_agent_loop_reads_file_applies_diff_and_completes(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "def add(a, b):\n    return a - b\n")
    tools = build_default_tool_registry(workspace, auto_approve=True)
    context = ContextManager(system_prompt=AGENT_SYSTEM_PROMPT)

    diff_text = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )

    fake_llm = FakeToolChatClient(
        [
            ModelResponse(
                content="",
                model="google/gemini-2.5-flash",
                prompt_tokens=40,
                completion_tokens=15,
                total_tokens=55,
                cost_usd=0.0001,
                elapsed_seconds=0.3,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="read_file",
                        arguments_json=json.dumps({"path": "calc.py"}),
                    ),
                ),
            ),
            ModelResponse(
                content="",
                model="google/gemini-2.5-flash",
                prompt_tokens=80,
                completion_tokens=30,
                total_tokens=110,
                cost_usd=0.0002,
                elapsed_seconds=0.4,
                tool_calls=(
                    ToolCall(
                        id="call_2",
                        name="apply_diff",
                        arguments_json=json.dumps({"diff": diff_text}),
                    ),
                ),
            ),
            ModelResponse(
                content="Fixed add() in calc.py to return a + b.",
                model="google/gemini-2.5-flash",
                prompt_tokens=100,
                completion_tokens=12,
                total_tokens=112,
                cost_usd=0.0001,
                elapsed_seconds=0.2,
            ),
        ]
    )

    result = run_agent_turn(
        user_request="Fix add() in calc.py.",
        llm=fake_llm,
        tools=tools,
        context=context,
        model="google/gemini-2.5-flash",
        max_model_calls=5,
    )

    assert result.stop_reason == "completed"
    assert result.calls_made == 3
    assert result.max_model_calls == 5
    assert result.tool_calls_executed == 2
    assert result.total_output_tokens == 57
    assert "Fixed add()" in result.final_reply
    assert workspace.read_file("calc.py") == "def add(a, b):\n    return a + b\n"

    # Verify tool results were sent back with their exact matching tool_call_ids.
    third_call_messages = fake_llm.recorded_messages[2]
    tool_messages = [m for m in third_call_messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_1", "call_2"]


def test_agent_loop_enforces_model_call_limit(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "x = 1\n")
    tools = build_default_tool_registry(workspace, auto_approve=True)
    context = ContextManager(system_prompt=AGENT_SYSTEM_PROMPT)

    endless_read = ModelResponse(
        content="",
        model="google/gemini-2.5-flash",
        prompt_tokens=20,
        completion_tokens=10,
        total_tokens=30,
        cost_usd=0.00005,
        elapsed_seconds=0.1,
        tool_calls=(
            ToolCall(
                id="call_loop",
                name="read_file",
                arguments_json=json.dumps({"path": "calc.py"}),
            ),
        ),
    )

    fake_llm = FakeToolChatClient([endless_read, endless_read])

    result = run_agent_turn(
        user_request="Keep reading calc.py",
        llm=fake_llm,
        tools=tools,
        context=context,
        model="google/gemini-2.5-flash",
        max_model_calls=2,
    )

    assert result.stop_reason == "model_call_limit_reached"
    assert result.calls_made == 2
    assert result.max_model_calls == 2
    assert result.tool_calls_executed == 2
    assert "limit (2)" in result.final_reply
