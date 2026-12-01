"""Unit tests for diffy.runtime.agent (tool-calling loop, call limit, and auto-compaction)."""

import json
from pathlib import Path
from typing import Any

from diffy.runtime.agent import AGENT_SYSTEM_PROMPT, run_agent_turn
from diffy.runtime.context import ContextManager
from diffy.providers.llm import ModelResponse, ToolCall
from diffy.runtime.test_runner import TestFailure, TestRunResult
from diffy.runtime.tools import ToolSessionState, build_default_tool_registry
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


class ScriptedTestRunner:
    """Mock test runner returning a scripted sequence of TestRunResults."""

    def __init__(self, results: list[TestRunResult]) -> None:
        self._results = list(results)
        self.run_count = 0

    def run(self, workspace: Workspace, extra_files=None, on_waiting=None) -> TestRunResult:
        self.run_count += 1
        return self._results.pop(0)


def test_agent_auto_runs_tests_after_edit_and_repairs_failure(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "def add(a, b):\n    return a - b\n")
    workspace.write_file("tests/test_calc.py", "from calc import add\ndef test_add():\n    assert add(2, 3) == 5\n")

    failing_result = TestRunResult(
        command="pytest",
        sandbox="docker",
        timeout_seconds=30.0,
        exit_code=1,
        passed=0,
        failed=1,
        errors=0,
        skipped=0,
        failures=(TestFailure("tests/test_calc.py::test_add", "AssertionError: assert -1 == 5"),),
        raw_output="FAILED tests/test_calc.py::test_add - AssertionError: assert -1 == 5",
    )
    passing_result = TestRunResult(
        command="pytest",
        sandbox="docker",
        timeout_seconds=30.0,
        exit_code=0,
        passed=1,
        failed=0,
        errors=0,
        skipped=0,
        failures=(),
        raw_output="1 passed in 0.05s",
    )

    runner = ScriptedTestRunner([failing_result, passing_result])
    state = ToolSessionState()
    tools = build_default_tool_registry(
        workspace, auto_approve=True, test_runner=runner, state=state
    )
    context = ContextManager(system_prompt=AGENT_SYSTEM_PROMPT)

    # First edit introduces a still-wrong return (a * b); model tries to finish without running tests.
    bad_fix_diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a * b\n"
    )
    # Second edit fixes it properly to a + b.
    good_fix_diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a * b\n"
        "+    return a + b\n"
    )

    fake_llm = FakeToolChatClient(
        [
            ModelResponse("", "test-model", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c1", "read_file", json.dumps({"path": "calc.py"})),
            )),
            ModelResponse("", "test-model", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c2", "apply_diff", json.dumps({"diff": bad_fix_diff})),
            )),
            # Model tries to finish without running tests -> harness auto-runs tests -> FAILS -> feeds back!
            ModelResponse("Done!", "test-model", 10, 5, 15, 0.0, 0.1),
            # Model repairs the bug using the failure feedback.
            ModelResponse("", "test-model", 20, 15, 35, 0.0, 0.1, tool_calls=(
                ToolCall("c3", "apply_diff", json.dumps({"diff": good_fix_diff})),
            )),
            # Model finishes -> harness auto-runs tests -> PASSES!
            ModelResponse("Fixed add() and verified tests.", "test-model", 20, 10, 30, 0.0, 0.1),
        ]
    )

    result = run_agent_turn(
        user_request="Fix add() in calc.py.",
        llm=fake_llm,
        tools=tools,
        context=context,
        model="test-model",
        max_model_calls=8,
        workspace=workspace,
        test_runner=runner,
        tool_state=state,
    )

    assert result.stop_reason == "completed"
    assert result.edited_files is True
    assert result.edit_verified is True
    assert runner.run_count == 2
    assert workspace.read_file("calc.py") == "def add(a, b):\n    return a + b\n"
    # Repair lock is released once the turn finishes.
    assert state.repair_lock is False


def test_agent_marks_edit_unverified_when_no_tests_ran(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "x = 1\n")

    no_tests_result = TestRunResult(
        command="pytest",
        sandbox="docker",
        timeout_seconds=30.0,
        exit_code=5,
        passed=0,
        failed=0,
        errors=0,
        skipped=0,
        failures=(),
        raw_output="collected 0 items",
    )
    runner = ScriptedTestRunner([no_tests_result])
    state = ToolSessionState()
    tools = build_default_tool_registry(
        workspace, auto_approve=True, test_runner=runner, state=state
    )
    context = ContextManager(system_prompt=AGENT_SYSTEM_PROMPT)

    diff_text = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    fake_llm = FakeToolChatClient(
        [
            ModelResponse("", "test-model", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c1", "read_file", json.dumps({"path": "calc.py"})),
            )),
            ModelResponse("", "test-model", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c2", "apply_diff", json.dumps({"diff": diff_text})),
            )),
            ModelResponse("Updated x.", "test-model", 10, 5, 15, 0.0, 0.1),
        ]
    )

    result = run_agent_turn(
        user_request="Set x to 2.",
        llm=fake_llm,
        tools=tools,
        context=context,
        model="test-model",
        max_model_calls=5,
        workspace=workspace,
        test_runner=runner,
        tool_state=state,
    )

    assert result.stop_reason == "edit_unverified"
    assert result.edited_files is True
    assert result.edit_verified is False
    assert "No tests ran" in result.final_reply


def test_agent_auto_compacts_and_executes_parallel_tool_calls(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("a.py", "a = 1\n")
    workspace.write_file("b.py", "b = 2\n")
    tools = build_default_tool_registry(workspace, auto_approve=True)

    # Seed history exceeding the low token cap so run_agent_turn auto-compacts before the turn.
    context = ContextManager(system_prompt=AGENT_SYSTEM_PROMPT, max_context_tokens=120)
    context.add_user_message("Old turn " + ("context " * 80))
    context.add_assistant_message("Old answer " + ("details " * 80))

    compactions: list[int] = []
    fake_llm = FakeToolChatClient(
        [
            # Response 1: compaction summary call.
            ModelResponse("Summary of prior work.", "test-model", 50, 15, 65, 0.0001, 0.1),
            # Response 2: two parallel tool calls in a single assistant turn.
            ModelResponse(
                "",
                "test-model",
                40,
                20,
                60,
                0.0001,
                0.1,
                tool_calls=(
                    ToolCall("p1", "read_file", json.dumps({"path": "a.py"})),
                    ToolCall("p2", "read_file", json.dumps({"path": "b.py"})),
                ),
            ),
            # Response 3: final answer.
            ModelResponse("Read both a.py and b.py.", "test-model", 50, 10, 60, 0.0001, 0.1),
        ]
    )

    result = run_agent_turn(
        user_request="Inspect a.py and b.py",
        llm=fake_llm,
        tools=tools,
        context=context,
        model="test-model",
        max_model_calls=4,
        on_compact=lambda comp: compactions.append(comp.tokens_after),
    )

    assert result.stop_reason == "completed"
    assert result.compacted is True
    assert len(compactions) == 1
    assert result.tool_calls_executed == 2
    assert result.calls_made == 2


def test_agent_fails_closed_on_timeout_and_call_limit_during_failing_tests(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "x = 1\n")

    diff_text = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"

    # Case 1: Test sandbox timeout fails closed immediately without spinning in repair.
    timeout_result = TestRunResult(
        command="pytest",
        sandbox="docker",
        timeout_seconds=10.0,
        exit_code=None,
        passed=0,
        failed=0,
        errors=0,
        skipped=0,
        failures=(),
        raw_output="",
        timed_out=True,
    )
    runner_timeout = ScriptedTestRunner([timeout_result])
    state1 = ToolSessionState()
    tools1 = build_default_tool_registry(workspace, auto_approve=True, test_runner=runner_timeout, state=state1)
    llm1 = FakeToolChatClient(
        [
            ModelResponse("", "m", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c1", "read_file", json.dumps({"path": "calc.py"})),
            )),
            ModelResponse("", "m", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c2", "apply_diff", json.dumps({"diff": diff_text})),
            )),
            ModelResponse("Done.", "m", 10, 5, 15, 0.0, 0.1),
        ]
    )
    res_timeout = run_agent_turn(
        user_request="Update x",
        llm=llm1,
        tools=tools1,
        context=ContextManager(system_prompt=AGENT_SYSTEM_PROMPT),
        model="m",
        max_model_calls=6,
        workspace=workspace,
        test_runner=runner_timeout,
        tool_state=state1,
    )
    assert res_timeout.stop_reason == "edit_unverified"
    assert res_timeout.edit_verified is False
    assert "timed out" in res_timeout.final_reply.lower()

    # Case 2: Failing auto-test right when max_model_calls is reached stops cleanly as unverified.
    workspace.write_file("calc.py", "x = 1\n")
    failing_result = TestRunResult(
        command="pytest",
        sandbox="docker",
        timeout_seconds=10.0,
        exit_code=1,
        passed=0,
        failed=1,
        errors=0,
        skipped=0,
        failures=(TestFailure("tests/test_calc.py::test_x", "AssertionError"),),
        raw_output="1 failed",
    )
    runner_fail = ScriptedTestRunner([failing_result])
    state2 = ToolSessionState()
    tools2 = build_default_tool_registry(workspace, auto_approve=True, test_runner=runner_fail, state=state2)
    llm2 = FakeToolChatClient(
        [
            ModelResponse("", "m", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c1", "read_file", json.dumps({"path": "calc.py"})),
            )),
            ModelResponse("", "m", 10, 10, 20, 0.0, 0.1, tool_calls=(
                ToolCall("c2", "apply_diff", json.dumps({"diff": diff_text})),
            )),
            ModelResponse("Done.", "m", 10, 5, 15, 0.0, 0.1),
        ]
    )
    res_limit = run_agent_turn(
        user_request="Update x",
        llm=llm2,
        tools=tools2,
        context=ContextManager(system_prompt=AGENT_SYSTEM_PROMPT),
        model="m",
        max_model_calls=3,
        workspace=workspace,
        test_runner=runner_fail,
        tool_state=state2,
    )
    assert res_limit.stop_reason == "model_call_limit_reached"
    assert res_limit.edit_verified is False
    assert res_limit.calls_made == 3
