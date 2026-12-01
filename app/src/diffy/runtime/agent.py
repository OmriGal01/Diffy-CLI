"""Tool-calling agent loop with model-call limit, Respan tracing, and post-edit test verification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from diffy.providers.llm import ModelResponse, ToolCall
from diffy.providers.tracing import TracingManager
from diffy.runtime.context import CompactionResult, ContextManager
from diffy.runtime.test_runner import TestRunResult, format_test_result_for_model
from diffy.runtime.tools import (
    TestRunnerProtocol,
    ToolExecutionResult,
    ToolRegistry,
    ToolSessionState,
)
from diffy.workspace import Workspace

DEFAULT_MAX_MODEL_CALLS = 8

AGENT_SYSTEM_PROMPT = """You are Diffy, a Python coding assistant working inside a single workspace folder.
Use your tools to discover files, inspect relevant code, edit files, and run unit tests inside the workspace.

Rules:
- When the developer does not specify filenames, start by exploring with `list_files`, `search_text` (for exact identifiers or strings), and `semantic_search` (for plain-English concepts or behaviors) to locate the relevant files and line ranges.
- Use `read_lines` to inspect relevant sections of files (or `read_file` for short files) before editing.
- Always read a file (`read_file` or `read_lines`) before editing it with `apply_diff`.
- Use `write_file` ONLY to create brand-new files; always use `apply_diff` to edit existing files.
- Every `apply_diff` call MUST be a valid standard Git unified diff containing ALL of these parts:
  1. File headers: `--- a/<path>` followed immediately by `+++ b/<path>`
  2. At least one hunk header: `@@ -<old_start>,<old_count> +<new_start>,<new_count> @@`
  3. Hunk body lines where column 0 is strictly `' '` (unchanged context), `'-'` (removed line), or `'+'` (added line), with 2-3 context lines before and after the change.
  4. Exact original indentation and characters on context/removed lines, with NO line-number prefixes (never copy ` 12 | ` from `read_file`/`read_lines`) and NO markdown fences.
- Example of a valid `diff` argument for `apply_diff`:
--- a/example.py
+++ b/example.py
@@ -10,5 +10,5 @@
 def calculate_min(values):
     if not values:
         return 0.0
-    return max(values)
+    return min(values)
 
- After applying edits, run `run_tests` (when available) to verify the full unit test suite passes before reporting success.
- NEVER weaken, delete, or cheat existing unit tests to make them pass. Fix the implementation instead; if you genuinely believe a test is wrong, explain why to the developer without altering it.
- Never attempt to read or modify files outside the workspace.
- Once the requested change is complete and verified (or if a patch was declined), stop calling tools and give a brief, clear summary to the developer.
"""


class ToolChatClient(Protocol):
    """Minimal LLM client interface supporting native OpenRouter tool calls."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse: ...


@dataclass(frozen=True)
class AgentRunResult:
    """Outcome, call accounting, test verification status, and metrics for one agent turn."""

    final_reply: str
    model: str
    calls_made: int
    max_model_calls: int
    stop_reason: str
    tool_calls_executed: int
    total_output_tokens: int | None
    total_elapsed_seconds: float
    total_cost_usd: float | None
    compacted: bool = False
    edited_files: bool = False
    edit_verified: bool | None = None
    last_test_result: TestRunResult | None = None
    total_reasoning_tokens: int | None = None


def run_agent_turn(
    user_request: str,
    llm: ToolChatClient,
    tools: ToolRegistry,
    context: ContextManager,
    model: str,
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
    tracer: TracingManager | None = None,
    workspace: Workspace | None = None,
    test_runner: TestRunnerProtocol | None = None,
    tool_state: ToolSessionState | None = None,
    reasoning_effort: str | None = None,
    on_tool_call: Callable[[ToolCall, ToolExecutionResult], None] | None = None,
    on_test_result: Callable[[TestRunResult], None] | None = None,
    on_compact: Callable[[CompactionResult], None] | None = None,
) -> AgentRunResult:
    """Run one user request through the tool-calling loop with automatic post-edit test verification."""
    if max_model_calls < 1:
        raise ValueError("max_model_calls must be at least 1.")

    active_tracer = tracer or TracingManager(respan_api_key=None)
    state = tool_state if tool_state is not None else ToolSessionState()
    state.reset_for_turn()

    def _run_harness_verification() -> TestRunResult:
        """Run the full test suite automatically after an edit before reporting success."""
        assert test_runner is not None and workspace is not None
        result = active_tracer.run_tool("run_tests_auto", test_runner.run, workspace)
        state.record_test_result(result)
        if on_test_result is not None:
            on_test_result(result)
        return result

    def _execute_turn() -> AgentRunResult:
        compacted = False
        compaction = context.maybe_compact(llm=llm, model=model)
        if compaction is not None and compaction.compacted:
            compacted = True
            if on_compact is not None:
                on_compact(compaction)

        context.add_user_message(user_request)

        calls_made = 0
        tool_calls_executed = 0
        total_output_tokens = 0
        has_token_data = False
        total_reasoning_tokens = 0
        has_reasoning_token_data = False
        total_elapsed_seconds = 0.0
        total_cost_usd = 0.0
        has_cost_data = False
        used_model = model
        tool_schemas = tools.schemas()

        while calls_made < max_model_calls:
            chat_kwargs: dict[str, Any] = {
                "messages": context.messages(),
                "model": model,
                "tools": tool_schemas,
            }
            if reasoning_effort is not None:
                chat_kwargs["reasoning_effort"] = reasoning_effort
            response = llm.chat(**chat_kwargs)
            calls_made += 1
            used_model = response.model
            total_elapsed_seconds += response.elapsed_seconds

            if response.completion_tokens is not None:
                total_output_tokens += response.completion_tokens
                has_token_data = True
            if response.reasoning_tokens is not None:
                total_reasoning_tokens += response.reasoning_tokens
                has_reasoning_token_data = True
            if response.cost_usd is not None:
                total_cost_usd += response.cost_usd
                has_cost_data = True

            context.add_assistant_message(response.content, response.tool_calls)

            if not response.tool_calls:
                # Enforce Milestone 4 invariant: after any edit, run the full test suite
                # before reporting success.
                if state.edited_in_turn and test_runner is not None and workspace is not None:
                    if not state.tests_run_since_last_edit:
                        _run_harness_verification()

                    latest = state.last_test_result
                    if latest is not None and not latest.verified:
                        # Fail-closed on 0 tests, command/Docker error, or timeout:
                        # do not spin in a repair loop; leave the edit explicitly UNVERIFIED.
                        if latest.timed_out or latest.command_error is not None or latest.total_ran == 0:
                            return AgentRunResult(
                                final_reply=(
                                    f"Edit left UNVERIFIED: {latest.unverified_reason}"
                                ),
                                model=used_model,
                                calls_made=calls_made,
                                max_model_calls=max_model_calls,
                                stop_reason="edit_unverified",
                                tool_calls_executed=tool_calls_executed,
                                total_output_tokens=total_output_tokens if has_token_data else None,
                                total_elapsed_seconds=total_elapsed_seconds,
                                total_cost_usd=total_cost_usd if has_cost_data else None,
                                compacted=compacted,
                                edited_files=True,
                                edit_verified=False,
                                last_test_result=latest,
                                total_reasoning_tokens=(
                                    total_reasoning_tokens if has_reasoning_token_data else None
                                ),
                            )

                        # Tests ran and failed: feed failure output back so the model can repair
                        # the implementation while test files stay locked.
                        if calls_made < max_model_calls:
                            context.add_user_message(
                                "The harness ran the full unit test suite after your edit and it failed.\n"
                                "Tests are now locked and must remain unchanged during repair. "
                                "Fix the implementation and verify with run_tests.\n\n"
                                + format_test_result_for_model(latest)
                            )
                            continue

                        return AgentRunResult(
                            final_reply=(
                                f"Edit left UNVERIFIED because tests failed and the model-call "
                                f"limit ({max_model_calls}) was reached."
                            ),
                            model=used_model,
                            calls_made=calls_made,
                            max_model_calls=max_model_calls,
                            stop_reason="model_call_limit_reached",
                            tool_calls_executed=tool_calls_executed,
                            total_output_tokens=total_output_tokens if has_token_data else None,
                            total_elapsed_seconds=total_elapsed_seconds,
                            total_cost_usd=total_cost_usd if has_cost_data else None,
                            compacted=compacted,
                            edited_files=True,
                            edit_verified=False,
                            last_test_result=latest,
                            total_reasoning_tokens=(
                                total_reasoning_tokens if has_reasoning_token_data else None
                            ),
                        )

                verified_flag: bool | None = None
                if state.edited_in_turn and state.last_test_result is not None:
                    verified_flag = state.last_test_result.verified

                return AgentRunResult(
                    final_reply=response.content.strip(),
                    model=used_model,
                    calls_made=calls_made,
                    max_model_calls=max_model_calls,
                    stop_reason="completed",
                    tool_calls_executed=tool_calls_executed,
                    total_output_tokens=total_output_tokens if has_token_data else None,
                    total_elapsed_seconds=total_elapsed_seconds,
                    total_cost_usd=total_cost_usd if has_cost_data else None,
                    compacted=compacted,
                    edited_files=state.edited_in_turn,
                    edit_verified=verified_flag,
                    last_test_result=state.last_test_result,
                    total_reasoning_tokens=(
                        total_reasoning_tokens if has_reasoning_token_data else None
                    ),
                )

            for call in response.tool_calls:
                # Wrap each tool invocation as a Respan @tool span nested under the workflow.
                tool_result = active_tracer.run_tool(
                    call.name,
                    tools.execute,
                    call.name,
                    call.arguments_json,
                )
                tool_calls_executed += 1
                context.add_tool_result(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    output=tool_result.output,
                )
                if on_tool_call is not None:
                    on_tool_call(call, tool_result)

        verified_on_limit: bool | None = None
        if state.edited_in_turn:
            verified_on_limit = bool(
                state.tests_run_since_last_edit
                and state.last_test_result is not None
                and state.last_test_result.verified
            )

        return AgentRunResult(
            final_reply=(
                f"Stopped before finishing because the model-call limit "
                f"({max_model_calls}) was reached."
            ),
            model=used_model,
            calls_made=calls_made,
            max_model_calls=max_model_calls,
            stop_reason="model_call_limit_reached",
            tool_calls_executed=tool_calls_executed,
            total_output_tokens=total_output_tokens if has_token_data else None,
            total_elapsed_seconds=total_elapsed_seconds,
            total_cost_usd=total_cost_usd if has_cost_data else None,
            compacted=compacted,
            edited_files=state.edited_in_turn,
            edit_verified=verified_on_limit,
            last_test_result=state.last_test_result,
            total_reasoning_tokens=(
                total_reasoning_tokens if has_reasoning_token_data else None
            ),
        )

    try:
        return active_tracer.run_workflow("diffy_agent_turn", _execute_turn)
    finally:
        # Release turn-scoped repair lock once the turn finishes.
        state.repair_lock = False
        active_tracer.flush()
