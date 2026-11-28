"""Milestone 3 tool-calling agent loop with model-call limit and Respan tracing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from diffy.context import CompactionResult, ContextManager
from diffy.llm import ModelResponse, ToolCall
from diffy.tools import ToolExecutionResult, ToolRegistry
from diffy.tracing import TracingManager

DEFAULT_MAX_MODEL_CALLS = 8

AGENT_SYSTEM_PROMPT = """You are Diffy, a Python coding assistant working inside a single workspace folder.
Use your tools to inspect and edit files inside the workspace.

Rules:
- Always call `read_file` before editing a file with `apply_diff`.
- When calling `apply_diff`, provide a valid Git unified diff starting with `--- a/<path>` and `+++ b/<path>`, with accurate `@@` hunks and exact indentation.
- Column 0 of every hunk line must be `' '` (context), `'-'` (removed), or `'+'` (added). Never include line-number prefixes like `12 | ` in diffs.
- Never attempt to read or modify files outside the workspace.
- Once the requested change is complete (or if a patch was declined), stop calling tools and give a brief, clear summary to the developer.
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
    """Outcome, call accounting, and metrics for one tool-calling agent run."""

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


def run_agent_turn(
    user_request: str,
    llm: ToolChatClient,
    tools: ToolRegistry,
    context: ContextManager,
    model: str,
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
    tracer: TracingManager | None = None,
    on_tool_call: Callable[[ToolCall, ToolExecutionResult], None] | None = None,
    on_compact: Callable[[CompactionResult], None] | None = None,
) -> AgentRunResult:
    """Run one user request through the native tool-calling loop until done or call limit hit."""
    if max_model_calls < 1:
        raise ValueError("max_model_calls must be at least 1.")

    active_tracer = tracer or TracingManager(respan_api_key=None)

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
        total_elapsed_seconds = 0.0
        total_cost_usd = 0.0
        has_cost_data = False
        used_model = model
        tool_schemas = tools.schemas()

        while calls_made < max_model_calls:
            response = llm.chat(
                messages=context.messages(),
                model=model,
                tools=tool_schemas,
            )
            calls_made += 1
            used_model = response.model
            total_elapsed_seconds += response.elapsed_seconds

            if response.completion_tokens is not None:
                total_output_tokens += response.completion_tokens
                has_token_data = True
            if response.cost_usd is not None:
                total_cost_usd += response.cost_usd
                has_cost_data = True

            context.add_assistant_message(response.content, response.tool_calls)

            if not response.tool_calls:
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
        )

    try:
        return active_tracer.run_workflow("diffy_agent_turn", _execute_turn)
    finally:
        active_tracer.flush()
