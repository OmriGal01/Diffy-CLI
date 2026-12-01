"""Unit tests for diffy.runtime.context (history, truncation, and LLM compaction)."""

from typing import Any

from diffy.runtime.context import ContextManager, truncate_tool_output
from diffy.providers.llm import ModelResponse, ToolCall


class FakeCompactionClient:
    """Mock LLM client that records compaction calls and returns a compact summary."""

    def __init__(self, summary: str = "User built expenses.py with add and total commands.") -> None:
        self.summary = summary
        self.calls: list[tuple[list[dict[str, Any]], str | None]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse:
        self.calls.append((messages, model))
        return ModelResponse(
            content=self.summary,
            model=model or "google/gemini-2.5-flash",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            cost_usd=0.0001,
            elapsed_seconds=0.3,
        )


def test_truncate_tool_output_keeps_head_and_tail() -> None:
    short = "hello"
    assert truncate_tool_output(short, max_chars=20) == short

    long_text = "A" * 100 + "B" * 100
    truncated = truncate_tool_output(long_text, max_chars=40)
    assert truncated.startswith("A" * 20)
    assert truncated.endswith("B" * 20)
    assert "truncated 160 characters" in truncated


def test_context_manager_retains_turns_and_tool_pairs() -> None:
    ctx = ContextManager(system_prompt="System rules", max_context_tokens=5000)

    ctx.add_user_message("Read calc.py")
    ctx.add_assistant_message(
        "",
        tool_calls=(ToolCall(id="call_1", name="read_file", arguments_json='{"path":"calc.py"}'),),
    )
    ctx.add_tool_result("call_1", "read_file", "   1 | x = 1")
    ctx.add_assistant_message("calc.py sets x = 1.")

    messages = ctx.messages()
    assert messages[0] == {"role": "system", "content": "System rules"}
    assert messages[1]["role"] == "user"
    assert messages[2]["tool_calls"][0]["id"] == "call_1"
    assert messages[3]["role"] == "tool"
    assert messages[3]["tool_call_id"] == "call_1"
    assert ctx.stats().turn_count == 1
    assert ctx.stats().message_count == 4


def test_manual_compact_shrinks_history_using_selected_model() -> None:
    ctx = ContextManager(system_prompt="System rules", max_context_tokens=5000)
    ctx.add_user_message("Create a large program " + ("details " * 80))
    ctx.add_assistant_message("Created the program " + ("explanation " * 80))

    fake_llm = FakeCompactionClient(summary="Created expenses.py.")
    result = ctx.compact(llm=fake_llm, model="google/gemini-2.5-flash", keep_recent_turns=0)

    assert result.compacted is True
    assert result.tokens_after < result.tokens_before
    assert fake_llm.calls[0][1] == "google/gemini-2.5-flash"

    messages = ctx.messages()
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Created expenses.py." in messages[1]["content"]
    assert messages[2]["role"] == "assistant"


def test_maybe_compact_triggers_when_cap_exceeded_and_preserves_recent_turn() -> None:
    ctx = ContextManager(system_prompt="System", max_context_tokens=80)

    # Turn 1 (large older turn)
    ctx.add_user_message("Old request " + ("x" * 400))
    ctx.add_assistant_message("Old reply " + ("y" * 400))

    # Turn 2 (recent turn with tool call + result that must stay intact)
    ctx.add_user_message("Recent request")
    ctx.add_assistant_message(
        "",
        tool_calls=(ToolCall(id="call_2", name="read_file", arguments_json='{"path":"a.py"}'),),
    )
    ctx.add_tool_result("call_2", "read_file", "   1 | print(1)")
    ctx.add_assistant_message("Done.")

    assert ctx.stats().needs_compaction is True

    fake_llm = FakeCompactionClient(summary="Old work completed.")
    result = ctx.maybe_compact(llm=fake_llm, model="anthropic/claude-3.5-haiku")

    assert result is not None
    assert result.compacted is True
    assert fake_llm.calls[0][1] == "anthropic/claude-3.5-haiku"

    # System + compacted summary pair + intact 4 messages of recent turn = 7 messages
    messages = ctx.messages()
    assert messages[0]["role"] == "system"
    assert "Old work completed." in messages[1]["content"]
    assert messages[3] == {"role": "user", "content": "Recent request"}
    assert messages[4]["tool_calls"][0]["id"] == "call_2"
    assert messages[5]["tool_call_id"] == "call_2"
    assert messages[6] == {"role": "assistant", "content": "Done."}


def test_compact_on_empty_history_makes_no_llm_call() -> None:
    ctx = ContextManager(system_prompt="System")
    fake_llm = FakeCompactionClient()

    result = ctx.compact(llm=fake_llm, model="openai/gpt-4o-mini")
    assert result.compacted is False
    assert fake_llm.calls == []
