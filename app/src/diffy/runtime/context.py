"""Conversation context management, tool-output truncation, and LLM compaction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from diffy.config import DEFAULT_MAX_CONTEXT_TOKENS, DEFAULT_MAX_TOOL_OUTPUT_CHARS
from diffy.editing.whole_file import ChatClient
from diffy.providers.llm import ModelResponse, ToolCall

COMPACTION_SYSTEM_PROMPT = """You are summarizing a coding assistant conversation so the assistant can continue seamlessly with a smaller context window.

Produce a concise, structured summary preserving:
- The developer's goals and requirements.
- Files read, created, or modified and their key changes.
- Important decisions, constraints, and any unresolved issues or errors.

Keep it factual and compact. Do not include raw full-file dumps.
"""


@dataclass(frozen=True)
class ContextStats:
    """Snapshot of current conversation context size and compaction status."""

    message_count: int
    turn_count: int
    estimated_tokens: int
    max_context_tokens: int

    @property
    def needs_compaction(self) -> bool:
        return self.estimated_tokens > self.max_context_tokens


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of a manual or automatic context compaction."""

    compacted: bool
    tokens_before: int
    tokens_after: int
    messages_before: int
    messages_after: int
    response: ModelResponse | None = None


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Conservatively estimate token count for one chat message (~4 chars per token)."""
    total_chars = len(str(message.get("content") or ""))
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        total_chars += len(json.dumps(tool_calls))
    # Add small per-message framing overhead.
    return max(4, (total_chars // 4) + 4)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total tokens across a list of chat messages."""
    return sum(estimate_message_tokens(msg) for msg in messages)


def truncate_tool_output(output: str, max_chars: int) -> str:
    """Truncate overly long tool outputs while keeping both head and tail context."""
    if len(output) <= max_chars:
        return output
    omitted = len(output) - max_chars
    head_len = max_chars // 2
    tail_len = max_chars - head_len
    return (
        f"{output[:head_len]}\n"
        f"... [truncated {omitted} characters to stay within context budget] ...\n"
        f"{output[-tail_len:] if tail_len > 0 else ''}"
    )


def _split_into_turns(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group non-system messages into complete turns starting at each user message.

    Keeping turns intact ensures an assistant tool_calls message is never separated
    from its matching role='tool' responses.
    """
    turns: list[list[dict[str, Any]]] = []
    current_turn: list[dict[str, Any]] = []

    for message in history:
        if message.get("role") == "user" and current_turn:
            turns.append(current_turn)
            current_turn = [message]
        else:
            current_turn.append(message)

    if current_turn:
        turns.append(current_turn)
    return turns


def _format_turns_for_summary(turns: list[list[dict[str, Any]]]) -> str:
    """Serialize conversation turns into plain text for the compaction LLM call."""
    lines: list[str] = []
    for turn_index, turn in enumerate(turns, start=1):
        lines.append(f"--- Turn {turn_index} ---")
        for message in turn:
            role = message.get("role", "unknown")
            content = str(message.get("content") or "").strip()
            if content:
                lines.append(f"[{role}]: {content}")
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                for call in tool_calls:
                    fn = call.get("function", {})
                    lines.append(
                        f"[assistant tool_call]: {fn.get('name')}({fn.get('arguments', '')})"
                    )
    return "\n".join(lines)


class ContextManager:
    """Maintains multi-turn conversation history with safe LLM-based compaction."""

    def __init__(
        self,
        system_prompt: str,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        max_tool_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.max_tool_output_chars = max_tool_output_chars
        self._history: list[dict[str, Any]] = []

    def messages(self) -> list[dict[str, Any]]:
        """Return the full message list (pinned system prompt + conversation history)."""
        return [{"role": "system", "content": self.system_prompt}, *self._history]

    def add_user_message(self, content: str) -> None:
        """Append a user prompt to conversation history."""
        self._history.append({"role": "user", "content": content})

    def add_assistant_message(
        self,
        content: str,
        tool_calls: tuple[ToolCall, ...] = (),
    ) -> None:
        """Append an assistant reply (with optional native tool calls) to history."""
        message: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments_json,
                    },
                }
                for call in tool_calls
            ]
        self._history.append(message)

    def add_tool_result(self, tool_call_id: str, tool_name: str, output: str) -> None:
        """Append a tool execution result matched to its tool_call_id."""
        safe_output = truncate_tool_output(output, self.max_tool_output_chars)
        self._history.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": safe_output,
            }
        )

    def clear(self) -> None:
        """Remove all conversation history while keeping the system prompt."""
        self._history.clear()

    def stats(self) -> ContextStats:
        """Return current message count, turn count, and estimated token usage."""
        all_messages = self.messages()
        return ContextStats(
            message_count=len(self._history),
            turn_count=len(_split_into_turns(self._history)),
            estimated_tokens=estimate_tokens(all_messages),
            max_context_tokens=self.max_context_tokens,
        )

    def compact(
        self,
        llm: ChatClient,
        model: str,
        keep_recent_turns: int = 0,
    ) -> CompactionResult:
        """Summarize conversation history using the selected model to shrink context."""
        tokens_before = estimate_tokens(self.messages())
        messages_before = len(self._history)

        if not self._history:
            return CompactionResult(
                compacted=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                messages_before=0,
                messages_after=0,
            )

        turns = _split_into_turns(self._history)
        if keep_recent_turns > 0 and len(turns) > keep_recent_turns:
            turns_to_summarize = turns[:-keep_recent_turns]
            preserved_turns = turns[-keep_recent_turns:]
        else:
            turns_to_summarize = turns
            preserved_turns = []

        transcript = _format_turns_for_summary(turns_to_summarize)
        compaction_messages = [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Summarize the following conversation history:\n\n{transcript}",
            },
        ]
        response = llm.chat(messages=compaction_messages, model=model)
        summary_text = response.content.strip() or "(Empty summary)"

        # Use a user + assistant pair so providers requiring user-first alternation accept it.
        compacted_history: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"[Compacted conversation summary]\n{summary_text}",
            },
            {
                "role": "assistant",
                "content": "Understood. I have the compacted conversation context and am ready to continue.",
            },
        ]
        for turn in preserved_turns:
            compacted_history.extend(turn)

        self._history = compacted_history
        tokens_after = estimate_tokens(self.messages())
        return CompactionResult(
            compacted=True,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            messages_before=messages_before,
            messages_after=len(self._history),
            response=response,
        )

    def maybe_compact(
        self,
        llm: ChatClient,
        model: str,
        keep_recent_turns: int = 1,
    ) -> CompactionResult | None:
        """Automatically compact history when estimated tokens exceed max_context_tokens."""
        if not self.stats().needs_compaction:
            return None
        return self.compact(llm=llm, model=model, keep_recent_turns=keep_recent_turns)
