"""Shared deterministic test doubles for offline unit and integration tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from diffy.providers.llm import ModelResponse, ToolCall


def make_model_response(
    content: str = "",
    *,
    model: str = "test/model",
    prompt_tokens: int | None = 50,
    completion_tokens: int | None = 25,
    cost_usd: float | None = 0.0001,
    elapsed_seconds: float = 0.1,
    tool_calls: tuple[ToolCall, ...] = (),
    finish_reason: str | None = None,
    reasoning_tokens: int | None = None,
) -> ModelResponse:
    """Build a ModelResponse concisely with consistent token totals."""
    total_tokens = (
        prompt_tokens + completion_tokens
        if prompt_tokens is not None and completion_tokens is not None
        else None
    )
    return ModelResponse(
        content=content,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        elapsed_seconds=elapsed_seconds,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        reasoning_tokens=reasoning_tokens,
    )


class KeywordFakeEmbedder:
    """Deterministic bag-of-concepts fake embedder for fast offline unit and integration tests."""

    _CONCEPTS: tuple[tuple[str, ...], ...] = (
        ("json", "load", "disk", "storage", "file"),
        ("corrupt", "missing", "recover", "unreadable", "jsondecodeerror", "ioerror"),
        ("save", "write", "dump", "persist"),
        ("average", "mean", "divide"),
        ("total", "sum"),
        ("min", "smallest", "minimum"),
        ("category", "group", "alphabetical", "sort"),
        ("cli", "argv", "numeric", "number", "reject", "valueerror", "usage"),
    )

    def __init__(self, model_name: str = "fake/test-embedder") -> None:
        self.model_name = model_name
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def status_message(self) -> str:
        return "ready"

    def start_background_warmup(
        self,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        return None

    def wait_until_ready(
        self,
        on_waiting: Callable[[str], None] | None = None,
    ) -> tuple[bool, str | None]:
        return True, None

    def _encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.zeros(len(self._CONCEPTS), dtype=np.float32)
        for idx, keywords in enumerate(self._CONCEPTS):
            vec[idx] = float(sum(1 for kw in keywords if kw in lower))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_passages(
        self,
        texts: Sequence[str],
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        self.passage_calls.append(list(texts))
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(
        self,
        text: str,
        on_waiting: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        self.query_calls.append(text)
        return self._encode_one(text)


class ScriptedChatClient:
    """Versatile offline LLM client returning scripted ModelResponses or Exceptions."""

    def __init__(self, responses: Sequence[ModelResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
    ) -> ModelResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
                "tools": tools,
                "reasoning_effort": reasoning_effort,
            }
        )
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item
