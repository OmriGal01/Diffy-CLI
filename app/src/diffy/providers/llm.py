"""Thin OpenRouter adapter built on top of the official OpenAI Python SDK."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from openai import OpenAI

from diffy.config import Settings

VALID_REASONING_EFFORTS: tuple[str, ...] = ("default", "off", "low", "medium", "high")


def normalize_reasoning_effort(raw_effort: str | None) -> str | None:
    """Validate and normalize a reasoning effort level ('default' -> None, 'none' -> 'off')."""
    if raw_effort is None:
        return None
    cleaned = raw_effort.strip().lower()
    if not cleaned or cleaned == "default":
        return None
    if cleaned == "none":
        return "off"
    if cleaned in {"off", "low", "medium", "high"}:
        return cleaned
    raise ValueError(
        f"Invalid reasoning effort '{raw_effort}'. "
        f"Choose from: {', '.join(VALID_REASONING_EFFORTS)}."
    )


def build_reasoning_extra_body(reasoning_effort: str | None) -> dict[str, Any] | None:
    """Map a normalized reasoning effort setting to OpenRouter's unified `reasoning` payload."""
    normalized = normalize_reasoning_effort(reasoning_effort)
    if normalized is None:
        return None
    if normalized == "off":
        return {"effort": "none"}
    return {"effort": normalized}


@dataclass(frozen=True)
class ToolCall:
    """Single native tool call requested by the model."""

    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class ModelResponse:
    """Normalized result from a single OpenRouter chat completion call."""

    content: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost_usd: float | None
    elapsed_seconds: float
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


class ChatClient(Protocol):
    """Minimal LLM client interface for single-turn chat completions."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse: ...


class ToolChatClient(Protocol):
    """LLM client interface supporting native OpenRouter tool calling."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse: ...


def _extract_reasoning_tokens(usage: Any) -> int | None:
    """Read optional reasoning token count from OpenRouter/OpenAI completion_tokens_details."""
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        model_extra = getattr(usage, "model_extra", None)
        if isinstance(model_extra, dict):
            details = model_extra.get("completion_tokens_details")
    if details is None:
        return None
    if isinstance(details, dict):
        raw = details.get("reasoning_tokens")
    else:
        raw = getattr(details, "reasoning_tokens", None)
    return int(raw) if raw is not None else None


def _extract_cost_usd(usage: Any) -> float | None:
    """Read OpenRouter's optional cost field from an OpenAI SDK usage object."""
    if usage is None:
        return None
    direct_cost = getattr(usage, "cost", None)
    if direct_cost is not None:
        return float(direct_cost)
    model_extra = getattr(usage, "model_extra", None)
    if isinstance(model_extra, dict) and model_extra.get("cost") is not None:
        return float(model_extra["cost"])
    return None


def _extract_tool_calls(message: Any) -> tuple[ToolCall, ...]:
    """Normalize OpenAI SDK tool_calls into immutable ToolCall dataclasses."""
    raw_calls = getattr(message, "tool_calls", None) or []
    normalized: list[ToolCall] = []
    for call in raw_calls:
        function = getattr(call, "function", None)
        if function is None:
            continue
        normalized.append(
            ToolCall(
                id=str(getattr(call, "id", "")),
                name=str(getattr(function, "name", "")),
                arguments_json=str(getattr(function, "arguments", "") or "{}"),
            )
        )
    return tuple(normalized)


class OpenRouterClient:
    """Sends chat completion requests directly to OpenRouter via the OpenAI SDK."""

    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        self._default_model = settings.default_model
        # Allowing a pre-built client makes unit testing possible without live API calls.
        if client is None:
            # The OpenAI SDK lazy-imports httpx on the first API call. Pre-importing it on
            # the main thread prevents a concurrent-import race with the background FastEmbed
            # warmup thread (which also imports httpx via huggingface_hub).
            import httpx  # noqa: F401

            self._client = OpenAI(
                base_url=settings.openrouter_base_url,
                api_key=settings.openrouter_api_key,
            )
        else:
            self._client = client

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
    ) -> ModelResponse:
        """Send chat messages (and optional tool schemas / reasoning effort) to OpenRouter."""
        selected_model = model or self._default_model
        extra_body: dict[str, Any] = {
            # OpenRouter includes token cost in usage when this flag is set.
            "usage": {"include": True},
        }
        reasoning_payload = build_reasoning_extra_body(reasoning_effort)
        if reasoning_payload is not None:
            extra_body["reasoning"] = reasoning_payload

        request_kwargs: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "extra_body": extra_body,
        }
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"

        start_time = time.perf_counter()
        response = self._client.chat.completions.create(**request_kwargs)
        elapsed_seconds = time.perf_counter() - start_time

        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None) or ""
        usage = getattr(response, "usage", None)

        return ModelResponse(
            content=content,
            model=getattr(response, "model", None) or selected_model,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            cost_usd=_extract_cost_usd(usage),
            elapsed_seconds=elapsed_seconds,
            tool_calls=_extract_tool_calls(message),
            finish_reason=getattr(choice, "finish_reason", None),
            reasoning_tokens=_extract_reasoning_tokens(usage),
        )
