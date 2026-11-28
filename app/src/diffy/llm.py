"""Thin OpenRouter adapter built on top of the official OpenAI Python SDK."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from diffy.config import Settings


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


class OpenRouterClient:
    """Sends chat completion requests directly to OpenRouter via the OpenAI SDK."""

    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        self._default_model = settings.default_model
        # Allowing a pre-built client makes unit testing possible without live API calls.
        self._client = client or OpenAI(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse:
        """Send chat messages to OpenRouter and return the reply with timing and usage."""
        selected_model = model or self._default_model

        start_time = time.perf_counter()
        response = self._client.chat.completions.create(
            model=selected_model,
            messages=messages,
            # OpenRouter includes token cost in usage when this flag is set.
            extra_body={"usage": {"include": True}},
        )
        elapsed_seconds = time.perf_counter() - start_time

        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)

        return ModelResponse(
            content=content,
            model=getattr(response, "model", None) or selected_model,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            cost_usd=_extract_cost_usd(usage),
            elapsed_seconds=elapsed_seconds,
        )
