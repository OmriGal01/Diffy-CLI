"""OpenRouter model catalog lookup and tool-support validation."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from diffy.config import OPENROUTER_BASE_URL

DEFAULT_CATALOG_TIMEOUT_SECONDS = 10.0

CatalogFetcher = Callable[[str], dict[str, Any]]


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a single OpenRouter model from /api/v1/models."""

    id: str
    name: str
    supported_parameters: frozenset[str]

    @property
    def supports_tools(self) -> bool:
        return "tools" in self.supported_parameters

    @property
    def supports_reasoning(self) -> bool:
        return (
            "reasoning" in self.supported_parameters
            or "include_reasoning" in self.supported_parameters
        )


@dataclass(frozen=True)
class ModelValidationResult:
    """Outcome of validating whether a model is available and supports required features."""

    model_id: str
    ok: bool
    reason: str | None = None
    catalog_checked: bool = True
    info: ModelInfo | None = None


def _default_fetch_catalog(url: str) -> dict[str, Any]:
    """Fetch OpenRouter's free public model metadata endpoint using stdlib urllib."""
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "diffy-cli/0.1"},
    )
    with urllib.request.urlopen(request, timeout=DEFAULT_CATALOG_TIMEOUT_SECONDS) as response:
        raw = response.read().decode("utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Unexpected OpenRouter /models payload (expected JSON object).")
    return payload


class ModelCatalog:
    """Caches OpenRouter's active model list to fail fast on unavailable or non-tool models."""

    def __init__(
        self,
        base_url: str = OPENROUTER_BASE_URL,
        fetcher: CatalogFetcher = _default_fetch_catalog,
    ) -> None:
        self._models_url = f"{base_url.rstrip('/')}/models"
        self._fetcher = fetcher
        self._models: dict[str, ModelInfo] | None = None
        self._fetch_error: str | None = None

    def _ensure_loaded(self) -> dict[str, ModelInfo] | None:
        if self._models is not None or self._fetch_error is not None:
            return self._models

        try:
            payload = self._fetcher(self._models_url)
            entries = payload.get("data")
            if not isinstance(entries, list):
                raise ValueError("OpenRouter /models response missing 'data' list.")

            parsed: dict[str, ModelInfo] = {}
            for item in entries:
                if not isinstance(item, dict):
                    continue
                model_id = str(item.get("id") or "").strip()
                if not model_id:
                    continue
                raw_params = item.get("supported_parameters") or []
                params = frozenset(str(p).lower() for p in raw_params if isinstance(p, str))
                parsed[model_id] = ModelInfo(
                    id=model_id,
                    name=str(item.get("name") or model_id),
                    supported_parameters=params,
                )
            self._models = parsed
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            self._fetch_error = str(exc)
            return None

        return self._models

    def get(self, model_id: str) -> ModelInfo | None:
        """Return cached ModelInfo for a model ID, or None if unknown/unreachable."""
        models = self._ensure_loaded()
        if models is None:
            return None
        return models.get(model_id.strip())

    def validate(
        self,
        model_id: str,
        *,
        require_tools: bool = True,
    ) -> ModelValidationResult:
        """Check whether `model_id` is available on OpenRouter and supports tool calling."""
        cleaned = model_id.strip()
        if not cleaned:
            return ModelValidationResult(
                model_id=model_id,
                ok=False,
                reason="Model ID must not be empty.",
            )

        models = self._ensure_loaded()
        if models is None:
            # If the catalog endpoint is transiently unreachable, warn without blocking offline work.
            return ModelValidationResult(
                model_id=cleaned,
                ok=True,
                reason=(
                    f"Could not verify model against OpenRouter catalog ({self._fetch_error}); "
                    "proceeding without pre-flight check."
                ),
                catalog_checked=False,
            )

        info = models.get(cleaned)
        if info is None:
            return ModelValidationResult(
                model_id=cleaned,
                ok=False,
                reason=f"Model '{cleaned}' is unavailable on OpenRouter (not found in active catalog).",
                catalog_checked=True,
            )

        if require_tools and not info.supports_tools:
            return ModelValidationResult(
                model_id=cleaned,
                ok=False,
                reason=(
                    f"Model '{cleaned}' does not support native tool calling "
                    "(missing 'tools' in supported_parameters)."
                ),
                catalog_checked=True,
                info=info,
            )

        return ModelValidationResult(
            model_id=cleaned,
            ok=True,
            catalog_checked=True,
            info=info,
        )


def classify_model_api_error(model_id: str, exc: Exception) -> str | None:
    """Return a clear explanation when an OpenRouter API error is due to model availability or tool support."""
    text = str(exc).lower()
    if "no endpoints found that support tool" in text or (
        "tool" in text and ("not support" in text or "unsupported" in text)
    ):
        return (
            f"Model '{model_id}' does not support tool calling on OpenRouter. "
            "Use /model to choose a tool-capable model."
        )
    if (
        "is not a valid model id" in text
        or "no endpoints found for" in text
        or "model not found" in text
        or "404" in text and "model" in text
    ):
        return (
            f"Model '{model_id}' is currently unavailable on OpenRouter. "
            "Use /model to choose another model."
        )
    return None
