"""Respan tracing integration for OpenRouter model calls and tool executions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class TracingManager:
    """Manages optional Respan telemetry while keeping LLM calls routed directly to OpenRouter.

    When `respan_api_key` is omitted (for example in unit tests), every method
    acts as a zero-overhead no-op and sends no network traffic.
    """

    def __init__(
        self,
        respan_api_key: str | None = None,
        app_name: str = "diffy",
        respan_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._app_name = app_name
        self._client: Any | None = None

        if not respan_api_key:
            return

        if respan_factory is not None:
            self._client = respan_factory(api_key=respan_api_key, app_name=app_name)
        else:
            from respan import Respan
            from respan_instrumentation_openai import OpenAIInstrumentor

            # Only instrument the OpenAI SDK (eliminates warnings for uninstalled SDKs),
            # silence verbose INFO logs, and export each span immediately so Ctrl+C never
            # drops completed spans.
            self._client = Respan(
                api_key=respan_api_key,
                app_name=app_name,
                instrumentations=[OpenAIInstrumentor()],
                is_batching_enabled=False,
                log_level="WARNING",
            )

    @property
    def enabled(self) -> bool:
        """Return True when Respan tracing is active."""
        return self._client is not None

    def run_workflow(
        self,
        name: str,
        fn: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Execute a callable inside a Respan @workflow span when tracing is enabled."""
        if not self.enabled:
            return fn(*args, **kwargs)

        from respan import workflow

        wrapped = workflow(name=name)(fn)
        return wrapped(*args, **kwargs)

    def run_tool(
        self,
        name: str,
        fn: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Execute a tool callable inside a Respan @tool span when tracing is enabled."""
        if not self.enabled:
            return fn(*args, **kwargs)

        from respan import tool

        wrapped = tool(name=name)(fn)
        return wrapped(*args, **kwargs)

    def flush(self) -> None:
        """Flush buffered trace spans so short CLI runs don't drop telemetry."""
        if self._client is not None and hasattr(self._client, "flush"):
            self._client.flush()

    def shutdown(self) -> None:
        """Flush and shut down the Respan exporter cleanly on CLI exit."""
        if self._client is not None and hasattr(self._client, "shutdown"):
            self._client.shutdown()
            self._client = None
