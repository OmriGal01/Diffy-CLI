"""Unit tests for diffy.providers.tracing (Respan wrapper, 100% offline/mocked)."""

from typing import Any

from diffy.providers.tracing import TracingManager


class FakeRespanClient:
    """Minimal stand-in for respan.Respan to verify lifecycle calls without network access."""

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.flushed = 0
        self.shutdown_called = False

    def flush(self) -> None:
        self.flushed += 1

    def shutdown(self) -> None:
        self.shutdown_called = True


def test_tracing_disabled_when_api_key_is_none() -> None:
    tracer = TracingManager(respan_api_key=None)

    assert tracer.enabled is False
    assert tracer.run_workflow("agent_run", lambda x: x * 2, 21) == 42
    assert tracer.run_tool("read_file", lambda p: f"read:{p}", "a.py") == "read:a.py"
    tracer.flush()
    tracer.shutdown()


def test_tracing_initializes_and_flushes_when_api_key_is_set() -> None:
    created: list[FakeRespanClient] = []

    def fake_factory(**kwargs: Any) -> FakeRespanClient:
        client = FakeRespanClient(**kwargs)
        created.append(client)
        return client

    tracer = TracingManager(
        respan_api_key="respan-test-key",
        app_name="diffy",
        respan_factory=fake_factory,
    )

    assert tracer.enabled is True
    assert len(created) == 1
    assert created[0].init_kwargs == {"api_key": "respan-test-key", "app_name": "diffy"}

    tracer.flush()
    assert created[0].flushed == 1

    tracer.shutdown()
    assert created[0].shutdown_called is True
    assert tracer.enabled is False
