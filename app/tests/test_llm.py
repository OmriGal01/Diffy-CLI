"""Unit tests for diffy.providers.llm using a mocked OpenAI SDK client."""

from types import SimpleNamespace
from typing import Any

from diffy.config import Settings
from diffy.providers.llm import OpenRouterClient, build_reasoning_extra_body, normalize_reasoning_effort


class FakeCompletions:
    """Minimal stand-in for openai.OpenAI().chat.completions."""

    def __init__(self, response: Any) -> None:
        self.response = response
        self.last_kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return self.response


def _build_fake_client(response: Any) -> tuple[Any, FakeCompletions]:
    completions = FakeCompletions(response)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return fake_client, completions


def test_chat_returns_content_usage_and_cost() -> None:
    fake_response = SimpleNamespace(
        model="openai/gpt-4o-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hello world"))],
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=5,
            total_tokens=17,
            cost=0.000042,
        ),
    )
    fake_client, completions = _build_fake_client(fake_response)
    settings = Settings(openrouter_api_key="sk-or-test")
    llm = OpenRouterClient(settings=settings, client=fake_client)

    result = llm.chat(
        messages=[{"role": "user", "content": "Say hello"}],
        model="openai/gpt-4o-mini",
    )

    assert result.content == "Hello world"
    assert result.model == "openai/gpt-4o-mini"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 5
    assert result.total_tokens == 17
    assert result.cost_usd == 0.000042
    assert result.elapsed_seconds >= 0.0
    assert completions.last_kwargs is not None
    assert completions.last_kwargs["extra_body"] == {"usage": {"include": True}}


def test_chat_handles_missing_usage_gracefully() -> None:
    fake_response = SimpleNamespace(
        model="google/gemini-2.5-flash",
        choices=[SimpleNamespace(message=SimpleNamespace(content="Done"))],
        usage=None,
    )
    fake_client, _ = _build_fake_client(fake_response)
    settings = Settings(openrouter_api_key="sk-or-test", default_model="google/gemini-2.5-flash")
    llm = OpenRouterClient(settings=settings, client=fake_client)

    result = llm.chat(messages=[{"role": "user", "content": "Test"}])

    assert result.content == "Done"
    assert result.model == "google/gemini-2.5-flash"
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.total_tokens is None
    assert result.cost_usd is None
    assert result.tool_calls == ()


def test_chat_passes_tools_and_extracts_tool_calls() -> None:
    fake_tool_call = SimpleNamespace(
        id="call_abc123",
        function=SimpleNamespace(name="read_file", arguments='{"path": "expenses.py"}'),
    )
    fake_response = SimpleNamespace(
        model="openai/gpt-4o-mini",
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[fake_tool_call]),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30, cost=0.0001),
    )
    fake_client, completions = _build_fake_client(fake_response)
    settings = Settings(openrouter_api_key="sk-or-test")
    llm = OpenRouterClient(settings=settings, client=fake_client)

    schemas = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    result = llm.chat(
        messages=[{"role": "user", "content": "Read expenses.py"}],
        model="openai/gpt-4o-mini",
        tools=schemas,
    )

    assert result.content == ""
    assert result.finish_reason == "tool_calls"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_abc123"
    assert result.tool_calls[0].name == "read_file"
    assert result.tool_calls[0].arguments_json == '{"path": "expenses.py"}'
    assert completions.last_kwargs is not None
    assert completions.last_kwargs["tools"] == schemas
    assert completions.last_kwargs["tool_choice"] == "auto"


def test_chat_passes_reasoning_effort_and_extracts_reasoning_tokens() -> None:
    fake_response = SimpleNamespace(
        model="openai/gpt-5-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content="42"))],
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=150,
            total_tokens=170,
            cost=0.0004,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=120),
        ),
    )
    fake_client, completions = _build_fake_client(fake_response)
    settings = Settings(openrouter_api_key="sk-or-test")
    llm = OpenRouterClient(settings=settings, client=fake_client)

    result_high = llm.chat(
        messages=[{"role": "user", "content": "Solve"}],
        model="openai/gpt-5-mini",
        reasoning_effort="high",
    )
    assert result_high.reasoning_tokens == 120
    assert completions.last_kwargs is not None
    assert completions.last_kwargs["extra_body"] == {
        "usage": {"include": True},
        "reasoning": {"effort": "high"},
    }

    llm.chat(
        messages=[{"role": "user", "content": "Fast answer"}],
        model="openai/gpt-5-mini",
        reasoning_effort="off",
    )
    assert completions.last_kwargs["extra_body"] == {
        "usage": {"include": True},
        "reasoning": {"effort": "none"},
    }

    assert normalize_reasoning_effort("default") is None
    assert normalize_reasoning_effort("none") == "off"
    assert build_reasoning_extra_body("default") is None
    assert build_reasoning_extra_body("low") == {"effort": "low"}
