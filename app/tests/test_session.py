"""Unit tests for diffy.ui.session interactive REPL and slash commands."""

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from diffy.ui.session import ChatSession
from diffy.config import SUGGESTED_MODELS
from diffy.providers.llm import ModelResponse
from diffy.workspace import Workspace


class FakeChatClient:
    """Mock LLM client for CLI session tests."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.models_used: list[str | None] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        self.models_used.append(model)
        return ModelResponse(
            content=self._replies.pop(0),
            model=model or "openai/gpt-4o-mini",
            prompt_tokens=15,
            completion_tokens=30,
            total_tokens=45,
            cost_usd=0.00005,
            elapsed_seconds=0.12,
        )


def test_chat_session_slash_commands_and_prompt_flow(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    reply = json.dumps(
        {
            "filename": "hello.py",
            "content": "print('hello')\n",
            "summary": "Created hello.py",
        }
    )
    fake_llm = FakeChatClient([reply])
    console = Console(record=True)

    user_inputs = iter(
        [
            "/files",
            "/model 2",
            "Create a hello world script",
            "/files",
            "/unknown",
            "/exit",
        ]
    )

    session = ChatSession(
        workspace=workspace,
        llm=fake_llm,
        model=SUGGESTED_MODELS[0],
        mode="auto",
        console=console,
        input_fn=lambda _prompt: next(user_inputs),
    )
    session.run()

    output = console.export_text()
    assert "Workspace is empty." in output
    assert f"Switched model to: {SUGGESTED_MODELS[1]}" in output
    assert "Wrote hello.py" in output
    assert "hello.py" in workspace.list_files()
    assert fake_llm.models_used == [SUGGESTED_MODELS[1]]
    assert "Unknown command: /unknown" in output


def test_chat_session_switches_to_custom_model_id(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    fake_llm = FakeChatClient([])
    console = Console(record=True)

    session = ChatSession(
        workspace=workspace,
        llm=fake_llm,
        model=SUGGESTED_MODELS[0],
        console=console,
    )

    assert session.handle_command("/model meta-llama/llama-3.3-70b-instruct") is True
    assert session.model == "meta-llama/llama-3.3-70b-instruct"
    assert session.handle_command("/mode diff") is True
    assert session.mode == "diff"
    assert session.handle_command("/help") is True
    help_output = console.export_text()
    for cmd in session.registry.commands:
        assert cmd.usage in help_output
    assert session.handle_command("/quit") is False


def test_chat_session_auto_uses_diff_mode_for_existing_file(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("hello.py", "print('hi')\n")

    diff_reply = (
        "--- a/hello.py\n"
        "+++ b/hello.py\n"
        "@@ -1 +1 @@\n"
        "-print('hi')\n"
        "+print('hello world')\n"
    )
    fake_llm = FakeChatClient([diff_reply])
    console = Console(record=True)

    # First input is the prompt; second input confirms the diff preview; third exits.
    user_inputs = iter(["Change greeting to hello world", "y", "/exit"])

    session = ChatSession(
        workspace=workspace,
        llm=fake_llm,
        model=SUGGESTED_MODELS[0],
        mode="auto",
        console=console,
        input_fn=lambda _prompt: next(user_inputs),
    )
    session.run()

    output = console.export_text()
    assert "Proposed Diff" in output
    assert "Patched hello.py" in output
    assert workspace.read_file("hello.py") == "print('hello world')\n"


def test_chat_session_compact_context_and_clear_commands(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    fake_llm = FakeChatClient(["Summary of earlier chat."])
    console = Console(record=True)

    session = ChatSession(
        workspace=workspace,
        llm=fake_llm,
        model="google/gemini-2.5-flash",
        console=console,
    )

    session.context.add_user_message("Explain expenses.py " + ("detail " * 40))
    session.context.add_assistant_message("It tracks expenses " + ("info " * 40))

    assert session.handle_command("/context") is True
    assert session.handle_command("/compact") is True
    assert fake_llm.models_used == ["google/gemini-2.5-flash"]

    assert session.handle_command("/clear") is True
    assert session.context.stats().message_count == 0
    assert session.handle_command("/auto-approve on") is True
    assert session.auto_approve is True
    assert session.handle_command("/protect-tests on") is True
    assert session.protect_tests is True
    assert session.handle_command("/protect-tests off") is True
    assert session.protect_tests is False
    assert session.handle_command("/limit 3") is True
    assert session.max_model_calls == 3

    output = console.export_text()
    assert "Compacted context:" in output
    assert "Conversation context cleared." in output


def test_chat_session_reindex_command_and_embeddings_banner(tmp_path: Path) -> None:
    from diffy.retrieval.semantic_index import SemanticCodeIndex
    from tests.fakes import KeywordFakeEmbedder

    workspace = Workspace(tmp_path)
    workspace.write_file("analytics.py", "def calculate_average(xs):\n    return 0.0\n")
    semantic_index = SemanticCodeIndex(workspace=workspace, embedder=KeywordFakeEmbedder())
    console = Console(record=True)

    session = ChatSession(
        workspace=workspace,
        llm=FakeChatClient([]),
        model=SUGGESTED_MODELS[0],
        console=console,
        semantic_index=semantic_index,
    )
    session.print_banner()
    assert session.handle_command("/reindex") is True
    assert "semantic_search" in session.tools.tool_names

    output = console.export_text()
    assert "fake/test-embedder" in output
    assert "Semantic index ready: 1 file(s), 1 chunk(s)" in output


def test_chat_session_effort_command_forwards_effort_and_warns_non_reasoning_model(
    tmp_path: Path,
) -> None:
    from diffy.providers.models import ModelCatalog

    class EffortRecordingLLM:
        def __init__(self) -> None:
            self.efforts_used: list[str | None] = []

        def chat(
            self,
            messages: list[dict[str, Any]],
            model: str | None = None,
            tools: list[dict[str, Any]] | None = None,
            reasoning_effort: str | None = None,
        ) -> ModelResponse:
            self.efforts_used.append(reasoning_effort)
            return ModelResponse(
                content="Answered.",
                model=model or "openai/gpt-5-mini",
                prompt_tokens=10,
                completion_tokens=60,
                total_tokens=70,
                cost_usd=0.0001,
                elapsed_seconds=0.2,
                reasoning_tokens=40 if reasoning_effort == "high" else None,
            )

    catalog = ModelCatalog(
        fetcher=lambda _url: {
            "data": [
                {
                    "id": "openai/gpt-5-mini",
                    "name": "GPT-5 Mini",
                    "supported_parameters": ["tools", "reasoning"],
                },
                {
                    "id": "meta-llama/plain-coder",
                    "name": "Plain Coder",
                    "supported_parameters": ["tools"],
                },
            ]
        }
    )

    workspace = Workspace(tmp_path)
    llm = EffortRecordingLLM()
    console = Console(record=True, width=140)

    session = ChatSession(
        workspace=workspace,
        llm=llm,
        model="openai/gpt-5-mini",
        mode="agent",
        console=console,
        model_catalog=catalog,
    )

    assert session.handle_command("/effort") is True
    assert session.handle_command("/effort high") is True
    assert session.reasoning_effort == "high"

    session.handle_prompt("Explain the workspace")
    assert llm.efforts_used == ["high"]

    # Invalid effort is rejected cleanly without changing state.
    assert session.handle_command("/effort turbo") is True
    assert session.reasoning_effort == "high"

    # Switching to a non-reasoning model and setting effort emits a clear note.
    assert session.handle_command("/model meta-llama/plain-coder") is True
    assert session.handle_command("/effort low") is True
    assert session.reasoning_effort == "low"

    # Resetting to default clears the explicit override.
    assert session.handle_command("/effort default") is True
    assert session.reasoning_effort is None

    output = console.export_text()
    assert "Reasoning effort: default" in output
    assert "Reasoning effort set to: high" in output
    assert "reasoning=40" in output
    assert "Invalid reasoning effort 'turbo'" in output
    assert "does not advertise 'reasoning' support" in output
    assert "Reasoning effort set to: default" in output
