"""Unit tests for diffy.editing.diff_edit using a mocked LLM client."""

from pathlib import Path
from typing import Any

from diffy.editing.diff_edit import apply_diff_request, build_diff_messages, extract_unified_diff
from diffy.providers.llm import ModelResponse
from diffy.workspace import Workspace


class FakeChatClient:
    """Mock LLM client returning canned diff replies."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse:
        self.calls.append(list(messages))
        return ModelResponse(
            content=self._replies.pop(0),
            model=model or "openai/gpt-4o-mini",
            prompt_tokens=30,
            completion_tokens=25,
            total_tokens=55,
            cost_usd=0.00003,
            elapsed_seconds=0.2,
        )


def test_build_diff_messages_includes_reference_line_numbers() -> None:
    messages = build_diff_messages(
        user_request="Update x",
        existing_filename="app.py",
        existing_content="a = 1\nb = 2\n",
    )
    user_prompt = messages[1]["content"]
    assert "   1 | a = 1" in user_prompt
    assert "   2 | b = 2" in user_prompt


def test_extract_unified_diff_strips_fences_and_prose() -> None:
    raw = (
        "Here is the patch:\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    extracted = extract_unified_diff(raw)
    assert extracted.startswith("--- a/app.py\n")

    fenced = f"```diff\n{extracted}\n```"
    assert extract_unified_diff(fenced) == extracted


def test_apply_diff_request_succeeds_and_retries_bad_patch(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "def add(a, b):\n    return a - b\n")

    bad_diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a * b\n"
        "+    return a + b\n"
    )
    good_diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )

    fake_llm = FakeChatClient([bad_diff, good_diff])
    previewed_diffs: list[str] = []
    retry_events: list[tuple[int, int, str]] = []

    result = apply_diff_request(
        workspace=workspace,
        llm=fake_llm,
        user_request="Fix add() to return a + b.",
        max_retries=1,
        preview_and_confirm=lambda diff: (previewed_diffs.append(diff) or True),
        on_retry=lambda attempt, total, err: retry_events.append((attempt, total, err)),
    )

    assert result.applied is True
    assert result.error is None
    assert result.attempts == 2
    assert result.total_output_tokens == 50
    assert result.total_elapsed_seconds == 0.4
    # Broken attempt 1 triggers on_retry and never prompts the user; only valid attempt 2 is previewed.
    assert len(retry_events) == 1
    assert retry_events[0][0] == 1 and retry_events[0][1] == 2
    assert len(previewed_diffs) == 1
    assert "-    return a - b" in previewed_diffs[0]
    assert workspace.read_file("calc.py") == "def add(a, b):\n    return a + b\n"


def test_apply_diff_request_respects_user_decline(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    original = "x = 1\n"
    workspace.write_file("app.py", original)

    valid_diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    fake_llm = FakeChatClient([valid_diff])

    result = apply_diff_request(
        workspace=workspace,
        llm=fake_llm,
        user_request="Set x to 2.",
        preview_and_confirm=lambda _diff: False,
    )

    assert result.applied is False
    assert result.error == "User declined to apply the patch."
    assert workspace.read_file("app.py") == original


def test_apply_diff_request_records_failure_when_all_attempts_fail(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    original = "x = 1\n"
    workspace.write_file("app.py", original)

    bad_diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 999\n+x = 2\n"
    fake_llm = FakeChatClient([bad_diff])

    result = apply_diff_request(
        workspace=workspace,
        llm=fake_llm,
        user_request="Set x to 2.",
        max_retries=0,
    )

    assert result.applied is False
    assert result.error is not None
    assert result.attempts == 1
    assert workspace.read_file("app.py") == original
