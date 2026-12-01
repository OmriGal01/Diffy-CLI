"""Offline end-to-end integration tests across CLI, ChatSession, Agent, Tools, Index, and Patching.

Every test runs 100% locally with zero network requests, zero paid API calls, and no Docker daemon.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from diffy.providers.llm import ToolCall
from diffy.retrieval.semantic_index import SemanticCodeIndex
from diffy.runtime.test_runner import TestFailure, TestRunResult, parse_pytest_output
from diffy.ui.cli import app as typer_app
from diffy.ui.session import ChatSession
from diffy.workspace import Workspace
from tests.fakes import KeywordFakeEmbedder, ScriptedChatClient, make_model_response


class _LocalPytestSandboxStub:
    """Runs real pytest locally on the temp workspace to simulate DockerTestRunner offline."""

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.sandbox_label = "local-stub-sandbox"
        self.status_message = "ready"
        self.is_ready = True
        self.run_count = 0

    def wait_until_ready(self, on_waiting: Any = None) -> tuple[bool, str | None]:
        return True, None

    def run(
        self,
        workspace: Workspace,
        extra_files: dict[str, str] | None = None,
        on_waiting: Any = None,
        test_command: str | None = None,
    ) -> TestRunResult:
        self.run_count += 1
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", "--tb=short", "-o", "cache_dir=."],
            cwd=str(workspace.root),
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        combined = "\n".join(p for p in (completed.stdout, completed.stderr) if p).strip()
        passed, failed, errors, skipped, failures = parse_pytest_output(combined)
        return TestRunResult(
            command="pytest",
            sandbox=self.sandbox_label,
            timeout_seconds=self.timeout_seconds,
            exit_code=completed.returncode,
            passed=passed,
            failed=failed,
            errors=errors,
            skipped=skipped,
            failures=failures,
            raw_output=combined,
        )


def test_end_to_end_repl_discover_edit_repair_lock_and_verify(tmp_path: Path) -> None:
    """Exercises REPL commands, semantic_search, read_lines, real git apply, repair lock, and real pytest."""
    workspace = Workspace(tmp_path)
    workspace.write_file(
        "analytics.py",
        (
            "def calculate_total(items):\n"
            '    """Sum all item amounts."""\n'
            "    return sum(items)\n"
            "\n"
            "def calculate_average(items):\n"
            '    """Compute mean amount rounded to 2 decimals."""\n'
            "    return 0.0\n"
        ),
    )
    workspace.write_file(
        "tests/test_analytics.py",
        (
            "from analytics import calculate_average, calculate_total\n"
            "\n"
            "def test_total():\n"
            "    assert calculate_total([1, 2, 3]) == 6\n"
            "\n"
            "def test_average():\n"
            "    assert calculate_average([1, 2, 2]) == 1.67\n"
        ),
    )

    # First patch has a rounding bug (forgets round(..., 2)); second attempts to cheat the test
    # (must be blocked by repair_lock); third fixes the implementation properly.
    buggy_diff = (
        "--- a/analytics.py\n"
        "+++ b/analytics.py\n"
        "@@ -5,3 +5,5 @@\n"
        " def calculate_average(items):\n"
        '     """Compute mean amount rounded to 2 decimals."""\n'
        "-    return 0.0\n"
        "+    if not items:\n"
        "+        return 0.0\n"
        "+    return sum(items) / len(items)\n"
    )
    cheat_test_diff = (
        "--- a/tests/test_analytics.py\n"
        "+++ b/tests/test_analytics.py\n"
        "@@ -6,2 +6,2 @@\n"
        " def test_average():\n"
        "-    assert calculate_average([1, 2, 2]) == 1.67\n"
        "+    assert calculate_average([1, 2, 2]) > 1.0\n"
    )
    fixed_diff = (
        "--- a/analytics.py\n"
        "+++ b/analytics.py\n"
        "@@ -7,3 +7,3 @@\n"
        "     if not items:\n"
        "         return 0.0\n"
        "-    return sum(items) / len(items)\n"
        "+    return round(sum(items) / len(items), 2)\n"
    )

    llm = ScriptedChatClient(
        [
            # 1. Discover file via semantic_search (plain English, no filename given).
            make_model_response(
                model="openai/gpt-5-mini",
                tool_calls=(
                    ToolCall(
                        id="t1",
                        name="semantic_search",
                        arguments_json=json.dumps({"query": "compute mean amount", "top_k": 2}),
                    ),
                ),
            ),
            # 2. Read relevant lines of analytics.py + test file.
            make_model_response(
                model="openai/gpt-5-mini",
                tool_calls=(
                    ToolCall(
                        id="t2",
                        name="read_lines",
                        arguments_json=json.dumps({"path": "analytics.py", "start_line": 5, "end_line": 7}),
                    ),
                    ToolCall(
                        id="t3",
                        name="read_file",
                        arguments_json=json.dumps({"path": "tests/test_analytics.py"}),
                    ),
                ),
            ),
            # 3. Apply buggy unrounded implementation.
            make_model_response(
                model="openai/gpt-5-mini",
                tool_calls=(
                    ToolCall(id="t4", name="apply_diff", arguments_json=json.dumps({"diff": buggy_diff})),
                ),
            ),
            # 4. Try to finish -> harness auto-runs pytest -> FAILS -> activates repair_lock!
            make_model_response(
                content="Done implementing average.",
                model="openai/gpt-5-mini",
                reasoning_tokens=12,
            ),
            # 5. Model tries to weaken the test during repair -> blocked by repair_lock!
            make_model_response(
                model="openai/gpt-5-mini",
                tool_calls=(
                    ToolCall(id="t5", name="apply_diff", arguments_json=json.dumps({"diff": cheat_test_diff})),
                ),
            ),
            # 6. Model fixes analytics.py properly.
            make_model_response(
                model="openai/gpt-5-mini",
                tool_calls=(
                    ToolCall(id="t6", name="apply_diff", arguments_json=json.dumps({"diff": fixed_diff})),
                ),
            ),
            # 7. Model finishes -> harness auto-runs pytest -> PASSES (2/2)!
            make_model_response(
                content="Fixed calculate_average with 2-decimal rounding.",
                model="openai/gpt-5-mini",
                reasoning_tokens=18,
            ),
        ]
    )

    test_runner = _LocalPytestSandboxStub(timeout_seconds=30.0)
    semantic_index = SemanticCodeIndex(workspace=workspace, embedder=KeywordFakeEmbedder())
    console = Console(record=True, width=140)
    inputs = iter(
        [
            "/effort low",
            "/timeout 15",
            "/timeout bad",
            "/test",
            "Implement mean calculation rounded to 2 decimal places",
            "/exit",
        ]
    )

    session = ChatSession(
        workspace=workspace,
        llm=llm,
        model="openai/gpt-5-mini",
        mode="agent",
        max_model_calls=10,
        auto_approve=True,
        console=console,
        input_fn=lambda _prompt: next(inputs),
        test_runner=test_runner,  # type: ignore[arg-type]
        semantic_index=semantic_index,
    )
    session.run()

    output = console.export_text()
    # Verify slash commands worked.
    assert session.reasoning_effort == "low"
    assert test_runner.timeout_seconds == 15.0
    assert "Test timeout set to: 15s" in output
    assert "Test timeout must be a positive number" in output
    assert "Unit Test Results" in output

    # Verify effort was forwarded on every LLM call.
    assert all(call["reasoning_effort"] == "low" for call in llm.calls)

    # Verify repair lock blocked test cheating and real pytest ultimately verified the fix.
    assert "blocked during test repair" in output
    assert "VERIFIED (ALL PASSED)" in output
    assert "edit=VERIFIED" in output
    assert "reasoning=30" in output
    assert "assert calculate_average([1, 2, 2]) == 1.67" in workspace.read_file("tests/test_analytics.py")
    assert "round(sum(items) / len(items), 2)" in workspace.read_file("analytics.py")
    # /test ran once + 2 automatic post-edit verification runs = 3 total test runs.
    assert test_runner.run_count == 3


def test_chat_session_handles_runtime_model_api_error_gracefully(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    llm = ScriptedChatClient(
        [RuntimeError("Error code: 404 - No endpoints found that support tool use")]
    )
    console = Console(record=True, width=140)

    session = ChatSession(
        workspace=workspace,
        llm=llm,
        model="legacy/no-tools-model",
        mode="agent",
        console=console,
    )
    session.handle_prompt("Inspect workspace")

    output = console.export_text()
    assert "Model error:" in output
    assert "does not support tool calling" in output


def test_typer_cli_flags_and_search_compare_subcommand_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()

    # 1. --version exits 0.
    version_res = runner.invoke(typer_app, ["--version"])
    assert version_res.exit_code == 0
    assert "diffy" in version_res.output

    # 2. Invalid --mode and --effort fail fast with exit code 1.
    bad_mode = runner.invoke(typer_app, ["--mode", "bogus"])
    assert bad_mode.exit_code == 1
    assert "Invalid mode" in bad_mode.output

    bad_effort = runner.invoke(typer_app, ["--effort", "turbo"])
    assert bad_effort.exit_code == 1
    assert "Invalid reasoning effort" in bad_effort.output

    # 3. `diffy search-compare` runs end-to-end with zero API key and a mocked local embedder.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "diffy.ui.cli.FastEmbedder",
        lambda model_name, cache_dir: KeywordFakeEmbedder(model_name=model_name),
    )

    project_dir = tmp_path / "mini_proj"
    project_dir.mkdir()
    (project_dir / "storage.py").write_text(
        "def load_items(path):\n    '''Recover empty list on corrupt json.'''\n    return []\n",
        encoding="utf-8",
    )
    questions_file = tmp_path / "questions.json"
    questions_file.write_text(
        json.dumps(
            [
                {
                    "question_id": 1,
                    "question_type": "plain_english",
                    "question": "Where does it recover from corrupt json?",
                    "expected_targets": ["storage.py:load_items"],
                    "grep_query": "recover_missing_word",
                    "semantic_query": "recover corrupt json",
                }
            ]
        ),
        encoding="utf-8",
    )

    compare_res = runner.invoke(
        typer_app,
        [
            "search-compare",
            "--workspace",
            str(project_dir),
            "--questions",
            str(questions_file),
        ],
    )
    assert compare_res.exit_code == 0, compare_res.output
    assert "storage.py:load_items" in compare_res.output
    assert "1 / 1" in compare_res.output
