"""Unit tests for diffy.benchmarks.diff_benchmark using a mocked LLM client."""

import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console

from diffy.benchmarks.diff_benchmark import build_benchmark_table, run_whole_file_vs_diff_benchmark
from diffy.providers.llm import ModelResponse
from diffy.workspace import Workspace


class FakeBenchmarkClient:
    """Mock LLM client returning canned responses with controllable usage stats."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse:
        return self._responses.pop(0)


def test_benchmark_compares_whole_file_and_diff_without_modifying_source(tmp_path: Path) -> None:
    source = Workspace(tmp_path)
    original_code = "def add(a, b):\n    return a - b\n"
    source.write_file("calc.py", original_code)

    whole_file_reply = json.dumps(
        {
            "filename": "calc.py",
            "content": "def add(a, b):\n    return a + b\n",
            "summary": "Fixed add()",
        }
    )
    diff_reply = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )

    fake_llm = FakeBenchmarkClient(
        [
            ModelResponse(
                content=whole_file_reply,
                model="google/gemini-2.5-flash",
                prompt_tokens=50,
                completion_tokens=120,
                total_tokens=170,
                cost_usd=0.0005,
                elapsed_seconds=1.5,
            ),
            ModelResponse(
                content=diff_reply,
                model="google/gemini-2.5-flash",
                prompt_tokens=60,
                completion_tokens=35,
                total_tokens=95,
                cost_usd=None,  # Verify missing cost renders as "unavailable"
                elapsed_seconds=0.6,
            ),
        ]
    )

    test_cmd = f'"{sys.executable}" -c "import calc; assert calc.add(2, 3) == 5"'
    rows = run_whole_file_vs_diff_benchmark(
        source_workspace=source,
        llm=fake_llm,
        user_request="Fix add() to return a + b.",
        test_command=test_cmd,
        model="google/gemini-2.5-flash",
    )

    assert len(rows) == 2
    wf_row, diff_row = rows

    assert wf_row.mode == "whole-file"
    assert wf_row.test_result == "PASS"
    assert wf_row.total_output_tokens == 120

    assert diff_row.mode == "diff"
    assert diff_row.test_result == "PASS"
    assert diff_row.total_output_tokens == 35
    assert diff_row.cost_usd is None

    # Source workspace must stay untouched after the benchmark.
    assert source.read_file("calc.py") == original_code

    console = Console(record=True, width=120)
    console.print(build_benchmark_table(rows, model="google/gemini-2.5-flash"))
    rendered = console.export_text()
    assert "unavailable" in rendered
    assert "PASS" in rendered


def test_benchmark_records_failed_edit_even_if_old_tests_pass(tmp_path: Path) -> None:
    source = Workspace(tmp_path)
    source.write_file("calc.py", "def add(a, b):\n    return a + b\n")

    whole_file_reply = json.dumps(
        {
            "filename": "calc.py",
            "content": "def add(a, b):\n    return a + b\n",
            "summary": "No change",
        }
    )
    bad_diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-nonexistent_line\n"
        "+broken\n"
    )

    fake_llm = FakeBenchmarkClient(
        [
            ModelResponse(
                content=whole_file_reply,
                model="openai/gpt-4o-mini",
                prompt_tokens=20,
                completion_tokens=40,
                total_tokens=60,
                cost_usd=0.0001,
                elapsed_seconds=0.5,
            ),
            ModelResponse(
                content=bad_diff,
                model="openai/gpt-4o-mini",
                prompt_tokens=20,
                completion_tokens=25,
                total_tokens=45,
                cost_usd=0.00005,
                elapsed_seconds=0.4,
            ),
        ]
    )

    # This test would pass on the unmodified file, but the diff never applied!
    always_passing_test = f'"{sys.executable}" -c "import calc; assert calc.add(2, 3) == 5"'
    rows = run_whole_file_vs_diff_benchmark(
        source_workspace=source,
        llm=fake_llm,
        user_request="Add docstring.",
        test_command=always_passing_test,
        model="openai/gpt-4o-mini",
        max_diff_retries=0,
    )

    assert rows[0].test_result == "PASS"
    assert rows[1].edit_applied is False
    assert rows[1].test_result == "FAILED (edit did not apply)"
