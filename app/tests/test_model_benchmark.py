"""Unit tests for diffy.benchmarks.model_benchmark (100% mocked LLM + sandbox, $0 API cost)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from diffy.benchmarks.model_benchmark import (
    ModelBenchmarkTask,
    build_model_comparison_table,
    load_model_benchmark_task,
    model_family,
    prepare_clean_workspace_copy,
    run_model_comparison,
)
from diffy.providers.llm import ModelResponse, ToolCall
from diffy.runtime.test_runner import DockerTestRunner, TestFailure, TestRunResult
from diffy.workspace import Workspace


class _ScriptedBenchmarkLLM:
    """Mock LLM returning model-specific tool calls to simulate two distinct models."""

    def __init__(self, scripts: dict[str, list[ModelResponse | Exception]]) -> None:
        self._scripts = {model: list(items) for model, items in scripts.items()}
        self.calls: list[str] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        assert model is not None
        self.calls.append(model)
        queue = self._scripts[model]
        next_item = queue.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeSandboxRunner:
    """Records visible vs. hidden acceptance evaluations without invoking Docker."""

    def __init__(self) -> None:
        self.invocations: list[tuple[Path, dict[str, str] | None, str | None]] = []

    def run(
        self,
        workspace: Workspace,
        extra_files: dict[str, str] | None = None,
        on_waiting: Any = None,
        test_command: str | None = None,
    ) -> TestRunResult:
        self.invocations.append((workspace.root, extra_files, test_command))
        content = workspace.read_file("calc.py")

        if extra_files:
            # Hidden acceptance test expects exact "return round(a / b, 2)"
            if "return round(a / b, 2)" in content:
                return TestRunResult(
                    command=test_command or "pytest",
                    sandbox="fake-docker",
                    timeout_seconds=30.0,
                    exit_code=0,
                    passed=1,
                    failed=0,
                    errors=0,
                    skipped=0,
                    failures=(),
                    raw_output="1 passed in 0.05s",
                )
            return TestRunResult(
                command=test_command or "pytest",
                sandbox="fake-docker",
                timeout_seconds=30.0,
                exit_code=1,
                passed=0,
                failed=1,
                errors=0,
                skipped=0,
                failures=(
                    TestFailure(
                        test_name="tests/_diffy_acceptance_test_accept.py::test_rounding",
                        message="AssertionError: expected 1.67, got 1.6666",
                    ),
                ),
                raw_output="1 failed in 0.05s",
            )

        # Visible test only checks that average() exists.
        if "def average(" in content:
            return TestRunResult(
                command=test_command or "pytest",
                sandbox="fake-docker",
                timeout_seconds=30.0,
                exit_code=0,
                passed=2,
                failed=0,
                errors=0,
                skipped=0,
                failures=(),
                raw_output="2 passed in 0.05s",
            )
        return TestRunResult(
            command=test_command or "pytest",
            sandbox="fake-docker",
            timeout_seconds=30.0,
            exit_code=1,
            passed=1,
            failed=1,
            errors=0,
            skipped=0,
            failures=(TestFailure(test_name="tests/test_calc.py::test_avg", message="missing average"),),
            raw_output="1 failed, 1 passed in 0.05s",
        )


def test_load_demo_average_task_from_evals() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    task_file = repo_root / "evals" / "demo_average_task.json"
    task = load_model_benchmark_task(task_file)

    assert task.name == "demo-average-command"
    assert task.git_revision == "f30af72"
    assert "Average: <amount>" in task.prompt
    assert task.acceptance_test_path is not None
    assert task.acceptance_test_path.name == "test_average_acceptance.py"
    assert task.acceptance_test_path.is_file()
    # Acceptance test must stay outside demo/.
    assert "demo" not in task.acceptance_test_path.parts


def test_prepare_clean_workspace_copy_from_git_revision(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    demo_ws = Workspace(repo_root / "demo")

    extracted_dir = tmp_path / "clean_demo"
    extracted_ws = prepare_clean_workspace_copy(
        source_workspace=demo_ws,
        destination=extracted_dir,
        git_revision="f30af72",
    )

    files = set(extracted_ws.list_files())
    assert {"analytics.py", "expenses.py", "storage.py", "tests/test_expenses.py"}.issubset(files)
    # Commit f30af72 is the baseline right before calculate_average was implemented.
    assert "calculate_average" not in extracted_ws.read_file("analytics.py")


def _make_response(
    *,
    content: str,
    model: str,
    elapsed_seconds: float,
    completion_tokens: int | None,
    cost_usd: float | None,
    tool_calls: tuple[ToolCall, ...] = (),
) -> ModelResponse:
    prompt_tokens = 100 if completion_tokens is not None else None
    total_tokens = (prompt_tokens + completion_tokens) if (prompt_tokens is not None and completion_tokens is not None) else None
    return ModelResponse(
        content=content,
        model=model,
        elapsed_seconds=elapsed_seconds,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        tool_calls=tool_calls,
    )


def test_run_model_comparison_isolates_copies_and_runs_hidden_acceptance(tmp_path: Path) -> None:
    source_dir = tmp_path / "project"
    source_dir.mkdir()
    (source_dir / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (source_dir / "tests").mkdir()
    (source_dir / "tests" / "test_calc.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    acceptance_file = tmp_path / "external_evals" / "test_accept.py"
    acceptance_file.parent.mkdir()
    acceptance_file.write_text("def test_rounding():\n    assert True\n", encoding="utf-8")

    diff_good = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,5 @@\n"
        " def add(a, b):\n"
        "     return a + b\n"
        "+\n"
        "+def average(a, b):\n"
        "+    return round(a / b, 2)\n"
    )
    diff_unrounded = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,5 @@\n"
        " def add(a, b):\n"
        "     return a + b\n"
        "+\n"
        "+def average(a, b):\n"
        "+    return a / b\n"
    )

    llm = _ScriptedBenchmarkLLM(
        {
            "alpha/coder-1": [
                _make_response(
                    content="",
                    model="alpha/coder-1",
                    elapsed_seconds=1.1,
                    completion_tokens=120,
                    cost_usd=0.0005,
                    tool_calls=(
                        ToolCall(id="1", name="read_file", arguments_json=json.dumps({"path": "calc.py"})),
                    ),
                ),
                _make_response(
                    content="",
                    model="alpha/coder-1",
                    elapsed_seconds=1.2,
                    completion_tokens=200,
                    cost_usd=0.0008,
                    tool_calls=(
                        ToolCall(id="2", name="apply_diff", arguments_json=json.dumps({"diff": diff_good})),
                    ),
                ),
                _make_response(
                    content="Implemented rounded average.",
                    model="alpha/coder-1",
                    elapsed_seconds=0.5,
                    completion_tokens=40,
                    cost_usd=0.0002,
                ),
            ],
            "beta/coder-2": [
                _make_response(
                    content="",
                    model="beta/coder-2",
                    elapsed_seconds=0.9,
                    completion_tokens=None,
                    cost_usd=None,
                    tool_calls=(
                        ToolCall(id="3", name="read_file", arguments_json=json.dumps({"path": "calc.py"})),
                    ),
                ),
                _make_response(
                    content="",
                    model="beta/coder-2",
                    elapsed_seconds=1.0,
                    completion_tokens=None,
                    cost_usd=None,
                    tool_calls=(
                        ToolCall(id="4", name="apply_diff", arguments_json=json.dumps({"diff": diff_unrounded})),
                    ),
                ),
                _make_response(
                    content="Implemented average.",
                    model="beta/coder-2",
                    elapsed_seconds=0.4,
                    completion_tokens=None,
                    cost_usd=None,
                ),
            ],
        }
    )

    runner = _FakeSandboxRunner()
    save_dir = tmp_path / "saved_runs"
    task = ModelBenchmarkTask(
        name="calc-average",
        prompt="Add average(a, b) rounded to 2 decimals.",
        acceptance_test_path=acceptance_file,
    )

    report = run_model_comparison(
        source_workspace=Workspace(source_dir),
        llm=llm,
        models=["alpha/coder-1", "beta/coder-2"],
        task=task,
        test_runner=runner,
        max_model_calls=8,
        save_dir=save_dir,
    )

    assert report.same_family_warning is None
    assert len(report.rows) == 2

    row_a, row_b = report.rows
    assert row_a.model_id == "alpha/coder-1"
    assert row_a.visible_test_result is not None and row_a.visible_test_result.verified
    assert row_a.acceptance_test_result is not None and row_a.acceptance_test_result.verified
    assert row_a.output_tokens == 360
    assert row_a.saved_workspace_dir is not None
    # Hidden acceptance test must never be written into the saved workspace directory on disk.
    assert not (row_a.saved_workspace_dir / "tests" / "_diffy_acceptance_test_accept.py").exists()

    assert row_b.model_id == "beta/coder-2"
    assert row_b.visible_test_result is not None and row_b.visible_test_result.verified
    assert row_b.acceptance_test_result is not None and not row_b.acceptance_test_result.verified
    assert row_b.output_tokens is None
    assert row_b.cost_usd is None
    # Source workspace must stay untouched.
    assert "average" not in (source_dir / "calc.py").read_text(encoding="utf-8")

    # Verify table renders both rows and prints 'unavailable' for missing tokens/cost.
    console = Console(record=True, width=160)
    console.print(build_model_comparison_table(report))
    rendered = console.export_text()
    assert "alpha/coder-1" in rendered
    assert "beta/coder-2" in rendered
    assert "PASS (1/1)" in rendered
    assert "FAIL (0p/1f/0e)" in rendered
    assert "unavailable" in rendered


def test_run_model_comparison_records_model_crash_without_aborting_second_model(tmp_path: Path) -> None:
    source_dir = tmp_path / "project"
    source_dir.mkdir()
    (source_dir / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    llm = _ScriptedBenchmarkLLM(
        {
            "openai/bad-model": [RuntimeError("No endpoints found that support tool use")],
            "openai/other-model": [
                _make_response(
                    content="Done without edits.",
                    model="openai/other-model",
                    elapsed_seconds=0.3,
                    completion_tokens=15,
                    cost_usd=0.0001,
                )
            ],
        }
    )

    runner = _FakeSandboxRunner()
    task = ModelBenchmarkTask(name="crash-test", prompt="Do something.")

    report = run_model_comparison(
        source_workspace=Workspace(source_dir),
        llm=llm,
        models=["openai/bad-model", "openai/other-model"],
        task=task,
        test_runner=runner,
        max_model_calls=4,
    )

    assert model_family("openai/bad-model") == "openai"
    assert report.same_family_warning is not None
    assert len(report.rows) == 2
    assert report.rows[0].error_message is not None
    assert "does not support tool calling" in report.rows[0].error_message
    assert report.rows[1].error_message is None
    assert report.rows[1].calls_made == 1


def test_docker_runner_supports_test_command_override(tmp_path: Path) -> None:
    runner = DockerTestRunner(timeout_seconds=15.0)
    cmd = runner.build_docker_run_command(
        staged_dir=tmp_path,
        container_name="diffy-test-accept",
        test_command="python -m pytest -v tests/_diffy_acceptance_test.py",
    )
    assert "--network" in cmd and "none" in cmd
    assert cmd[-4:] == ["python", "-m", "pytest", "-v", "tests/_diffy_acceptance_test.py"][-4:]
    assert "tests/_diffy_acceptance_test.py" in cmd
