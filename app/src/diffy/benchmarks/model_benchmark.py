"""Generic multi-model coding benchmark with isolated clean copies and hidden acceptance tests."""

from __future__ import annotations

import io
import json
import re
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from diffy.providers.models import classify_model_api_error
from diffy.providers.tracing import TracingManager
from diffy.retrieval.semantic_index import EmbedderProtocol, SemanticCodeIndex
from diffy.runtime.agent import AGENT_SYSTEM_PROMPT, AgentRunResult, ToolChatClient, run_agent_turn
from diffy.runtime.context import ContextManager
from diffy.runtime.test_runner import TestRunResult
from diffy.runtime.tools import ToolSessionState, build_default_tool_registry
from diffy.workspace import Workspace

DEFAULT_MODEL_COMPARE_MAX_CALLS = 12
_SAFE_SLUG_PATTERN = re.compile(r"[^a-zA-Z0-9._-]+")


class BenchmarkTestRunner(Protocol):
    """Test runner interface supporting visible and staged hidden-test runs in the same sandbox."""

    def run(
        self,
        workspace: Workspace,
        extra_files: dict[str, str] | None = None,
        on_waiting: Callable[[str], None] | None = None,
        test_command: str | None = None,
    ) -> TestRunResult: ...


@dataclass(frozen=True)
class ModelBenchmarkTask:
    """Project-agnostic definition of one coding benchmark task."""

    name: str
    prompt: str
    git_revision: str | None = None
    acceptance_test_path: Path | None = None
    description: str = ""


@dataclass(frozen=True)
class ModelBenchmarkRow:
    """Recorded agent execution and post-run sandbox evaluation for one model."""

    model_id: str
    family: str
    saved_workspace_dir: Path | None
    agent_result: AgentRunResult | None
    visible_test_result: TestRunResult | None
    acceptance_test_result: TestRunResult | None
    elapsed_seconds: float
    error_message: str | None = None

    @property
    def calls_made(self) -> int:
        return self.agent_result.calls_made if self.agent_result is not None else 0

    @property
    def max_model_calls(self) -> int:
        return self.agent_result.max_model_calls if self.agent_result is not None else 0

    @property
    def output_tokens(self) -> int | None:
        return self.agent_result.total_output_tokens if self.agent_result is not None else None

    @property
    def cost_usd(self) -> float | None:
        return self.agent_result.total_cost_usd if self.agent_result is not None else None

    @property
    def stop_reason(self) -> str:
        if self.error_message:
            return "error"
        if self.agent_result is not None:
            return self.agent_result.stop_reason
        return "unknown"


@dataclass(frozen=True)
class ModelComparisonReport:
    """Complete summary of a multi-model benchmark run."""

    task: ModelBenchmarkTask
    max_model_calls: int
    rows: tuple[ModelBenchmarkRow, ...]
    same_family_warning: str | None = None


def model_family(model_id: str) -> str:
    """Extract the provider/family prefix of an OpenRouter model ID (e.g. 'openai/gpt-5-mini' -> 'openai')."""
    cleaned = model_id.strip().lower()
    if "/" in cleaned:
        return cleaned.split("/", 1)[0]
    return cleaned


def _model_slug(model_id: str, index: int) -> str:
    """Create a filesystem-safe directory name for a saved model workspace copy."""
    safe = _SAFE_SLUG_PATTERN.sub("_", model_id.strip()).strip("._-")
    return f"{index + 1}_{safe or 'model'}"


def load_model_benchmark_task(path: Path) -> ModelBenchmarkTask:
    """Load a project-specific benchmark task definition from a JSON file outside the workspace."""
    resolved = path.expanduser().resolve()
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {resolved}.")

    prompt = str(raw.get("prompt") or "").strip()
    if not prompt:
        raise ValueError(f"Task file {resolved} must contain a non-empty 'prompt' string.")

    name = str(raw.get("name") or resolved.stem).strip()
    description = str(raw.get("description") or "").strip()

    raw_revision = raw.get("git_revision")
    git_revision = str(raw_revision).strip() if raw_revision is not None and str(raw_revision).strip() else None

    acceptance_test_path: Path | None = None
    raw_acceptance = raw.get("acceptance_test")
    if raw_acceptance is not None and str(raw_acceptance).strip():
        candidate = Path(str(raw_acceptance).strip())
        if not candidate.is_absolute():
            candidate = (resolved.parent / candidate).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Acceptance test file referenced by {resolved} was not found: {candidate}"
            )
        acceptance_test_path = candidate

    return ModelBenchmarkTask(
        name=name,
        prompt=prompt,
        git_revision=git_revision,
        acceptance_test_path=acceptance_test_path,
        description=description,
    )


def _find_git_repo_root(path: Path) -> Path:
    """Return the Git repository top-level directory containing `path`."""
    completed = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        stderr = completed.stderr.strip() or "not a git repository"
        raise RuntimeError(f"Could not locate Git repository for {path}: {stderr}")
    return Path(completed.stdout.strip()).resolve()


def _extract_git_revision_workspace(
    workspace_path: Path,
    git_revision: str,
    destination: Path,
) -> None:
    """Extract a clean snapshot of `workspace_path` at `git_revision` via `git archive`."""
    resolved_workspace = workspace_path.expanduser().resolve()
    repo_root = _find_git_repo_root(resolved_workspace)

    try:
        rel_path = resolved_workspace.relative_to(repo_root).as_posix()
    except ValueError as exc:
        raise RuntimeError(
            f"Workspace {resolved_workspace} is outside Git repo {repo_root}."
        ) from exc

    tree_spec = git_revision if rel_path in ("", ".") else f"{git_revision}:{rel_path}"
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", tree_spec],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        err_text = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Failed to export Git revision '{tree_spec}': {err_text or 'unknown git archive error'}"
        )

    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(completed.stdout), mode="r:") as archive:
        # Use Python 3.12+ data filter to prevent unsafe paths or symlinks during extraction.
        archive.extractall(path=destination, filter="data")


def _copy_clean_workspace(source_workspace: Workspace, destination: Path) -> None:
    """Copy clean text files from `source_workspace` into a fresh directory."""
    destination.mkdir(parents=True, exist_ok=True)
    for rel_path in source_workspace.list_files():
        target = destination / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source_workspace.read_file(rel_path), encoding="utf-8")


def prepare_clean_workspace_copy(
    source_workspace: Workspace,
    destination: Path,
    git_revision: str | None = None,
    extra_ignores: tuple[str, ...] = (),
) -> Workspace:
    """Populate `destination` with a clean baseline copy (from Git or the live workspace)."""
    if git_revision:
        _extract_git_revision_workspace(source_workspace.root, git_revision, destination)
    else:
        _copy_clean_workspace(source_workspace, destination)
    return Workspace(destination, extra_ignores=extra_ignores)


def _evaluate_hidden_acceptance_test(
    workspace: Workspace,
    acceptance_test_path: Path,
    test_runner: BenchmarkTestRunner,
    on_waiting: Callable[[str], None] | None = None,
) -> TestRunResult:
    """Stage the external acceptance test strictly inside the disposable Docker copy and run it."""
    acceptance_source = acceptance_test_path.read_text(encoding="utf-8")
    staged_rel_path = f"tests/_diffy_acceptance_{acceptance_test_path.name}"
    acceptance_cmd = (
        f"python -m pytest -v --tb=short -o cache_dir=/tmp/pytest_cache {staged_rel_path}"
    )
    return test_runner.run(
        workspace,
        extra_files={staged_rel_path: acceptance_source},
        on_waiting=on_waiting,
        test_command=acceptance_cmd,
    )


def run_model_comparison(
    source_workspace: Workspace,
    llm: ToolChatClient,
    models: list[str],
    task: ModelBenchmarkTask,
    test_runner: BenchmarkTestRunner,
    max_model_calls: int = DEFAULT_MODEL_COMPARE_MAX_CALLS,
    embedder: EmbedderProtocol | None = None,
    tracer: TracingManager | None = None,
    save_dir: Path | None = None,
    extra_ignores: tuple[str, ...] = (),
    on_progress: Callable[[str], None] | None = None,
    on_waiting: Callable[[str], None] | None = None,
) -> ModelComparisonReport:
    """Run multiple models on identical clean copies, then evaluate all saved copies in one sandbox."""
    if len(models) < 2:
        raise ValueError("Provide at least two models to compare.")

    families = [model_family(model_id) for model_id in models]
    same_family_warning: str | None = None
    if len(set(families)) < len(families):
        same_family_warning = (
            "Warning: selected models share a provider/family "
            f"({', '.join(families)}). For Milestone 7, compare models from different families."
        )

    def _emit(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    def _run_all_in_root(root_dir: Path, keep_saved_paths: bool) -> ModelComparisonReport:
        staged_workspaces: list[tuple[str, str, Workspace, AgentRunResult | None, float, str | None]] = []

        # Phase 1: Run every model sequentially on its own clean baseline copy with identical tools.
        for idx, model_id in enumerate(models):
            family = model_family(model_id)
            slug = _model_slug(model_id, idx)
            model_dir = root_dir / slug
            _emit(
                f"[{idx + 1}/{len(models)}] Preparing clean copy for {model_id}"
                + (f" (git {task.git_revision})" if task.git_revision else "")
                + "..."
            )
            model_ws = prepare_clean_workspace_copy(
                source_workspace=source_workspace,
                destination=model_dir,
                git_revision=task.git_revision,
                extra_ignores=extra_ignores,
            )

            tool_state = ToolSessionState()
            semantic_index = (
                SemanticCodeIndex(workspace=model_ws, embedder=embedder)
                if embedder is not None
                else None
            )
            tools = build_default_tool_registry(
                workspace=model_ws,
                auto_approve=True,
                test_runner=test_runner,
                semantic_index=semantic_index,
                state=tool_state,
                on_embedder_waiting=on_waiting,
            )
            context = ContextManager(system_prompt=AGENT_SYSTEM_PROMPT)

            _emit(
                f"[{idx + 1}/{len(models)}] Running agent turn for {model_id} "
                f"(limit={max_model_calls} calls)..."
            )
            started = time.perf_counter()
            agent_result: AgentRunResult | None = None
            error_message: str | None = None
            try:
                agent_result = run_agent_turn(
                    user_request=task.prompt,
                    llm=llm,
                    tools=tools,
                    context=context,
                    model=model_id,
                    max_model_calls=max_model_calls,
                    tracer=tracer,
                    workspace=model_ws,
                    test_runner=test_runner,
                    tool_state=tool_state,
                )
            except Exception as exc:
                classified = classify_model_api_error(model_id, exc)
                error_message = classified or f"{type(exc).__name__}: {exc}"
                _emit(f"[{idx + 1}/{len(models)}] Run failed for {model_id}: {error_message}")
            elapsed = time.perf_counter() - started

            if agent_result is not None:
                _emit(
                    f"[{idx + 1}/{len(models)}] Finished {model_id}: "
                    f"stop={agent_result.stop_reason}, calls={agent_result.calls_made}/{max_model_calls}, "
                    f"elapsed={elapsed:.1f}s"
                )

            staged_workspaces.append(
                (model_id, family, model_ws, agent_result, elapsed, error_message)
            )

        # Phase 2: After ALL runs have stopped, evaluate every saved copy in the same sandbox.
        rows: list[ModelBenchmarkRow] = []
        for idx, (model_id, family, model_ws, agent_result, elapsed, error_message) in enumerate(
            staged_workspaces
        ):
            _emit(
                f"[Eval {idx + 1}/{len(staged_workspaces)}] Running visible unit tests for {model_id}..."
            )
            try:
                visible_result: TestRunResult | None = test_runner.run(
                    model_ws,
                    on_waiting=on_waiting,
                )
            except Exception as exc:
                visible_result = TestRunResult(
                    command="visible tests",
                    sandbox="unknown",
                    timeout_seconds=0.0,
                    exit_code=None,
                    passed=0,
                    failed=0,
                    errors=0,
                    skipped=0,
                    failures=(),
                    raw_output="",
                    timed_out=False,
                    command_error=f"Evaluation crashed: {exc}",
                )

            acceptance_result: TestRunResult | None = None
            if task.acceptance_test_path is not None:
                _emit(
                    f"[Eval {idx + 1}/{len(staged_workspaces)}] Running hidden acceptance test "
                    f"({task.acceptance_test_path.name}) for {model_id}..."
                )
                try:
                    acceptance_result = _evaluate_hidden_acceptance_test(
                        workspace=model_ws,
                        acceptance_test_path=task.acceptance_test_path,
                        test_runner=test_runner,
                        on_waiting=on_waiting,
                    )
                except Exception as exc:
                    acceptance_result = TestRunResult(
                        command=str(task.acceptance_test_path.name),
                        sandbox="unknown",
                        timeout_seconds=0.0,
                        exit_code=None,
                        passed=0,
                        failed=0,
                        errors=0,
                        skipped=0,
                        failures=(),
                        raw_output="",
                        timed_out=False,
                        command_error=f"Acceptance evaluation crashed: {exc}",
                    )

            rows.append(
                ModelBenchmarkRow(
                    model_id=model_id,
                    family=family,
                    saved_workspace_dir=model_ws.root if keep_saved_paths else None,
                    agent_result=agent_result,
                    visible_test_result=visible_result,
                    acceptance_test_result=acceptance_result,
                    elapsed_seconds=elapsed,
                    error_message=error_message,
                )
            )

        return ModelComparisonReport(
            task=task,
            max_model_calls=max_model_calls,
            rows=tuple(rows),
            same_family_warning=same_family_warning,
        )

    if save_dir is not None:
        resolved_save = save_dir.expanduser().resolve()
        resolved_save.mkdir(parents=True, exist_ok=True)
        return _run_all_in_root(resolved_save, keep_saved_paths=True)

    with tempfile.TemporaryDirectory(prefix="diffy-model-compare-") as temp_root:
        return _run_all_in_root(Path(temp_root), keep_saved_paths=False)


def _format_test_cell(result: TestRunResult | None, *, not_configured_label: str = "N/A") -> str:
    """Format a TestRunResult cleanly for a Rich table cell."""
    if result is None:
        return f"[dim]{not_configured_label}[/dim]"
    if result.verified:
        return f"[green]PASS ({result.passed}/{result.total_ran})[/green]"
    if result.timed_out:
        return f"[red]TIMEOUT ({result.timeout_seconds:.0f}s)[/red]"
    if result.command_error:
        return "[red]ERROR[/red]"
    if result.total_ran == 0:
        return "[red]FAIL (0 tests)[/red]"
    return f"[red]FAIL ({result.passed}p/{result.failed}f/{result.errors}e)[/red]"


def _format_notes_cell(row: ModelBenchmarkRow, max_model_calls: int) -> str:
    """Summarize stop reason, API errors, or acceptance failure reasons concisely."""
    notes: list[str] = []
    if row.error_message:
        notes.append(f"error: {row.error_message}")
    elif row.agent_result is not None:
        notes.append(row.agent_result.stop_reason)
    else:
        notes.append("no run result")

    if row.visible_test_result is not None and row.visible_test_result.command_error:
        notes.append(f"visible: {row.visible_test_result.command_error}")
    if row.acceptance_test_result is not None and not row.acceptance_test_result.verified:
        if row.acceptance_test_result.command_error:
            notes.append(f"accept: {row.acceptance_test_result.command_error}")
        elif row.acceptance_test_result.failures:
            first_failure = row.acceptance_test_result.failures[0]
            notes.append(f"accept failed: {first_failure.message}")
    return escape("; ".join(notes))


def build_model_comparison_table(report: ModelComparisonReport) -> Table:
    """Render a 1-row-per-model Rich comparison table."""
    title = f"Model Comparison: {report.task.name}"
    if report.task.git_revision:
        title += f" (baseline git {report.task.git_revision})"

    table = Table(title=title, show_lines=True)
    table.add_column("Model", style="bold cyan", no_wrap=True)
    table.add_column("Visible Tests", justify="center")
    table.add_column("Acceptance Test", justify="center")
    table.add_column("Calls", justify="right")
    table.add_column("Elapsed", justify="right")
    table.add_column("Output Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Stop Reason / Notes")

    for row in report.rows:
        calls_text = (
            f"{row.calls_made}/{report.max_model_calls}"
            if row.agent_result is not None
            else f"0/{report.max_model_calls}"
        )
        elapsed_text = f"{row.elapsed_seconds:.1f}s"
        tokens_text = (
            f"{row.output_tokens:,}" if row.output_tokens is not None else "unavailable"
        )
        cost_text = f"${row.cost_usd:.5f}" if row.cost_usd is not None else "unavailable"

        table.add_row(
            escape(row.model_id),
            _format_test_cell(row.visible_test_result),
            _format_test_cell(row.acceptance_test_result),
            calls_text,
            elapsed_text,
            tokens_text,
            cost_text,
            _format_notes_cell(row, report.max_model_calls),
        )

    return table


def print_model_comparison_report(console: Console, report: ModelComparisonReport) -> None:
    """Print the model comparison table plus any warnings or saved workspace paths."""
    if report.same_family_warning:
        console.print(f"[yellow]{escape(report.same_family_warning)}[/yellow]")

    console.print(build_model_comparison_table(report))

    saved_dirs = [
        (row.model_id, row.saved_workspace_dir)
        for row in report.rows
        if row.saved_workspace_dir is not None
    ]
    if saved_dirs:
        console.print("[dim]Saved workspace copies:[/dim]")
        for model_id, saved_path in saved_dirs:
            console.print(f"  [dim]{escape(model_id)} -> {escape(str(saved_path))}[/dim]")
