"""Milestone 2 side-by-side benchmark comparing whole-file edits vs. unified diffs."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rich.table import Table

from diffy.editing.diff_edit import apply_diff_request
from diffy.editing.whole_file import (
    ChatClient,
    WholeFileParseError,
    apply_whole_file_request,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError


@dataclass(frozen=True)
class BenchmarkRow:
    """Single row in the whole-file vs. diff comparison table."""

    mode: str
    model: str
    edit_applied: bool
    test_result: str
    total_output_tokens: int | None
    elapsed_seconds: float
    cost_usd: float | None
    attempts: int
    notes: str = ""


def _copy_workspace_files(source: Workspace, destination: Path) -> Workspace:
    """Copy all workspace files into a fresh directory for an isolated comparison run."""
    destination.mkdir(parents=True, exist_ok=True)
    copied_workspace = Workspace(destination)
    for rel_path in source.list_files():
        copied_workspace.write_file(rel_path, source.read_file(rel_path))
    return copied_workspace


def _run_test_command(
    test_command: str,
    cwd: Path,
    timeout_seconds: float = 30.0,
) -> tuple[bool, str]:
    """Run the verification test command against a copied workspace."""
    try:
        completed = subprocess.run(
            test_command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return False, f"Test timed out after {timeout_seconds:.0f}s."

    if completed.returncode == 0:
        return True, ""

    error_output = (completed.stderr or completed.stdout or "").strip()
    first_line = error_output.splitlines()[0] if error_output else f"exit code {completed.returncode}"
    return False, first_line


def run_whole_file_vs_diff_benchmark(
    source_workspace: Workspace,
    llm: ChatClient,
    user_request: str,
    test_command: str,
    model: str,
    target_filename: str | None = None,
    max_diff_retries: int = 1,
    test_timeout_seconds: float = 30.0,
) -> list[BenchmarkRow]:
    """Compare whole-file vs. diff edits on identical clean copies of the workspace."""
    with tempfile.TemporaryDirectory(prefix="diffy-bench-") as temp_root_str:
        temp_root = Path(temp_root_str)
        whole_file_workspace = _copy_workspace_files(source_workspace, temp_root / "whole_file")
        diff_workspace = _copy_workspace_files(source_workspace, temp_root / "diff")

        # 1. Whole-file run
        whole_file_row = _run_whole_file_trial(
            workspace=whole_file_workspace,
            llm=llm,
            user_request=user_request,
            test_command=test_command,
            model=model,
            target_filename=target_filename,
            test_timeout_seconds=test_timeout_seconds,
        )

        # 2. Unified-diff run
        diff_row = _run_diff_trial(
            workspace=diff_workspace,
            llm=llm,
            user_request=user_request,
            test_command=test_command,
            model=model,
            target_filename=target_filename,
            max_diff_retries=max_diff_retries,
            test_timeout_seconds=test_timeout_seconds,
        )

    return [whole_file_row, diff_row]


def _run_whole_file_trial(
    workspace: Workspace,
    llm: ChatClient,
    user_request: str,
    test_command: str,
    model: str,
    target_filename: str | None,
    test_timeout_seconds: float,
) -> BenchmarkRow:
    """Execute the whole-file half of the benchmark."""
    try:
        result = apply_whole_file_request(
            workspace=workspace,
            llm=llm,
            user_request=user_request,
            model=model,
            target_filename=target_filename,
        )
    except (WholeFileParseError, WorkspaceBoundaryError, ValueError) as exc:
        return BenchmarkRow(
            mode="whole-file",
            model=model,
            edit_applied=False,
            test_result="FAILED (edit did not apply)",
            total_output_tokens=None,
            elapsed_seconds=0.0,
            cost_usd=None,
            attempts=1,
            notes=str(exc),
        )

    passed, test_notes = _run_test_command(
        test_command=test_command,
        cwd=workspace.root,
        timeout_seconds=test_timeout_seconds,
    )
    return BenchmarkRow(
        mode="whole-file",
        model=result.response.model,
        edit_applied=True,
        test_result="PASS" if passed else "FAIL",
        total_output_tokens=result.response.completion_tokens,
        elapsed_seconds=result.response.elapsed_seconds,
        cost_usd=result.response.cost_usd,
        attempts=1,
        notes=test_notes,
    )


def _run_diff_trial(
    workspace: Workspace,
    llm: ChatClient,
    user_request: str,
    test_command: str,
    model: str,
    target_filename: str | None,
    max_diff_retries: int,
    test_timeout_seconds: float,
) -> BenchmarkRow:
    """Execute the unified-diff half of the benchmark."""
    result = apply_diff_request(
        workspace=workspace,
        llm=llm,
        user_request=user_request,
        model=model,
        target_filename=target_filename,
        max_retries=max_diff_retries,
        preview_and_confirm=None,
    )

    # Spec requirement: if the patch never applies, record a failed edit even if old tests pass.
    if not result.applied:
        return BenchmarkRow(
            mode="diff",
            model=result.model,
            edit_applied=False,
            test_result="FAILED (edit did not apply)",
            total_output_tokens=result.total_output_tokens,
            elapsed_seconds=result.total_elapsed_seconds,
            cost_usd=result.total_cost_usd,
            attempts=result.attempts,
            notes=result.error or "Patch did not apply.",
        )

    passed, test_notes = _run_test_command(
        test_command=test_command,
        cwd=workspace.root,
        timeout_seconds=test_timeout_seconds,
    )
    return BenchmarkRow(
        mode="diff",
        model=result.model,
        edit_applied=True,
        test_result="PASS" if passed else "FAIL",
        total_output_tokens=result.total_output_tokens,
        elapsed_seconds=result.total_elapsed_seconds,
        cost_usd=result.total_cost_usd,
        attempts=result.attempts,
        notes=test_notes,
    )


def build_benchmark_table(rows: list[BenchmarkRow], model: str) -> Table:
    """Format benchmark rows as a Rich table, marking missing measurements as unavailable."""
    table = Table(title=f"Whole-File vs. Diff Comparison ({model})")
    table.add_column("Mode", style="bold cyan", no_wrap=True)
    table.add_column("Test Result", no_wrap=True)
    table.add_column("Output Tokens", justify="right", no_wrap=True)
    table.add_column("Elapsed (incl. retries)", justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    table.add_column("Attempts", justify="right", no_wrap=True)
    table.add_column("Notes")

    for row in rows:
        result_style = "green" if row.test_result == "PASS" else "red"
        tokens_str = (
            str(row.total_output_tokens) if row.total_output_tokens is not None else "unavailable"
        )
        cost_str = f"${row.cost_usd:.6f}" if row.cost_usd is not None else "unavailable"
        table.add_row(
            row.mode,
            f"[{result_style}]{row.test_result}[/{result_style}]",
            tokens_str,
            f"{row.elapsed_seconds:.2f}s",
            cost_str,
            str(row.attempts),
            row.notes,
        )

    return table
