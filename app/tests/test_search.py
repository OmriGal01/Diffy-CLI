"""Unit tests for diffy.retrieval.search (ripgrep -> grep -> pure-Python fallback & exclusions)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from diffy.retrieval.search import (
    detect_search_backend,
    format_search_result,
    search_workspace_text,
)
from diffy.workspace import Workspace


def test_detect_search_backend_priority() -> None:
    assert detect_search_backend(lambda cmd: "/usr/bin/rg" if cmd == "rg" else None) == "ripgrep"
    assert detect_search_backend(lambda cmd: "/usr/bin/grep" if cmd == "grep" else None) == "grep"
    assert detect_search_backend(lambda _cmd: None) == "python"


def test_python_search_returns_path_line_number_and_line_and_excludes_sensitive_files(
    tmp_path: Path,
) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("analytics.py", "def calculate_min(items):\n    return min(items)\n")
    workspace.write_file("expenses.py", "result = calculate_min(data)\n")
    # Excluded files containing the same keyword must never appear in results.
    workspace.write_file(".env", "NOTE=calculate_min\n")
    workspace.write_file("api_key.pem", "calculate_min\n")
    workspace.write_file(".git/config", "calculate_min\n")
    workspace.write_file(".venv/lib/site.py", "calculate_min\n")
    workspace.write_file("node_modules/pkg/a.js", "calculate_min\n")
    workspace.write_file("__pycache__/a.pyc", "calculate_min\n")

    result = search_workspace_text(
        workspace,
        "calculate_min",
        preferred_backend="python",
    )

    assert result.backend == "python"
    assert result.truncated is False
    assert [(h.path, h.line_number, h.line_text) for h in result.hits] == [
        ("analytics.py", 1, "def calculate_min(items):"),
        ("expenses.py", 1, "result = calculate_min(data)"),
    ]

    formatted = format_search_result(result)
    assert "analytics.py:1: def calculate_min(items):" in formatted
    assert "expenses.py:1: result = calculate_min(data)" in formatted


def test_ripgrep_backend_parses_output_and_enforces_exclusions(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("expenses.py", "total = 0\n")
    workspace.write_file(".env", "SECRET=total\n")

    def fake_rg(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "rg"
        stdout = "./expenses.py:1:total = 0\n./.env:1:SECRET=total\n"
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")

    result = search_workspace_text(
        workspace,
        "total",
        preferred_backend="ripgrep",
        run_fn=fake_rg,
    )

    assert result.backend == "ripgrep"
    assert len(result.hits) == 1
    assert result.hits[0].path == "expenses.py"
    assert result.hits[0].line_number == 1
    assert result.hits[0].line_text == "total = 0"


def test_grep_backend_parses_output_and_falls_back_to_python_if_missing(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("storage.py", "def load_expenses():\n    return []\n")

    def fake_grep(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "grep"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="./storage.py:1:def load_expenses():\n",
            stderr="",
        )

    grep_res = search_workspace_text(
        workspace,
        "load_expenses",
        preferred_backend="grep",
        run_fn=fake_grep,
    )
    assert grep_res.backend == "grep"
    assert len(grep_res.hits) == 1
    assert grep_res.hits[0].path == "storage.py"

    def missing_binary(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("rg not found")

    fallback_res = search_workspace_text(
        workspace,
        "load_expenses",
        preferred_backend="ripgrep",
        which_fn=lambda _cmd: None,
        run_fn=missing_binary,
    )
    assert fallback_res.backend == "python"
    assert len(fallback_res.hits) == 1


def test_search_respects_regex_case_sensitivity_and_max_results(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("a.py", "foo_1\nFOO_2\nfoo_3\n")

    insensitive = search_workspace_text(
        workspace, r"foo_\d", is_regex=True, case_sensitive=False, preferred_backend="python"
    )
    assert len(insensitive.hits) == 3

    sensitive = search_workspace_text(
        workspace, r"foo_\d", is_regex=True, case_sensitive=True, preferred_backend="python"
    )
    assert [h.line_number for h in sensitive.hits] == [1, 3]

    capped = search_workspace_text(
        workspace, "foo", max_results=2, preferred_backend="python"
    )
    assert len(capped.hits) == 2
    assert capped.truncated is True

    with pytest.raises(ValueError):
        search_workspace_text(workspace, "", preferred_backend="python")
