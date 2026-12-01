"""Unit tests for diffy.runtime.test_runner (100% mocked, no Docker daemon required)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from diffy.runtime.test_runner import (
    SANDBOX_DOCKERFILE,
    DockerTestRunner,
    format_test_result_for_model,
    parse_pytest_output,
)
from diffy.workspace import Workspace


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["docker"], returncode=returncode, stdout=stdout, stderr=stderr)


def test_parse_pytest_output_passing_and_failing() -> None:
    failing_output = """
============================= test session starts =============================
tests/test_expenses.py::test_add PASSED                                  [ 50%]
tests/test_expenses.py::test_total FAILED                                [100%]
=========================== short test summary info ===========================
FAILED tests/test_expenses.py::test_total - AssertionError: assert 10.0 == 15.5
========================= 1 failed, 1 passed in 0.12s =========================
"""
    passed, failed, errors, skipped, failures = parse_pytest_output(failing_output)

    assert (passed, failed, errors, skipped) == (1, 1, 0, 0)
    assert len(failures) == 1
    assert failures[0].test_name == "tests/test_expenses.py::test_total"
    assert "AssertionError: assert 10.0 == 15.5" in failures[0].message


def test_parse_pytest_output_extracts_full_error_when_summary_is_truncated() -> None:
    truncated_output = """
================================== FAILURES ===================================
_______________________ test_calculate_min_handles_empty ______________________
tests/test_expenses.py:48: in test_calculate_min_handles_empty
    assert tracker.calculate_min() == 3.50
E   AssertionError: assert 19.99 == 3.5
=========================== short test summary info ===========================
FAILED tests/test_expenses.py::test_calculate_min_handles_empty
========================= 1 failed, 2 passed in 0.15s =========================
"""
    passed, failed, errors, skipped, failures = parse_pytest_output(truncated_output)
    assert (passed, failed, errors, skipped) == (2, 1, 0, 0)
    assert len(failures) == 1
    assert failures[0].test_name == "tests/test_expenses.py::test_calculate_min_handles_empty"
    assert failures[0].message == "AssertionError: assert 19.99 == 3.5"


def test_docker_runner_uses_sealed_flags_and_excludes_secrets(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("expenses.py", "x = 1\n")
    workspace.write_file(".env", "OPENROUTER_API_KEY=super-secret\n")

    recorded_cmds: list[list[str]] = []
    staged_files_seen: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        if cmd[:2] == ["docker", "info"]:
            return _completed(0, "Server Version: 29.9.3")
        if cmd[:3] == ["docker", "image", "inspect"]:
            return _completed(0, "[]")
        if cmd[:2] == ["docker", "run"]:
            # Inspect the staged temp directory passed via -v <dir>:/workspace:ro
            mount_arg = cmd[cmd.index("-v") + 1]
            host_dir = Path(mount_arg.rsplit(":/workspace:ro", maxsplit=1)[0])
            staged_files_seen.extend(
                p.relative_to(host_dir).as_posix() for p in host_dir.rglob("*") if p.is_file()
            )
            return _completed(
                0,
                "tests/test_expenses.py::test_one PASSED\n=== 1 passed in 0.05s ===\n",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = DockerTestRunner(subprocess_runner=fake_run, sleep_fn=lambda _: None)
    result = runner.run(workspace)

    assert result.verified is True
    assert result.passed == 1
    assert result.failed == 0
    assert result.unverified_reason is None

    # Verify strict isolation flags and that .env was excluded from the staged copy.
    docker_run_cmd = recorded_cmds[-1]
    assert "--rm" in docker_run_cmd
    assert "--network" in docker_run_cmd
    assert docker_run_cmd[docker_run_cmd.index("--network") + 1] == "none"
    assert "--read-only" in docker_run_cmd
    assert "-e" not in docker_run_cmd
    assert "expenses.py" in staged_files_seen
    assert ".env" not in staged_files_seen


def test_docker_runner_auto_starts_docker_desktop_async(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("expenses.py", "x = 1\n")

    info_calls = {"count": 0}
    desktop_launched = {"called": False}
    status_updates: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "info"]:
            info_calls["count"] += 1
            # First check fails (engine stopped); second succeeds after auto-launch.
            return _completed(0 if info_calls["count"] >= 2 else 1, stderr="cannot connect")
        if cmd[:3] == ["docker", "image", "inspect"]:
            return _completed(0)
        if cmd[:2] == ["docker", "run"]:
            return _completed(0, "=== 2 passed in 0.08s ===\n")
        raise AssertionError(f"Unexpected command: {cmd}")

    def fake_launcher() -> bool:
        desktop_launched["called"] = True
        return True

    runner = DockerTestRunner(
        subprocess_runner=fake_run,
        docker_desktop_launcher=fake_launcher,
        sleep_fn=lambda _: None,
    )
    runner.start_background_warmup(on_status=status_updates.append)
    result = runner.run(workspace)

    assert desktop_launched["called"] is True
    assert any("Docker Engine is loading" in msg for msg in status_updates)
    assert result.verified is True
    assert result.passed == 2


def test_zero_tests_collected_leaves_edit_unverified(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("expenses.py", "x = 1\n")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "info"] or cmd[:3] == ["docker", "image", "inspect"]:
            return _completed(0)
        return _completed(5, stdout="collected 0 items\n=== no tests ran in 0.01s ===\n")

    runner = DockerTestRunner(subprocess_runner=fake_run, sleep_fn=lambda _: None)
    result = runner.run(workspace)

    assert result.verified is False
    assert result.total_ran == 0
    assert result.unverified_reason == "No tests ran (0 tests collected)."


def test_timeout_kills_container_and_leaves_edit_unverified(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("expenses.py", "while True: pass\n")
    killed_containers: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "info"] or cmd[:3] == ["docker", "image", "inspect"]:
            return _completed(0)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0, output="hanging...")
        if cmd[:3] == ["docker", "rm", "-f"]:
            killed_containers.append(cmd[3])
            return _completed(0)
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = DockerTestRunner(
        timeout_seconds=5.0,
        subprocess_runner=fake_run,
        sleep_fn=lambda _: None,
    )
    result = runner.run(workspace)

    assert result.verified is False
    assert result.timed_out is True
    assert "timed out after 5s" in (result.unverified_reason or "")
    assert len(killed_containers) == 1
    assert killed_containers[0].startswith("diffy-test-")

    formatted = format_test_result_for_model(result)
    assert "UNVERIFIED" in formatted
    assert "Timeout: 5s" in formatted


def test_sandbox_dockerfile_exists_and_runner_handles_image_build_and_errors(tmp_path: Path) -> None:
    assert SANDBOX_DOCKERFILE.is_file()

    workspace = Workspace(tmp_path)
    workspace.write_file("a.py", "x = 1\n")

    # 1. Missing sandbox image triggers `docker build`, then container startup failure (exit 125).
    seen_cmds: list[list[str]] = []

    def fake_build_then_daemon_err(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        if cmd[:2] == ["docker", "info"]:
            return _completed(0)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return _completed(1, stderr="No such image")
        if cmd[:2] == ["docker", "build"]:
            return _completed(0, stdout="Successfully built")
        if cmd[:2] == ["docker", "run"]:
            return _completed(125, stderr="docker: Error response from daemon: image pull failed.")
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = DockerTestRunner(subprocess_runner=fake_build_then_daemon_err, sleep_fn=lambda _: None)
    res_err = runner.run(workspace)
    assert any(cmd[:2] == ["docker", "build"] for cmd in seen_cmds)
    assert res_err.verified is False
    assert res_err.command_error is not None
    assert "Docker container failed" in res_err.command_error

    # 2. Missing `docker` CLI on PATH fails closed cleanly.
    def missing_docker(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("docker not found")

    runner_missing = DockerTestRunner(subprocess_runner=missing_docker, sleep_fn=lambda _: None)
    res_missing = runner_missing.run(workspace)
    assert res_missing.verified is False
    assert res_missing.command_error is not None
    assert "not installed" in res_missing.command_error.lower() or "docker" in res_missing.command_error.lower()
