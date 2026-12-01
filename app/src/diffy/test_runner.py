"""Disposable Docker test sandbox with async engine warmup, timeout enforcement, and pytest parsing."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diffy.workspace import Workspace

DEFAULT_SANDBOX_IMAGE = "diffy-test-sandbox:latest"
DEFAULT_TEST_COMMAND = "python -m pytest -v --tb=short -o cache_dir=/tmp/pytest_cache"
DEFAULT_TEST_TIMEOUT_SECONDS = 30.0
DEFAULT_DOCKER_STARTUP_TIMEOUT_SECONDS = 60.0

SANDBOX_DOCKERFILE = Path(__file__).resolve().parents[2] / "sandbox.Dockerfile"

_SUMMARY_COUNT_PATTERN = re.compile(
    r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)\b",
    re.IGNORECASE,
)
_FAILED_LINE_PATTERN = re.compile(r"^(?:FAILED|ERROR)\s+([^\s]+)(?:\s+-\s+(.*))?$")
_FAILURE_SECTION_HEADER = re.compile(r"^_{3,}\s+([^\s]+)\s+_{3,}$")
_SECRET_FILENAME_PREFIXES = (".env",)


@dataclass(frozen=True)
class TestFailure:
    """Name and error message of a single failing or erroring unit test."""

    __test__ = False

    test_name: str
    message: str


@dataclass(frozen=True)
class TestRunResult:
    """Structured outcome from running a workspace's test suite inside the sandbox."""

    __test__ = False

    command: str
    sandbox: str
    timeout_seconds: float
    exit_code: int | None
    passed: int
    failed: int
    errors: int
    skipped: int
    failures: tuple[TestFailure, ...]
    raw_output: str
    timed_out: bool = False
    command_error: str | None = None

    @property
    def total_ran(self) -> int:
        return self.passed + self.failed + self.errors + self.skipped

    @property
    def verified(self) -> bool:
        """Fail-closed check: an edit is verified ONLY if tests actually ran and all passed."""
        return (
            not self.timed_out
            and self.command_error is None
            and self.exit_code == 0
            and self.total_ran > 0
            and self.failed == 0
            and self.errors == 0
        )

    @property
    def unverified_reason(self) -> str | None:
        """Human-readable explanation whenever verified is False."""
        if self.timed_out:
            return f"Test command timed out after {self.timeout_seconds:.0f}s."
        if self.command_error is not None:
            return self.command_error
        if self.total_ran == 0:
            return "No tests ran (0 tests collected)."
        if self.failed > 0 or self.errors > 0 or self.exit_code != 0:
            return (
                f"{self.failed} failed, {self.errors} error(s) "
                f"(exit code {self.exit_code})."
            )
        return None


def _extract_failure_details_by_short_name(lines: list[str]) -> dict[str, str]:
    """Pull full 'E   ...' error lines from pytest's FAILURES section keyed by test name."""
    details: dict[str, str] = {}
    current_test: str | None = None
    error_lines: list[str] = []

    def _flush() -> None:
        if current_test and error_lines:
            details[current_test] = " | ".join(error_lines)

    for line in lines:
        header_match = _FAILURE_SECTION_HEADER.match(line.strip())
        if header_match:
            _flush()
            current_test = header_match.group(1)
            error_lines = []
            continue
        if current_test is not None:
            if line.startswith("===") or line.startswith("---"):
                _flush()
                current_test = None
                error_lines = []
            elif line.startswith("E   "):
                error_lines.append(line[4:].strip())

    _flush()
    return details


def parse_pytest_output(output: str) -> tuple[int, int, int, int, tuple[TestFailure, ...]]:
    """Extract (passed, failed, errors, skipped, failures) from pytest -v --tb=short output."""
    passed = 0
    failed = 0
    errors = 0
    skipped = 0
    failures: list[TestFailure] = []
    seen_failures: set[str] = set()

    lines = output.replace("\r\n", "\n").splitlines()
    detailed_errors = _extract_failure_details_by_short_name(lines)

    # Extract failing/erroring test names and error messages from pytest's short summary lines.
    for line in lines:
        match = _FAILED_LINE_PATTERN.match(line.strip())
        if match:
            test_name = match.group(1)
            summary_msg = (match.group(2) or "").strip()
            short_name = test_name.split("::")[-1]
            # Prefer the full FAILURES-section 'E   ...' line when short summary is missing or truncated.
            if (not summary_msg or summary_msg.endswith("...")) and short_name in detailed_errors:
                message = detailed_errors[short_name]
            else:
                message = summary_msg or "Test failed (see output)."
            if test_name not in seen_failures:
                seen_failures.add(test_name)
                failures.append(TestFailure(test_name=test_name, message=message))

    # Parse counts from the final pytest summary footer line (search from bottom up).
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if " in " in stripped and ("===" in stripped or _SUMMARY_COUNT_PATTERN.search(stripped)):
            counts = _SUMMARY_COUNT_PATTERN.findall(stripped)
            if counts:
                for raw_num, label in counts:
                    num = int(raw_num)
                    key = label.lower()
                    if key == "passed":
                        passed = num
                    elif key == "failed":
                        failed = num
                    elif key.startswith("error"):
                        errors = num
                    elif key == "skipped":
                        skipped = num
                break

    return passed, failed, errors, skipped, tuple(failures)


def format_test_result_for_model(result: TestRunResult) -> str:
    """Serialize a TestRunResult cleanly so the model sees status, counts, and failure details."""
    status = "VERIFIED (ALL PASSED)" if result.verified else f"UNVERIFIED ({result.unverified_reason})"
    lines = [
        f"Command: {result.command}",
        f"Sandbox: {result.sandbox}",
        f"Timeout: {result.timeout_seconds:.0f}s",
        f"Exit status: {result.exit_code if result.exit_code is not None else 'none'}",
        f"Status: {status}",
        f"Summary: {result.passed} passed, {result.failed} failed, {result.errors} errors, {result.skipped} skipped",
    ]

    if result.failures:
        lines.append("Failing tests:")
        for failure in result.failures:
            lines.append(f"  - {failure.test_name}: {failure.message}")

    if result.raw_output.strip():
        lines.append("")
        lines.append("Test output:")
        lines.append(result.raw_output.strip())

    return "\n".join(lines)


def _is_secret_file(rel_path: str) -> bool:
    """Guard against accidentally staging .env files into the test container."""
    name = Path(rel_path).name.lower()
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in _SECRET_FILENAME_PREFIXES)


def _stage_workspace_copy(
    workspace: Workspace,
    destination: Path,
    extra_files: dict[str, str] | None = None,
) -> None:
    """Copy workspace files (excluding secrets) into a fresh disposable host temp folder."""
    for rel_path in workspace.list_files():
        if _is_secret_file(rel_path):
            continue
        target = destination / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(workspace.read_file(rel_path), encoding="utf-8")

    if extra_files:
        for rel_path, content in extra_files.items():
            target = destination / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")


def _default_launch_docker_desktop() -> bool:
    """Best-effort launch of Docker Desktop on Windows or macOS."""
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Docker"
            / "Docker"
            / "Docker Desktop.exe",
            Path(os.environ.get("LOCALAPPDATA", ""))
            / "Docker"
            / "Docker Desktop.exe",
        ]
        for exe in candidates:
            if exe.is_file():
                subprocess.Popen(
                    [str(exe)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
        return False

    if sys.platform == "darwin":
        subprocess.Popen(
            ["open", "-a", "Docker"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True

    return False


SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


class DockerTestRunner:
    """Runs workspace unit tests inside a disposable, no-network, no-secrets Docker container.

    Supports asynchronous background warmup so Docker Desktop (and image checks)
    can load while the user types their first prompt, only blocking when a prompt
    or test run actually needs the engine.
    """

    def __init__(
        self,
        test_command: str = DEFAULT_TEST_COMMAND,
        timeout_seconds: float = DEFAULT_TEST_TIMEOUT_SECONDS,
        sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
        dockerfile_path: Path = SANDBOX_DOCKERFILE,
        startup_timeout_seconds: float = DEFAULT_DOCKER_STARTUP_TIMEOUT_SECONDS,
        auto_start_docker: bool = True,
        subprocess_runner: SubprocessRunner = subprocess.run,
        docker_desktop_launcher: Callable[[], bool] = _default_launch_docker_desktop,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.test_command = test_command
        self.timeout_seconds = timeout_seconds
        self.sandbox_image = sandbox_image
        self.dockerfile_path = dockerfile_path
        self.startup_timeout_seconds = startup_timeout_seconds
        self.auto_start_docker = auto_start_docker
        self._run = subprocess_runner
        self._launch_docker = docker_desktop_launcher
        self._sleep = sleep_fn

        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._warmup_started = False
        self._ready = False
        self._startup_error: str | None = None
        self._status_message = "not checked"

    @property
    def sandbox_label(self) -> str:
        return f"docker ({self.sandbox_image}, --network none, no secrets)"

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def status_message(self) -> str:
        with self._lock:
            return self._status_message

    def _set_status(self, message: str) -> None:
        with self._lock:
            self._status_message = message

    def _docker_engine_responsive(self) -> tuple[bool, str | None]:
        """Check whether the Docker daemon is reachable right now."""
        try:
            check = self._run(
                ["docker", "info"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return check.returncode == 0, (check.stderr or check.stdout or "").strip()
        except FileNotFoundError:
            return False, "Docker CLI ('docker') is not installed or not on PATH."
        except subprocess.TimeoutExpired:
            return False, "Timed out checking Docker Engine status."

    def _ensure_image_exists(self) -> str | None:
        """Verify sandbox image exists, or build it automatically from sandbox.Dockerfile."""
        inspect = self._run(
            ["docker", "image", "inspect", self.sandbox_image],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if inspect.returncode == 0:
            return None

        if not self.dockerfile_path.is_file():
            return (
                f"Docker sandbox image '{self.sandbox_image}' not found and "
                f"{self.dockerfile_path} is missing."
            )

        self._set_status(f"building sandbox image {self.sandbox_image}...")
        build = self._run(
            [
                "docker",
                "build",
                "-f",
                str(self.dockerfile_path),
                "-t",
                self.sandbox_image,
                str(self.dockerfile_path.parent),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if build.returncode != 0:
            err = (build.stderr or build.stdout or "").strip()
            return f"Failed to build sandbox image '{self.sandbox_image}': {err}"
        return None

    def _warmup_worker(self, already_responsive: bool, info_err: str | None) -> None:
        """Background worker that finishes booting Docker Engine and checks the sandbox image."""
        try:
            responsive = already_responsive
            if not responsive:
                if info_err and "not installed" in info_err:
                    self._finish_warmup(False, info_err, "unavailable")
                    return

                if not self.auto_start_docker:
                    self._finish_warmup(
                        False,
                        "Docker Engine is not running. Start Docker Desktop and try again.",
                        "stopped",
                    )
                    return

                self._set_status("starting Docker Engine...")
                launched = self._launch_docker()
                if not launched:
                    self._finish_warmup(
                        False,
                        "Docker Engine is not running and Docker Desktop could not be auto-launched. "
                        "Please start Docker Desktop manually.",
                        "stopped",
                    )
                    return

                deadline = time.monotonic() + self.startup_timeout_seconds
                while time.monotonic() < deadline:
                    self._sleep(1.5)
                    responsive, _ = self._docker_engine_responsive()
                    if responsive:
                        break

                if not responsive:
                    self._finish_warmup(
                        False,
                        f"Docker Engine did not become ready within "
                        f"{self.startup_timeout_seconds:.0f}s.",
                        "timeout",
                    )
                    return

            image_error = self._ensure_image_exists()
            if image_error is not None:
                self._finish_warmup(False, image_error, "image missing")
                return

            self._finish_warmup(True, None, "ready")
        except Exception as exc:
            self._finish_warmup(False, f"Failed to initialize Docker sandbox: {exc}", "error")

    def _finish_warmup(self, ready: bool, error: str | None, status: str) -> None:
        with self._lock:
            self._ready = ready
            self._startup_error = error
            self._status_message = status
        self._ready_event.set()

    def start_background_warmup(
        self,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        """Check Docker quickly, notify synchronously if loading, then warm up asynchronously.

        Notifying on the calling thread prevents background prints from colliding with
        the interactive `diffy>` input prompt.
        """
        with self._lock:
            if self._warmup_started:
                return
            self._warmup_started = True
            self._status_message = "checking Docker Engine..."

        responsive, info_err = self._docker_engine_responsive()
        if not responsive and self.auto_start_docker and not (info_err and "not installed" in info_err):
            self._set_status("loading in background...")
            if on_status is not None:
                on_status("Docker Engine is loading in the background...")

        thread = threading.Thread(
            target=self._warmup_worker,
            args=(responsive, info_err),
            name="diffy-docker-warmup",
            daemon=True,
        )
        thread.start()

    def wait_until_ready(
        self,
        on_waiting: Callable[[str], None] | None = None,
    ) -> tuple[bool, str | None]:
        """Block until background Docker warmup completes (starts warmup if not yet started)."""
        if not self._warmup_started:
            self.start_background_warmup()

        if not self._ready_event.is_set():
            if on_waiting is not None:
                on_waiting(self.status_message)
            self._ready_event.wait()

        with self._lock:
            return self._ready, self._startup_error

    def build_docker_run_command(
        self,
        staged_dir: Path,
        container_name: str,
        test_command: str | None = None,
    ) -> list[str]:
        """Construct the sealed docker run command with zero network and zero secrets."""
        effective_command = test_command or self.test_command
        cmd_parts = shlex.split(effective_command)
        return [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--memory",
            "256m",
            "--cpus",
            "1",
            "-v",
            f"{staged_dir.resolve()}:/workspace:ro",
            "-w",
            "/workspace",
            self.sandbox_image,
            *cmd_parts,
        ]

    def _force_remove_container(self, container_name: str) -> None:
        """Kill and remove a timed-out container so no runaway process lingers."""
        try:
            self._run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception:
            pass

    def run(
        self,
        workspace: Workspace,
        extra_files: dict[str, str] | None = None,
        on_waiting: Callable[[str], None] | None = None,
        test_command: str | None = None,
    ) -> TestRunResult:
        """Run the test suite in a fresh disposable Docker container and parse results."""
        effective_command = test_command or self.test_command
        ready, startup_error = self.wait_until_ready(on_waiting=on_waiting)
        if not ready:
            return TestRunResult(
                command=effective_command,
                sandbox=self.sandbox_label,
                timeout_seconds=self.timeout_seconds,
                exit_code=None,
                passed=0,
                failed=0,
                errors=0,
                skipped=0,
                failures=(),
                raw_output="",
                timed_out=False,
                command_error=startup_error or "Docker sandbox is not ready.",
            )

        container_name = f"diffy-test-{uuid.uuid4().hex[:10]}"

        with tempfile.TemporaryDirectory(prefix="diffy-sandbox-") as temp_dir_str:
            staged_dir = Path(temp_dir_str)
            _stage_workspace_copy(workspace, staged_dir, extra_files=extra_files)
            docker_cmd = self.build_docker_run_command(
                staged_dir,
                container_name,
                test_command=effective_command,
            )

            try:
                completed = self._run(
                    docker_cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                self._force_remove_container(container_name)
                partial_out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                partial_err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
                combined = "\n".join(part for part in (partial_out, partial_err) if part).strip()
                return TestRunResult(
                    command=effective_command,
                    sandbox=self.sandbox_label,
                    timeout_seconds=self.timeout_seconds,
                    exit_code=None,
                    passed=0,
                    failed=0,
                    errors=0,
                    skipped=0,
                    failures=(),
                    raw_output=combined,
                    timed_out=True,
                    command_error=None,
                )
            except FileNotFoundError:
                return TestRunResult(
                    command=effective_command,
                    sandbox=self.sandbox_label,
                    timeout_seconds=self.timeout_seconds,
                    exit_code=None,
                    passed=0,
                    failed=0,
                    errors=0,
                    skipped=0,
                    failures=(),
                    raw_output="",
                    timed_out=False,
                    command_error="Docker CLI ('docker') could not be started.",
                )

        combined_output = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part
        ).strip()

        # Detect Docker daemon / container startup errors (distinct from pytest test failures).
        if completed.returncode in {125, 126, 127} or (
            completed.returncode != 0
            and "docker: " in combined_output.lower()
            and "pytest" not in combined_output.lower()
        ):
            return TestRunResult(
                command=effective_command,
                sandbox=self.sandbox_label,
                timeout_seconds=self.timeout_seconds,
                exit_code=completed.returncode,
                passed=0,
                failed=0,
                errors=0,
                skipped=0,
                failures=(),
                raw_output=combined_output,
                timed_out=False,
                command_error=f"Docker container failed to run tests: {combined_output.splitlines()[0] if combined_output else 'unknown error'}",
            )

        passed, failed, errors, skipped, failures = parse_pytest_output(combined_output)

        return TestRunResult(
            command=effective_command,
            sandbox=self.sandbox_label,
            timeout_seconds=self.timeout_seconds,
            exit_code=completed.returncode,
            passed=passed,
            failed=failed,
            errors=errors,
            skipped=skipped,
            failures=failures,
            raw_output=combined_output,
            timed_out=False,
            command_error=None,
        )
