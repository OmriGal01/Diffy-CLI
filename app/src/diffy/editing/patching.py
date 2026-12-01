"""Unified diff parsing, safety validation, preview rendering, and atomic application."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rich.syntax import Syntax

from diffy.workspace import Workspace, compute_content_sha256


class PatchError(ValueError):
    """Base error raised when a unified diff is malformed or cannot be applied."""


class StaleFileError(PatchError):
    """Raised when a file on disk changed after the model read it."""


class PatchApplyError(PatchError):
    """Raised when git apply rejects a patch (files remain untouched)."""


@dataclass(frozen=True)
class PatchResult:
    """Result of validating and applying a unified diff."""

    modified_files: tuple[str, ...]
    diff_text: str


def _strip_diff_header_path(raw_header_value: str, expected_prefix: str) -> str:
    """Extract a clean workspace-relative path from a --- or +++ diff header."""
    # Diff headers may include a tab-separated timestamp after the filename.
    path_part = raw_header_value.split("\t", maxsplit=1)[0].strip()
    if path_part == "/dev/null":
        return path_part
    if path_part.startswith(f"{expected_prefix}/"):
        path_part = path_part[len(expected_prefix) + 1 :]
    return path_part


def normalize_unified_diff(diff_text: str) -> tuple[str, tuple[str, ...]]:
    """Normalize diff headers to a/ and b/ prefixes and return target relative paths."""
    normalized_text = diff_text.replace("\r\n", "\n").strip("\n")
    if not normalized_text:
        raise PatchError("Unified diff is empty.")

    lines = normalized_text.split("\n")
    rebuilt_lines: list[str] = []
    target_paths: list[str] = []
    has_hunk = False

    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            old_path = _strip_diff_header_path(line[4:], "a")
            new_path = _strip_diff_header_path(lines[index + 1][4:], "b")

            # Prepend a `diff --git` file boundary header when missing so `git apply --recount`
            # never misreads a second file's `--- a/...` line as a deleted line in the previous hunk.
            if not (rebuilt_lines and rebuilt_lines[-1].startswith("diff --git ")):
                git_old = new_path if old_path == "/dev/null" else old_path
                git_new = old_path if new_path == "/dev/null" else new_path
                rebuilt_lines.append(f"diff --git a/{git_old} b/{git_new}")

            old_header = "--- /dev/null" if old_path == "/dev/null" else f"--- a/{old_path}"
            new_header = "+++ /dev/null" if new_path == "/dev/null" else f"+++ b/{new_path}"
            rebuilt_lines.append(old_header)
            rebuilt_lines.append(new_header)

            for candidate in (old_path, new_path):
                if candidate != "/dev/null" and candidate not in target_paths:
                    target_paths.append(candidate)

            index += 2
            continue

        if line.startswith("@@ "):
            has_hunk = True
        elif has_hunk and line.startswith(" ") and line.strip() == "":
            # LLMs frequently emit extra trailing spaces on blank context lines;
            # normalize blank context lines to a single space without touching code indentation.
            line = " "

        rebuilt_lines.append(line)
        index += 1

    if not target_paths:
        raise PatchError("Unified diff must include '---' and '+++' file headers.")
    if not has_hunk:
        raise PatchError("Unified diff must include at least one '@@' hunk header.")

    return "\n".join(rebuilt_lines) + "\n", tuple(target_paths)


def render_diff_preview(diff_text: str) -> Syntax:
    """Create a syntax-highlighted Rich renderable for previewing a unified diff."""
    return Syntax(diff_text, "diff", theme="monokai", line_numbers=False)


def _stage_and_check_patch(
    temp_root: Path,
    resolved_targets: dict[str, Path],
    normalized_diff: str,
) -> Path:
    """Copy target files into temp_root and verify the entire patch with git apply --check."""
    for rel_path, real_path in resolved_targets.items():
        if real_path.is_file():
            normalized_content = real_path.read_text(encoding="utf-8").replace("\r\n", "\n")

            staged_file = temp_root / rel_path
            staged_file.parent.mkdir(parents=True, exist_ok=True)
            staged_file.write_bytes(normalized_content.encode("utf-8"))

    patch_file = temp_root / ".diffy.patch"
    patch_file.write_bytes(normalized_diff.encode("utf-8"))

    # --recount tolerates miscounted @@ hunk totals from LLMs, and --unidiff-zero allows
    # mid-file hunks that omit leading/trailing context lines while still strictly verifying
    # every context and removed line against the file on disk.
    check_run = subprocess.run(
        ["git", "apply", "--check", "--recount", "--unidiff-zero", str(patch_file)],
        cwd=temp_root,
        capture_output=True,
        text=True,
    )
    if check_run.returncode != 0:
        reason = check_run.stderr.strip() or "git apply --check failed."
        raise PatchApplyError(f"Patch does not apply cleanly: {reason}")

    return patch_file


def _validate_paths_and_hashes(
    workspace: Workspace,
    diff_text: str,
    expected_hashes: dict[str, str] | None,
) -> tuple[str, tuple[str, ...], dict[str, Path]]:
    """Normalize diff, enforce workspace boundary, and verify file hashes match."""
    normalized_diff, target_paths = normalize_unified_diff(diff_text)

    resolved_targets: dict[str, Path] = {
        rel_path: workspace.resolve_path(rel_path) for rel_path in target_paths
    }

    if expected_hashes:
        for rel_path, expected_hash in expected_hashes.items():
            current_content = workspace.read_file(rel_path)
            current_hash = compute_content_sha256(current_content)
            if current_hash != expected_hash:
                raise StaleFileError(
                    f"File '{rel_path}' changed on disk since the model read it. "
                    "Leaving files untouched."
                )

    return normalized_diff, target_paths, resolved_targets


def check_unified_diff(
    workspace: Workspace,
    diff_text: str,
    expected_hashes: dict[str, str] | None = None,
) -> PatchResult:
    """Dry-run all safety and git apply checks without modifying any workspace files."""
    normalized_diff, target_paths, resolved_targets = _validate_paths_and_hashes(
        workspace=workspace,
        diff_text=diff_text,
        expected_hashes=expected_hashes,
    )

    with tempfile.TemporaryDirectory(prefix="diffy-check-") as temp_dir_str:
        _stage_and_check_patch(Path(temp_dir_str), resolved_targets, normalized_diff)

    return PatchResult(modified_files=target_paths, diff_text=normalized_diff)


def apply_unified_diff(
    workspace: Workspace,
    diff_text: str,
    expected_hashes: dict[str, str] | None = None,
) -> PatchResult:
    """Validate and atomically apply a unified diff inside the workspace.

    Checks performed before any workspace file is modified:
    1. Every target path in the diff stays strictly inside the workspace boundary.
    2. Every file in expected_hashes still matches the exact version the model read.
    3. `git apply --check` succeeds for the entire patch in an isolated temp copy.
    """
    normalized_diff, target_paths, resolved_targets = _validate_paths_and_hashes(
        workspace=workspace,
        diff_text=diff_text,
        expected_hashes=expected_hashes,
    )

    # Apply the patch in a temporary copy first so failures never partially edit the workspace.
    with tempfile.TemporaryDirectory(prefix="diffy-patch-") as temp_dir_str:
        temp_root = Path(temp_dir_str)
        patch_file = _stage_and_check_patch(temp_root, resolved_targets, normalized_diff)

        apply_run = subprocess.run(
            ["git", "apply", "--recount", "--unidiff-zero", str(patch_file)],
            cwd=temp_root,
            capture_output=True,
            text=True,
        )
        if apply_run.returncode != 0:
            reason = apply_run.stderr.strip() or "git apply failed."
            raise PatchApplyError(f"Patch failed while applying: {reason}")

        # Commit all patched files back to the workspace only after full success.
        for rel_path in target_paths:
            patched_file = temp_root / rel_path
            if patched_file.is_file():
                patched_text = patched_file.read_text(encoding="utf-8")
                workspace.write_file(rel_path, patched_text)

    return PatchResult(modified_files=target_paths, diff_text=normalized_diff)
