"""Unit tests for diffy.editing.patching."""

from pathlib import Path

import pytest

from diffy.editing.patching import (
    PatchApplyError,
    PatchError,
    StaleFileError,
    apply_unified_diff,
    compute_content_sha256,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError


def test_apply_valid_unified_diff(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    original = "def add(a, b):\n    return a - b\n"
    workspace.write_file("calc.py", original)
    expected_hash = compute_content_sha256(original)

    diff_text = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )

    result = apply_unified_diff(
        workspace=workspace,
        diff_text=diff_text,
        expected_hashes={"calc.py": expected_hash},
    )

    assert result.modified_files == ("calc.py",)
    assert workspace.read_file("calc.py") == "def add(a, b):\n    return a + b\n"


def test_apply_diff_without_ab_prefixes(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("greet.py", "print('hi')\n")

    diff_text = (
        "--- greet.py\n"
        "+++ greet.py\n"
        "@@ -1 +1 @@\n"
        "-print('hi')\n"
        "+print('hello')\n"
    )

    apply_unified_diff(workspace=workspace, diff_text=diff_text)
    assert workspace.read_file("greet.py") == "print('hello')\n"


def test_stale_file_is_rejected_and_left_untouched(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    original = "value = 1\n"
    workspace.write_file("config.py", original)
    stale_hash = compute_content_sha256(original)

    # Simulate another edit modifying the file after the model read it.
    workspace.write_file("config.py", "value = 99\n")

    diff_text = (
        "--- a/config.py\n"
        "+++ b/config.py\n"
        "@@ -1 +1 @@\n"
        "-value = 1\n"
        "+value = 2\n"
    )

    with pytest.raises(StaleFileError, match="changed on disk"):
        apply_unified_diff(
            workspace=workspace,
            diff_text=diff_text,
            expected_hashes={"config.py": stale_hash},
        )

    assert workspace.read_file("config.py") == "value = 99\n"


def test_bad_patch_is_rejected_and_file_stays_intact(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    original = "line1\nline2\nline3\n"
    workspace.write_file("notes.py", original)

    bad_diff = (
        "--- a/notes.py\n"
        "+++ b/notes.py\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n"
        "-nonexistent_line\n"
        "+changed_line\n"
        " line3\n"
    )

    with pytest.raises(PatchApplyError, match="does not apply cleanly"):
        apply_unified_diff(workspace=workspace, diff_text=bad_diff)

    assert workspace.read_file("notes.py") == original


def test_diff_escaping_workspace_is_blocked(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "demo"
    workspace_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top_secret\n", encoding="utf-8")

    workspace = Workspace(workspace_dir)
    malicious_diff = (
        "--- a/../secret.txt\n"
        "+++ b/../secret.txt\n"
        "@@ -1 +1 @@\n"
        "-top_secret\n"
        "+hacked\n"
    )

    with pytest.raises(WorkspaceBoundaryError):
        apply_unified_diff(workspace=workspace, diff_text=malicious_diff)

    assert outside.read_text(encoding="utf-8") == "top_secret\n"


def test_apply_diff_with_miscounted_hunk_header_succeeds_via_recount(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "def add(a, b):\n    return a + b\n")

    # Header claims +1,2 even though the hunk actually produces 3 new lines.
    diff_with_wrong_count = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "+    # sum two numbers\n"
        "     return a + b\n"
    )

    apply_unified_diff(workspace=workspace, diff_text=diff_with_wrong_count)
    assert workspace.read_file("calc.py") == "def add(a, b):\n    # sum two numbers\n    return a + b\n"


def test_apply_diff_ignores_trailing_spaces_on_blank_context_lines(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("app.py", "def a():\n    return 1\n\n\nif __name__ == '__main__':\n    a()\n")

    # Blank context lines contain trailing spaces (a common LLM quirk).
    diff_with_trailing_spaces = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,6 +1,7 @@\n"
        " def a():\n"
        "-    return 1\n"
        "+    return 2\n"
        "     \n"
        " \n"
        " if __name__ == '__main__':\n"
        "     a()\n"
    )

    apply_unified_diff(workspace=workspace, diff_text=diff_with_trailing_spaces)
    assert "return 2" in workspace.read_file("app.py")


def test_apply_diff_allows_mid_file_hunk_with_zero_trailing_context(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file(
        "expenses.py",
        "import json\nimport sys\nimport os\n\ndef calculate_min(xs):\n    return max(xs)\n\ndef other():\n    pass\n",
    )

    # Zero trailing context lines after the modified line (mid-file, not EOF).
    diff_without_trailing_context = (
        "--- a/expenses.py\n"
        "+++ b/expenses.py\n"
        "@@ -5,2 +5,2 @@\n"
        " def calculate_min(xs):\n"
        "-    return max(xs)\n"
        "+    return min(xs)\n"
    )

    apply_unified_diff(workspace=workspace, diff_text=diff_without_trailing_context)
    assert "return min(xs)" in workspace.read_file("expenses.py")
    assert "def other():" in workspace.read_file("expenses.py")


def test_malformed_diff_raises_patch_error(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    with pytest.raises(PatchError):
        apply_unified_diff(workspace=workspace, diff_text="not a diff at all")
