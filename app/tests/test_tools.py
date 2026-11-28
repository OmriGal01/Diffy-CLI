"""Unit tests for diffy.tools (ToolRegistry, read_file, apply_diff)."""

import json
from pathlib import Path

from diffy.tools import build_default_tool_registry
from diffy.workspace import Workspace


def test_read_file_and_apply_diff_happy_path(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "def add(a, b):\n    return a - b\n")
    registry = build_default_tool_registry(workspace, auto_approve=True)

    assert registry.tool_names == ("read_file", "apply_diff")
    assert len(registry.schemas()) == 2

    read_res = registry.execute("read_file", json.dumps({"path": "calc.py"}))
    assert read_res.ok is True
    assert "   1 | def add(a, b):" in read_res.output
    assert "   2 |     return a - b" in read_res.output

    diff_text = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    patch_res = registry.execute("apply_diff", json.dumps({"diff": diff_text}))
    assert patch_res.ok is True
    assert "Successfully applied diff to: calc.py" in patch_res.output
    assert workspace.read_file("calc.py") == "def add(a, b):\n    return a + b\n"


def test_apply_diff_requires_reading_file_first(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "x = 1\n")
    registry = build_default_tool_registry(workspace, auto_approve=True)

    diff_text = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    patch_res = registry.execute("apply_diff", json.dumps({"diff": diff_text}))

    assert patch_res.ok is False
    assert "must read 'calc.py' with read_file" in patch_res.output
    assert workspace.read_file("calc.py") == "x = 1\n"


def test_apply_diff_detects_stale_file_after_read(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "x = 1\n")
    registry = build_default_tool_registry(workspace, auto_approve=True)

    assert registry.execute("read_file", json.dumps({"path": "calc.py"})).ok is True

    # Simulate an external modification after the model read the file.
    workspace.write_file("calc.py", "x = 99\n")

    diff_text = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    patch_res = registry.execute("apply_diff", json.dumps({"diff": diff_text}))

    assert patch_res.ok is False
    assert "changed on disk" in patch_res.output
    assert workspace.read_file("calc.py") == "x = 99\n"


def test_apply_diff_respects_user_approval_and_auto_approve_toggle(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "x = 1\n")
    auto_mode = {"enabled": False}
    previews: list[str] = []

    registry = build_default_tool_registry(
        workspace,
        preview_and_confirm=lambda diff: (previews.append(diff) or False),
        auto_approve=lambda: auto_mode["enabled"],
    )
    registry.execute("read_file", json.dumps({"path": "calc.py"}))

    diff_text = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"

    # Declined when auto_approve is False
    declined = registry.execute("apply_diff", json.dumps({"diff": diff_text}))
    assert declined.ok is True
    assert "declined" in declined.output.lower()
    assert len(previews) == 1
    assert workspace.read_file("calc.py") == "x = 1\n"

    # Toggling auto_approve to True bypasses preview prompt and applies immediately
    auto_mode["enabled"] = True
    approved = registry.execute("apply_diff", json.dumps({"diff": diff_text}))
    assert approved.ok is True
    assert len(previews) == 1
    assert workspace.read_file("calc.py") == "x = 2\n"


def test_tools_enforce_workspace_boundary_and_handle_bad_calls(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "demo"
    workspace_dir.mkdir()
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=secret\n", encoding="utf-8")

    workspace = Workspace(workspace_dir)
    registry = build_default_tool_registry(workspace, auto_approve=True)

    escape_res = registry.execute("read_file", json.dumps({"path": "../.env"}))
    assert escape_res.ok is False
    assert "escapes workspace" in escape_res.output.lower()

    unknown_res = registry.execute("delete_everything", "{}")
    assert unknown_res.ok is False
    assert "Unknown tool" in unknown_res.output

    bad_json_res = registry.execute("read_file", "{not valid json")
    assert bad_json_res.ok is False
    assert "Invalid JSON" in bad_json_res.output


def test_apply_diff_failure_includes_surrounding_lines_from_disk(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "line1\nline2\nline3\nline4\n")
    registry = build_default_tool_registry(workspace, auto_approve=True)
    registry.execute("read_file", json.dumps({"path": "calc.py"}))

    bad_diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n"
        "-wrong_line\n"
        "+fixed_line\n"
        " line3\n"
    )
    res = registry.execute("apply_diff", json.dumps({"diff": bad_diff}))

    assert res.ok is False
    assert "Actual lines" in res.output
    assert "   2 | line2" in res.output
