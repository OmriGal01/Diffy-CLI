"""Unit tests for diffy.runtime.tools (ToolRegistry, read_file, apply_diff)."""

import json
from pathlib import Path

from diffy.runtime.test_runner import TestFailure, TestRunResult
from diffy.runtime.tools import ToolSessionState, build_default_tool_registry, is_test_file
from diffy.workspace import Workspace


def test_read_file_and_apply_diff_happy_path(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("calc.py", "def add(a, b):\n    return a - b\n")
    registry = build_default_tool_registry(workspace, auto_approve=True)

    assert registry.tool_names == (
        "list_files",
        "read_file",
        "read_lines",
        "search_text",
        "write_file",
        "apply_diff",
    )
    assert len(registry.schemas()) == 6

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


def test_is_test_file_detection_and_repair_lock_blocks_test_edits(tmp_path: Path) -> None:
    assert is_test_file("tests/test_expenses.py") is True
    assert is_test_file("test_calc.py") is True
    assert is_test_file("calc_test.py") is True
    assert is_test_file("expenses.py") is False

    workspace = Workspace(tmp_path)
    workspace.write_file("tests/test_calc.py", "def test_one():\n    assert 1 == 1\n")

    class FailingRunner:
        def run(self, ws: Workspace, extra_files=None, on_waiting=None) -> TestRunResult:
            return TestRunResult(
                command="pytest",
                sandbox="docker",
                timeout_seconds=30.0,
                exit_code=1,
                passed=0,
                failed=1,
                errors=0,
                skipped=0,
                failures=(TestFailure("tests/test_calc.py::test_one", "AssertionError"),),
                raw_output="FAILED tests/test_calc.py::test_one",
            )

    state = ToolSessionState()
    registry = build_default_tool_registry(
        workspace,
        auto_approve=True,
        test_runner=FailingRunner(),
        protect_tests=False,
        state=state,
    )
    assert "run_tests" in registry.tool_names

    # Before any test failure, editing a test file is allowed when protect_tests=False.
    registry.execute("read_file", json.dumps({"path": "tests/test_calc.py"}))
    ok_diff = (
        "--- a/tests/test_calc.py\n"
        "+++ b/tests/test_calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def test_one():\n"
        "-    assert 1 == 1\n"
        "+    assert 2 == 2\n"
    )
    assert registry.execute("apply_diff", json.dumps({"diff": ok_diff})).ok is True

    # Running failing tests automatically activates repair_lock for this turn.
    test_res = registry.execute("run_tests", "{}")
    assert test_res.ok is True
    assert state.repair_lock is True

    # Attempting to alter the test file during repair is now strictly blocked.
    cheat_diff = (
        "--- a/tests/test_calc.py\n"
        "+++ b/tests/test_calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def test_one():\n"
        "-    assert 2 == 2\n"
        "+    assert True\n"
    )
    blocked = registry.execute("apply_diff", json.dumps({"diff": cheat_diff}))
    assert blocked.ok is False
    assert "blocked during test repair" in blocked.output
    assert "assert 2 == 2" in workspace.read_file("tests/test_calc.py")


def test_list_files_read_lines_search_text_and_write_file_tools(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("analytics.py", "def total(xs):\n    return sum(xs)\n\ndef avg(xs):\n    return 0\n")
    workspace.write_file(".env", "OPENROUTER_API_KEY=avg\n")

    state = ToolSessionState()
    registry = build_default_tool_registry(workspace, auto_approve=True, state=state)

    listed = registry.execute("list_files", "{}")
    assert listed.ok is True
    assert listed.output == "analytics.py"

    search = registry.execute("search_text", json.dumps({"query": "avg"}))
    assert search.ok is True
    assert "analytics.py:4: def avg(xs):" in search.output
    assert ".env" not in search.output

    # read_lines records the file hash so apply_diff works directly afterward.
    sliced = registry.execute(
        "read_lines",
        json.dumps({"path": "analytics.py", "start_line": 4, "end_line": 5}),
    )
    assert sliced.ok is True
    assert "lines 4-5 of 5" in sliced.output
    assert "   4 | def avg(xs):" in sliced.output

    diff_after_read_lines = (
        "--- a/analytics.py\n"
        "+++ b/analytics.py\n"
        "@@ -4,2 +4,2 @@\n"
        " def avg(xs):\n"
        "-    return 0\n"
        "+    return sum(xs) / len(xs) if xs else 0\n"
    )
    assert registry.execute("apply_diff", json.dumps({"diff": diff_after_read_lines})).ok is True

    # write_file creates new files and refuses to overwrite existing ones.
    created = registry.execute(
        "write_file",
        json.dumps({"path": "storage.py", "content": "def load():\n    return []\n"}),
    )
    assert created.ok is True
    assert workspace.read_file("storage.py") == "def load():\n    return []\n"
    assert state.edited_in_turn is True

    overwrite_attempt = registry.execute(
        "write_file",
        json.dumps({"path": "storage.py", "content": "x = 1\n"}),
    )
    assert overwrite_attempt.ok is False
    assert "already exists" in overwrite_attempt.output


def test_semantic_search_tool_and_post_edit_refresh(tmp_path: Path) -> None:
    from diffy.retrieval.semantic_index import SemanticCodeIndex
    from tests.fakes import KeywordFakeEmbedder

    workspace = Workspace(tmp_path)
    workspace.write_file(
        "storage.py",
        "def load_expenses(path):\n    '''Recover empty list on corrupt json.'''\n    return []\n",
    )
    workspace.write_file(
        "analytics.py",
        "def calculate_total(xs):\n    '''Sum total amount.'''\n    return sum(xs)\n",
    )

    embedder = KeywordFakeEmbedder()
    semantic_index = SemanticCodeIndex(workspace=workspace, embedder=embedder)
    registry = build_default_tool_registry(
        workspace,
        auto_approve=True,
        semantic_index=semantic_index,
    )
    assert "semantic_search" in registry.tool_names

    hit = registry.execute(
        "semantic_search",
        json.dumps({"query": "missing or corrupt json file", "top_k": 2}),
    )
    assert hit.ok is True
    assert "storage.py:1-3 (load_expenses)" in hit.output

    # Edit storage.py via apply_diff -> warm semantic index refreshes updated line range automatically.
    assert registry.execute("read_file", json.dumps({"path": "storage.py"})).ok is True
    diff_text = (
        "--- a/storage.py\n"
        "+++ b/storage.py\n"
        "@@ -1,3 +1,5 @@\n"
        "+# Header line 1\n"
        "+# Header line 2\n"
        " def load_expenses(path):\n"
        "     '''Recover empty list on corrupt json.'''\n"
        "     return []\n"
    )
    assert registry.execute("apply_diff", json.dumps({"diff": diff_text})).ok is True

    updated_hit = registry.execute(
        "semantic_search",
        json.dumps({"query": "corrupt json file", "top_k": 1}),
    )
    assert updated_hit.ok is True
    assert "storage.py:3-5 (load_expenses)" in updated_hit.output


def test_tools_block_in_workspace_secret_files(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file(".env", "OPENROUTER_API_KEY=secret\n")
    workspace.write_file("secrets.json", '{"key": "top-secret"}\n')
    registry = build_default_tool_registry(workspace, auto_approve=True)

    assert registry.execute("read_file", json.dumps({"path": ".env"})).ok is False
    assert registry.execute("read_file", json.dumps({"path": "secrets.json"})).ok is False
    assert (
        registry.execute(
            "read_lines",
            json.dumps({"path": ".env", "start_line": 1, "end_line": 1}),
        ).ok
        is False
    )
    assert (
        registry.execute(
            "write_file",
            json.dumps({"path": ".env.local", "content": "LEAK=1\n"}),
        ).ok
        is False
    )
    assert not (tmp_path / ".env.local").exists()


def test_protect_tests_blocks_before_failure_and_write_file_respects_decline(
    tmp_path: Path,
) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("tests/test_app.py", "def test_ok():\n    assert True\n")

    previews: list[str] = []
    registry = build_default_tool_registry(
        workspace,
        preview_and_confirm=lambda diff: (previews.append(diff) or False),
        auto_approve=False,
        protect_tests=True,
    )
    registry.execute("read_file", json.dumps({"path": "tests/test_app.py"}))

    # Session-wide protect_tests=True blocks test edits even before any test has failed.
    test_diff = (
        "--- a/tests/test_app.py\n"
        "+++ b/tests/test_app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def test_ok():\n"
        "-    assert True\n"
        "+    assert 1 == 1\n"
    )
    blocked_diff = registry.execute("apply_diff", json.dumps({"diff": test_diff}))
    assert blocked_diff.ok is False
    assert "test protection is enabled" in blocked_diff.output.lower()

    blocked_write = registry.execute(
        "write_file",
        json.dumps({"path": "tests/test_new.py", "content": "def test_x(): pass\n"}),
    )
    assert blocked_write.ok is False
    assert not (tmp_path / "tests" / "test_new.py").exists()

    # Non-test write_file shows a diff preview and respects user decline.
    declined = registry.execute(
        "write_file",
        json.dumps({"path": "helper.py", "content": "x = 1\n"}),
    )
    assert declined.ok is True
    assert "declined" in declined.output.lower()
    assert len(previews) == 1
    assert not (tmp_path / "helper.py").exists()


def test_multi_file_apply_diff_is_atomic_and_requires_all_targets_read(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("a.py", "x = 1\n")
    workspace.write_file("b.py", "y = 1\n")
    registry = build_default_tool_registry(workspace, auto_approve=True)

    multi_diff = (
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "--- a/b.py\n"
        "+++ b/b.py\n"
        "@@ -1 +1 @@\n"
        "-y = 1\n"
        "+y = 2\n"
    )

    # Reading only a.py -> must reject the whole multi-file diff and leave a.py untouched.
    assert registry.execute("read_file", json.dumps({"path": "a.py"})).ok is True
    rejected = registry.execute("apply_diff", json.dumps({"diff": multi_diff}))
    assert rejected.ok is False
    assert "must read 'b.py'" in rejected.output
    assert workspace.read_file("a.py") == "x = 1\n"

    # Reading b.py as well -> both files patch atomically.
    assert registry.execute("read_file", json.dumps({"path": "b.py"})).ok is True
    applied = registry.execute("apply_diff", json.dumps({"diff": multi_diff}))
    assert applied.ok is True
    assert workspace.read_file("a.py") == "x = 2\n"
    assert workspace.read_file("b.py") == "y = 2\n"
