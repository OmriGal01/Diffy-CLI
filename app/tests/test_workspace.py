"""Unit tests for diffy.workspace."""

from pathlib import Path

import pytest

from diffy.workspace import Workspace, WorkspaceBoundaryError


def test_workspace_requires_existing_directory(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        Workspace(missing_dir)

    plain_file = tmp_path / "file.txt"
    plain_file.write_text("hello", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        Workspace(plain_file)


def test_write_read_and_list_files(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)

    written = workspace.write_file("src/calculator.py", "def add(a, b):\n    return a + b\n")
    assert written == (tmp_path / "src" / "calculator.py").resolve()
    assert workspace.read_file("src/calculator.py") == "def add(a, b):\n    return a + b\n"
    assert workspace.list_files() == ["src/calculator.py"]


def test_list_files_skips_ignored_directories(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file("app.py", "print('hi')\n")
    workspace.write_file("__pycache__/app.cpython-312.pyc", "binary")
    workspace.write_file(".git/HEAD", "ref: refs/heads/main\n")

    assert workspace.list_files() == ["app.py"]


def test_path_traversal_is_blocked(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "demo"
    workspace_dir.mkdir()
    secret_file = tmp_path / ".env"
    secret_file.write_text("OPENROUTER_API_KEY=secret\n", encoding="utf-8")

    workspace = Workspace(workspace_dir)

    with pytest.raises(WorkspaceBoundaryError):
        workspace.read_file("../.env")

    with pytest.raises(WorkspaceBoundaryError):
        workspace.write_file("sub/../../escape.txt", "nope")


def test_absolute_path_is_blocked(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)

    with pytest.raises(WorkspaceBoundaryError):
        workspace.resolve_path(tmp_path / "inside.py")


def test_empty_path_and_root_overwrite_are_blocked(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)

    with pytest.raises(WorkspaceBoundaryError):
        workspace.resolve_path("   ")

    with pytest.raises(WorkspaceBoundaryError):
        workspace.write_file(".", "nope")
