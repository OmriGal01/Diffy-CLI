"""Sandboxed filesystem access restricted to a single workspace directory."""

from __future__ import annotations

from pathlib import Path

IGNORED_DIRECTORY_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
    }
)


class WorkspaceBoundaryError(ValueError):
    """Raised when a requested path escapes the configured workspace root."""


class Workspace:
    """Provides safe file operations jailed to a single workspace directory.

    Every path passed to read, write, or list operations is canonicalized and
    checked against the workspace root so model-generated paths cannot access
    files outside the target project (such as .env or harness source code).
    """

    def __init__(self, root: Path | str) -> None:
        resolved_root = Path(root).resolve()
        if not resolved_root.exists():
            raise FileNotFoundError(f"Workspace directory does not exist: {resolved_root}")
        if not resolved_root.is_dir():
            raise NotADirectoryError(f"Workspace path is not a directory: {resolved_root}")
        self.root: Path = resolved_root

    def resolve_path(self, relative_path: str | Path) -> Path:
        """Resolve a workspace-relative path and ensure it stays inside the root."""
        raw_path = Path(relative_path)
        if not str(relative_path).strip():
            raise WorkspaceBoundaryError("Path must not be empty.")
        if raw_path.is_absolute():
            raise WorkspaceBoundaryError(
                f"Absolute paths are not allowed inside the workspace: {relative_path}"
            )

        candidate = (self.root / raw_path).resolve()
        if not candidate.is_relative_to(self.root):
            raise WorkspaceBoundaryError(
                f"Path escapes workspace root ({self.root}): {relative_path}"
            )
        return candidate

    def list_files(self) -> list[str]:
        """Return sorted POSIX-style relative paths of files in the workspace."""
        discovered_files: list[str] = []
        for path in self.root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(self.root)
            if any(part in IGNORED_DIRECTORY_NAMES for part in relative.parts):
                continue
            discovered_files.append(relative.as_posix())
        return sorted(discovered_files)

    def read_file(self, relative_path: str | Path) -> str:
        """Read a UTF-8 text file inside the workspace."""
        target = self.resolve_path(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: {relative_path}")
        return target.read_text(encoding="utf-8")

    def write_file(self, relative_path: str | Path, content: str) -> Path:
        """Write UTF-8 text to a file inside the workspace, creating parent folders if needed."""
        target = self.resolve_path(relative_path)
        if target == self.root:
            raise WorkspaceBoundaryError("Cannot overwrite the workspace root directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target
