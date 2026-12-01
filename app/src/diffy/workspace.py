"""Sandboxed filesystem access restricted to a single workspace directory."""

from __future__ import annotations

import fnmatch
import hashlib
from collections.abc import Iterable
from pathlib import Path

IGNORED_DIRECTORY_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
        "site-packages",
        "dist",
        "build",
        ".eggs",
        ".idea",
        ".vscode",
        ".diffy_cache",
    }
)

IGNORED_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".exe",
        ".bin",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".whl",
    }
)

IGNORED_GENERATED_FILENAMES: frozenset[str] = frozenset(
    {
        "uv.lock",
        "poetry.lock",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
    }
)

_SECRET_SUBSTRINGS: tuple[str, ...] = ("secret", "credential", "id_rsa", "id_ed25519")


def is_secret_filename(filename: str) -> bool:
    """Return True if a filename looks like a secret, key, or environment file."""
    lower = filename.lower()
    if lower == ".env" or lower.startswith(".env."):
        return True
    if any(token in lower for token in _SECRET_SUBSTRINGS):
        return True
    return False


def compute_content_sha256(content: str) -> str:
    """Compute a deterministic SHA-256 digest for UTF-8 file content (CRLF-normalized)."""
    normalized = content.replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def format_numbered_lines(content: str) -> str:
    """Prefix each line with its 1-based line number so models produce accurate hunk headers."""
    lines = content.replace("\r\n", "\n").splitlines()
    return "\n".join(f"{line_number:>4} | {line}" for line_number, line in enumerate(lines, start=1))


def is_excluded_relative_path(relative_path: Path | str) -> bool:
    """Central exclusion policy hiding secrets, Git internals, dependencies, and generated files."""
    path = Path(relative_path)
    parts = path.parts
    if not parts:
        return True

    for part in parts[:-1]:
        lower_part = part.lower()
        if lower_part in IGNORED_DIRECTORY_NAMES or lower_part.endswith(".egg-info"):
            return True

    filename = parts[-1]
    lower_name = filename.lower()
    if lower_name in IGNORED_DIRECTORY_NAMES or lower_name in IGNORED_GENERATED_FILENAMES:
        return True
    if is_secret_filename(filename):
        return True
    if path.suffix.lower() in IGNORED_FILE_EXTENSIONS:
        return True

    return False


class WorkspaceBoundaryError(ValueError):
    """Raised when a requested path escapes the configured workspace root."""


class Workspace:
    """Provides safe file operations jailed to a single workspace directory.

    Every path passed to read, write, list, or search operations is canonicalized and
    checked against the workspace root so model-generated paths cannot access
    files outside the target project (such as .env or harness source code).
    """

    def __init__(
        self,
        root: Path | str,
        extra_ignores: Iterable[str] = (),
    ) -> None:
        resolved_root = Path(root).resolve()
        if not resolved_root.exists():
            raise FileNotFoundError(f"Workspace directory does not exist: {resolved_root}")
        if not resolved_root.is_dir():
            raise NotADirectoryError(f"Workspace path is not a directory: {resolved_root}")
        self.root: Path = resolved_root
        self.extra_ignores: tuple[str, ...] = tuple(
            pattern.strip() for pattern in extra_ignores if pattern.strip()
        )

    def is_excluded(self, relative_path: Path | str) -> bool:
        """Check baseline safety exclusions plus any project-specific extra_ignores patterns."""
        if is_excluded_relative_path(relative_path):
            return True
        if not self.extra_ignores:
            return False

        path = Path(relative_path)
        posix_path = path.as_posix().lower()
        parts_lower = [part.lower() for part in path.parts]
        for raw_pattern in self.extra_ignores:
            pattern = raw_pattern.strip("/\\").lower()
            if not pattern:
                continue
            if any(fnmatch.fnmatch(part, pattern) for part in parts_lower):
                return True
            if fnmatch.fnmatch(posix_path, pattern):
                return True
        return False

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

    def list_files(self, subdir: str | None = None) -> list[str]:
        """Return sorted POSIX-style relative paths of non-excluded files in the workspace."""
        if subdir is not None and subdir.strip() and subdir.strip() != ".":
            base_dir = self.resolve_path(subdir)
            if not base_dir.is_dir():
                raise NotADirectoryError(f"Directory not found in workspace: {subdir}")
        else:
            base_dir = self.root

        discovered_files: list[str] = []
        for path in base_dir.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(self.root)
            if self.is_excluded(relative):
                continue
            discovered_files.append(relative.as_posix())
        return sorted(discovered_files)

    def read_file(self, relative_path: str | Path) -> str:
        """Read a UTF-8 text file inside the workspace."""
        target = self.resolve_path(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: {relative_path}")
        return target.read_text(encoding="utf-8")

    def read_lines(
        self,
        relative_path: str | Path,
        start_line: int,
        end_line: int,
    ) -> tuple[list[tuple[int, str]], int]:
        """Read a 1-based inclusive range of lines from a workspace file.

        Returns `(numbered_lines, total_lines)`.
        """
        if start_line < 1:
            raise ValueError("start_line must be at least 1.")
        if end_line < start_line:
            raise ValueError("end_line must be greater than or equal to start_line.")

        content = self.read_file(relative_path)
        lines = content.replace("\r\n", "\n").splitlines()
        total_lines = len(lines)
        if total_lines == 0 or start_line > total_lines:
            return [], total_lines

        clamped_end = min(end_line, total_lines)
        sliced = [
            (line_num, lines[line_num - 1])
            for line_num in range(start_line, clamped_end + 1)
        ]
        return sliced, total_lines

    def write_file(self, relative_path: str | Path, content: str) -> Path:
        """Write UTF-8 text to a file inside the workspace, creating parent folders if needed."""
        target = self.resolve_path(relative_path)
        if target == self.root:
            raise WorkspaceBoundaryError("Cannot overwrite the workspace root directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def copy_clean_to(
        self,
        destination: Path,
        *,
        extra_files: dict[str, str] | None = None,
        extra_ignores: tuple[str, ...] = (),
    ) -> Workspace:
        """Copy non-excluded, non-secret workspace files into `destination` and return a Workspace."""
        destination.mkdir(parents=True, exist_ok=True)
        for rel_path in self.list_files():
            if is_secret_filename(Path(rel_path).name):
                continue
            target = destination / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.read_file(rel_path), encoding="utf-8")

        if extra_files:
            for rel_path, content in extra_files.items():
                target = destination / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

        return Workspace(destination, extra_ignores=extra_ignores or self.extra_ignores)
