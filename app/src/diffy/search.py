"""Workspace text search using ripgrep (rg) -> grep -> pure-Python fallback."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from diffy.workspace import (
    IGNORED_DIRECTORY_NAMES,
    Workspace,
    WorkspaceBoundaryError,
)

DEFAULT_MAX_SEARCH_RESULTS = 50


@dataclass(frozen=True)
class SearchHit:
    """Single text match inside the workspace."""

    path: str
    line_number: int
    line_text: str


@dataclass(frozen=True)
class SearchResult:
    """Collection of search hits along with the backend used."""

    query: str
    backend: str
    hits: tuple[SearchHit, ...]
    truncated: bool = False


WhichFn = Callable[[str], str | None]
SubprocessRunFn = Callable[..., subprocess.CompletedProcess[str]]


def detect_search_backend(which_fn: WhichFn = shutil.which) -> str:
    """Pick the fastest available text-search backend: ripgrep -> grep -> python."""
    if which_fn("rg"):
        return "ripgrep"
    if which_fn("grep"):
        return "grep"
    return "python"


def _normalize_hit_path(workspace: Workspace, raw_path: str) -> str | None:
    """Normalize a backend-reported file path and enforce workspace + exclusion rules."""
    cleaned = raw_path.strip()
    if cleaned.startswith("./") or cleaned.startswith(".\\"):
        cleaned = cleaned[2:]
    try:
        resolved = workspace.resolve_path(cleaned)
    except WorkspaceBoundaryError:
        return None
    rel_path = resolved.relative_to(workspace.root).as_posix()
    if workspace.is_excluded(rel_path):
        return None
    return rel_path


def _search_with_ripgrep(
    workspace: Workspace,
    query: str,
    case_sensitive: bool,
    is_regex: bool,
    max_results: int,
    run_fn: SubprocessRunFn,
) -> SearchResult:
    """Run ripgrep inside the workspace root and filter results through our exclusion policy."""
    cmd = [
        "rg",
        "--line-number",
        "--with-filename",
        "--no-heading",
        "--color",
        "never",
        "--no-ignore-vcs",
        "--sort",
        "path",
    ]
    if not case_sensitive:
        cmd.append("--ignore-case")
    if not is_regex:
        cmd.append("--fixed-strings")

    for dir_name in sorted(IGNORED_DIRECTORY_NAMES):
        cmd.extend(["--glob", f"!{dir_name}/**"])
    cmd.extend(["--glob", "!.env", "--glob", "!.env.*", "--glob", "!*.key", "--glob", "!*.pem"])
    for extra in workspace.extra_ignores:
        cleaned_extra = extra.strip("/\\")
        if cleaned_extra:
            cmd.extend(["--glob", f"!{cleaned_extra}", "--glob", f"!{cleaned_extra}/**"])

    cmd.extend(["--", query, "."])

    completed = run_fn(
        cmd,
        cwd=workspace.root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    # ripgrep exits 0 on matches, 1 on no matches, 2 on error (e.g. invalid regex).
    if completed.returncode == 2:
        raise ValueError(f"ripgrep search error: {(completed.stderr or '').strip()}")

    hits: list[SearchHit] = []
    truncated = False
    for raw_line in (completed.stdout or "").splitlines():
        parts = raw_line.split(":", maxsplit=2)
        if len(parts) < 3:
            continue
        raw_path, raw_line_no, line_text = parts
        if not raw_line_no.isdigit():
            continue
        rel_path = _normalize_hit_path(workspace, raw_path)
        if rel_path is None:
            continue
        if len(hits) >= max_results:
            truncated = True
            break
        hits.append(SearchHit(path=rel_path, line_number=int(raw_line_no), line_text=line_text))

    return SearchResult(
        query=query,
        backend="ripgrep",
        hits=tuple(hits),
        truncated=truncated,
    )


def _search_with_grep(
    workspace: Workspace,
    query: str,
    case_sensitive: bool,
    is_regex: bool,
    max_results: int,
    run_fn: SubprocessRunFn,
) -> SearchResult:
    """Run GNU/POSIX grep inside the workspace root and filter through our exclusion policy."""
    cmd = ["grep", "-rnIH"]
    if not case_sensitive:
        cmd.append("-i")
    cmd.append("-E" if is_regex else "-F")

    for dir_name in sorted(IGNORED_DIRECTORY_NAMES):
        cmd.append(f"--exclude-dir={dir_name}")

    cmd.extend(["--", query, "."])

    completed = run_fn(
        cmd,
        cwd=workspace.root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    if completed.returncode not in {0, 1}:
        raise ValueError(f"grep search error: {(completed.stderr or '').strip()}")

    hits: list[SearchHit] = []
    truncated = False
    for raw_line in (completed.stdout or "").splitlines():
        parts = raw_line.split(":", maxsplit=2)
        if len(parts) < 3:
            continue
        raw_path, raw_line_no, line_text = parts
        if not raw_line_no.isdigit():
            continue
        rel_path = _normalize_hit_path(workspace, raw_path)
        if rel_path is None:
            continue
        if len(hits) >= max_results:
            truncated = True
            break
        hits.append(SearchHit(path=rel_path, line_number=int(raw_line_no), line_text=line_text))

    return SearchResult(
        query=query,
        backend="grep",
        hits=tuple(hits),
        truncated=truncated,
    )


def _search_with_python(
    workspace: Workspace,
    query: str,
    case_sensitive: bool,
    is_regex: bool,
    max_results: int,
) -> SearchResult:
    """Pure-Python fallback text search over non-excluded workspace files."""
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern_text = query if is_regex else re.escape(query)
    try:
        compiled = re.compile(pattern_text, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regular expression {query!r}: {exc}") from exc

    hits: list[SearchHit] = []
    truncated = False

    for rel_path in workspace.list_files():
        file_path: Path = workspace.resolve_path(rel_path)
        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            # Skip binary or unreadable files cleanly.
            continue

        for line_number, line_text in enumerate(content.replace("\r\n", "\n").splitlines(), start=1):
            if compiled.search(line_text):
                if len(hits) >= max_results:
                    truncated = True
                    return SearchResult(
                        query=query,
                        backend="python",
                        hits=tuple(hits),
                        truncated=truncated,
                    )
                hits.append(
                    SearchHit(
                        path=rel_path,
                        line_number=line_number,
                        line_text=line_text,
                    )
                )

    return SearchResult(
        query=query,
        backend="python",
        hits=tuple(hits),
        truncated=truncated,
    )


def search_workspace_text(
    workspace: Workspace,
    query: str,
    *,
    case_sensitive: bool = False,
    is_regex: bool = False,
    max_results: int = DEFAULT_MAX_SEARCH_RESULTS,
    preferred_backend: str | None = None,
    which_fn: WhichFn = shutil.which,
    run_fn: SubprocessRunFn = subprocess.run,
) -> SearchResult:
    """Search non-excluded workspace files using ripgrep -> grep -> pure-Python fallback."""
    if not query:
        raise ValueError("Search query must not be empty.")
    if max_results < 1:
        raise ValueError("max_results must be at least 1.")

    backend = preferred_backend or detect_search_backend(which_fn=which_fn)

    if backend == "ripgrep":
        try:
            return _search_with_ripgrep(
                workspace, query, case_sensitive, is_regex, max_results, run_fn
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            backend = "grep" if which_fn("grep") else "python"

    if backend == "grep":
        try:
            return _search_with_grep(
                workspace, query, case_sensitive, is_regex, max_results, run_fn
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            backend = "python"

    return _search_with_python(workspace, query, case_sensitive, is_regex, max_results)


def format_search_result(result: SearchResult) -> str:
    """Format search hits clearly as `path:line_number: matching_line` for the model."""
    if not result.hits:
        return f'No matches found for "{result.query}" (backend={result.backend}).'

    lines = [
        f'Search hits for "{result.query}" (backend={result.backend}, {len(result.hits)} hit(s)):'
    ]
    for hit in result.hits:
        lines.append(f"{hit.path}:{hit.line_number}: {hit.line_text}")
    if result.truncated:
        lines.append(f"... (results truncated at {len(result.hits)} hits; refine your query)")
    return "\n".join(lines)
