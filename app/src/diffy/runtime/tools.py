"""Tool registry and workspace tools (read_file, apply_diff, run_tests)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from diffy.editing.patching import (
    PatchApplyError,
    PatchError,
    apply_unified_diff,
    check_unified_diff,
    compute_content_sha256,
    normalize_unified_diff,
)
from diffy.retrieval.search import (
    DEFAULT_MAX_SEARCH_RESULTS,
    format_search_result,
    search_workspace_text,
)
from diffy.retrieval.semantic_index import (
    DEFAULT_SEMANTIC_TOP_K,
    SemanticCodeIndex,
    format_semantic_search_result,
)
from diffy.runtime.test_runner import TestRunResult, format_test_result_for_model
from diffy.workspace import Workspace, WorkspaceBoundaryError, is_secret_filename

ToolHandler = Callable[[dict[str, Any]], str]


class TestRunnerProtocol(Protocol):
    """Minimal interface expected from a test runner (simplifies mocking in tests)."""

    def run(
        self,
        workspace: Workspace,
        extra_files: dict[str, str] | None = None,
        on_waiting: Callable[[str], None] | None = None,
    ) -> TestRunResult: ...


@dataclass
class ToolSessionState:
    """Shared per-turn state coordinating edit verification and test-file locking."""

    repair_lock: bool = False
    edited_in_turn: bool = False
    tests_run_since_last_edit: bool = False
    last_test_result: TestRunResult | None = None

    def reset_for_turn(self) -> None:
        """Reset turn-scoped flags at the start of a new developer prompt."""
        self.repair_lock = False
        self.edited_in_turn = False
        self.tests_run_since_last_edit = False
        self.last_test_result = None

    def record_test_result(self, result: TestRunResult) -> None:
        """Record a test run outcome and lock test files if tests failed."""
        self.last_test_result = result
        self.tests_run_since_last_edit = True
        if not result.verified and (result.failed > 0 or result.errors > 0 or result.total_ran > 0):
            # Entering repair after a failing test run locks test files for the rest of this turn.
            self.repair_lock = True


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata, JSON Schema parameters, and handler for one LLM-callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize this tool into the OpenAI / OpenRouter tool-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured outcome returned to the agent loop after executing a tool."""

    tool_name: str
    ok: bool
    output: str


class ToolRegistry:
    """Single source of truth for registering, exposing, and executing LLM tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
    ) -> Callable[[ToolHandler], ToolHandler]:
        """Decorator that registers a tool handler under its schema name."""

        def decorator(handler: ToolHandler) -> ToolHandler:
            self._tools[name] = ToolDefinition(
                name=name,
                description=description,
                parameters=parameters,
                handler=handler,
            )
            return handler

        return decorator

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Return registered tool names in registration order."""
        return tuple(self._tools.keys())

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI/OpenRouter tool schemas for all registered tools."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments_json: str) -> ToolExecutionResult:
        """Validate arguments, invoke the named tool, and catch errors cleanly."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Error: Unknown tool '{name}'. Available tools: {', '.join(self._tools)}.",
            )

        try:
            parsed_args = json.loads(arguments_json) if arguments_json.strip() else {}
        except json.JSONDecodeError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Error: Invalid JSON arguments for '{name}': {exc}",
            )

        if not isinstance(parsed_args, dict):
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Error: Arguments for '{name}' must be a JSON object.",
            )

        try:
            output = tool.handler(parsed_args)
        except (WorkspaceBoundaryError, FileNotFoundError, PatchError, ValueError, KeyError) as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Error: {exc}",
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Error executing '{name}': {exc}",
            )

        return ToolExecutionResult(tool_name=name, ok=True, output=output)


_PATCH_FAILED_LINE_PATTERN = re.compile(r"patch failed:\s+([^\s:]+):(\d+)")


def is_test_file(rel_path: str) -> bool:
    """Return True if a workspace-relative path looks like a unit test file."""
    path = Path(rel_path)
    parent_parts = {part.lower() for part in path.parts[:-1]}
    if "tests" in parent_parts or "test" in parent_parts:
        return True
    filename = path.name.lower()
    stem = path.stem.lower()
    return filename.startswith("test_") or stem.endswith("_test")


def _format_failure_context(workspace: Workspace, error_message: str, radius: int = 5) -> str:
    """Append actual surrounding lines from disk when git apply reports a failing line."""
    match = _PATCH_FAILED_LINE_PATTERN.search(error_message)
    if not match:
        return error_message

    rel_path, raw_line_no = match.group(1), match.group(2)
    try:
        content = workspace.read_file(rel_path)
    except (WorkspaceBoundaryError, FileNotFoundError):
        return error_message

    lines = content.replace("\r\n", "\n").splitlines()
    target_line = max(1, min(int(raw_line_no), len(lines)))
    start = max(1, target_line - radius)
    end = min(len(lines), target_line + radius)
    snippet = "\n".join(f"{idx:>4} | {lines[idx - 1]}" for idx in range(start, end + 1))
    return f"{error_message}\n\nActual lines {start}-{end} of {rel_path}:\n{snippet}"


def _format_numbered_file(content: str) -> str:
    """Format file content with 1-based reference line numbers for accurate diff creation."""
    lines = content.replace("\r\n", "\n").splitlines()
    return "\n".join(f"{line_number:>4} | {line}" for line_number, line in enumerate(lines, start=1))


def _canonical_rel_path(workspace: Workspace, raw_path: str) -> str:
    """Normalize a workspace-relative path to POSIX format after boundary validation."""
    resolved = workspace.resolve_path(raw_path)
    return resolved.relative_to(workspace.root).as_posix()


def _format_new_file_as_diff(rel_path: str, content: str) -> str:
    """Format a brand-new file as a unified diff preview for user confirmation."""
    lines = content.replace("\r\n", "\n").splitlines()
    header = f"--- /dev/null\n+++ b/{rel_path}\n@@ -0,0 +1,{len(lines)} @@"
    body = "\n".join(f"+{line}" for line in lines)
    return f"{header}\n{body}\n" if body else f"{header}\n"


def build_default_tool_registry(
    workspace: Workspace,
    preview_and_confirm: Callable[[str], bool] | None = None,
    auto_approve: Callable[[], bool] | bool = False,
    test_runner: TestRunnerProtocol | None = None,
    protect_tests: Callable[[], bool] | bool = False,
    state: ToolSessionState | None = None,
    on_test_result: Callable[[TestRunResult], None] | None = None,
    semantic_index: SemanticCodeIndex | None = None,
    on_embedder_waiting: Callable[[str], None] | None = None,
) -> ToolRegistry:
    """Register workspace tools (list_files, read_file, read_lines, search_text, write_file, apply_diff, semantic_search, and run_tests).

    `auto_approve` and `protect_tests` accept either bools or zero-arg callables
    so they can be toggled live during an interactive session.
    """
    registry = ToolRegistry()
    session_state = state if state is not None else ToolSessionState()
    # Tracks SHA-256 digests of files read by the model so apply_diff can catch stale edits.
    read_file_hashes: dict[str, str] = {}

    def _is_auto_approve() -> bool:
        return auto_approve() if callable(auto_approve) else bool(auto_approve)

    def _is_protect_tests() -> bool:
        return protect_tests() if callable(protect_tests) else bool(protect_tests)

    def _maybe_refresh_semantic_index() -> None:
        """Keep .diffy_cache updated right after edits when the embedder is already warm."""
        if semantic_index is None or not semantic_index.embedder.is_ready:
            return
        try:
            semantic_index.refresh()
        except Exception:
            # Never fail a completed edit if optional cache refresh hits an error;
            # the next semantic_search call will retry refresh cleanly.
            return

    @registry.register(
        name="list_files",
        description=(
            "List non-excluded files inside the workspace (or an optional subdirectory). "
            "Excludes secrets, Git data, dependencies, and generated files."
        ),
        parameters={
            "type": "object",
            "properties": {
                "subdir": {
                    "type": "string",
                    "description": "Optional workspace-relative subdirectory (leave empty for workspace root).",
                }
            },
            "additionalProperties": False,
        },
    )
    def _tool_list_files(args: dict[str, Any]) -> str:
        raw_subdir = args.get("subdir")
        if raw_subdir is not None and not isinstance(raw_subdir, str):
            raise ValueError("Argument 'subdir' must be a string.")
        files = workspace.list_files(subdir=raw_subdir)
        if not files:
            return "No files found."
        return "\n".join(files)

    @registry.register(
        name="read_file",
        description=(
            "Read an entire UTF-8 text file inside the workspace. Returns the file with 1-based "
            "reference line numbers (do not include line numbers when writing diffs)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative path to the file (for example, 'expenses.py').",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def _tool_read_file(args: dict[str, Any]) -> str:
        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Argument 'path' must be a non-empty string.")

        rel_path = _canonical_rel_path(workspace, raw_path)
        if is_secret_filename(Path(rel_path).name):
            raise WorkspaceBoundaryError(f"Reading secret file '{rel_path}' is not allowed.")
        content = workspace.read_file(rel_path)
        read_file_hashes[rel_path] = compute_content_sha256(content)
        return f"File: {rel_path}\n{_format_numbered_file(content)}"

    @registry.register(
        name="read_lines",
        description=(
            "Read a 1-based inclusive range of lines from a file inside the workspace. "
            "Prefer this over read_file when inspecting a specific function or section of a larger file."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative path to the file.",
                },
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "First line number to read (1-based, inclusive).",
                },
                "end_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Last line number to read (1-based, inclusive).",
                },
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
    )
    def _tool_read_lines(args: dict[str, Any]) -> str:
        raw_path = args.get("path")
        start_line = args.get("start_line")
        end_line = args.get("end_line")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Argument 'path' must be a non-empty string.")
        if not isinstance(start_line, int) or isinstance(start_line, bool):
            raise ValueError("Argument 'start_line' must be an integer >= 1.")
        if not isinstance(end_line, int) or isinstance(end_line, bool):
            raise ValueError("Argument 'end_line' must be an integer >= start_line.")

        rel_path = _canonical_rel_path(workspace, raw_path)
        if is_secret_filename(Path(rel_path).name):
            raise WorkspaceBoundaryError(f"Reading secret file '{rel_path}' is not allowed.")

        # Record full-file hash so apply_diff can verify freshness after a range read.
        full_content = workspace.read_file(rel_path)
        read_file_hashes[rel_path] = compute_content_sha256(full_content)

        sliced, total_lines = workspace.read_lines(rel_path, start_line, end_line)
        if not sliced:
            return f"File: {rel_path} (no lines in range {start_line}-{end_line}; total lines: {total_lines})"

        actual_start = sliced[0][0]
        actual_end = sliced[-1][0]
        formatted = "\n".join(f"{num:>4} | {text}" for num, text in sliced)
        return (
            f"File: {rel_path} (lines {actual_start}-{actual_end} of {total_lines})\n"
            f"{formatted}"
        )

    @registry.register(
        name="search_text",
        description=(
            "Search for text or a regex pattern across workspace source files. "
            "Returns path, line number, and matching line for each hit. "
            "Excludes secrets, Git data, dependencies, and generated files."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Text or regular expression to search for.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Match case exactly when true (default false).",
                },
                "is_regex": {
                    "type": "boolean",
                    "description": "Treat query as a regular expression when true (default false).",
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "Maximum number of matching lines to return (default 50).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    def _tool_search_text(args: dict[str, Any]) -> str:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Argument 'query' must be a non-empty string.")
        case_sensitive = bool(args.get("case_sensitive", False))
        is_regex = bool(args.get("is_regex", False))
        raw_max = args.get("max_results", DEFAULT_MAX_SEARCH_RESULTS)
        if not isinstance(raw_max, int) or isinstance(raw_max, bool) or raw_max < 1:
            raise ValueError("Argument 'max_results' must be a positive integer.")

        result = search_workspace_text(
            workspace=workspace,
            query=query,
            case_sensitive=case_sensitive,
            is_regex=is_regex,
            max_results=min(raw_max, 200),
        )
        return format_search_result(result)

    @registry.register(
        name="write_file",
        description=(
            "Create a brand-new UTF-8 file inside the workspace. "
            "Only for creating new files; use apply_diff to edit existing files."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative path for the new file (for example, 'storage.py').",
                },
                "content": {
                    "type": "string",
                    "description": "Complete text content for the new file.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    )
    def _tool_write_file(args: dict[str, Any]) -> str:
        raw_path = args.get("path")
        content = args.get("content")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Argument 'path' must be a non-empty string.")
        if not isinstance(content, str):
            raise ValueError("Argument 'content' must be a string.")

        resolved_target = workspace.resolve_path(raw_path)
        rel_path = resolved_target.relative_to(workspace.root).as_posix()
        if is_secret_filename(Path(rel_path).name):
            raise WorkspaceBoundaryError(f"Creating secret file '{rel_path}' is not allowed.")

        if (session_state.repair_lock or _is_protect_tests()) and is_test_file(rel_path):
            reason = (
                "during test repair"
                if session_state.repair_lock
                else "because test protection is enabled"
            )
            raise ValueError(
                f"Creating test file '{rel_path}' is blocked {reason}."
            )

        if resolved_target.exists():
            raise ValueError(
                f"File '{rel_path}' already exists. Use read_file/read_lines and apply_diff to edit existing files."
            )

        if not _is_auto_approve() and preview_and_confirm is not None:
            preview_diff = _format_new_file_as_diff(rel_path, content)
            if not preview_and_confirm(preview_diff):
                return f"Creation of '{rel_path}' declined by the user. Files were left untouched."

        workspace.write_file(rel_path, content)
        read_file_hashes[rel_path] = compute_content_sha256(content)
        session_state.edited_in_turn = True
        session_state.tests_run_since_last_edit = False
        _maybe_refresh_semantic_index()
        return f"Successfully created new file: {rel_path}"

    @registry.register(
        name="apply_diff",
        description=(
            "Apply a standard Git unified diff to an existing file inside the workspace. "
            "You MUST read the target file with read_file first. The diff MUST include "
            "'--- a/<path>', '+++ b/<path>', at least one '@@ -old_start,old_count +new_start,new_count @@' "
            "hunk header, and column-0 prefixes (' ', '-', '+') with exact indentation and no line-number prefixes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "diff": {
                    "type": "string",
                    "description": (
                        "Raw Git unified diff (no markdown fences) with '--- a/<path>', '+++ b/<path>', "
                        "and at least one '@@ -old,count +new,count @@' hunk."
                    ),
                }
            },
            "required": ["diff"],
            "additionalProperties": False,
        },
    )
    def _tool_apply_diff(args: dict[str, Any]) -> str:
        raw_diff = args.get("diff")
        if not isinstance(raw_diff, str) or not raw_diff.strip():
            raise ValueError("Argument 'diff' must be a non-empty string.")

        normalized_diff, target_paths = normalize_unified_diff(raw_diff)

        expected_hashes: dict[str, str] = {}
        canonical_targets: list[str] = []
        for raw_target in target_paths:
            resolved_target = workspace.resolve_path(raw_target)
            rel_target = resolved_target.relative_to(workspace.root).as_posix()

            # Gatekeeper: keep tests unchanged during repair (or when /protect-tests is on).
            if (session_state.repair_lock or _is_protect_tests()) and is_test_file(rel_target):
                reason = (
                    "during test repair"
                    if session_state.repair_lock
                    else "because test protection is enabled"
                )
                raise ValueError(
                    f"Editing test file '{rel_target}' is blocked {reason}. "
                    "Fix the implementation instead, or tell the developer if the test itself appears wrong."
                )

            canonical_targets.append(rel_target)
            if resolved_target.is_file():
                if rel_target not in read_file_hashes:
                    raise ValueError(
                        f"You must read '{rel_target}' with read_file before applying a diff to it."
                    )
                expected_hashes[rel_target] = read_file_hashes[rel_target]

        # Dry-run all safety checks (workspace jail, stale-file hash, git apply --check) first.
        try:
            check_unified_diff(
                workspace=workspace,
                diff_text=normalized_diff,
                expected_hashes=expected_hashes,
            )
        except PatchApplyError as exc:
            raise PatchApplyError(_format_failure_context(workspace, str(exc))) from exc

        if not _is_auto_approve() and preview_and_confirm is not None:
            approved = preview_and_confirm(normalized_diff)
            if not approved:
                return "Patch declined by the user. Files were left untouched."

        apply_unified_diff(
            workspace=workspace,
            diff_text=normalized_diff,
            expected_hashes=expected_hashes,
        )

        # Refresh recorded hashes so follow-up diffs in the same session see the new version.
        for rel_target in canonical_targets:
            target_path: Path = workspace.resolve_path(rel_target)
            if target_path.is_file():
                read_file_hashes[rel_target] = compute_content_sha256(
                    workspace.read_file(rel_target)
                )

        session_state.edited_in_turn = True
        session_state.tests_run_since_last_edit = False
        _maybe_refresh_semantic_index()

        return f"Successfully applied diff to: {', '.join(canonical_targets)}"

    if semantic_index is not None:

        @registry.register(
            name="semantic_search",
            description=(
                "Search workspace code by meaning using local embeddings. "
                "Best for plain-English concepts or behavior descriptions when you do not know exact symbol names. "
                "Returns file paths, 1-based line ranges, and symbol names so you can inspect matches with read_lines."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Plain-English description of the behavior or concept to find.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": f"Maximum number of code blocks to return (default {DEFAULT_SEMANTIC_TOP_K}).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )
        def _tool_semantic_search(args: dict[str, Any]) -> str:
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Argument 'query' must be a non-empty string.")
            raw_top_k = args.get("top_k", DEFAULT_SEMANTIC_TOP_K)
            if not isinstance(raw_top_k, int) or isinstance(raw_top_k, bool) or raw_top_k < 1:
                raise ValueError("Argument 'top_k' must be a positive integer.")

            result = semantic_index.search(
                query=query,
                top_k=min(raw_top_k, 20),
                on_waiting=on_embedder_waiting,
            )
            return format_semantic_search_result(result)

    if test_runner is not None:

        @registry.register(
            name="run_tests",
            description=(
                "Run the workspace unit test suite inside a disposable, no-network, "
                "no-secrets sandbox. Returns command, exit status, pass/fail counts, "
                "failing test names and error messages, and full output."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        )
        def _tool_run_tests(_args: dict[str, Any]) -> str:
            result = test_runner.run(workspace)
            session_state.record_test_result(result)
            if on_test_result is not None:
                on_test_result(result)
            return format_test_result_for_model(result)

    return registry
