"""Tool registry and Milestone 3 workspace tools (read_file, apply_diff)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diffy.patching import (
    PatchApplyError,
    PatchError,
    apply_unified_diff,
    check_unified_diff,
    compute_content_sha256,
    normalize_unified_diff,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError

ToolHandler = Callable[[dict[str, Any]], str]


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
    snippet = "\n".join(
        f"{idx:>4} | {lines[idx - 1]}" for idx in range(start, end + 1)
    )
    return (
        f"{error_message}\n\n"
        f"Actual lines {start}-{end} of {rel_path}:\n{snippet}"
    )


def _format_numbered_file(content: str) -> str:
    """Format file content with 1-based reference line numbers for accurate diff creation."""
    lines = content.replace("\r\n", "\n").splitlines()
    return "\n".join(f"{line_number:>4} | {line}" for line_number, line in enumerate(lines, start=1))


def _canonical_rel_path(workspace: Workspace, raw_path: str) -> str:
    """Normalize a workspace-relative path to POSIX format after boundary validation."""
    resolved = workspace.resolve_path(raw_path)
    return resolved.relative_to(workspace.root).as_posix()


def build_default_tool_registry(
    workspace: Workspace,
    preview_and_confirm: Callable[[str], bool] | None = None,
    auto_approve: Callable[[], bool] | bool = False,
) -> ToolRegistry:
    """Register the Milestone 3 workspace tools (read_file and apply_diff).

    `auto_approve` can be a bool or a zero-arg callable so the user can toggle
    automatic edits mid-session without rebuilding the registry.
    """
    registry = ToolRegistry()
    # Tracks SHA-256 digests of files read by the model so apply_diff can catch stale edits.
    read_file_hashes: dict[str, str] = {}

    def _is_auto_approve() -> bool:
        return auto_approve() if callable(auto_approve) else bool(auto_approve)

    @registry.register(
        name="read_file",
        description=(
            "Read a UTF-8 text file inside the workspace. Returns the file with 1-based "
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
        content = workspace.read_file(rel_path)
        read_file_hashes[rel_path] = compute_content_sha256(content)
        return f"File: {rel_path}\n{_format_numbered_file(content)}"

    @registry.register(
        name="apply_diff",
        description=(
            "Apply a Git unified diff to an existing file inside the workspace. "
            "You must read the target file with read_file first. Column 0 of each hunk line "
            "must be ' ' (context), '-' (removed), or '+' (added) with no line-number prefixes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "diff": {
                    "type": "string",
                    "description": "Valid Git unified diff starting with '--- a/<path>' and '+++ b/<path>'.",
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

        return f"Successfully applied diff to: {', '.join(canonical_targets)}"

    return registry
