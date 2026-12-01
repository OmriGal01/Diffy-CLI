"""Milestone 1 whole-file generation and follow-up editing workflow."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from diffy.providers.llm import ModelResponse
from diffy.workspace import Workspace

WHOLE_FILE_SYSTEM_PROMPT = """You are Diffy, a Python coding assistant working inside a single workspace folder.
Your task is to create or update ONE runnable source file based on the developer's request.

Respond with ONLY a valid JSON object (no markdown fences, no extra prose) containing:
- "filename": workspace-relative file path (for example, "calculator.py"). Never use absolute paths or "..".
- "content": the COMPLETE updated source code for that file.
- "summary": a brief one-sentence explanation of what you created or changed.
"""

_FENCED_BLOCK_PATTERN = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)


class ChatClient(Protocol):
    """Minimal interface expected from an LLM client (makes testing easy)."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ModelResponse: ...


class WholeFileParseError(ValueError):
    """Raised when the model's reply cannot be validated as a WholeFileEdit."""


class WholeFileEdit(BaseModel):
    """Validated whole-file edit returned by the model."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    filename: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    content: str
    summary: Annotated[str, StringConstraints(strip_whitespace=True)] = ""


@dataclass(frozen=True)
class WholeFileResult:
    """Outcome of executing a whole-file generation or follow-up edit."""

    filename: str
    summary: str
    response: ModelResponse


def build_whole_file_messages(
    user_request: str,
    existing_filename: str | None = None,
    existing_content: str | None = None,
) -> list[dict[str, str]]:
    """Build system and user messages for single-file creation or follow-up edits."""
    if existing_filename is not None and existing_content is not None:
        user_content = (
            f"Current workspace file: {existing_filename}\n"
            f"```\n{existing_content}\n```\n\n"
            f"Developer request:\n{user_request}\n\n"
            f"Return the COMPLETE updated file as the required JSON object."
        )
    else:
        user_content = (
            f"The workspace is currently empty.\n\n"
            f"Developer request:\n{user_request}\n\n"
            f"Create one runnable source file and return it as the required JSON object."
        )

    return [
        {"role": "system", "content": WHOLE_FILE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_whole_file_response(raw_text: str) -> WholeFileEdit:
    """Parse and validate the model's JSON response into a WholeFileEdit."""
    cleaned = raw_text.strip()
    fenced_match = _FENCED_BLOCK_PATTERN.match(cleaned)
    if fenced_match:
        cleaned = fenced_match.group(1).strip()

    try:
        return WholeFileEdit.model_validate_json(cleaned)
    except ValidationError as first_error:
        # Some models add brief prose before or after JSON; retry on the outermost object.
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = cleaned[first_brace : last_brace + 1]
            if candidate != cleaned:
                try:
                    return WholeFileEdit.model_validate_json(candidate)
                except ValidationError as second_error:
                    raise WholeFileParseError(
                        f"Invalid model response structure: {second_error}"
                    ) from second_error

        raise WholeFileParseError(
            f"Invalid model response structure: {first_error}"
        ) from first_error


def _resolve_existing_file(
    workspace: Workspace,
    target_filename: str | None,
) -> tuple[str | None, str | None]:
    """Load the single existing workspace file for a follow-up request, if present."""
    if target_filename is not None:
        return target_filename, workspace.read_file(target_filename)

    existing_files = workspace.list_files()
    if not existing_files:
        return None, None
    if len(existing_files) == 1:
        only_file = existing_files[0]
        return only_file, workspace.read_file(only_file)

    raise ValueError(
        "Workspace contains multiple files. Specify target_filename for whole-file mode: "
        + ", ".join(existing_files)
    )


def apply_whole_file_request(
    workspace: Workspace,
    llm: ChatClient,
    user_request: str,
    model: str | None = None,
    target_filename: str | None = None,
) -> WholeFileResult:
    """Send a whole-file prompt to the model, validate the reply, and write it inside the workspace."""
    existing_filename, existing_content = _resolve_existing_file(workspace, target_filename)
    messages = build_whole_file_messages(
        user_request=user_request,
        existing_filename=existing_filename,
        existing_content=existing_content,
    )

    response = llm.chat(messages=messages, model=model)
    edit = parse_whole_file_response(response.content)

    # Workspace.write_file enforces the workspace boundary before touching disk.
    workspace.write_file(edit.filename, edit.content)

    return WholeFileResult(
        filename=edit.filename,
        summary=edit.summary,
        response=response,
    )
