"""Milestone 2 unified-diff editing workflow with preview, safety checks, and retry tracking."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from diffy.editing.patching import (
    PatchApplyError,
    PatchError,
    StaleFileError,
    apply_unified_diff,
    check_unified_diff,
    compute_content_sha256,
)
from diffy.editing.whole_file import ChatClient
from diffy.workspace import Workspace, WorkspaceBoundaryError

DIFF_EDIT_SYSTEM_PROMPT = """You are Diffy, a Python coding assistant editing an existing file inside a workspace.
Return ONLY a valid Git unified diff for the requested change.

Rules:
- Output ONLY the unified diff (no explanation before or after, no markdown fences, no full file rewrite).
- Start with `--- a/<filename>` and `+++ b/<filename>`.
- Include accurate `@@ -old_start,old_count +new_start,new_count @@` hunk headers and 3 unchanged context lines around each change.
- Column 0 of every hunk line MUST be: `' '` (space) for unchanged context, `'-'` for removed lines, or `'+'` for added lines. Never put spaces before `'-'` or `'+'`.
- Preserve exact indentation and characters from the original file on every context and removed line.
- Line numbers shown on the left (e.g. `  12 | ...`) are for reference only; NEVER include line numbers or `|` prefixes in the diff.
- Never reference paths outside the workspace.

Example of a valid response:
--- a/example.py
+++ b/example.py
@@ -10,3 +10,3 @@
 def greet(name: str) -> str:
-    return f"Hi {name}"
+    return f"Hello, {name}!"
     # end
"""

_FENCED_DIFF_PATTERN = re.compile(r"^```(?:diff|patch)?\s*\n(.*?)\n```\s*$", re.DOTALL)


@dataclass(frozen=True)
class DiffEditResult:
    """Outcome and cumulative metrics of a unified-diff edit request."""

    filename: str
    diff_text: str
    applied: bool
    error: str | None
    attempts: int
    model: str
    total_output_tokens: int | None
    total_elapsed_seconds: float
    total_cost_usd: float | None


def extract_unified_diff(raw_text: str) -> str:
    """Extract a unified diff from a model reply, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fenced_match = _FENCED_DIFF_PATTERN.match(cleaned)
    if fenced_match:
        cleaned = fenced_match.group(1).strip()

    if not cleaned:
        raise PatchError("Model returned an empty diff.")

    # If the model included brief prose before the diff headers, trim up to the first header.
    if not cleaned.startswith("--- ") and not cleaned.startswith("diff --git "):
        header_match = re.search(r"^(?:diff --git |--- )", cleaned, re.MULTILINE)
        if header_match:
            cleaned = cleaned[header_match.start() :].strip()

    return cleaned


def _format_numbered_lines(content: str) -> str:
    """Prefix each line with its 1-based line number so models produce accurate hunk headers."""
    lines = content.replace("\r\n", "\n").splitlines()
    return "\n".join(f"{line_number:>4} | {line}" for line_number, line in enumerate(lines, start=1))


def build_diff_messages(
    user_request: str,
    existing_filename: str,
    existing_content: str,
) -> list[dict[str, Any]]:
    """Build system and user messages requesting a unified diff for an existing file."""
    numbered_content = _format_numbered_lines(existing_content)
    user_content = (
        f"File: {existing_filename} (with 1-based reference line numbers)\n"
        f"```\n{numbered_content}\n```\n\n"
        f"Developer request:\n{user_request}\n\n"
        f"Return ONLY a unified diff for {existing_filename}."
    )
    return [
        {"role": "system", "content": DIFF_EDIT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _resolve_target_file(workspace: Workspace, target_filename: str | None) -> str:
    """Find the single file to edit when target_filename is not explicitly provided."""
    if target_filename is not None:
        return target_filename

    existing_files = workspace.list_files()
    if not existing_files:
        raise FileNotFoundError(
            "Workspace is empty. Create a file first before requesting a diff edit."
        )
    if len(existing_files) == 1:
        return existing_files[0]

    raise ValueError(
        "Workspace contains multiple files. Specify target_filename for diff mode: "
        + ", ".join(existing_files)
    )


def apply_diff_request(
    workspace: Workspace,
    llm: ChatClient,
    user_request: str,
    model: str | None = None,
    target_filename: str | None = None,
    max_retries: int = 1,
    preview_and_confirm: Callable[[str], bool] | None = None,
    on_retry: Callable[[int, int, str], None] | None = None,
) -> DiffEditResult:
    """Request a unified diff from the model, validate it, preview it, and apply it atomically."""
    filename = _resolve_target_file(workspace, target_filename)
    existing_content = workspace.read_file(filename)
    expected_hash = compute_content_sha256(existing_content)

    messages = build_diff_messages(
        user_request=user_request,
        existing_filename=filename,
        existing_content=existing_content,
    )

    total_output_tokens = 0
    has_token_data = False
    total_elapsed_seconds = 0.0
    total_cost_usd = 0.0
    has_cost_data = False

    last_diff = ""
    last_error: str | None = None
    used_model = model or "unknown"
    max_attempts = max(1, max_retries + 1)

    for attempt in range(1, max_attempts + 1):
        response = llm.chat(messages=messages, model=model)
        used_model = response.model
        total_elapsed_seconds += response.elapsed_seconds

        if response.completion_tokens is not None:
            total_output_tokens += response.completion_tokens
            has_token_data = True
        if response.cost_usd is not None:
            total_cost_usd += response.cost_usd
            has_cost_data = True

        try:
            diff_text = extract_unified_diff(response.content)
            last_diff = diff_text
            # Dry-run git apply --check before showing the preview so broken diffs retry first.
            check_unified_diff(
                workspace=workspace,
                diff_text=diff_text,
                expected_hashes={filename: expected_hash},
            )
        except (StaleFileError, WorkspaceBoundaryError) as exc:
            # Never retry on stale files or boundary violations; leave files untouched.
            return DiffEditResult(
                filename=filename,
                diff_text=last_diff,
                applied=False,
                error=str(exc),
                attempts=attempt,
                model=used_model,
                total_output_tokens=total_output_tokens if has_token_data else None,
                total_elapsed_seconds=total_elapsed_seconds,
                total_cost_usd=total_cost_usd if has_cost_data else None,
            )
        except (PatchApplyError, PatchError) as exc:
            last_error = str(exc)
            if attempt < max_attempts:
                if on_retry is not None:
                    on_retry(attempt, max_attempts, last_error)
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"That patch failed to apply:\n{last_error}\n\n"
                            f"Return a corrected unified diff for {filename} with exact context lines "
                            "and no line-number prefixes."
                        ),
                    }
                )
                continue
            break

        if preview_and_confirm is not None and not preview_and_confirm(diff_text):
            return DiffEditResult(
                filename=filename,
                diff_text=diff_text,
                applied=False,
                error="User declined to apply the patch.",
                attempts=attempt,
                model=used_model,
                total_output_tokens=total_output_tokens if has_token_data else None,
                total_elapsed_seconds=total_elapsed_seconds,
                total_cost_usd=total_cost_usd if has_cost_data else None,
            )

        try:
            # Re-verify file hash right before writing in case the file changed during preview.
            patch_result = apply_unified_diff(
                workspace=workspace,
                diff_text=diff_text,
                expected_hashes={filename: expected_hash},
            )
            return DiffEditResult(
                filename=filename,
                diff_text=patch_result.diff_text,
                applied=True,
                error=None,
                attempts=attempt,
                model=used_model,
                total_output_tokens=total_output_tokens if has_token_data else None,
                total_elapsed_seconds=total_elapsed_seconds,
                total_cost_usd=total_cost_usd if has_cost_data else None,
            )
        except (StaleFileError, WorkspaceBoundaryError, PatchApplyError, PatchError) as exc:
            return DiffEditResult(
                filename=filename,
                diff_text=diff_text,
                applied=False,
                error=str(exc),
                attempts=attempt,
                model=used_model,
                total_output_tokens=total_output_tokens if has_token_data else None,
                total_elapsed_seconds=total_elapsed_seconds,
                total_cost_usd=total_cost_usd if has_cost_data else None,
            )

    return DiffEditResult(
        filename=filename,
        diff_text=last_diff,
        applied=False,
        error=last_error or "Patch failed to apply.",
        attempts=max_attempts,
        model=used_model,
        total_output_tokens=total_output_tokens if has_token_data else None,
        total_elapsed_seconds=total_elapsed_seconds,
        total_cost_usd=total_cost_usd if has_cost_data else None,
    )
