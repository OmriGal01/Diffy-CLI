"""Syntax-aware code chunking for semantic indexing (Python AST + line-window fallback)."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WINDOW_LINES = 30
DEFAULT_OVERLAP_LINES = 5


@dataclass(frozen=True)
class CodeChunk:
    """One indexed function, method, class, or line-window block inside the workspace."""

    path: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    code: str

    @property
    def chunk_id(self) -> str:
        """Stable identifier combining file path, symbol name, and 1-based line range."""
        return f"{self.path}:{self.symbol}:{self.start_line}-{self.end_line}"

    @property
    def location(self) -> str:
        """Compact path:start-end display string."""
        return f"{self.path}:{self.start_line}-{self.end_line}"

    @property
    def preview_line(self) -> str:
        """First non-empty line of the chunk for concise search summaries."""
        for line in self.code.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
        return ""

    def embedding_text(self) -> str:
        """Prepend file path and symbol metadata so short methods keep semantic context."""
        return (
            f"File: {self.path} | Symbol: {self.symbol} ({self.kind}) | "
            f"Lines: {self.start_line}-{self.end_line}\n{self.code}"
        )


def _node_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """Include leading decorators when computing a Python definition's 1-based start line."""
    decorator_lines = [getattr(dec, "lineno", node.lineno) for dec in node.decorator_list]
    return min([node.lineno, *decorator_lines])


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Extract a 1-based inclusive slice of lines as a single string."""
    clamped_start = max(1, start_line)
    clamped_end = min(len(lines), end_line)
    return "\n".join(lines[clamped_start - 1 : clamped_end])


def _chunk_line_windows(
    relative_path: str,
    lines: list[str],
    window_lines: int = DEFAULT_WINDOW_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[CodeChunk]:
    """Split arbitrary text files into overlapping fixed-size line windows."""
    if not lines:
        return []
    if window_lines < 1:
        raise ValueError("window_lines must be at least 1.")
    if overlap_lines < 0 or overlap_lines >= window_lines:
        raise ValueError("overlap_lines must satisfy 0 <= overlap_lines < window_lines.")

    step = window_lines - overlap_lines
    chunks: list[CodeChunk] = []
    total = len(lines)
    start = 1

    while start <= total:
        end = min(total, start + window_lines - 1)
        snippet = _slice_lines(lines, start, end)
        if snippet.strip():
            chunks.append(
                CodeChunk(
                    path=relative_path,
                    symbol=f"lines_{start}-{end}",
                    kind="block",
                    start_line=start,
                    end_line=end,
                    code=snippet,
                )
            )
        if end >= total:
            break
        start += step

    return chunks


def _chunk_python_source(
    relative_path: str,
    source: str,
    lines: list[str],
    window_lines: int,
    overlap_lines: int,
) -> list[CodeChunk]:
    """Chunk Python code along top-level functions, class methods, and methodless classes."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Mid-edit files may temporarily contain syntax errors; fall back instead of failing indexing.
        return _chunk_line_windows(relative_path, lines, window_lines, overlap_lines)

    chunks: list[CodeChunk] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _node_start_line(node)
            end = node.end_lineno or node.lineno
            chunks.append(
                CodeChunk(
                    path=relative_path,
                    symbol=node.name,
                    kind="function",
                    start_line=start,
                    end_line=end,
                    code=_slice_lines(lines, start, end),
                )
            )
        elif isinstance(node, ast.ClassDef):
            methods = [
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if methods:
                for method in methods:
                    start = _node_start_line(method)
                    end = method.end_lineno or method.lineno
                    chunks.append(
                        CodeChunk(
                            path=relative_path,
                            symbol=f"{node.name}.{method.name}",
                            kind="method",
                            start_line=start,
                            end_line=end,
                            code=_slice_lines(lines, start, end),
                        )
                    )
            else:
                start = _node_start_line(node)
                end = node.end_lineno or node.lineno
                chunks.append(
                    CodeChunk(
                        path=relative_path,
                        symbol=node.name,
                        kind="class",
                        start_line=start,
                        end_line=end,
                        code=_slice_lines(lines, start, end),
                    )
                )

    if not chunks:
        # Script/config-only Python files still get indexed via line windows.
        return _chunk_line_windows(relative_path, lines, window_lines, overlap_lines)

    return chunks


def chunk_source_file(
    relative_path: str,
    content: str,
    *,
    window_lines: int = DEFAULT_WINDOW_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[CodeChunk]:
    """Chunk a single workspace file into semantic units with exact 1-based line ranges."""
    normalized = content.replace("\r\n", "\n")
    lines = normalized.splitlines()
    if not lines:
        return []

    if Path(relative_path).suffix.lower() == ".py":
        return _chunk_python_source(
            relative_path=relative_path,
            source=normalized,
            lines=lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    return _chunk_line_windows(
        relative_path=relative_path,
        lines=lines,
        window_lines=window_lines,
        overlap_lines=overlap_lines,
    )


def find_chunk_for_line(
    chunks: Sequence[CodeChunk],
    path: str,
    line_number: int,
) -> CodeChunk | None:
    """Find the narrowest indexed chunk covering `(path, line_number)`, if any."""
    candidates = [
        chunk
        for chunk in chunks
        if chunk.path == path and chunk.start_line <= line_number <= chunk.end_line
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda c: (c.end_line - c.start_line, c.start_line))
