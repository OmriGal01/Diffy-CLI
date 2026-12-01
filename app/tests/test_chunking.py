"""Unit tests for diffy.retrieval.chunking."""

from __future__ import annotations

from diffy.retrieval.chunking import chunk_source_file, find_chunk_for_line


def test_chunk_python_extracts_functions_methods_decorators_and_methodless_classes() -> None:
    source = (
        '"""Sample module."""\n'
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass\n"
        "class Config:\n"
        "    limit: int = 10\n"
        "\n"
        "class Calculator:\n"
        "    @staticmethod\n"
        "    def add(a: int, b: int) -> int:\n"
        "        return a + b\n"
        "\n"
        "    def double(self, x: int) -> int:\n"
        "        return x * 2\n"
        "\n"
        "async def fetch_data() -> str:\n"
        '    return "ok"\n'
    )

    chunks = chunk_source_file("calc.py", source)
    assert [(c.symbol, c.kind, c.start_line, c.end_line) for c in chunks] == [
        ("Config", "class", 4, 6),
        ("Calculator.add", "method", 9, 11),
        ("Calculator.double", "method", 13, 14),
        ("fetch_data", "function", 16, 17),
    ]
    assert chunks[0].code.startswith("@dataclass")
    assert "File: calc.py | Symbol: Calculator.add (method) | Lines: 9-11" in chunks[1].embedding_text()


def test_chunk_python_keeps_nested_helpers_inside_parent_function() -> None:
    source = (
        "def outer(x: int) -> int:\n"
        "    def inner(y: int) -> int:\n"
        "        return y + 1\n"
        "    return inner(x)\n"
    )

    chunks = chunk_source_file("nested.py", source)
    assert len(chunks) == 1
    assert chunks[0].symbol == "outer"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 4


def test_chunk_python_falls_back_to_line_windows_on_syntax_error_or_script_only() -> None:
    broken_python = "def broken(:\n    pass\n"
    broken_chunks = chunk_source_file("broken.py", broken_python)
    assert len(broken_chunks) == 1
    assert broken_chunks[0].kind == "block"
    assert broken_chunks[0].start_line == 1
    assert broken_chunks[0].end_line == 2

    constants_only = "HOST = 'localhost'\nPORT = 8080\n"
    const_chunks = chunk_source_file("settings.py", constants_only)
    assert len(const_chunks) == 1
    assert const_chunks[0].kind == "block"


def test_chunk_non_python_uses_overlapping_line_windows() -> None:
    lines = "\n".join(f"line {idx}" for idx in range(1, 56))
    chunks = chunk_source_file("notes.md", lines, window_lines=30, overlap_lines=5)

    assert [(c.start_line, c.end_line, c.kind) for c in chunks] == [
        (1, 30, "block"),
        (26, 55, "block"),
    ]


def test_find_chunk_for_line_matches_enclosing_function() -> None:
    source = (
        '"""Analytics module."""\n'
        "\n"
        "def calculate_total(items):\n"
        "    return sum(items)\n"
        "\n"
        "def calculate_average(items):\n"
        "    if not items:\n"
        "        return 0.0\n"
        "    return sum(items) / len(items)\n"
    )
    chunks = chunk_source_file("analytics.py", source)

    hit = find_chunk_for_line(chunks, "analytics.py", 8)
    assert hit is not None
    assert hit.symbol == "calculate_average"
    assert hit.start_line == 6 and hit.end_line == 9

    # Line 1 is the module docstring outside any function.
    assert find_chunk_for_line(chunks, "analytics.py", 1) is None
