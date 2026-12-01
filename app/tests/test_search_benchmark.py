"""Unit tests for diffy.benchmarks.search_benchmark (offline, zero model downloads)."""

from __future__ import annotations

import shutil
from pathlib import Path

from rich.console import Console

from diffy.benchmarks.search_benchmark import (
    LookupQuestion,
    load_lookup_questions,
    print_search_comparison_report,
    run_search_comparison,
)
from diffy.semantic_index import SemanticCodeIndex
from diffy.workspace import Workspace
from tests.test_semantic_index import KeywordFakeEmbedder


def test_run_search_comparison_on_demo_workspace_with_fake_embedder(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    demo_src = repo_root / "demo"
    questions_path = repo_root / "evals" / "demo_lookup_questions.json"
    demo_copy = tmp_path / "demo"
    shutil.copytree(demo_src, demo_copy)

    workspace = Workspace(demo_copy)
    embedder = KeywordFakeEmbedder()
    index = SemanticCodeIndex(workspace=workspace, embedder=embedder)
    questions = load_lookup_questions(questions_path)

    report = run_search_comparison(
        workspace=workspace,
        semantic_index=index,
        questions=questions,
        top_k=3,
        preferred_grep_backend="python",
    )

    assert len(report.rows) == 4
    assert report.grep_backend == "python"
    assert report.model_name == "fake/test-embedder"
    # Exact code-name questions Q1 and Q2 must hit via grep within top 3 distinct functions.
    assert report.rows[0].grep_hit is True
    assert report.rows[1].grep_hit is True
    # Plain-English vocabulary-gap questions Q3 ("recover") and Q4 ("numeric") miss via grep.
    assert report.rows[2].grep_hit is False
    assert report.rows[3].grep_hit is False
    assert report.grep_hits == 2
    # Semantic search should hit the plain-English questions too.
    assert report.rows[2].semantic_hit is True
    assert report.rows[3].semantic_hit is True
    assert report.semantic_hits >= 3

    # Verify rendering prints queries, targets, hit counts, and lookup times without errors.
    console = Console(record=True)
    print_search_comparison_report(console, report)
    output = console.export_text()
    assert "Q1 (exact)" in output
    assert "Q4 (plain english)" in output
    assert "calculate_by_category" in output
    assert "numeric" in output
    assert "2 / 4" in output
    assert "ms" in output


def test_grep_block_deduplication_collapses_multiple_hits_in_same_function(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write_file(
        "mod.py",
        (
            "def first_fn():\n"
            "    token = 1\n"
            "    token += 2\n"
            "    return token\n"
            "\n"
            "def second_fn():\n"
            "    return token_value\n"
        ),
    )
    index = SemanticCodeIndex(workspace=workspace, embedder=KeywordFakeEmbedder())
    question = LookupQuestion(
        question_id=1,
        question_type="exact",
        question="Find second_fn",
        expected_targets=("mod.py:second_fn",),
        grep_query="token",
        semantic_query="second function",
    )

    report = run_search_comparison(
        workspace=workspace,
        semantic_index=index,
        questions=(question,),
        top_k=3,
        preferred_grep_backend="python",
    )
    grep_blocks = report.rows[0].grep_results
    assert [b.target_key for b in grep_blocks] == ["mod.py:first_fn", "mod.py:second_fn"]
    assert report.rows[0].grep_hit is True
