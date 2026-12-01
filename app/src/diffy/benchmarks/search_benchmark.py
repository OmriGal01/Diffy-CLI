"""Generic grep vs. local embeddings comparison benchmark (project-agnostic)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from diffy.retrieval.chunking import CodeChunk, find_chunk_for_line
from diffy.retrieval.search import search_workspace_text
from diffy.retrieval.semantic_index import IndexRefreshStats, SemanticCodeIndex
from diffy.workspace import Workspace

DEFAULT_COMPARE_TOP_K = 3


@dataclass(frozen=True)
class LookupQuestion:
    """One lookup question with pre-marked ground-truth targets and both query forms."""

    question_id: int
    question_type: str  # "exact" or "plain_english"
    question: str
    expected_targets: tuple[str, ...]
    grep_query: str
    semantic_query: str


def load_lookup_questions(path: Path | str) -> tuple[LookupQuestion, ...]:
    """Load pre-marked lookup questions from an external JSON file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Lookup questions file not found: {file_path}")

    raw_items = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Lookup questions JSON must be a non-empty list of question objects.")

    questions: list[LookupQuestion] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question entry #{idx} must be a JSON object.")
        targets = item.get("expected_targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"Question entry #{idx} must include non-empty 'expected_targets'.")
        questions.append(
            LookupQuestion(
                question_id=int(item.get("question_id", idx)),
                question_type=str(item.get("question_type", "plain_english")),
                question=str(item["question"]),
                expected_targets=tuple(str(t) for t in targets),
                grep_query=str(item["grep_query"]),
                semantic_query=str(item["semantic_query"]),
            )
        )
    return tuple(questions)


@dataclass(frozen=True)
class RankedBlock:
    """One distinct function or code block returned by either grep or embeddings."""

    path: str
    symbol: str
    start_line: int
    end_line: int
    detail: str

    @property
    def target_key(self) -> str:
        """Canonical `path:symbol` key used to check hits against pre-marked ground truth."""
        return f"{self.path}:{self.symbol}"

    @property
    def location(self) -> str:
        """Compact `path:start-end` display string."""
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class QuestionComparisonRow:
    """Side-by-side grep vs. semantic search outcome for one lookup question."""

    question: LookupQuestion
    grep_backend: str
    grep_results: tuple[RankedBlock, ...]
    grep_hit: bool
    grep_elapsed_seconds: float
    semantic_results: tuple[RankedBlock, ...]
    semantic_hit: bool
    semantic_elapsed_seconds: float


@dataclass(frozen=True)
class SearchComparisonReport:
    """Aggregate hits and post-index lookup timing across all lookup questions."""

    model_name: str
    grep_backend: str
    top_k: int
    rows: tuple[QuestionComparisonRow, ...]
    grep_hits: int
    semantic_hits: int
    grep_total_seconds: float
    semantic_total_seconds: float
    refresh_stats: IndexRefreshStats


def _map_grep_hits_to_distinct_blocks(
    workspace: Workspace,
    query: str,
    indexed_chunks: Sequence[CodeChunk],
    top_k: int,
    preferred_backend: str | None = None,
) -> tuple[str, tuple[RankedBlock, ...]]:
    """Run text search and collapse line hits into the first `top_k` distinct functions/blocks."""
    result = search_workspace_text(
        workspace=workspace,
        query=query,
        case_sensitive=False,
        is_regex=False,
        max_results=50,
        preferred_backend=preferred_backend,
    )
    distinct: list[RankedBlock] = []
    seen_keys: set[tuple[str, str, int, int]] = set()

    for hit in result.hits:
        enclosing = find_chunk_for_line(indexed_chunks, hit.path, hit.line_number)
        if enclosing is not None:
            key = (enclosing.path, enclosing.symbol, enclosing.start_line, enclosing.end_line)
            block = RankedBlock(
                path=enclosing.path,
                symbol=enclosing.symbol,
                start_line=enclosing.start_line,
                end_line=enclosing.end_line,
                detail=f"line {hit.line_number}: {hit.line_text.strip()}",
            )
        else:
            key = (hit.path, "<module>", hit.line_number, hit.line_number)
            block = RankedBlock(
                path=hit.path,
                symbol="<module>",
                start_line=hit.line_number,
                end_line=hit.line_number,
                detail=f"line {hit.line_number}: {hit.line_text.strip()}",
            )

        if key in seen_keys:
            continue
        seen_keys.add(key)
        distinct.append(block)
        if len(distinct) >= top_k:
            break

    return result.backend, tuple(distinct)


def run_search_comparison(
    workspace: Workspace,
    semantic_index: SemanticCodeIndex,
    questions: Sequence[LookupQuestion],
    *,
    top_k: int = DEFAULT_COMPARE_TOP_K,
    preferred_grep_backend: str | None = None,
    on_waiting: Callable[[str], None] | None = None,
) -> SearchComparisonReport:
    """Compare grep vs. local embeddings on the same lookup questions after indexing."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not questions:
        raise ValueError("At least one lookup question is required.")

    # Build/load index and finish model warmup BEFORE timing lookups.
    ready, error = semantic_index.embedder.wait_until_ready(on_waiting=on_waiting)
    if not ready:
        raise RuntimeError(
            error or f"Embedding model '{semantic_index.embedder.model_name}' is unavailable."
        )
    refresh_stats = semantic_index.refresh(on_waiting=on_waiting)
    indexed_chunks = semantic_index.chunks

    rows: list[QuestionComparisonRow] = []
    grep_backend_name = preferred_grep_backend or "unknown"
    grep_hits = 0
    semantic_hits = 0
    grep_total_seconds = 0.0
    semantic_total_seconds = 0.0

    for item in questions:
        expected_set = set(item.expected_targets)

        grep_start = time.perf_counter()
        backend, grep_blocks = _map_grep_hits_to_distinct_blocks(
            workspace=workspace,
            query=item.grep_query,
            indexed_chunks=indexed_chunks,
            top_k=top_k,
            preferred_backend=preferred_grep_backend,
        )
        grep_elapsed = time.perf_counter() - grep_start
        grep_backend_name = backend
        grep_hit = any(block.target_key in expected_set for block in grep_blocks)

        sem_result = semantic_index.search(
            item.semantic_query,
            top_k=top_k,
            on_waiting=on_waiting,
        )
        sem_blocks: list[RankedBlock] = []
        seen_sem: set[tuple[str, str, int, int]] = set()
        for hit in sem_result.hits:
            chunk = hit.chunk
            key = (chunk.path, chunk.symbol, chunk.start_line, chunk.end_line)
            if key in seen_sem:
                continue
            seen_sem.add(key)
            sem_blocks.append(
                RankedBlock(
                    path=chunk.path,
                    symbol=chunk.symbol,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    detail=f"score={hit.score:.3f}",
                )
            )
            if len(sem_blocks) >= top_k:
                break

        sem_tuple = tuple(sem_blocks)
        sem_hit = any(block.target_key in expected_set for block in sem_tuple)

        if grep_hit:
            grep_hits += 1
        if sem_hit:
            semantic_hits += 1
        grep_total_seconds += grep_elapsed
        semantic_total_seconds += sem_result.lookup_seconds

        rows.append(
            QuestionComparisonRow(
                question=item,
                grep_backend=backend,
                grep_results=grep_blocks,
                grep_hit=grep_hit,
                grep_elapsed_seconds=grep_elapsed,
                semantic_results=sem_tuple,
                semantic_hit=sem_hit,
                semantic_elapsed_seconds=sem_result.lookup_seconds,
            )
        )

    return SearchComparisonReport(
        model_name=semantic_index.embedder.model_name,
        grep_backend=grep_backend_name,
        top_k=top_k,
        rows=tuple(rows),
        grep_hits=grep_hits,
        semantic_hits=semantic_hits,
        grep_total_seconds=grep_total_seconds,
        semantic_total_seconds=semantic_total_seconds,
        refresh_stats=refresh_stats,
    )


def _format_block_list(blocks: Sequence[RankedBlock], expected_targets: set[str]) -> list[str]:
    if not blocks:
        return ["    (no matches)"]
    lines: list[str] = []
    for idx, block in enumerate(blocks, start=1):
        marker = " [bold green]<-- TARGET[/bold green]" if block.target_key in expected_targets else ""
        detail = block.detail if len(block.detail) <= 75 else block.detail[:72] + "..."
        lines.append(
            f"    {idx}. {escape(block.location)} ({escape(block.symbol)}) "
            f"[dim]{escape(detail)}[/dim]{marker}"
        )
    return lines


def build_search_comparison_table(report: SearchComparisonReport) -> Table:
    """Build a Rich summary table of hits out of N and post-index lookup time."""
    total_q = len(report.rows)
    table = Table(
        title=(
            f"Grep vs. Local Embeddings Summary (top {report.top_k} distinct functions/blocks, "
            f"{report.refresh_stats.total_chunks} indexed chunks)"
        )
    )
    table.add_column("Method", style="bold cyan")
    table.add_column("Backend / Model")
    table.add_column("Hits", justify="right")
    table.add_column("Total Lookup Time", justify="right")
    table.add_column("Avg / Query", justify="right")

    grep_avg_ms = (report.grep_total_seconds / total_q * 1000.0) if total_q else 0.0
    sem_avg_ms = (report.semantic_total_seconds / total_q * 1000.0) if total_q else 0.0

    table.add_row(
        "Text Search (grep)",
        report.grep_backend,
        f"{report.grep_hits} / {total_q}",
        f"{report.grep_total_seconds * 1000.0:.2f} ms",
        f"{grep_avg_ms:.2f} ms",
    )
    table.add_row(
        "Semantic Search",
        report.model_name,
        f"{report.semantic_hits} / {total_q}",
        f"{report.semantic_total_seconds * 1000.0:.2f} ms",
        f"{sem_avg_ms:.2f} ms",
    )
    return table


def print_search_comparison_report(console: Console, report: SearchComparisonReport) -> None:
    """Print every question's queries, top-3 distinct results, and final summary table."""
    stats = report.refresh_stats
    console.print(
        f"[dim]Index ready: {stats.total_files} file(s), {stats.total_chunks} chunk(s) "
        f"(+{stats.added_files} added, ~{stats.updated_files} updated, "
        f"-{stats.removed_files} removed, {stats.unchanged_files} cached)[/dim]"
    )

    for row in report.rows:
        q = row.question
        expected_set = set(q.expected_targets)
        grep_badge = "[bold green]HIT[/bold green]" if row.grep_hit else "[bold red]MISS[/bold red]"
        sem_badge = (
            "[bold green]HIT[/bold green]" if row.semantic_hit else "[bold red]MISS[/bold red]"
        )

        body_lines = [
            f"[bold]Question:[/bold] {escape(q.question)}",
            f"[dim]Marked target:[/dim] {', '.join(escape(t) for t in q.expected_targets)}",
            "",
            (
                f"[bold]Grep query:[/bold] {escape(repr(q.grep_query))} "
                f"({escape(row.grep_backend)}, {row.grep_elapsed_seconds * 1000.0:.2f} ms) -> {grep_badge}"
            ),
            *_format_block_list(row.grep_results, expected_set),
            "",
            (
                f"[bold]Semantic query:[/bold] {escape(repr(q.semantic_query))} "
                f"({row.semantic_elapsed_seconds * 1000.0:.2f} ms) -> {sem_badge}"
            ),
            *_format_block_list(row.semantic_results, expected_set),
        ]

        title = f"Q{q.question_id} ({q.question_type.replace('_', ' ')})"
        console.print(Panel("\n".join(body_lines), title=title, border_style="cyan"))

    console.print(build_search_comparison_table(report))
