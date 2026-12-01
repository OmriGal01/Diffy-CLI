"""Typer CLI entrypoints and subcommands for Diffy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from diffy import __version__
from diffy.benchmarks.diff_benchmark import (
    build_benchmark_table,
    run_whole_file_vs_diff_benchmark,
)
from diffy.benchmarks.model_benchmark import (
    DEFAULT_MODEL_COMPARE_MAX_CALLS,
    ModelBenchmarkTask,
    load_model_benchmark_task,
    model_family,
    print_model_comparison_report,
    run_model_comparison,
)
from diffy.benchmarks.search_benchmark import (
    DEFAULT_COMPARE_TOP_K,
    load_lookup_questions,
    print_search_comparison_report,
    run_search_comparison,
)
from diffy.config import (
    ConfigError,
    SUGGESTED_MODELS,
    load_settings,
)
from diffy.providers.llm import OpenRouterClient, normalize_reasoning_effort
from diffy.providers.models import ModelCatalog
from diffy.providers.tracing import TracingManager
from diffy.retrieval.semantic_index import (
    FastEmbedder,
    SemanticCodeIndex,
    format_semantic_search_result,
)
from diffy.runtime.agent import AGENT_SYSTEM_PROMPT, DEFAULT_MAX_MODEL_CALLS
from diffy.runtime.context import ContextManager
from diffy.runtime.test_runner import DockerTestRunner
from diffy.ui.commands import VALID_MODES
from diffy.ui.session import ChatSession
from diffy.workspace import Workspace

app = typer.Typer(
    name="diffy",
    help="Diffy — a terminal coding harness powered by OpenRouter.",
    add_completion=False,
)


def resolve_valid_model_interactively(
    initial_model: str,
    catalog: ModelCatalog,
    console: Console,
    *,
    require_tools: bool = True,
    input_fn: Callable[[str], str] = input,
) -> str:
    """Validate an initial model choice and prompt the user to pick another if unavailable."""
    candidate = initial_model
    while True:
        validation = catalog.validate(candidate, require_tools=require_tools)
        if validation.ok:
            if not validation.catalog_checked and validation.reason:
                console.print(f"[yellow]{escape(validation.reason)}[/yellow]")
            return validation.model_id

        console.print(
            f"[red]Model selection error:[/red] {escape(validation.reason or 'Model unavailable.')}"
        )
        console.print("[bold]Choose another model:[/bold]")
        for index, model_id in enumerate(SUGGESTED_MODELS, start=1):
            console.print(f"  {index}. {model_id}")

        try:
            raw_choice = input_fn("Enter model number or OpenRouter model ID (or 'q' to quit): ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise typer.Exit(code=1) from exc

        if raw_choice.lower() in {"q", "quit", "exit"}:
            raise typer.Exit(code=1)

        if raw_choice.isdigit():
            idx = int(raw_choice) - 1
            if 0 <= idx < len(SUGGESTED_MODELS):
                candidate = SUGGESTED_MODELS[idx]
                continue
            console.print(f"[red]Choose 1-{len(SUGGESTED_MODELS)} or enter a full model ID.[/red]")
            continue

        candidate = raw_choice


@app.callback(invoke_without_command=True)
def cli(
    ctx: typer.Context,
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        "-w",
        help="Target project folder the model is allowed to read and edit.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="OpenRouter model ID to use (defaults to DIFFY_DEFAULT_MODEL).",
    ),
    mode: str = typer.Option(
        "agent",
        "--mode",
        help="Edit mode: agent (tool-calling loop), auto, diff, or whole-file.",
    ),
    max_calls: int = typer.Option(
        DEFAULT_MAX_MODEL_CALLS,
        "--max-calls",
        min=1,
        help="Maximum number of model calls allowed per agent turn.",
    ),
    auto_approve: bool = typer.Option(
        False,
        "--auto-approve",
        help="Apply validated diffs automatically without prompting [y/N].",
    ),
    effort: str = typer.Option(
        "default",
        "--effort",
        help="Model reasoning effort: default, off, low, medium, or high.",
    ),
    test_timeout: float | None = typer.Option(
        None,
        "--test-timeout",
        min=1.0,
        help="Timeout in seconds for isolated unit test runs (defaults to DIFFY_TEST_TIMEOUT).",
    ),
    test_cmd: str | None = typer.Option(
        None,
        "--test-cmd",
        help="Command executed inside the Docker test sandbox (defaults to pytest).",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show the Diffy version and exit.",
    ),
) -> None:
    """Start an interactive Diffy coding session inside the target workspace."""
    console = Console()

    if version:
        console.print(f"[bold cyan]diffy[/bold cyan] v{__version__}")
        raise typer.Exit()

    # Do not launch the interactive REPL when a subcommand (e.g. `diffy compare`) was invoked.
    if ctx.invoked_subcommand is not None:
        return

    if mode not in VALID_MODES:
        console.print(
            f"[red]Error:[/red] Invalid mode '{mode}'. Choose from: {', '.join(VALID_MODES)}."
        )
        raise typer.Exit(code=1)

    try:
        normalized_effort = normalize_reasoning_effort(effort)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    try:
        settings = load_settings()
        target_workspace = Workspace(workspace, extra_ignores=settings.extra_ignores)
    except (ConfigError, FileNotFoundError, NotADirectoryError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    # Validate model availability and tool support up front before starting the session.
    model_catalog = ModelCatalog(base_url=settings.openrouter_base_url)
    selected_model = resolve_valid_model_interactively(
        initial_model=model or settings.default_model,
        catalog=model_catalog,
        console=console,
        require_tools=(mode == "agent"),
    )

    # Initialize Respan before creating the OpenAI client so auto-instrumentation attaches cleanly.
    tracer = TracingManager(respan_api_key=settings.respan_api_key)
    llm_client = OpenRouterClient(settings=settings)
    context_manager = ContextManager(
        system_prompt=AGENT_SYSTEM_PROMPT,
        max_context_tokens=settings.max_context_tokens,
        max_tool_output_chars=settings.max_tool_output_chars,
    )
    test_runner = DockerTestRunner(
        test_command=test_cmd or settings.test_command,
        timeout_seconds=test_timeout or settings.test_timeout_seconds,
        sandbox_image=settings.sandbox_image,
    )
    # Start warming up Docker Engine asynchronously so the user can type immediately.
    test_runner.start_background_warmup(
        on_status=lambda msg: console.print(f"[cyan]{escape(msg)}[/cyan]")
    )
    embedder = FastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.model_cache_dir,
    )
    embedder.start_background_warmup(
        on_status=lambda msg: console.print(f"[cyan]{escape(msg)}[/cyan]")
    )
    semantic_index = SemanticCodeIndex(workspace=target_workspace, embedder=embedder)

    session = ChatSession(
        workspace=target_workspace,
        llm=llm_client,
        model=selected_model,
        mode=mode,
        max_model_calls=max_calls,
        auto_approve=auto_approve,
        reasoning_effort=normalized_effort,
        console=console,
        context=context_manager,
        tracer=tracer,
        test_runner=test_runner,
        semantic_index=semantic_index,
        model_catalog=model_catalog,
    )
    try:
        session.run()
    finally:
        tracer.shutdown()


@app.command()
def compare(
    prompt: str = typer.Option(
        ...,
        "--prompt",
        "-p",
        help="Small change request to run in both whole-file and diff modes.",
    ),
    test: str = typer.Option(
        ...,
        "--test",
        "-t",
        help="Shell command that exits 0 if the requested change works (runs inside each temp copy).",
    ),
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        "-w",
        help="Source workspace to clone into two identical temporary copies.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="OpenRouter model ID to benchmark (defaults to DIFFY_DEFAULT_MODEL).",
    ),
    target_file: str | None = typer.Option(
        None,
        "--file",
        "-f",
        help="Optional workspace-relative filename when the workspace has multiple files.",
    ),
    retries: int = typer.Option(
        1,
        "--retries",
        min=0,
        help="Maximum patch retries allowed for diff mode.",
    ),
) -> None:
    """Compare a whole-file edit vs. a unified diff on identical copies of the workspace."""
    console = Console()

    try:
        settings = load_settings()
        source_workspace = Workspace(workspace, extra_ignores=settings.extra_ignores)
    except (ConfigError, FileNotFoundError, NotADirectoryError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    selected_model = model or settings.default_model
    llm_client = OpenRouterClient(settings=settings)

    with console.status(
        f"[cyan]Running whole-file vs. diff benchmark with {selected_model}...[/cyan]"
    ):
        rows = run_whole_file_vs_diff_benchmark(
            source_workspace=source_workspace,
            llm=llm_client,
            user_request=prompt,
            test_command=test,
            model=selected_model,
            target_filename=target_file,
            max_diff_retries=retries,
        )

    console.print(build_benchmark_table(rows, model=selected_model))


@app.command("search-compare")
def search_compare(
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        "-w",
        help="Target workspace to index and search (for example, '../demo').",
    ),
    questions_file: Path | None = typer.Option(
        None,
        "--questions",
        "-f",
        help="JSON file of pre-marked lookup questions (defaults to ../evals/demo_lookup_questions.json if present).",
    ),
    embedding_model: str | None = typer.Option(
        None,
        "--embedding-model",
        "-e",
        help="Local FastEmbed model ID (defaults to DIFFY_EMBEDDING_MODEL).",
    ),
    query: str | None = typer.Option(
        None,
        "--query",
        "-q",
        help="Optional single semantic query to run after refreshing the index (skips the multi-question benchmark).",
    ),
    top_k: int = typer.Option(
        DEFAULT_COMPARE_TOP_K,
        "--top-k",
        "-k",
        min=1,
        max=20,
        help="Number of distinct functions or blocks to return per search.",
    ),
) -> None:
    """Compare grep vs. local code embeddings on pre-marked lookup questions (no LLM / $0 API cost)."""
    console = Console()

    try:
        settings = load_settings(require_api_key=False)
        target_workspace = Workspace(workspace, extra_ignores=settings.extra_ignores)
    except (ConfigError, FileNotFoundError, NotADirectoryError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    selected_model = embedding_model or settings.embedding_model
    embedder = FastEmbedder(model_name=selected_model, cache_dir=settings.model_cache_dir)
    embedder.start_background_warmup(
        on_status=lambda msg: console.print(f"[cyan]{escape(msg)}[/cyan]")
    )
    semantic_index = SemanticCodeIndex(workspace=target_workspace, embedder=embedder)

    def _on_waiting(status_message: str) -> None:
        console.print(
            f"[cyan]Waiting for embedding model ({escape(status_message)})...[/cyan]"
        )

    if query is not None:
        try:
            result = semantic_index.search(query, top_k=top_k, on_waiting=_on_waiting)
        except Exception as exc:
            console.print(f"[red]Semantic search failed:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

        stats = result.refresh_stats
        console.print(
            f"[dim]Index refreshed: {stats.total_files} file(s), {stats.total_chunks} chunk(s) "
            f"(+{stats.added_files} added, ~{stats.updated_files} updated, "
            f"-{stats.removed_files} removed, {stats.unchanged_files} cached)[/dim]"
        )
        console.print(escape(format_semantic_search_result(result)))
        return

    resolved_questions_path = questions_file
    if resolved_questions_path is None:
        default_evals_path = Path(__file__).resolve().parents[4] / "evals" / "demo_lookup_questions.json"
        if default_evals_path.is_file():
            resolved_questions_path = default_evals_path
        else:
            console.print(
                "[red]Error:[/red] Pass --questions <path.json> with your lookup questions."
            )
            raise typer.Exit(code=1)

    try:
        questions = load_lookup_questions(resolved_questions_path)
        report = run_search_comparison(
            workspace=target_workspace,
            semantic_index=semantic_index,
            questions=questions,
            top_k=top_k,
            on_waiting=_on_waiting,
        )
    except Exception as exc:
        console.print(f"[red]Search comparison failed:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    print_search_comparison_report(console, report)


@app.command("model-compare")
def model_compare(
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        "-w",
        help="Target workspace to benchmark (for example, '../demo').",
    ),
    model_a: str | None = typer.Option(
        None,
        "--model-a",
        "-a",
        help="First OpenRouter model ID (defaults to DIFFY_DEFAULT_MODEL).",
    ),
    model_b: str | None = typer.Option(
        None,
        "--model-b",
        "-b",
        help="Second OpenRouter model ID from a different family.",
    ),
    task_file: Path | None = typer.Option(
        None,
        "--task-file",
        "-t",
        help="JSON task spec file (defaults to ../evals/demo_average_task.json if --prompt is omitted).",
    ),
    prompt: str | None = typer.Option(
        None,
        "--prompt",
        "-p",
        help="Ad-hoc coding prompt (overrides or replaces --task-file).",
    ),
    revision: str | None = typer.Option(
        None,
        "--revision",
        "-r",
        help="Optional Git commit/ref to extract clean baseline copies from.",
    ),
    acceptance_test: Path | None = typer.Option(
        None,
        "--acceptance-test",
        help="Optional hidden pytest file outside the workspace to run after both models finish.",
    ),
    max_calls: int = typer.Option(
        DEFAULT_MODEL_COMPARE_MAX_CALLS,
        "--max-calls",
        min=1,
        help="Maximum LLM calls allowed per model (same for both models).",
    ),
    test_timeout: float = typer.Option(
        30.0,
        "--test-timeout",
        min=1.0,
        help="Timeout in seconds for each Docker test run.",
    ),
    save_dir: Path | None = typer.Option(
        None,
        "--save-dir",
        help="Optional directory to keep each model's edited workspace copy after evaluation.",
    ),
    no_embeddings: bool = typer.Option(
        False,
        "--no-embeddings",
        help="Disable semantic_search tool during comparison.",
    ),
) -> None:
    """Compare two tool-capable models on clean copies with visible + hidden Docker tests."""
    console = Console()

    try:
        settings = load_settings()
        source_workspace = Workspace(workspace, extra_ignores=settings.extra_ignores)
    except (ConfigError, FileNotFoundError, NotADirectoryError) as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    # Resolve benchmark task spec (either from --task-file, --prompt, or default evals JSON).
    resolved_task_file = task_file
    if resolved_task_file is None and prompt is None:
        default_task = Path(__file__).resolve().parents[4] / "evals" / "demo_average_task.json"
        if default_task.is_file():
            resolved_task_file = default_task
        else:
            console.print(
                "[red]Error:[/red] Pass --task-file <path.json> or --prompt <text>."
            )
            raise typer.Exit(code=1)

    try:
        if resolved_task_file is not None:
            base_task = load_model_benchmark_task(resolved_task_file)
            resolved_acceptance = (
                acceptance_test.expanduser().resolve()
                if acceptance_test is not None
                else base_task.acceptance_test_path
            )
            task = ModelBenchmarkTask(
                name=base_task.name,
                prompt=prompt.strip() if prompt is not None else base_task.prompt,
                git_revision=revision if revision is not None else base_task.git_revision,
                acceptance_test_path=resolved_acceptance,
                description=base_task.description,
            )
        else:
            assert prompt is not None
            resolved_acceptance = (
                acceptance_test.expanduser().resolve() if acceptance_test is not None else None
            )
            task = ModelBenchmarkTask(
                name="custom-task",
                prompt=prompt.strip(),
                git_revision=revision,
                acceptance_test_path=resolved_acceptance,
            )
    except (OSError, ValueError) as exc:
        console.print(f"[red]Task error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if task.acceptance_test_path is not None and not task.acceptance_test_path.is_file():
        console.print(
            f"[red]Error:[/red] Acceptance test file not found: {escape(str(task.acceptance_test_path))}"
        )
        raise typer.Exit(code=1)

    chosen_a = model_a or settings.default_model
    chosen_b = model_b
    if chosen_b is None:
        family_a = model_family(chosen_a)
        chosen_b = next(
            (candidate for candidate in SUGGESTED_MODELS if model_family(candidate) != family_a),
            SUGGESTED_MODELS[0],
        )

    model_catalog = ModelCatalog(base_url=settings.openrouter_base_url)
    validated_a = resolve_valid_model_interactively(
        initial_model=chosen_a,
        catalog=model_catalog,
        console=console,
        require_tools=True,
    )
    validated_b = resolve_valid_model_interactively(
        initial_model=chosen_b,
        catalog=model_catalog,
        console=console,
        require_tools=True,
    )

    llm_client = OpenRouterClient(settings=settings)
    tracer = TracingManager(respan_api_key=settings.respan_api_key)
    test_runner = DockerTestRunner(timeout_seconds=test_timeout)
    test_runner.start_background_warmup(
        on_status=lambda msg: console.print(f"[cyan]{escape(msg)}[/cyan]")
    )

    embedder: FastEmbedder | None = None
    if not no_embeddings:
        embedder = FastEmbedder(
            model_name=settings.embedding_model,
            cache_dir=settings.model_cache_dir,
        )
        embedder.start_background_warmup(
            on_status=lambda msg: console.print(f"[cyan]{escape(msg)}[/cyan]")
        )

    console.print(
        f"[bold]Comparing models:[/bold] [cyan]{escape(validated_a)}[/cyan] vs "
        f"[cyan]{escape(validated_b)}[/cyan] (limit={max_calls} calls each)"
    )

    try:
        report = run_model_comparison(
            source_workspace=source_workspace,
            llm=llm_client,
            models=[validated_a, validated_b],
            task=task,
            test_runner=test_runner,
            max_model_calls=max_calls,
            embedder=embedder,
            tracer=tracer,
            save_dir=save_dir,
            extra_ignores=settings.extra_ignores,
            on_progress=lambda msg: console.print(f"[dim]{escape(msg)}[/dim]"),
            on_waiting=lambda msg: console.print(f"[cyan]Waiting: {escape(msg)}[/cyan]"),
        )
    except Exception as exc:
        console.print(f"[red]Model comparison failed:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    finally:
        tracer.shutdown()

    print_model_comparison_report(console, report)


def main() -> None:
    """Run the Diffy CLI."""
    app()
