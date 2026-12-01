"""Interactive command-line interface for Diffy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from diffy import __version__
from diffy.agent import (
    AGENT_SYSTEM_PROMPT,
    DEFAULT_MAX_MODEL_CALLS,
    AgentRunResult,
    ToolChatClient,
    run_agent_turn,
)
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
from diffy.commands import (
    VALID_MODES,
    CommandRegistry,
    build_default_command_registry,
)
from diffy.config import (
    ConfigError,
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    SUGGESTED_MODELS,
    load_settings,
)
from diffy.context import CompactionResult, ContextManager
from diffy.diff_edit import DiffEditResult, apply_diff_request
from diffy.llm import (
    VALID_REASONING_EFFORTS,
    ModelResponse,
    OpenRouterClient,
    ToolCall,
    normalize_reasoning_effort,
)
from diffy.models import ModelCatalog, classify_model_api_error
from diffy.patching import render_diff_preview
from diffy.semantic_index import (
    FastEmbedder,
    SemanticCodeIndex,
    format_semantic_search_result,
)
from diffy.test_runner import DockerTestRunner, TestRunResult
from diffy.tools import (
    ToolExecutionResult,
    ToolRegistry,
    ToolSessionState,
    build_default_tool_registry,
)
from diffy.tracing import TracingManager
from diffy.whole_file import (
    WholeFileParseError,
    apply_whole_file_request,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError

app = typer.Typer(
    name="diffy",
    help="Diffy — a terminal coding harness powered by OpenRouter.",
    add_completion=False,
)


def _format_metrics(
    model: str,
    output_tokens: int | None,
    elapsed_seconds: float,
    cost_usd: float | None,
    attempts: int | None = None,
    reasoning_tokens: int | None = None,
) -> str:
    """Format model usage and timing stats, marking missing values as unavailable."""
    tokens_str = str(output_tokens) if output_tokens is not None else "unavailable"
    if reasoning_tokens is not None and output_tokens is not None:
        tokens_str = f"{tokens_str} (reasoning={reasoning_tokens})"
    cost_str = f"${cost_usd:.6f}" if cost_usd is not None else "unavailable"
    base = (
        f"model={model} | "
        f"output_tokens={tokens_str} | "
        f"elapsed={elapsed_seconds:.2f}s | "
        f"cost={cost_str}"
    )
    if attempts is not None and attempts > 1:
        return f"{base} | attempts={attempts}"
    return base


def _format_response_metrics(response: ModelResponse) -> str:
    return _format_metrics(
        model=response.model,
        output_tokens=response.completion_tokens,
        elapsed_seconds=response.elapsed_seconds,
        cost_usd=response.cost_usd,
        reasoning_tokens=response.reasoning_tokens,
    )


def _format_diff_metrics(result: DiffEditResult) -> str:
    return _format_metrics(
        model=result.model,
        output_tokens=result.total_output_tokens,
        elapsed_seconds=result.total_elapsed_seconds,
        cost_usd=result.total_cost_usd,
        attempts=result.attempts,
    )


def _format_agent_metrics(result: AgentRunResult) -> str:
    base = _format_metrics(
        model=result.model,
        output_tokens=result.total_output_tokens,
        elapsed_seconds=result.total_elapsed_seconds,
        cost_usd=result.total_cost_usd,
        reasoning_tokens=result.total_reasoning_tokens,
    )
    verified_part = ""
    if result.edited_files:
        verified_label = "VERIFIED" if result.edit_verified else "UNVERIFIED"
        verified_part = f" | edit={verified_label}"
    return (
        f"calls={result.calls_made}/{result.max_model_calls} | "
        f"stop_reason={result.stop_reason}{verified_part} | "
        f"tools={result.tool_calls_executed} | "
        f"{base}"
    )


def render_test_result_panel(result: TestRunResult) -> Panel:
    """Build a Rich Panel displaying command, timeout, counts, and failing test details."""
    status_line = (
        "[bold green]VERIFIED (ALL PASSED)[/bold green]"
        if result.verified
        else f"[bold red]UNVERIFIED[/bold red] — {escape(result.unverified_reason or 'failed')}"
    )
    lines = [
        f"[dim]Command:[/dim] {escape(result.command)}",
        f"[dim]Sandbox:[/dim] {escape(result.sandbox)} | [dim]Timeout:[/dim] {result.timeout_seconds:.0f}s",
        f"[dim]Status:[/dim]  {status_line}",
        (
            f"[dim]Counts:[/dim]  [green]{result.passed} passed[/green], "
            f"[red]{result.failed} failed[/red], "
            f"[yellow]{result.errors} errors[/yellow], "
            f"{result.skipped} skipped"
        ),
    ]
    if result.failures:
        lines.append("[bold red]Failing tests:[/bold red]")
        for failure in result.failures:
            lines.append(f"  - [bold]{escape(failure.test_name)}[/bold]: {escape(failure.message)}")

    border = "green" if result.verified else "red"
    return Panel("\n".join(lines), title="Unit Test Results", border_style=border)


class ChatSession:
    """Interactive REPL session for chatting with Diffy inside a workspace."""

    def __init__(
        self,
        workspace: Workspace,
        llm: ToolChatClient,
        model: str,
        mode: str = "agent",
        max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
        auto_approve: bool = False,
        protect_tests: bool = False,
        reasoning_effort: str | None = None,
        console: Console | None = None,
        input_fn: Callable[[str], str] = input,
        registry: CommandRegistry | None = None,
        context: ContextManager | None = None,
        tools: ToolRegistry | None = None,
        tracer: TracingManager | None = None,
        test_runner: DockerTestRunner | None = None,
        tool_state: ToolSessionState | None = None,
        semantic_index: SemanticCodeIndex | None = None,
        model_catalog: ModelCatalog | None = None,
    ) -> None:
        self.workspace = workspace
        self.llm = llm
        self.model = model
        self.mode = mode if mode in VALID_MODES else "agent"
        self.max_model_calls = max_model_calls
        self.auto_approve = auto_approve
        self.protect_tests = protect_tests
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self.console = console or Console()
        self._input_fn = input_fn
        self.registry = registry or build_default_command_registry()
        self.tracer = tracer or TracingManager(respan_api_key=None)
        self.test_runner = test_runner
        self.tool_state = tool_state or ToolSessionState()
        self.semantic_index = semantic_index
        self.model_catalog = model_catalog
        self.context = context or ContextManager(
            system_prompt=AGENT_SYSTEM_PROMPT,
            max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS,
            max_tool_output_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
        )
        self.tools = tools or build_default_tool_registry(
            workspace=self.workspace,
            preview_and_confirm=self._preview_and_confirm_diff,
            auto_approve=lambda: self.auto_approve,
            test_runner=self.test_runner,
            protect_tests=lambda: self.protect_tests,
            state=self.tool_state,
            on_test_result=self._display_test_result,
            semantic_index=self.semantic_index,
            on_embedder_waiting=self._notify_embedder_waiting,
        )

    def print_banner(self) -> None:
        """Display the Diffy header with workspace, model, sandbox, and tracing info."""
        auto_state = "on" if self.auto_approve else "off"
        effort_state = self.reasoning_effort or "default"
        respan_state = "enabled" if self.tracer.enabled else "disabled"
        sandbox_line = ""
        if self.test_runner is not None:
            sandbox_line = (
                f"\n[dim]Test sandbox:[/dim] {escape(self.test_runner.sandbox_label)} "
                f"(timeout={self.test_runner.timeout_seconds:.0f}s, "
                f"status={escape(self.test_runner.status_message)})"
            )
        embeddings_line = ""
        if self.semantic_index is not None:
            embeddings_line = (
                f"\n[dim]Embeddings:[/dim]   {escape(self.semantic_index.embedder.model_name)} "
                f"(status={escape(self.semantic_index.embedder.status_message)})"
            )
        banner_body = (
            f"[bold cyan]Diffy[/bold cyan] v{__version__}\n"
            f"[dim]Workspace:[/dim]    {self.workspace.root}\n"
            f"[dim]Model:[/dim]        {self.model}\n"
            f"[dim]Mode:[/dim]         {self.mode} "
            f"(limit={self.max_model_calls}, auto-approve={auto_state}, effort={effort_state})\n"
            f"[dim]Respan trace:[/dim] {respan_state}"
            f"{sandbox_line}"
            f"{embeddings_line}\n"
            f"[dim]Commands:[/dim]     {self.registry.summary_list()}"
        )
        self.console.print(Panel.fit(banner_body, border_style="cyan"))

    def print_help(self) -> None:
        """Print available slash commands directly from the command registry."""
        self.console.print("[bold]Available commands:[/bold]")
        max_width = max((len(cmd.usage) for cmd in self.registry.commands), default=10)
        for cmd in self.registry.commands:
            # Escape usage strings so brackets like [id|number] aren't parsed as Rich markup.
            padded_usage = escape(f"{cmd.usage:<{max_width}}")
            self.console.print(f"  [cyan]{padded_usage}[/cyan]  {cmd.description}")

    def handle_command(self, raw_line: str) -> bool:
        """Dispatch a slash command through the registry."""
        return self.registry.dispatch(self, raw_line)

    def select_model(self, candidate: str) -> bool:
        """Validate availability/tool support before switching the active model."""
        require_tools = self.mode == "agent"
        if self.model_catalog is not None:
            validation = self.model_catalog.validate(candidate, require_tools=require_tools)
            if not validation.ok:
                self.console.print(
                    f"[red]Cannot switch to {escape(candidate)}:[/red] {escape(validation.reason or 'unavailable')}"
                )
                self.console.print(
                    f"[dim]Keeping current model: {escape(self.model)}. "
                    "Choose another with /model <number|id>.[/dim]"
                )
                return False
            if not validation.catalog_checked and validation.reason:
                self.console.print(f"[yellow]{escape(validation.reason)}[/yellow]")

        self.model = candidate.strip()
        self.console.print(f"[green]Switched model to:[/green] {self.model}")
        return True

    def set_reasoning_effort(self, raw_effort: str) -> bool:
        """Update session reasoning effort, warning if the active model lacks reasoning support."""
        try:
            normalized = normalize_reasoning_effort(raw_effort)
        except ValueError as exc:
            self.console.print(f"[red]{escape(str(exc))}[/red]")
            return False

        self.reasoning_effort = normalized
        label = normalized or "default"
        self.console.print(f"[green]Reasoning effort set to:[/green] {label}")

        if normalized is not None and self.model_catalog is not None:
            info = self.model_catalog.get(self.model)
            if info is not None and not info.supports_reasoning:
                self.console.print(
                    f"[yellow]Note:[/yellow] {escape(self.model)} does not advertise "
                    "'reasoning' support on OpenRouter; the provider may ignore this setting."
                )
        return True

    def _ensure_docker_ready_before_work(self) -> None:
        """Block until background Docker warmup completes, showing a clear loading status."""
        if self.test_runner is None or self.test_runner.is_ready:
            return
        with self.console.status("[cyan]Waiting for Docker Engine to finish loading...[/cyan]"):
            ready, error = self.test_runner.wait_until_ready()
        if ready:
            self.console.print("[green]Docker Engine is ready.[/green]")
        elif error:
            self.console.print(f"[yellow]Docker sandbox unavailable:[/yellow] {escape(error)}")

    def _notify_embedder_waiting(self, status_message: str) -> None:
        """Inform the user if semantic_search has to wait for background model warmup."""
        self.console.print(
            f"[cyan]Waiting for embedding model to finish loading ({escape(status_message)})...[/cyan]"
        )

    def reindex_workspace(self) -> None:
        """Refresh the cached semantic code index on demand via /reindex."""
        if self.semantic_index is None:
            self.console.print("[yellow]Semantic index is not configured for this session.[/yellow]")
            return
        try:
            with self.console.status("[cyan]Refreshing semantic code index...[/cyan]"):
                stats = self.semantic_index.refresh(on_waiting=self._notify_embedder_waiting)
        except Exception as exc:
            self.console.print(f"[red]Reindex failed:[/red] {escape(str(exc))}")
            return

        self.console.print(
            f"[bold green]Semantic index ready:[/bold green] "
            f"{stats.total_files} file(s), {stats.total_chunks} chunk(s) "
            f"(+{stats.added_files} added, ~{stats.updated_files} updated, "
            f"-{stats.removed_files} removed, {stats.unchanged_files} cached)"
        )
        self.console.print(f"[dim]Cache: {self.semantic_index.cache_dir}[/dim]")

    def _display_test_result(self, result: TestRunResult) -> None:
        """Print the structured test summary panel whenever tests run."""
        self.console.print(render_test_result_panel(result))

    def run_tests_now(self) -> None:
        """Run the workspace test suite on demand via /test."""
        if self.test_runner is None:
            self.console.print("[yellow]No test runner configured for this session.[/yellow]")
            return
        self._ensure_docker_ready_before_work()
        with self.console.status(
            f"[cyan]Running tests (timeout={self.test_runner.timeout_seconds:.0f}s)...[/cyan]"
        ):
            result = self.test_runner.run(self.workspace)
        self._display_test_result(result)

    def compact_context(self) -> None:
        """Manually compact conversation history using the currently selected model."""
        if self.context.stats().message_count == 0:
            self.console.print("[dim]Conversation context is empty; nothing to compact.[/dim]")
            return
        try:
            with self.console.status(f"[cyan]Compacting context with {self.model}...[/cyan]"):
                result = self.context.compact(llm=self.llm, model=self.model, keep_recent_turns=0)
        except Exception as exc:
            self.console.print(f"[red]Compaction failed:[/red] {exc}")
            return

        self.console.print(
            f"[bold green]Compacted context:[/bold green] "
            f"{result.messages_before} → {result.messages_after} messages, "
            f"~{result.tokens_before} → ~{result.tokens_after} tokens"
        )
        if result.response is not None:
            self.console.print(f"[dim]{_format_response_metrics(result.response)}[/dim]")

    def _should_use_diff_mode(self) -> bool:
        """Use diff mode when explicitly selected, or in auto mode if a file already exists."""
        if self.mode == "diff":
            return True
        if self.mode == "whole-file":
            return False
        return len(self.workspace.list_files()) > 0

    def _preview_and_confirm_diff(self, diff_text: str) -> bool:
        """Show a syntax-highlighted diff preview and ask the user whether to apply it."""
        self.console.print(
            Panel(render_diff_preview(diff_text), title="Proposed Diff", border_style="yellow")
        )
        answer = self._input_fn("Apply this diff? [y/N]: ").strip().lower()
        return answer in {"y", "yes"}

    def _report_tool_call(self, call: ToolCall, result: ToolExecutionResult) -> None:
        """Print a concise status line whenever the agent invokes a workspace tool."""
        status = "[green]ok[/green]" if result.ok else "[red]error[/red]"
        first_line = result.output.splitlines()[0] if result.output else ""
        preview = first_line if len(first_line) <= 90 else first_line[:87] + "..."
        self.console.print(
            f"  [cyan]tool[/cyan] {call.name} → {status}: [dim]{escape(preview)}[/dim]"
        )

    def _report_auto_compaction(self, result: CompactionResult) -> None:
        """Notify the user when auto-compaction shrinks context before a model call."""
        self.console.print(
            f"[yellow]Auto-compacted context:[/yellow] "
            f"~{result.tokens_before} → ~{result.tokens_after} tokens"
        )

    def handle_prompt(self, user_request: str) -> None:
        """Send a coding request using agent, diff, or whole-file mode."""
        if self.mode == "agent":
            self._handle_agent_prompt(user_request)
        elif self._should_use_diff_mode():
            self._handle_diff_prompt(user_request)
        else:
            self._handle_whole_file_prompt(user_request)

    def _handle_agent_prompt(self, user_request: str) -> None:
        """Wait for Docker sandbox readiness, run the tool-calling loop, and print results."""
        self._ensure_docker_ready_before_work()
        try:
            result = run_agent_turn(
                user_request=user_request,
                llm=self.llm,
                tools=self.tools,
                context=self.context,
                model=self.model,
                max_model_calls=self.max_model_calls,
                tracer=self.tracer,
                workspace=self.workspace,
                test_runner=self.test_runner,
                tool_state=self.tool_state,
                reasoning_effort=self.reasoning_effort,
                on_tool_call=self._report_tool_call,
                on_test_result=self._display_test_result,
                on_compact=self._report_auto_compaction,
            )
        except Exception as exc:
            friendly = classify_model_api_error(self.model, exc)
            if friendly is not None:
                self.console.print(f"[red]Model error:[/red] {escape(friendly)}")
            else:
                self.console.print(f"[red]Agent run failed:[/red] {escape(str(exc))}")
            return

        if result.stop_reason == "completed":
            self.console.print(f"[bold green]Diffy:[/bold green] {result.final_reply}")
        elif result.stop_reason == "edit_unverified":
            self.console.print(f"[bold red]{result.final_reply}[/bold red]")
        else:
            self.console.print(f"[yellow]{result.final_reply}[/yellow]")
        self.console.print(f"[dim]{_format_agent_metrics(result)}[/dim]")

    def _handle_whole_file_prompt(self, user_request: str) -> None:
        """Create or overwrite a single file using whole-file mode."""
        try:
            with self.console.status(f"[cyan]Thinking with {self.model}...[/cyan]"):
                result = apply_whole_file_request(
                    workspace=self.workspace,
                    llm=self.llm,
                    user_request=user_request,
                    model=self.model,
                )
        except (WholeFileParseError, WorkspaceBoundaryError, ValueError) as exc:
            self.console.print(f"[red]Edit rejected:[/red] {exc}")
            return
        except Exception as exc:
            self.console.print(f"[red]Model request failed:[/red] {exc}")
            return

        summary_line = result.summary or "File updated."
        self.console.print(f"[bold green]Wrote {result.filename}[/bold green] — {summary_line}")
        self.console.print(f"[dim]{_format_response_metrics(result.response)}[/dim]")

    def _notify_diff_retry(self, attempt: int, max_attempts: int, error: str) -> None:
        """Inform the user clearly when a diff failed validation and the model is retried."""
        self.console.print(
            f"[yellow]Diff check failed on attempt {attempt}/{max_attempts}:[/yellow] {error}"
        )
        self.console.print(
            f"[cyan]Calling {self.model} again (attempt {attempt + 1}/{max_attempts})...[/cyan]"
        )

    def _handle_diff_prompt(self, user_request: str) -> None:
        """Edit an existing file using unified diff mode with preview and safety checks."""
        try:
            result = apply_diff_request(
                workspace=self.workspace,
                llm=self.llm,
                user_request=user_request,
                model=self.model,
                preview_and_confirm=self._preview_and_confirm_diff,
                on_retry=self._notify_diff_retry,
            )
        except (FileNotFoundError, ValueError) as exc:
            self.console.print(f"[red]Edit rejected:[/red] {exc}")
            return
        except Exception as exc:
            self.console.print(f"[red]Model request failed:[/red] {exc}")
            return

        if result.applied:
            self.console.print(f"[bold green]Patched {result.filename}[/bold green]")
        else:
            self.console.print(f"[red]Patch not applied:[/red] {result.error}")
        self.console.print(f"[dim]{_format_diff_metrics(result)}[/dim]")

    def run(self) -> None:
        """Run the interactive chat loop until the user exits."""
        self.print_banner()
        while True:
            try:
                raw_line = self._input_fn("diffy> ")
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Goodbye.[/dim]")
                return

            stripped = raw_line.strip()
            if not stripped:
                continue

            if stripped.startswith(self.registry.prefix):
                should_continue = self.handle_command(stripped)
                if not should_continue:
                    return
            else:
                self.handle_prompt(stripped)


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
        default_evals_path = Path(__file__).resolve().parents[3] / "evals" / "demo_lookup_questions.json"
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
        default_task = Path(__file__).resolve().parents[3] / "evals" / "demo_average_task.json"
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
