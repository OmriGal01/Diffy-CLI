"""Interactive command-line interface for Diffy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from diffy import __version__
from diffy.config import ConfigError, SUGGESTED_MODELS, load_settings
from diffy.diff_edit import DiffEditResult, apply_diff_request
from diffy.llm import ModelResponse, OpenRouterClient
from diffy.patching import render_diff_preview
from diffy.whole_file import (
    ChatClient,
    WholeFileParseError,
    apply_whole_file_request,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError

COMMAND_PREFIX = "/"
VALID_MODES: tuple[str, ...] = ("auto", "diff", "whole-file")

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
) -> str:
    """Format model usage and timing stats, marking missing values as unavailable."""
    tokens_str = str(output_tokens) if output_tokens is not None else "unavailable"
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
    )


def _format_diff_metrics(result: DiffEditResult) -> str:
    return _format_metrics(
        model=result.model,
        output_tokens=result.total_output_tokens,
        elapsed_seconds=result.total_elapsed_seconds,
        cost_usd=result.total_cost_usd,
        attempts=result.attempts,
    )


class ChatSession:
    """Interactive REPL session for chatting with Diffy inside a workspace."""

    def __init__(
        self,
        workspace: Workspace,
        llm: ChatClient,
        model: str,
        mode: str = "auto",
        console: Console | None = None,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self.workspace = workspace
        self.llm = llm
        self.model = model
        self.mode = mode if mode in VALID_MODES else "auto"
        self.console = console or Console()
        self._input_fn = input_fn

    def print_banner(self) -> None:
        """Display the Diffy header with workspace, model, and edit mode info."""
        banner_body = (
            f"[bold cyan]Diffy[/bold cyan] v{__version__}\n"
            f"[dim]Workspace:[/dim] {self.workspace.root}\n"
            f"[dim]Model:[/dim]     {self.model}\n"
            f"[dim]Mode:[/dim]      {self.mode}\n"
            f"[dim]Commands:[/dim]  {COMMAND_PREFIX}help, {COMMAND_PREFIX}model, "
            f"{COMMAND_PREFIX}mode, {COMMAND_PREFIX}files, {COMMAND_PREFIX}exit"
        )
        self.console.print(Panel.fit(banner_body, border_style="cyan"))

    def print_help(self) -> None:
        """Print available slash commands."""
        self.console.print(
            "[bold]Available commands:[/bold]\n"
            f"  [cyan]{COMMAND_PREFIX}model[/cyan]              Show current model and suggested models\n"
            f"  [cyan]{COMMAND_PREFIX}model <id|number>[/cyan]  Switch to a model ID or suggested number\n"
            f"  [cyan]{COMMAND_PREFIX}mode [auto|diff|whole-file][/cyan]  Show or switch edit mode\n"
            f"  [cyan]{COMMAND_PREFIX}files[/cyan]              List files in the workspace\n"
            f"  [cyan]{COMMAND_PREFIX}help[/cyan]               Show this help message\n"
            f"  [cyan]{COMMAND_PREFIX}exit[/cyan]               Exit Diffy"
        )

    def handle_command(self, raw_line: str) -> bool:
        """Execute a slash command. Returns False when the session should exit."""
        parts = raw_line[len(COMMAND_PREFIX) :].strip().split(maxsplit=1)
        command = parts[0].lower() if parts else ""
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in {"exit", "quit"}:
            self.console.print("[dim]Goodbye.[/dim]")
            return False

        if command == "help":
            self.print_help()
            return True

        if command == "files":
            files = self.workspace.list_files()
            if not files:
                self.console.print("[dim]Workspace is empty.[/dim]")
            else:
                self.console.print("[bold]Workspace files:[/bold]")
                for file_path in files:
                    self.console.print(f"  - {file_path}")
            return True

        if command == "model":
            self._handle_model_command(argument)
            return True

        if command == "mode":
            self._handle_mode_command(argument)
            return True

        self.console.print(
            f"[yellow]Unknown command: {COMMAND_PREFIX}{command}. "
            f"Type {COMMAND_PREFIX}help for available commands.[/yellow]"
        )
        return True

    def _handle_model_command(self, argument: str) -> None:
        """Display or switch the active OpenRouter model."""
        if not argument:
            self.console.print(f"[bold]Current model:[/bold] {self.model}")
            self.console.print("[bold]Suggested models:[/bold]")
            for index, model_id in enumerate(SUGGESTED_MODELS, start=1):
                marker = " [green](active)[/green]" if model_id == self.model else ""
                self.console.print(f"  {index}. {model_id}{marker}")
            self.console.print(
                f"[dim]Switch with {COMMAND_PREFIX}model <number> or "
                f"{COMMAND_PREFIX}model <openrouter-model-id>.[/dim]"
            )
            return

        if argument.isdigit():
            choice_index = int(argument) - 1
            if 0 <= choice_index < len(SUGGESTED_MODELS):
                self.model = SUGGESTED_MODELS[choice_index]
                self.console.print(f"[green]Switched model to:[/green] {self.model}")
                return
            self.console.print(
                f"[red]Invalid model number. Choose 1-{len(SUGGESTED_MODELS)} "
                f"or pass a full model ID.[/red]"
            )
            return

        self.model = argument
        self.console.print(f"[green]Switched model to:[/green] {self.model}")

    def _handle_mode_command(self, argument: str) -> None:
        """Display or switch between auto, diff, and whole-file edit modes."""
        if not argument:
            self.console.print(f"[bold]Current mode:[/bold] {self.mode}")
            self.console.print(f"[dim]Available modes: {', '.join(VALID_MODES)}[/dim]")
            return

        normalized = argument.lower()
        if normalized not in VALID_MODES:
            self.console.print(
                f"[red]Invalid mode '{argument}'. Choose from: {', '.join(VALID_MODES)}.[/red]"
            )
            return

        self.mode = normalized
        self.console.print(f"[green]Switched mode to:[/green] {self.mode}")

    def _should_use_diff_mode(self) -> bool:
        """Use diff mode when explicitly selected, or in auto mode if a file already exists."""
        if self.mode == "diff":
            return True
        if self.mode == "whole-file":
            return False
        return len(self.workspace.list_files()) > 0

    def _preview_and_confirm_diff(self, diff_text: str) -> bool:
        """Show a syntax-highlighted diff preview and ask the user whether to apply it."""
        self.console.print(Panel(render_diff_preview(diff_text), title="Proposed Diff", border_style="yellow"))
        answer = self._input_fn("Apply this diff? [y/N]: ").strip().lower()
        return answer in {"y", "yes"}

    def handle_prompt(self, user_request: str) -> None:
        """Send a coding request using either diff mode or whole-file mode."""
        if self._should_use_diff_mode():
            self._handle_diff_prompt(user_request)
        else:
            self._handle_whole_file_prompt(user_request)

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

            if stripped.startswith(COMMAND_PREFIX):
                should_continue = self.handle_command(stripped)
                if not should_continue:
                    return
            else:
                self.handle_prompt(stripped)


@app.callback(invoke_without_command=True)
def cli(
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
        "auto",
        "--mode",
        help="Edit mode: auto (whole-file for new, diff for edits), diff, or whole-file.",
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

    if mode not in VALID_MODES:
        console.print(f"[red]Error:[/red] Invalid mode '{mode}'. Choose from: {', '.join(VALID_MODES)}.")
        raise typer.Exit(code=1)

    try:
        settings = load_settings()
        target_workspace = Workspace(workspace)
    except (ConfigError, FileNotFoundError, NotADirectoryError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    selected_model = model or settings.default_model
    llm_client = OpenRouterClient(settings=settings)
    session = ChatSession(
        workspace=target_workspace,
        llm=llm_client,
        model=selected_model,
        mode=mode,
        console=console,
    )
    session.run()


def main() -> None:
    """Run the Diffy CLI."""
    app()
