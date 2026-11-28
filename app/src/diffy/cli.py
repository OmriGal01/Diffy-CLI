"""Interactive command-line interface for Diffy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from diffy import __version__
from diffy.config import ConfigError, SUGGESTED_MODELS, load_settings
from diffy.llm import ModelResponse, OpenRouterClient
from diffy.whole_file import (
    ChatClient,
    WholeFileParseError,
    apply_whole_file_request,
)
from diffy.workspace import Workspace, WorkspaceBoundaryError

COMMAND_PREFIX = "/"

app = typer.Typer(
    name="diffy",
    help="Diffy — a terminal coding harness powered by OpenRouter.",
    add_completion=False,
)


def _format_metrics(response: ModelResponse) -> str:
    """Format model usage and timing stats, marking missing values as unavailable."""
    output_tokens = (
        str(response.completion_tokens)
        if response.completion_tokens is not None
        else "unavailable"
    )
    cost = f"${response.cost_usd:.6f}" if response.cost_usd is not None else "unavailable"
    return (
        f"model={response.model} | "
        f"output_tokens={output_tokens} | "
        f"elapsed={response.elapsed_seconds:.2f}s | "
        f"cost={cost}"
    )


class ChatSession:
    """Interactive REPL session for chatting with Diffy inside a workspace."""

    def __init__(
        self,
        workspace: Workspace,
        llm: ChatClient,
        model: str,
        console: Console | None = None,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self.workspace = workspace
        self.llm = llm
        self.model = model
        self.console = console or Console()
        self._input_fn = input_fn

    def print_banner(self) -> None:
        """Display the Diffy header with workspace and model info."""
        banner_body = (
            f"[bold cyan]Diffy[/bold cyan] v{__version__}\n"
            f"[dim]Workspace:[/dim] {self.workspace.root}\n"
            f"[dim]Model:[/dim]     {self.model}\n"
            f"[dim]Commands:[/dim]  {COMMAND_PREFIX}help, {COMMAND_PREFIX}model, "
            f"{COMMAND_PREFIX}files, {COMMAND_PREFIX}exit"
        )
        self.console.print(Panel.fit(banner_body, border_style="cyan"))

    def print_help(self) -> None:
        """Print available slash commands."""
        self.console.print(
            "[bold]Available commands:[/bold]\n"
            f"  [cyan]{COMMAND_PREFIX}model[/cyan]              Show current model and suggested models\n"
            f"  [cyan]{COMMAND_PREFIX}model <id|number>[/cyan]  Switch to a model ID or suggested number\n"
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

    def handle_prompt(self, user_request: str) -> None:
        """Send a coding request to the model and write the resulting file."""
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
        self.console.print(f"[dim]{_format_metrics(result.response)}[/dim]")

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
        console=console,
    )
    session.run()


def main() -> None:
    """Run the Diffy CLI."""
    app()
