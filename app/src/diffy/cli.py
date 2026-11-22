"""Command-line entry point for Diffy."""

import typer
from rich.console import Console

from diffy import __version__

app = typer.Typer(
    name="diffy",
    help="Diffy — a terminal coding harness powered by OpenRouter.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def cli() -> None:
    """Diffy — a terminal coding harness powered by OpenRouter."""


@app.command()
def version() -> None:
    """Print the installed Diffy version."""
    console.print(f"[bold cyan]diffy[/bold cyan] v{__version__}")


def main() -> None:
    """Run the Diffy CLI."""
    app()
