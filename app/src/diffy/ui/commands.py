"""Slash command registry and default interactive commands for Diffy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from diffy.config import SUGGESTED_MODELS
from diffy.providers.llm import VALID_REASONING_EFFORTS

if TYPE_CHECKING:
    from diffy.ui.session import ChatSession

COMMAND_PREFIX = "/"
VALID_MODES: tuple[str, ...] = ("agent", "auto", "diff", "whole-file")

CommandHandler = Callable[["ChatSession", str], bool]


@dataclass(frozen=True)
class SlashCommand:
    """Metadata and handler for a single interactive slash command."""

    name: str
    usage: str
    description: str
    handler: CommandHandler
    aliases: tuple[str, ...] = ()


class CommandRegistry:
    """Single source of truth for registering, documenting, and dispatching slash commands."""

    def __init__(self, prefix: str = COMMAND_PREFIX) -> None:
        self.prefix = prefix
        self._commands: list[SlashCommand] = []
        self._lookup: dict[str, SlashCommand] = {}

    def register(
        self,
        name: str,
        description: str,
        *,
        usage: str | None = None,
        aliases: tuple[str, ...] = (),
    ) -> Callable[[CommandHandler], CommandHandler]:
        """Decorator that registers a slash command and any aliases."""
        normalized_name = name.lower()
        display_usage = usage or f"{self.prefix}{normalized_name}"

        def decorator(handler: CommandHandler) -> CommandHandler:
            command = SlashCommand(
                name=normalized_name,
                usage=display_usage,
                description=description,
                handler=handler,
                aliases=tuple(alias.lower() for alias in aliases),
            )
            self._commands.append(command)
            self._lookup[command.name] = command
            for alias in command.aliases:
                self._lookup[alias] = command
            return handler

        return decorator

    @property
    def commands(self) -> tuple[SlashCommand, ...]:
        """Return registered primary commands in registration order."""
        return tuple(self._commands)

    def summary_list(self) -> str:
        """Return a comma-separated list of primary commands for the banner."""
        return ", ".join(f"{self.prefix}{cmd.name}" for cmd in self._commands)

    def dispatch(self, session: ChatSession, raw_line: str) -> bool:
        """Parse and execute a slash command. Returns False when the session should exit."""
        parts = raw_line[len(self.prefix) :].strip().split(maxsplit=1)
        command_name = parts[0].lower() if parts else ""
        argument = parts[1].strip() if len(parts) > 1 else ""

        command = self._lookup.get(command_name)
        if command is None:
            session.console.print(
                f"[yellow]Unknown command: {self.prefix}{command_name}. "
                f"Type {self.prefix}help for available commands.[/yellow]"
            )
            return True

        return command.handler(session, argument)


def build_default_command_registry() -> CommandRegistry:
    """Create the default slash command registry for interactive Diffy sessions."""
    registry = CommandRegistry(prefix=COMMAND_PREFIX)

    @registry.register("help", "Show available commands")
    def _cmd_help(session: ChatSession, _argument: str) -> bool:
        session.print_help()
        return True

    @registry.register(
        "model",
        "Show current model or switch by number / OpenRouter ID",
        usage=f"{COMMAND_PREFIX}model [id|number]",
    )
    def _cmd_model(session: ChatSession, argument: str) -> bool:
        if not argument:
            session.console.print(f"[bold]Current model:[/bold] {session.model}")
            session.console.print("[bold]Suggested models:[/bold]")
            for index, model_id in enumerate(SUGGESTED_MODELS, start=1):
                marker = " [green](active)[/green]" if model_id == session.model else ""
                session.console.print(f"  {index}. {model_id}{marker}")
            session.console.print(
                f"[dim]Switch with {COMMAND_PREFIX}model <number> or "
                f"{COMMAND_PREFIX}model <openrouter-model-id>.[/dim]"
            )
            return True

        if argument.isdigit():
            choice_index = int(argument) - 1
            if 0 <= choice_index < len(SUGGESTED_MODELS):
                candidate = SUGGESTED_MODELS[choice_index]
            else:
                session.console.print(
                    f"[red]Invalid model number. Choose 1-{len(SUGGESTED_MODELS)} "
                    f"or pass a full model ID.[/red]"
                )
                return True
        else:
            candidate = argument

        session.select_model(candidate)
        return True

    @registry.register(
        "effort",
        "Show or set model reasoning effort (default, off, low, medium, high)",
        usage=f"{COMMAND_PREFIX}effort [default|off|low|medium|high]",
    )
    def _cmd_effort(session: ChatSession, argument: str) -> bool:
        if not argument:
            active = session.reasoning_effort or "default"
            session.console.print(f"[bold]Reasoning effort:[/bold] {active}")
            session.console.print(
                f"[dim]Available levels: {', '.join(VALID_REASONING_EFFORTS)}[/dim]"
            )
            return True

        session.set_reasoning_effort(argument)
        return True

    @registry.register(
        "mode",
        "Show or switch edit mode (agent, auto, diff, whole-file)",
        usage=f"{COMMAND_PREFIX}mode [agent|auto|diff|whole-file]",
    )
    def _cmd_mode(session: ChatSession, argument: str) -> bool:
        if not argument:
            session.console.print(f"[bold]Current mode:[/bold] {session.mode}")
            session.console.print(f"[dim]Available modes: {', '.join(VALID_MODES)}[/dim]")
            return True

        normalized = argument.lower()
        if normalized not in VALID_MODES:
            session.console.print(
                f"[red]Invalid mode '{argument}'. Choose from: {', '.join(VALID_MODES)}.[/red]"
            )
            return True

        session.mode = normalized
        session.console.print(f"[green]Switched mode to:[/green] {session.mode}")
        return True

    @registry.register(
        "auto-approve",
        "Toggle automatic patch application (on/off)",
        usage=f"{COMMAND_PREFIX}auto-approve [on|off]",
    )
    def _cmd_auto_approve(session: ChatSession, argument: str) -> bool:
        if not argument:
            state = "on" if session.auto_approve else "off"
            session.console.print(f"[bold]Auto-approve edits:[/bold] {state}")
            return True

        normalized = argument.lower()
        if normalized in {"on", "true", "yes"}:
            session.auto_approve = True
        elif normalized in {"off", "false", "no"}:
            session.auto_approve = False
        else:
            session.console.print("[red]Usage: /auto-approve [on|off][/red]")
            return True

        state = "on" if session.auto_approve else "off"
        session.console.print(f"[green]Auto-approve edits set to:[/green] {state}")
        return True

    @registry.register(
        "limit",
        "Show or change the maximum model calls per turn",
        usage=f"{COMMAND_PREFIX}limit [n]",
    )
    def _cmd_limit(session: ChatSession, argument: str) -> bool:
        if not argument:
            session.console.print(f"[bold]Model-call limit:[/bold] {session.max_model_calls}")
            return True

        if not argument.isdigit() or int(argument) < 1:
            session.console.print("[red]Model-call limit must be a positive integer.[/red]")
            return True

        session.max_model_calls = int(argument)
        session.console.print(
            f"[green]Model-call limit set to:[/green] {session.max_model_calls}"
        )
        return True

    @registry.register(
        "protect-tests",
        "Toggle session-wide test-file edit lock (on/off; repair lock is always automatic)",
        usage=f"{COMMAND_PREFIX}protect-tests [on|off]",
    )
    def _cmd_protect_tests(session: ChatSession, argument: str) -> bool:
        if not argument:
            state = "on" if session.protect_tests else "off"
            session.console.print(
                f"[bold]Session test protection:[/bold] {state} "
                "[dim](tests are always locked automatically during repair)[/dim]"
            )
            return True

        normalized = argument.lower()
        if normalized in {"on", "true", "yes"}:
            session.protect_tests = True
        elif normalized in {"off", "false", "no"}:
            session.protect_tests = False
        else:
            session.console.print("[red]Usage: /protect-tests [on|off][/red]")
            return True

        state = "on" if session.protect_tests else "off"
        session.console.print(f"[green]Session test protection set to:[/green] {state}")
        return True

    @registry.register("test", "Run the workspace unit tests inside the isolated Docker sandbox")
    def _cmd_test(session: ChatSession, _argument: str) -> bool:
        session.run_tests_now()
        return True

    @registry.register(
        "timeout",
        "Show or change the unit test timeout in seconds",
        usage=f"{COMMAND_PREFIX}timeout [seconds]",
    )
    def _cmd_timeout(session: ChatSession, argument: str) -> bool:
        if session.test_runner is None:
            session.console.print("[yellow]No test runner configured for this session.[/yellow]")
            return True

        if not argument:
            session.console.print(
                f"[bold]Test timeout:[/bold] {session.test_runner.timeout_seconds:.0f}s"
            )
            return True

        try:
            seconds = float(argument)
            if seconds <= 0:
                raise ValueError
        except ValueError:
            session.console.print("[red]Test timeout must be a positive number of seconds.[/red]")
            return True

        session.test_runner.timeout_seconds = seconds
        session.console.print(f"[green]Test timeout set to:[/green] {seconds:.0f}s")
        return True

    @registry.register("files", "List files in the workspace")
    def _cmd_files(session: ChatSession, _argument: str) -> bool:
        files = session.workspace.list_files()
        if not files:
            session.console.print("[dim]Workspace is empty.[/dim]")
        else:
            session.console.print("[bold]Workspace files:[/bold]")
            for file_path in files:
                session.console.print(f"  - {file_path}")
        return True

    @registry.register("reindex", "Refresh the local semantic code index (.diffy_cache)")
    def _cmd_reindex(session: ChatSession, _argument: str) -> bool:
        session.reindex_workspace()
        return True

    @registry.register("context", "Show current conversation context size and token cap")
    def _cmd_context(session: ChatSession, _argument: str) -> bool:
        stats = session.context.stats()
        session.console.print(
            f"[bold]Context:[/bold] {stats.turn_count} turn(s), "
            f"{stats.message_count} message(s), "
            f"~{stats.estimated_tokens} / {stats.max_context_tokens} tokens"
        )
        return True

    @registry.register("compact", "Compact conversation history using the active model")
    def _cmd_compact(session: ChatSession, _argument: str) -> bool:
        session.compact_context()
        return True

    @registry.register("clear", "Clear conversation history")
    def _cmd_clear(session: ChatSession, _argument: str) -> bool:
        session.context.clear()
        session.console.print("[green]Conversation context cleared.[/green]")
        return True

    @registry.register("exit", "Exit Diffy", aliases=("quit",))
    def _cmd_exit(session: ChatSession, _argument: str) -> bool:
        session.console.print("[dim]Goodbye.[/dim]")
        return False

    return registry
