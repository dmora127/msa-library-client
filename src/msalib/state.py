"""Per-invocation state shared by every command."""

from __future__ import annotations

import sys
from typing import Any

import typer

from msalib.client import Client
from msalib.config import Config, Credentials, GlobalOptions, Settings, resolve_settings
from msalib.errors import UsageError
from msalib.output import Reporter


class State:
    def __init__(self, opts: GlobalOptions):
        self.opts = opts
        self.reporter = Reporter(output=opts.output, verbose=opts.verbose, quiet=opts.quiet)
        self._settings: Settings | None = None
        self._client: Client | None = None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = resolve_settings(self.opts, Config.load(), Credentials.load())
        return self._settings

    def client(self, **overrides: Any) -> Client:
        """The client for the active library (created once per invocation)."""
        if self._client is None or overrides:
            interactive = sys.stdin.isatty() and sys.stderr.isatty()
            options: dict[str, Any] = {
                "device_login": (
                    interactive if self.opts.device_login is None else self.opts.device_login
                ),
                "refresh_spec": self.opts.refresh_spec,
                **overrides,
            }
            client = Client(self.settings, self.reporter, **options)
            if overrides:
                return client
            self._client = client
        return self._client


# The context of the command that is running, so a usage mistake found inside
# it can be answered with that command's own help.
current_context: typer.Context | None = None


def confirm(state: State, question: str, *, yes: bool) -> None:
    """Ask before something that is hard to undo; --yes answers in advance."""
    if yes:
        return
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise UsageError(
            f"{question} This needs confirming and there is no terminal to ask on.",
            hint="Pass --yes to go ahead.",
        )
    if not typer.confirm(question, default=False, err=True):
        state.reporter.info("Cancelled.")
        raise typer.Exit(1)


def get_state(ctx: typer.Context) -> State:
    global current_context
    current_context = ctx
    state = ctx.obj
    if not isinstance(state, State):  # e.g. a command invoked without the root callback
        state = ctx.obj = State(GlobalOptions())
    return state
