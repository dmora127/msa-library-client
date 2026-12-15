"""Terminal output: results on stdout, everything else on stderr."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from typing import Any

from rich.console import Console
from rich.table import Table


def human_size(n: int | None) -> str:
    if n is None:
        return "-"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return str(n)


def short_hash(value: str | None, n: int = 12) -> str:
    if not value:
        return "-"
    return value if len(value) <= n else value[:n] + "…"


class Reporter:
    def __init__(self, *, json_mode: bool = False, verbose: bool = False, quiet: bool = False):
        self.json_mode = json_mode
        self.verbose_enabled = verbose
        self.quiet = quiet
        # Piped output is not folded to a terminal width, so it stays greppable.
        self.out = Console(highlight=False, width=None if sys.stdout.isatty() else 10_000)
        self.err = Console(stderr=True, highlight=False, soft_wrap=True)
        self._said: set[str] = set()

    # -- diagnostics (stderr) -------------------------------------------------
    def info(self, message: str) -> None:
        if not self.quiet:
            self.err.print(message, markup=False)

    def verbose(self, message: str) -> None:
        if self.verbose_enabled and not self.quiet:
            self.err.print(f"[dim]{_escape(message)}[/dim]")

    def warn(self, message: str, *, once: bool = False) -> None:
        if once:
            if message in self._said:
                return
            self._said.add(message)
        if not self.quiet:
            self.err.print(f"[yellow]warning:[/yellow] {_escape(message)}")

    def error(self, message: str, hint: str | None = None) -> None:
        self.err.print(f"[red]error:[/red] {_escape(message)}")
        if hint:
            self.err.print(_escape(hint))

    # -- results (stdout) -----------------------------------------------------
    def json(self, data: Any) -> None:
        sys.stdout.write(json.dumps(data, indent=2, default=str) + "\n")

    def text(self, message: str) -> None:
        self.out.print(message, markup=False)

    def table(self, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
        for column in columns:
            table.add_column(column, overflow="fold")
        for row in rows:
            table.add_row(*["-" if cell is None else str(cell) for cell in row])
        self.out.print(table)

    def fields(self, data: dict[str, Any], keys: Sequence[str] | None = None) -> None:
        """A two-column key/value listing for a single object."""
        table = Table(show_header=False, box=None, pad_edge=False)
        table.add_column(style="bold")
        table.add_column(overflow="fold")
        for key in keys or list(data):
            value = data.get(key)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, default=str)
            table.add_row(key, "-" if value is None else str(value))
        self.out.print(table)

    def result(self, data: Any, render) -> None:
        """Print `data` as JSON in --json mode, otherwise call `render()`."""
        if self.json_mode:
            self.json(data)
        else:
            render()


def _escape(text: str) -> str:
    return text.replace("[", "\\[")
