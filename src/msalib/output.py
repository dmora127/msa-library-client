"""Terminal output: results on stdout, everything else on stderr."""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterable, Sequence
from typing import Any

from rich.console import Console
from rich.table import Table

FORMATS = ("table", "csv", "json", "pretty")

# Colours (only used when writing to a terminal).
LABEL_STYLE = "cyan"  # field names
HEADER_STYLE = "bold cyan"  # table column headings
TITLE_STYLE = "bold"  # the heading of a record
FOUND_STYLE = "green"
MISSING_STYLE = "yellow"

# CSV is for other programs: values are written whole, not abbreviated.
_abbreviate = True


def human_size(n: int | None) -> str:
    if n is None:
        return "-"
    if not _abbreviate:
        return str(n)
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return str(n)


def short_hash(value: str | None, n: int = 12) -> str:
    if not value:
        return "-"
    if not _abbreviate:
        return value
    return value if len(value) <= n else value[:n] + "…"


def _cell(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    return "" if value is None else str(value)


class Reporter:
    """Writes results in one of four formats.

    table   aligned columns (the default)
    csv     comma-separated, full values, for other programs
    json    the library's answer as JSON
    pretty  one block per record, easier to read when rows are wide
    """

    def __init__(
        self,
        *,
        output: str | None = None,
        json_mode: bool = False,
        verbose: bool = False,
        quiet: bool = False,
    ):
        global _abbreviate
        self.format = output or ("json" if json_mode else "table")
        _abbreviate = self.format != "csv"
        self.verbose_enabled = verbose
        self.quiet = quiet
        # Piped output is not folded to a terminal width, so it stays greppable.
        self.out = Console(highlight=False, width=None if sys.stdout.isatty() else 10_000)
        self.err = Console(stderr=True, highlight=False, soft_wrap=True)
        self._said: set[str] = set()

    @property
    def json_mode(self) -> bool:
        return self.format == "json"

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

    def csv(self, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(cell) for cell in row])

    def table(self, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        """A list of records, in the chosen format."""
        if self.format == "csv":
            self.csv(columns, rows)
            return
        if self.format == "pretty":
            for number, row in enumerate(rows, 1):
                if number > 1:
                    self.out.print()
                self.record(dict(zip(columns, row, strict=False)), title=f"[{number}]")
            return
        table = Table(show_header=True, header_style=HEADER_STYLE, box=None, pad_edge=False)
        for column in columns:
            table.add_column(column, overflow="fold")
        for row in rows:
            table.add_row(*["-" if cell is None else _cell(cell) for cell in row])
        self.out.print(table)

    def record(self, data: dict[str, Any], *, title: str | None = None, indent: int = 0) -> None:
        """One record as aligned 'name  value' lines, skipping empty values."""
        pad = " " * indent
        if title:
            self.out.print(f"{pad}[{TITLE_STYLE}]{_escape(title)}[/{TITLE_STYLE}]")
        table = Table(show_header=False, box=None, pad_edge=False, padding=(0, 2, 0, 0))
        table.add_column(style=LABEL_STYLE)
        table.add_column(overflow="fold")
        for key, value in data.items():
            if value in (None, "", [], {}):
                continue
            table.add_row(f"{pad}  {key}" if title else f"{pad}{key}", _cell(value))
        self.out.print(table)

    def fields(self, data: dict[str, Any], keys: Sequence[str] | None = None) -> None:
        """A single object, as a two-column key/value listing."""
        chosen = {key: data.get(key) for key in (keys or list(data))}
        if self.format == "csv":
            self.csv(["field", "value"], chosen.items())
            return
        table = Table(show_header=False, box=None, pad_edge=False)
        table.add_column(style=LABEL_STYLE)
        table.add_column(overflow="fold")
        for key, value in chosen.items():
            table.add_row(key, "-" if value is None else _cell(value))
        self.out.print(table)

    def result(self, data: Any, render) -> None:
        """Print `data` as JSON in --json mode, otherwise call `render()`."""
        if self.json_mode:
            self.json(data)
        else:
            render()


def _escape(text: str) -> str:
    return text.replace("[", "\\[")
