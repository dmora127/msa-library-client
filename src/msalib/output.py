"""Terminal output: results on stdout, everything else on stderr.

For people, results are aligned and coloured; for other programs (whenever
stdout is not a terminal) they are tab-separated, complete and uncoloured.
Colour only ever reinforces something the text already says.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterable, Sequence
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

FORMATS = ("table", "pretty", "csv", "tsv", "json")

# The eight basic ANSI colours only, each with one meaning.
LABEL_STYLE = "bright_black"  # gray: field names and other secondary text
HEADER_STYLE = "bold"  # table column headings
TITLE_STYLE = "bold"  # the heading of a record
ID_STYLE = "cyan"  # hashes and ids
LINK_STYLE = "blue"  # object URIs and web links
SUCCESS_STYLE = "green"
FAILURE_STYLE = "red"
WARNING_STYLE = "yellow"
FOUND_STYLE = SUCCESS_STYLE
MISSING_STYLE = WARNING_STYLE

SUCCESS_MARK = "✓"
FAILURE_MARK = "✗"
ALERT_MARK = "!"
NEUTRAL_MARK = "-"

ID_COLUMNS = {"sequence", "hash", "matched hash", "entry id", "ingestion id", "id", "job"}
LINK_COLUMNS = {"uri", "url", "osdf_uri"}
STATE_STYLES = {
    "available": SUCCESS_STYLE,
    "exact": SUCCESS_STYLE,
    "ok": SUCCESS_STYLE,
    "true": SUCCESS_STYLE,
    "done": SUCCESS_STYLE,
    "rejected": FAILURE_STYLE,
    "failed": FAILURE_STYLE,
    "false": FAILURE_STYLE,
    "pending": WARNING_STYLE,
    "uploaded": WARNING_STYLE,
    "queued": WARNING_STYLE,
    "running": WARNING_STYLE,
    "miss": WARNING_STYLE,
    "private": WARNING_STYLE,
    "active": WARNING_STYLE,
    "scheduled": "",
}
STATE_COLUMNS = {
    "status",
    "state",
    "match",
    "visibility",
    "enabled",
    "accepting",
    "expired",
    "was",
}

# Values are shortened only where a person is reading them.
_abbreviate = True


def human_size(n: int | None) -> str:
    if n is None:
        return "-" if _abbreviate else ""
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
        return "-" if _abbreviate else ""
    if not _abbreviate:
        return value
    return value if len(value) <= n else value[:n] + "…"


def short_time(value: Any) -> str:
    """A timestamp to the second for people; exactly as given for programs."""
    text = "" if value is None else str(value)
    return text[:19].replace("T", " ") if _abbreviate else text


def _cell(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    return "" if value is None else str(value)


def _styled(column: str, value: Any) -> Text:
    """A table cell, coloured by what kind of thing it holds."""
    text = "-" if value is None else _cell(value)
    name = column.lower()
    if name in ID_COLUMNS:
        return Text(text, style=ID_STYLE)
    if name in LINK_COLUMNS:
        return Text(text, style=LINK_STYLE)
    if name in STATE_COLUMNS:
        key = text.split()[0].lower() if text.strip() else ""
        return Text(text, style=STATE_STYLES.get(key, ""))
    return Text(text)


class Reporter:
    """Writes results in one of five formats.

    table   aligned columns; the default in a terminal
    pretty  one block per record, easier to read when rows are wide
    tsv     tab-separated, no header, full values; the default when piped
    csv     comma-separated with a header row, full values
    json    the library's answer as JSON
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
        if output is None:
            output = "json" if json_mode else ("table" if sys.stdout.isatty() else "tsv")
        self.format = output
        _abbreviate = self.format in ("table", "pretty")
        self.verbose_enabled = verbose
        self.quiet = quiet
        # Piped output is not folded to a terminal width, so it stays greppable.
        self.out = Console(highlight=False, width=None if sys.stdout.isatty() else 10_000)
        self.err = Console(stderr=True, highlight=False, soft_wrap=True)
        self._said: set[str] = set()

    @property
    def json_mode(self) -> bool:
        return self.format == "json"

    @property
    def for_people(self) -> bool:
        return self.format in ("table", "pretty")

    # -- diagnostics (stderr) -------------------------------------------------
    def info(self, message: str) -> None:
        if not self.quiet:
            self.err.print(message, markup=False)

    def success(self, message: str) -> None:
        if not self.quiet:
            self.err.print(Text.assemble((SUCCESS_MARK, SUCCESS_STYLE), " ", message))

    def verbose(self, message: str) -> None:
        if self.verbose_enabled and not self.quiet:
            self.err.print(Text(message, style=LABEL_STYLE))

    def warn(self, message: str, *, once: bool = False) -> None:
        if once:
            if message in self._said:
                return
            self._said.add(message)
        if not self.quiet:
            self.err.print(Text.assemble((ALERT_MARK, WARNING_STYLE), " ", message))

    def error(self, message: str, hint: str | None = None) -> None:
        self.err.print(Text.assemble(("error:", FAILURE_STYLE), " ", message))
        if hint:
            self.err.print(Text(hint))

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

    def tsv(self, rows: Iterable[Sequence[Any]]) -> None:
        """Tab-separated, one record per line, no header: for cut, awk and friends."""
        for row in rows:
            cells = [_cell(cell).replace("\t", " ").replace("\n", " ") for cell in row]
            sys.stdout.write("\t".join(cells) + "\n")

    def table(
        self,
        columns: Sequence[str],
        rows: Iterable[Sequence[Any]],
        *,
        empty: str = "Nothing to show.",
    ) -> None:
        """A list of records, in the chosen format."""
        rows = list(rows)
        if self.format == "csv":
            self.csv(columns, rows)
            return
        if self.format == "tsv":
            self.tsv(rows)
            return
        if not rows:
            self.info(empty)
            return
        if self.format == "pretty":
            for number, row in enumerate(rows, 1):
                if number > 1:
                    self.out.print()
                self.record(dict(zip(columns, row, strict=False)), title=f"[{number}]")
            return
        table = Table(show_header=True, header_style=HEADER_STYLE, box=None, pad_edge=False)
        for column in columns:
            table.add_column(column.upper(), overflow="fold")
        for row in rows:
            table.add_row(*[_styled(c, cell) for c, cell in zip(columns, row, strict=False)])
        self.out.print(table)

    def record(self, data: dict[str, Any], *, title: str | None = None, indent: int = 0) -> None:
        """One record as aligned 'name  value' lines, skipping empty values."""
        pad = " " * indent
        if title:
            self.out.print(Text(pad + title, style=TITLE_STYLE))
        table = Table(show_header=False, box=None, pad_edge=False, padding=(0, 2, 0, 0))
        table.add_column(style=LABEL_STYLE)
        table.add_column(overflow="fold")
        for key, value in data.items():
            if value in (None, "", [], {}, "-"):
                continue
            table.add_row(f"{pad}  {key}" if title else f"{pad}{key}", _styled(key, value))
        self.out.print(table)

    def fields(self, data: dict[str, Any], keys: Sequence[str] | None = None) -> None:
        """A single object, as a two-column key/value listing."""
        chosen = {key: data.get(key) for key in (keys or list(data))}
        if self.format == "csv":
            self.csv(["field", "value"], chosen.items())
            return
        if self.format == "tsv":
            self.tsv(chosen.items())
            return
        table = Table(show_header=False, box=None, pad_edge=False, padding=(0, 2, 0, 0))
        table.add_column(style=LABEL_STYLE)
        table.add_column(overflow="fold")
        for key, value in chosen.items():
            table.add_row(key, _styled(key, value))
        self.out.print(table)

    def result(self, data: Any, render) -> None:
        """Print `data` as JSON in --json mode, otherwise call `render()`."""
        if self.json_mode:
            self.json(data)
        else:
            render()
