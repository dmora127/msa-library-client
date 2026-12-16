"""Help pages.

Every page has the same sections in the same order: what the command does,
Usage, the commands or arguments it takes, Flags, Global flags, Examples and
Learn more. A command's page describes only its own flags; the flags every
command shares are described once, on the tool's own page, in small groups.

Placeholders follow the usual conventions: ``<required>``, ``[optional]``,
``{one|of|these}``, ``repeatable...``, with dashes between words.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console
from rich.text import Text

HEADING_STYLE = "bold"
PLACEHOLDER_STYLE = "bright_black"

# How the top-level commands are grouped on the first help page.
ROOT_GROUPS = (
    ("Core commands", ("query", "fetch", "upload", "upload-status", "entries", "user", "claims")),
    ("Setup commands", ("configure", "config", "login", "logout")),
    ("Additional commands", ("af3", "admin", "api", "health", "stats")),
)

# Flags of the tool itself that make no sense on a subcommand.
ROOT_ONLY = ("version", "install_completion", "show_completion")
FORMAT_SHORTHANDS = ("table", "pretty", "csv", "tsv", "json")
FORMAT_FLAGS = ("output_format", *FORMAT_SHORTHANDS)
# How the shared flags are grouped on the tool's own page. A flag not named
# here lands in the last group.
GLOBAL_GROUPS = (
    ("Library flags", ("library", "url", "ca_bundle", "insecure", "refresh_spec")),
    ("Credential flags", ("api_key", "token", "token_file", "device_login")),
    ("Output flags", ("output_format", "verbose", "quiet")),
    ("Other flags", ("install_completion", "show_completion")),
)
# A flag whose name and value run longer than this gets its description on the
# next line, so one long flag does not squeeze every other description.
WIDEST_LABEL = 30
# Commands that set the client up or run a workflow rather than return
# something from the library. Every other command prints a result, so the
# output format is listed among its own flags.
NO_RESULT = ("configure", "config", "login", "logout", "af3", "api")


def prints_results(path: list[str]) -> bool:
    return bool(path) and path[0] not in NO_RESULT


# Value placeholders that say more than the value's type would.
VALUE_NAMES = {
    "library": "name",
    "url": "url",
    "api_key": "key",
    "token": "token",
    "db_version": "version",
    "name": "name",
    "source": "source",
    "species": "species",
    "cursor": "cursor",
    "search": "text",
    "seq_hash": "hash",
    "hashes": "hash",
    "sequence": "sequence",
    "requester": "name",
    "claim_id": "claim-id",
    "job_id": "job-id",
    "osdf_uri": "uri",
    "param": "key=value",
    "data": "json",
    "sha256": "hash",
    "molecule_type": "type",
    "artifact": "kind",
    "artifact_type": "kind",
    "visibility": "public|private",
    "status": "claimed|running",
    "work_dir": "dir",
    "af_input_dir": "dir",
    "af_output_dir": "dir",
    "output": "file",
    "input_json": "file",
    "fasta": "file",
    "spec_file": "file",
    "token_file": "file",
    "ca_bundle": "file",
    "claims_file": "file",
    "downtime_id": "id",
    "message": "text",
    "note": "text",
    "status_code": "code",
    "retry_after": "seconds",
    "starts_at": "time",
    "ends_at": "time",
    "method": "method",
    "only": "state",
    "clear": "field",
}

EXAMPLES: dict[str, tuple[str, ...]] = {
    "": (
        "msalib configure https://library.example.org",
        "msalib query MKTAYIAKQR",
        "msalib query --fasta proteins.fa --pretty",
        "msalib fetch MKTAYIAKQR --output chain-a.a3m",
    ),
    "configure": (
        "msalib configure https://library.example.org --name main",
        "msalib configure https://library.example.org --ca-bundle ca.crt",
        "msalib configure        # re-read the active library's API description",
    ),
    "config": (
        "msalib config show",
        "msalib config use dev",
        "msalib config set api-key",
    ),
    "config set": (
        "msalib config set api-key              # prompts, input hidden",
        "msalib config set insecure true",
        "msalib config set condor-service msalib",
    ),
    "login": (
        "msalib login                           # prompts for the token",
        "msalib login --token-file token.txt",
    ),
    "query": (
        "msalib query MKTAYIAKQR",
        "msalib query --fasta proteins.fa --pretty",
        "msalib query --hash <hash> --hash <hash> --csv",
        "msalib query MKTAYIAKQR --similar",
        "msalib query ACGU --molecule-type rna",
    ),
    "fetch": (
        "msalib fetch MKTAYIAKQR --output chain-a.a3m",
        'msalib fetch <hash> --source "OSG-Generated" --source "GDM"',
        "msalib fetch osdf:///namespace/object.a3m",
    ),
    "upload": (
        'msalib upload chain-a.a3m --sequence MKTAYIAKQR --db-version "<version>"',
        'msalib upload chain-a.a3m --fasta chain-a.fa --db-version "<version>" --wait',
        'msalib upload chain-a.a3m --fasta chain-a.fa --db-version "<version>" --visibility private',
    ),
    "upload-status": (
        "msalib upload-status <ingestion-id>",
        "msalib upload-status <ingestion-id> --wait",
    ),
    "entries": (
        "msalib entries list --search kinase",
        "msalib entries publish <entry-id>",
    ),
    "entries list": (
        "msalib entries list --limit 20",
        "msalib entries list --search kinase --species 'Homo sapiens'",
        "msalib entries list --visibility private",
        "msalib entries list --unclassified --csv",
    ),
    "entries publish": ("msalib entries publish <entry-id> --yes",),
    "user": ("msalib user whoami", "msalib user uploads --limit 10"),
    "claims": (
        'msalib claims create MKTAYIAKQR --db-version "<version>" --expected-seconds 3600',
        "msalib claims heartbeat <claim-id> --status running",
        "msalib claims release <claim-id>",
    ),
    "af3": (
        "msalib af3 lookup --input-json af_input/job.json --work-dir msa_cache",
        'msalib af3 upload --af-input-dir af_input --af-output-dir af_output --db-version "<version>"',
    ),
    "af3 lookup": (
        "msalib af3 lookup --input-json af_input/job.json --work-dir msa_cache",
        'msalib af3 lookup --input-json job.json --source "OSG-Generated" --source "GDM"',
        "msalib af3 lookup --input-json job.json --artifact templates",
        'msalib af3 lookup --input-json job.json --claim --db-version "<version>"',
    ),
    "af3 upload": (
        'msalib af3 upload --af-input-dir af_input --af-output-dir af_output --db-version "<version>"',
    ),
    "api": (
        "msalib api --list",
        "msalib api --check",
        "msalib api --check --spec openapi.json",
        "msalib api GET /v1/stats",
        """msalib api POST /v1/query --data '{"sequence": "MKTAYIAKQR"}'""",
        "msalib api GET /v1/entries --param limit=5",
    ),
    "admin": (
        "msalib admin config get",
        "msalib admin sources list",
        "msalib admin maintenance sweep-ingestions --dry-run",
    ),
    "admin config set": ("msalib admin config set token_ttl_seconds=1200",),
    "admin sources update": ('msalib admin sources update "GDM" --disable',),
    "admin downtime": (
        "msalib admin downtime list --state active",
        """msalib admin downtime create '/v1/uploads/*' --message "Uploads are paused." --ends-at +2h""",
        "msalib admin downtime end <id>",
    ),
    "admin downtime create": (
        """msalib admin downtime create '/v1/uploads/*' --message "Uploads are paused for maintenance." --ends-at +2h""",
        """msalib admin downtime create '/v2/query' --method POST --message "Similarity search is being rebuilt." \\
    --starts-at 2027-01-05T08:00 --ends-at 2027-01-05T10:00 --retry-after 600 --allow-admins""",
    ),
    "admin downtime update": (
        "msalib admin downtime update <id> --ends-at +1h",
        "msalib admin downtime update <id> --clear ends-at",
    ),
}


def dashed(name: str) -> str:
    return name.replace("_", "-").lower()


def choices_of(param: Any) -> list[str]:
    """The fixed set of values a parameter accepts, if it has one."""
    descriptor = getattr(param, "type_descriptor", None)
    if descriptor is None or not getattr(descriptor, "is_choice", False):
        return []
    return [str(getattr(c, "value", c)) for c in descriptor.choices or ()]


def is_argument(param: Any) -> bool:
    return getattr(param, "param_type_name", "") == "argument"


def takes_value(param: Any) -> bool:
    if is_argument(param):
        return False
    return not getattr(param, "is_flag", False) and not getattr(param, "count", False)


def _kind(param: Any) -> tuple[str, bool]:
    """A parameter's value type name and whether it repeats."""
    try:
        kind = str(param.bare_type())
    except Exception:  # noqa: BLE001 - only a display hint
        return "str", False
    many = kind.startswith("list[")
    return (kind[5:-1] if many else kind), many or getattr(param, "nargs", 1) == -1


def placeholder(param: Any) -> str:
    """What stands for a parameter's value in usage and help."""
    kind, many = _kind(param)
    if is_argument(param):
        name = dashed(param.name)
        text = f"<{name}>" if getattr(param, "required", False) else f"[{name}]"
        return text + ("..." if many else "")
    if not takes_value(param) or kind == "bool":
        return ""
    choices = choices_of(param)
    if choices:
        return "{" + "|".join(choices) + "}"
    name = VALUE_NAMES.get(param.name)
    if name and "|" in name:
        return "{" + name + "}"
    if name is None:
        name = {"Path": "path", "int": "number", "float": "number"}.get(kind, "text")
    return f"<{name}>" + ("..." if many else "")


def label(param: Any) -> str:
    """How a parameter is referred to in messages."""
    if is_argument(param):
        return placeholder(param)
    return max(getattr(param, "opts", None) or [param.name], key=len)


def _flag_names(param: Any) -> str:
    opts = list(getattr(param, "opts", []))
    short = next((o for o in opts if o.startswith("-") and not o.startswith("--")), None)
    longs = [o for o in opts if o.startswith("--")]
    longs += [o for o in getattr(param, "secondary_opts", []) if o.startswith("--")]
    return (f"{short}, " if short else "    ") + "/".join(longs)


def _default_note(param: Any) -> str:
    text = (getattr(param, "help", None) or "").lower()
    default = getattr(param, "default", None)
    if "default" in text or isinstance(default, bool) or not takes_value(param):
        return ""
    if isinstance(default, (int, float)) or (isinstance(default, (str, Path)) and str(default)):
        return f" (default: {default})"
    return ""


def _own_and_inherited(command: Any, root: Any) -> tuple[list[Any], list[Any], list[Any]]:
    inherited_names = set() if command is root else {p.name for p in root.params}
    arguments, flags = [], []
    for param in getattr(command, "params", []):
        if getattr(param, "hidden", False):
            continue
        if is_argument(param):
            arguments.append(param)
        elif not (param.name in inherited_names and not getattr(param, "expose_value", True)):
            flags.append(param)
    inherited = [] if command is root else [p for p in root.params if p.name not in ROOT_ONLY]
    return arguments, flags, inherited


def _print_rows(
    console: Console, rows: list[tuple[Text | str, str]], width: int | None = None
) -> None:
    """Print `label  description` lines, wrapped, with descriptions aligned."""
    rows = [(left if isinstance(left, Text) else Text(left), right) for left, right in rows]
    if width is None:
        width = _label_width(rows)
    indent = width + 3
    room = max(console.width - indent, 30)
    for left, right in rows:
        lines = textwrap.wrap(right, room) or [""]
        if len(left.plain) > width:
            console.print(left)
        else:
            first = left.copy()
            first.append(" " * (indent - len(left.plain)) + lines.pop(0))
            console.print(Text.assemble(first.rstrip() if not first.plain.strip() else first))
        for line in lines:
            console.print(Text(" " * indent + line))


def _label_width(rows: list[tuple[Text | str, str]]) -> int:
    lengths = [len(left.plain if isinstance(left, Text) else left) for left, _ in rows]
    return max([n for n in lengths if n <= WIDEST_LABEL] or [WIDEST_LABEL])


def _flag_rows(params: list[Any]) -> list[tuple[Text, str]]:
    rows = []
    for param in params:
        left = Text("  " + _flag_names(param))
        value = placeholder(param)
        if value:
            left.append(" " + value, style=PLACEHOLDER_STYLE)
        text = (getattr(param, "help", None) or "").strip()
        if getattr(param, "required", False):
            text += " (required)"
        rows.append((left, text + _default_note(param)))
    return rows


def _format_rows(root: Any) -> list[tuple[Text, str]]:
    """The output-format flag, with its shorthands in the same entry."""
    rows = _flag_rows([p for p in root.params if p.name == "output_format"])
    shorthands = ", ".join("--" + name for name in FORMAT_SHORTHANDS)
    return [(left, f"{text} Shorthands: {shorthands}.") for left, text in rows]


def _global_rows(root: Any) -> list[tuple[str, list[tuple[Text, str]]]]:
    """The tool's shared flags, grouped for its own help page."""
    params = {
        p.name: p
        for p in root.params
        if not getattr(p, "hidden", False) and not is_argument(p) and p.name != "version"
    }
    for name in FORMAT_SHORTHANDS:
        params.pop(name, None)
    grouped = []
    placed: set[str] = set()
    for index, (title, names) in enumerate(GLOBAL_GROUPS):
        chosen = [n for n in names if n in params]
        if index == len(GLOBAL_GROUPS) - 1:
            chosen += [n for n in params if n not in placed and n not in chosen]
        placed.update(chosen)
        rows: list[tuple[Text, str]] = []
        for name in chosen:
            rows += _format_rows(root) if name == "output_format" else _flag_rows([params[name]])
        grouped.append((title, rows))
    grouped[-1][1].extend(
        [
            (Text("  -h, --help"), "Show help for the tool or, after a command, for that command."),
            (Text("      --version"), "Print version and environment details."),
        ]
    )
    return grouped


def _global_names(inherited: list[Any]) -> str:
    """The shared flags by name only, for a command's page."""
    names = []
    for param in inherited:
        if param.name in FORMAT_SHORTHANDS:
            continue
        longs = [o for o in getattr(param, "opts", []) if o.startswith("--")]
        if longs:
            names.append(longs[0])
    return ", ".join(names)


def _first_line(command: Any) -> str:
    text = (getattr(command, "help", None) or "").strip()
    return text.split("\n\n")[0].replace("\n", " ") if text else ""


def render(
    root: Any,
    path: list[str],
    prog: str,
    stream: TextIO | None = None,
    *,
    brief: bool = False,
) -> None:
    """Print the help page of the command at `path` (empty for the tool itself).

    `brief` keeps to what is needed to correct a mistake: usage, commands,
    arguments and the command's own flags.
    """
    command = root
    for name in path:
        command = command.commands[name]
    children = getattr(command, "commands", None)
    if children:
        children = {n: c for n, c in children.items() if not getattr(c, "hidden", False)}
    arguments, flags, inherited = _own_and_inherited(command, root)
    own_format = not children and prints_results(path)
    if own_format:
        inherited = [p for p in inherited if p.name not in FORMAT_FLAGS]
    stream = stream or sys.stdout
    console = Console(file=stream, highlight=False, width=None if stream.isatty() else 100)

    def heading(title: str) -> None:
        console.print()
        console.print(title, style=HEADING_STYLE)

    description = (getattr(command, "help", None) or "").strip()
    for index, paragraph in enumerate(description.split("\n\n")):
        if index:
            console.print()
        console.print(Text(" ".join(line.strip() for line in paragraph.splitlines())))

    heading("Usage")
    words = [prog, *path]
    if children:
        words.append("<command>")
    words += [placeholder(a) for a in arguments]
    console.print(Text("  " + " ".join(words) + " [flags]"))

    if children:
        if command is root:
            listed = {name for _, names in ROOT_GROUPS for name in names}
            groups = [(title, [n for n in names if n in children]) for title, names in ROOT_GROUPS]
            rest = [n for n in children if n not in listed]
            if rest:
                groups.append(("Other commands", rest))
        else:
            groups = [("Commands", list(children))]
        for title, names in groups:
            if not names:
                continue
            heading(title)
            _print_rows(console, [(Text("  " + n), _first_line(children[n])) for n in names])

    if arguments:
        heading("Arguments")
        _print_rows(
            console,
            [
                (Text("  " + placeholder(a)), (getattr(a, "help", None) or "").strip())
                for a in arguments
            ],
        )

    if command is root:
        groups = _global_rows(root)
        width = _label_width([row for _, rows in groups for row in rows])
        for title, rows in groups:
            heading(title)
            _print_rows(console, rows, width)
    else:
        heading("Flags")
        rows = _flag_rows(flags)
        if own_format:
            rows += _format_rows(root)
        rows.append((Text("  -h, --help"), "Show help for this command."))
        _print_rows(console, rows)

    if brief:
        heading("Learn more")
        console.print(Text(f"  Use `{' '.join([prog, *path])} --help` for the full help."))
        return

    if inherited:
        heading("Global flags")
        names = textwrap.wrap(_global_names(inherited), max(console.width - 4, 40))
        for line in names:
            console.print(Text("  " + line))
        console.print(
            Text(f"  These work with every command. Use `{prog} --help` to read about them.")
        )

    examples = EXAMPLES.get(" ".join(path))
    if examples:
        heading("Examples")
        for example in examples:
            console.print(Text("  $ " + example))

    heading("Learn more")
    if children:
        console.print(
            Text(f"  Use `{' '.join([prog, *path])} <command> --help` for more about a command.")
        )
    else:
        console.print(Text(f"  Use `{prog} --help` to see every command."))
    if command is root:
        console.print(Text(f"  Use `{prog} api --list` to see what a library offers."))
