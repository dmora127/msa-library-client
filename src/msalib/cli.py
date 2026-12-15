"""The `msalib` command."""

from __future__ import annotations

import copy
import enum
import sys
import traceback
from pathlib import Path
from typing import Any

import typer

from msalib import __version__, state, usage
from msalib.commands import admin, af3, basic, claims, entries, query, upload, user
from msalib.config import Config, GlobalOptions
from msalib.errors import EXIT_ERROR, EXIT_USAGE, ApiError, MsalibError, UsageError
from msalib.output import Reporter
from msalib.state import State

app = typer.Typer(
    name="msalib",
    help=(
        "Client for the MSA Library: look up, download and contribute cached "
        "AlphaFold 3 alignments.\n\nStart with:  msalib configure <LIBRARY_URL>"
    ),
    no_args_is_help=True,
    add_completion=True,
    context_settings={"help_option_names": ["-h", "--help"]},
    pretty_exceptions_enable=False,
)

# Options that apply to every command. They may be written anywhere on the
# command line; `main` moves them in front of the subcommand.
_GLOBAL_FLAGS = {
    "--json",
    "--table",
    "--csv",
    "--pretty",
    "--verbose",
    "-v",
    "--quiet",
    "--insecure",
    "--device-login",
    "--no-device-login",
    "--refresh-spec",
}
_GLOBAL_VALUES = {
    "--library",
    "--url",
    "--api-key",
    "--token",
    "--token-file",
    "--ca-bundle",
    "--format",
}
PROG = "msalib"
OUTPUT_PANEL = "Output format"


class Format(enum.StrEnum):
    table = "table"
    pretty = "pretty"
    csv = "csv"
    json = "json"


_OUTPUT_OPTIONS = ("output_format", "table", "pretty", "csv", "json")


def hoist_global_options(argv: list[str]) -> list[str]:
    front: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            rest.extend(argv[i:])
            break
        if arg in _GLOBAL_FLAGS:
            front.append(arg)
        elif arg in _GLOBAL_VALUES:
            front.extend(argv[i : i + 2])
            i += 1
        elif arg.split("=", 1)[0] in _GLOBAL_VALUES and "=" in arg:
            front.append(arg)
        else:
            rest.append(arg)
        i += 1
    return front + rest


def _version(value: bool) -> None:
    if value:
        typer.echo(f"msalib {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    ctx: typer.Context,
    library: str | None = typer.Option(
        None, "--library", help="Saved library to use (default: the configured default)."
    ),
    url: str | None = typer.Option(
        None, "--url", help="Library base URL, instead of a saved library."
    ),
    api_key: str | None = typer.Option(None, "--api-key", help="API key for this call."),
    token: str | None = typer.Option(None, "--token", help="Bearer token for this call."),
    token_file: Path | None = typer.Option(
        None, "--token-file", exists=True, dir_okay=False, help="File holding a bearer token."
    ),
    ca_bundle: Path | None = typer.Option(
        None,
        "--ca-bundle",
        exists=True,
        dir_okay=False,
        help="CA certificate(s) to verify the library with.",
    ),
    insecure: bool = typer.Option(
        False, "--insecure", help="Do not verify the library's TLS certificate."
    ),
    device_login: bool | None = typer.Option(
        None,
        "--device-login/--no-device-login",
        help=(
            "Follow the library's interactive sign-in when it asks for one "
            "(default: only when run in a terminal)."
        ),
    ),
    refresh_spec: bool = typer.Option(
        False, "--refresh-spec", help="Re-read the library's API description first."
    ),
    output_format: Format | None = typer.Option(
        None, "--format", help="How to print results.", rich_help_panel=OUTPUT_PANEL
    ),
    table: bool = typer.Option(
        False, "--table", help="Same as --format table (the default).", rich_help_panel=OUTPUT_PANEL
    ),
    pretty: bool = typer.Option(
        False,
        "--pretty",
        help="Same as --format pretty: readable blocks, grouped where it helps.",
        rich_help_panel=OUTPUT_PANEL,
    ),
    csv: bool = typer.Option(
        False,
        "--csv",
        help="Same as --format csv: comma-separated, full values.",
        rich_help_panel=OUTPUT_PANEL,
    ),
    json: bool = typer.Option(
        False, "--json", help="Same as --format json.", rich_help_panel=OUTPUT_PANEL
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="More detail on stderr."),
    quiet: bool = typer.Option(False, "--quiet", help="Errors only."),
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Print the version and exit."
    ),
) -> None:
    chosen = [
        name
        for name, on in (("table", table), ("csv", csv), ("json", json), ("pretty", pretty))
        if on
    ]
    if output_format is not None:
        chosen.append(output_format.value)
    if len(set(chosen)) > 1:
        raise UsageError(f"Choose one output format, not {' and '.join(sorted(set(chosen)))}.")
    ctx.obj = State(
        GlobalOptions(
            library=library,
            url=url,
            api_key=api_key,
            token=token,
            token_file=token_file,
            insecure=insecure,
            ca_bundle=ca_bundle,
            output=chosen[0] if chosen else "table",
            verbose=verbose,
            quiet=quiet,
            device_login=device_login,
            refresh_spec=refresh_spec,
        )
    )


basic.register(app)
query.register(app)
upload.register(app)
app.add_typer(entries.app, name="entries")
app.add_typer(user.app, name="user")
app.add_typer(claims.app, name="claims")
app.add_typer(af3.app, name="af3")
app.add_typer(admin.app, name="admin")


def build_command() -> Any:
    """The runnable command tree.

    The output-format options belong to the root command, and `run` moves
    them there wherever they are typed. So that each command's help lists
    them too, a display-only copy is added to every command that prints
    results.
    """
    root = typer.main.get_command(app)
    shown = []
    for param in root.params:
        if param.name in _OUTPUT_OPTIONS:
            twin = copy.copy(param)
            twin.expose_value = False
            shown.append(twin)

    def visit(command: Any) -> None:
        children = getattr(command, "commands", None)
        if children is None:
            command.params.extend(shown)
            return
        for child in children.values():
            visit(child)

    for child in root.commands.values():
        visit(child)
    usage.tidy_help(root)
    return root


def _unexpected(exc: Exception, verbose: bool) -> int:
    """Something this program did not anticipate: say so plainly, no traceback."""
    if verbose:
        traceback.print_exception(exc)
    if isinstance(exc, OSError) and exc.strerror:
        where = f"{exc.filename}: " if exc.filename else ""
        Reporter().error(f"{where}{exc.strerror}")
        return EXIT_ERROR
    Reporter().error(
        f"Unexpected failure ({type(exc).__name__}): {exc}",
        None if verbose else "Run the command again with --verbose for the details.",
    )
    return EXIT_ERROR


def run(argv: list[str]) -> int:
    """Run the CLI and return its exit status.

    A command that is incomplete or invalid is answered with that command's
    own usage and options, followed by what was wrong and what to type.
    """
    state.current_context = None
    root = build_command()
    typed = argv[: argv.index("--")] if "--" in argv else argv
    if "-h" in typed or "--help" in typed:
        # Asking for help always works, however incomplete the rest of the line is.
        text = usage.help_context(root, argv, PROG).get_help()
        if text:
            sys.stdout.write(text.rstrip() + "\n")
        return 0
    missing = usage.option_missing_its_value(root, argv)
    if missing:
        usage.show_help(usage.help_context(root, argv, PROG))
        message, hint = usage.explain_missing_value(missing, root, argv)
        if missing == "--library":
            saved = sorted(Config.load().libraries)
            hint = f"Saved libraries: {', '.join(saved)}" if saved else "None are saved yet."
        Reporter().error(message, hint)
        return EXIT_USAGE
    try:
        result = root.main(args=hoist_global_options(argv), prog_name=PROG, standalone_mode=False)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else EXIT_ERROR)
    except UsageError as exc:
        usage.show_help(state.current_context)
        Reporter().error(exc.message, exc.hint)
        return exc.exit_code
    except MsalibError as exc:
        Reporter().error(str(exc) if isinstance(exc, ApiError) else exc.message, exc.hint)
        return exc.exit_code
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted.\n")
        return 130
    except BrokenPipeError:
        return EXIT_ERROR
    except Exception as exc:
        if type(exc).__name__ == "Abort":
            sys.stderr.write("\nInterrupted.\n")
            return 130
        if not hasattr(exc, "format_message"):
            return _unexpected(exc, "--verbose" in argv or "-v" in argv)
        # Raised by the command-line parser: unknown option, missing value, ...
        if type(exc).__name__ != "NoArgsIsHelpError":  # that one has printed the help itself
            usage.show_help(usage.help_context(root, argv, PROG))
            Reporter().error(*usage.explain(exc, root, argv))
        return int(getattr(exc, "exit_code", EXIT_USAGE))
    return result if isinstance(result, int) else 0


def main() -> None:
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
