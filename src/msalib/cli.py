"""The `msalib` command."""

from __future__ import annotations

import contextlib
import copy
import sys
from pathlib import Path
from typing import Any

import typer

from msalib import __version__, state
from msalib.commands import admin, af3, basic, claims, entries, query, upload, user
from msalib.config import GlobalOptions
from msalib.errors import EXIT_ERROR, EXIT_USAGE, ApiError, MsalibError, UsageError
from msalib.output import FORMATS, Reporter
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
OUTPUT_PANEL = "Output format"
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
        elif arg in _GLOBAL_VALUES and i + 1 < len(argv):
            front.extend([arg, argv[i + 1]])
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
        None, "--token-file", help="File holding a bearer token."
    ),
    ca_bundle: Path | None = typer.Option(
        None, "--ca-bundle", help="CA certificate(s) to verify the library with."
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
    output_format: str | None = typer.Option(
        None,
        "--format",
        help="Output format: table, pretty, csv or json.",
        rich_help_panel=OUTPUT_PANEL,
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
        if output_format not in FORMATS:
            raise UsageError(f"--format is one of: {', '.join(FORMATS)}.")
        chosen.append(output_format)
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
    return root


def _show_help(ctx: Any) -> None:
    """Print the help of the command `ctx` belongs to, on stderr."""
    if ctx is None:
        return
    with contextlib.suppress(Exception), contextlib.redirect_stdout(sys.stderr):
        text = ctx.get_help()
        if text:
            sys.stderr.write(text.rstrip() + "\n")
        sys.stderr.write("\n")


def run(argv: list[str]) -> int:
    """Run the CLI and return its exit status.

    A command that is incomplete or invalid is answered with that command's
    own usage and options, followed by what was wrong.
    """
    state.current_context = None
    try:
        result = build_command().main(
            args=hoist_global_options(argv), prog_name="msalib", standalone_mode=False
        )
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else EXIT_ERROR)
    except UsageError as exc:
        _show_help(state.current_context)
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
        # Errors raised by the command-line parser itself (unknown option,
        # missing argument, bad value) carry the context they occurred in.
        if not hasattr(exc, "format_message"):
            if type(exc).__name__ == "Abort":
                sys.stderr.write("\nInterrupted.\n")
                return 130
            raise
        if type(exc).__name__ != "NoArgsIsHelpError":  # that one has printed the help itself
            _show_help(getattr(exc, "ctx", None))
            Reporter().error(exc.format_message())
        return int(getattr(exc, "exit_code", EXIT_USAGE))
    return result if isinstance(result, int) else 0


def main() -> None:
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
