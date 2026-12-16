"""Setup and general commands: configure, config, login, api, health, stats."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import typer

from msalib import drift
from msalib.capabilities import Spec, baseline, drop_cache
from msalib.client import Client
from msalib.config import (
    Config,
    Credentials,
    Library,
    Settings,
    default_name,
    normalize_url,
    resolve_library,
)
from msalib.errors import EXIT_ERROR, ConfigError, NotSupported, UsageError
from msalib.state import State, confirm, get_state

config_app = typer.Typer(
    help="Show and change saved libraries and credentials.", no_args_is_help=True
)

# Command groups and one operation that tells whether a library offers them.
FEATURES = (
    ("query", "POST", "/v1/query"),
    ("similarity search", "POST", "/v2/query"),
    ("upload", "POST", "/v1/uploads/request"),
    ("upload status", "GET", "/v1/uploads/{ingestion_id}"),
    ("entries", "GET", "/v1/entries"),
    ("user", "GET", "/v1/user"),
    ("in-flight claims", "POST", "/v1/in-flight/claims"),
    ("admin", "GET", "/v1/admin/config"),
)


def describe_library(state: State, settings: Settings, spec: Spec) -> dict[str, Any]:
    accepted = []
    if spec.bearer_scheme:
        accepted.append("bearer token")
    if spec.api_key_scheme:
        accepted.append(f"API key ({spec.api_key_header} header)")
    return {
        "name": settings.name,
        "url": settings.url,
        "api": spec.title,
        "operations": len(spec.operations()),
        "tls_verification": (
            "off"
            if settings.verify is False
            else "on"
            if settings.verify is True
            else settings.verify
        ),
        "accepts": accepted or ["no credentials"],
        "features": {name: spec.has(method, path) for name, method, path in FEATURES},
    }


def print_library(state: State, settings: Settings, spec: Spec) -> None:
    summary = describe_library(state, settings, spec)
    reporter = state.reporter
    if reporter.json_mode:
        reporter.json(summary)
        return
    reporter.fields(
        {
            "library": settings.name or "(not saved)",
            "url": summary["url"],
            "api": f"{summary['api']} ({summary['operations']} operations)",
            "tls verification": summary["tls_verification"],
            "accepts": ", ".join(summary["accepts"]),
            "available": ", ".join(k for k, v in summary["features"].items() if v) or "-",
            "not available": ", ".join(k for k, v in summary["features"].items() if not v) or "-",
        }
    )
    for scheme in (spec.bearer_scheme, spec.api_key_scheme):
        note = spec.scheme_description(scheme)
        if note:
            reporter.info(f"  {scheme}: {note}")
    steps = []
    if spec.bearer_scheme and not settings.token:
        steps.append("msalib login                   # store a sign-in token")
    if spec.api_key_scheme and not settings.api_key and not settings.token:
        steps.append("msalib config set api-key      # store an API key")
    if steps:
        reporter.info("\nNext, give the client a credential (reading may work without one):")
        for step in steps:
            reporter.info("  " + step)


def register(app: typer.Typer) -> None:
    app.command()(configure)
    app.add_typer(config_app, name="config")
    app.command()(login)
    app.command()(logout)
    app.command()(api)
    app.command()(health)
    app.command()(stats)


def configure(
    ctx: typer.Context,
    url: str | None = typer.Argument(
        None, help="The library's base URL. Omit to refresh the active library."
    ),
    name: str | None = typer.Option(None, "--name", help="Name to save this library under."),
    make_default: bool | None = typer.Option(
        None, "--default/--no-default", help="Make it the default library."
    ),
    condor_service: str | None = typer.Option(
        None,
        "--condor-service",
        help="In jobs, read the token from $_CONDOR_CREDS/<service>.use.",
    ),
) -> None:
    """Add a library by URL and learn its API from its openapi.json.

    The library's own description decides which commands are available and
    which credentials it accepts. Use --insecure or --ca-bundle if its TLS
    certificate is not publicly trusted; the choice is saved.
    """
    state = get_state(ctx)
    opts = state.opts
    config = Config.load()

    if url is None:
        library, base = resolve_library(opts, config)
        if library is None:
            raise UsageError("Give the library URL: msalib configure <library-url>")
    else:
        base = normalize_url(url)
        existing = config.by_url(base)
        library = existing or Library(name=name or default_name(base), url=base)
    if name and name != library.name:
        config.libraries.pop(library.name, None)
        library = replace(library, name=name)
    if opts.ca_bundle:
        library = replace(library, ca_bundle=str(Path(opts.ca_bundle).resolve()), insecure=False)
    elif opts.insecure:
        library = replace(library, insecure=True, ca_bundle=None)
    if condor_service:
        library = replace(library, condor_service=condor_service)

    verify: bool | str = True
    if library.ca_bundle:
        verify = library.ca_bundle
    elif library.insecure:
        verify = False
    credentials = Credentials.load()
    settings = Settings(
        name=library.name,
        url=library.url,
        verify=verify,
        api_key=credentials.get(library.name, "api_key"),
        token=credentials.get(library.name, "token"),
    )
    client = Client(settings, state.reporter)
    try:
        spec = client.fetch_spec()
    finally:
        client.close()

    config.libraries[library.name] = library
    if make_default or (make_default is None and config.default not in config.libraries):
        config.default = library.name
    config.save()
    print_library(state, settings, spec)
    if not state.reporter.json_mode:
        default_note = " (default)" if config.default == library.name else ""
        state.reporter.info("")
        state.reporter.success(f"Saved as '{library.name}'{default_note} in {Config.path()}")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


@config_app.command("show")
def config_show(ctx: typer.Context) -> None:
    """List saved libraries and which credentials are stored for each."""
    state = get_state(ctx)
    config, credentials = Config.load(), Credentials.load()
    rows = []
    for name, library in sorted(config.libraries.items()):
        stored = [k for k in ("token", "api_key", "admin_key") if credentials.get(name, k)]
        rows.append(
            {
                "name": name,
                "default": name == config.default,
                "url": library.url,
                "tls": library.ca_bundle or ("insecure" if library.insecure else "verify"),
                "condor_service": library.condor_service,
                "stored_credentials": stored,
            }
        )
    state.reporter.result(
        {"config_file": str(Config.path()), "libraries": rows},
        lambda: (
            state.reporter.table(
                ["", "name", "url", "tls", "stored credentials"],
                [
                    [
                        "*" if r["default"] else "",
                        r["name"],
                        r["url"],
                        r["tls"],
                        ", ".join(r["stored_credentials"]) or "-",
                    ]
                    for r in rows
                ],
            )
            if rows
            else state.reporter.info("No libraries configured. Run: msalib configure <library-url>")
        ),
    )


@config_app.command("use")
def config_use(
    ctx: typer.Context, name: str = typer.Argument(..., help="Saved library name.")
) -> None:
    """Make a saved library the default."""
    config = Config.load()
    if name not in config.libraries:
        raise ConfigError(f"No library named '{name}' is configured.")
    config.default = name
    config.save()
    get_state(ctx).reporter.success(f"Default library is now '{name}'.")


@config_app.command("remove")
def config_remove(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Saved library name."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Forget a saved library and its stored credentials."""
    config, credentials = Config.load(), Credentials.load()
    if name not in config.libraries:
        raise ConfigError(f"No library named '{name}' is configured.")
    confirm(get_state(ctx), f"Forget '{name}' and its stored credentials?", yes=yes)
    library = config.libraries.pop(name)
    if config.default == name:
        config.default = next(iter(config.libraries), None)
    credentials.entries.pop(name, None)
    config.save()
    credentials.save()
    drop_cache(library.url)
    get_state(ctx).reporter.success(f"Removed '{name}'.")


_SECRET_KEYS = {"api-key": "api_key", "admin-key": "admin_key", "token": "token"}
_LIBRARY_KEYS = ("insecure", "ca-bundle", "condor-service", "url")


def _saved_library(state: State, config: Config) -> Library:
    library, _ = resolve_library(state.opts, config)
    if library is None:
        raise ConfigError(
            "That URL is not a saved library.", hint="Save it first: msalib configure <library-url>"
        )
    return library


@config_app.command("set")
def config_set(
    ctx: typer.Context,
    key: str = typer.Argument(
        ..., help="api-key, admin-key, token, insecure, ca-bundle, condor-service or url."
    ),
    value: str | None = typer.Argument(
        None, help="The value. Omit for a secret to be prompted (or piped on stdin)."
    ),
) -> None:
    """Set a value for the active library. Secrets go to a private file."""
    state = get_state(ctx)
    config = Config.load()
    library = _saved_library(state, config)
    if key in _SECRET_KEYS:
        if value is None:
            value = (
                typer.prompt(f"{key} for '{library.name}'", hide_input=True)
                if sys.stdin.isatty()
                else sys.stdin.read()
            )
        value = value.strip()
        if not value:
            raise UsageError(f"No {key} given.")
        credentials = Credentials.load()
        credentials.set(library.name, _SECRET_KEYS[key], value)
        credentials.save()
        state.reporter.success(f"Stored {key} for '{library.name}' in {Credentials.path()}")
        return
    if key not in _LIBRARY_KEYS:
        raise UsageError(f"Unknown setting '{key}'.")
    if value is None:
        raise UsageError(f"Give a value for {key}.")
    if key == "insecure":
        if value.lower() not in ("true", "false"):
            raise UsageError("insecure takes true or false.")
        library.insecure = value.lower() == "true"
        if library.insecure:
            library.ca_bundle = None
    elif key == "ca-bundle":
        path = Path(value).resolve()
        if not path.is_file():
            raise UsageError(f"CA bundle not found: {path}")
        library.ca_bundle, library.insecure = str(path), False
    elif key == "condor-service":
        library.condor_service = value
    elif key == "url":
        drop_cache(library.url)
        library.url = normalize_url(value)
    config.save()
    state.reporter.success(f"Set {key} for '{library.name}'.")


@config_app.command("unset")
def config_unset(
    ctx: typer.Context,
    key: str = typer.Argument(..., help="api-key, admin-key, token, ca-bundle or condor-service."),
) -> None:
    """Remove a stored value from the active library."""
    state = get_state(ctx)
    config = Config.load()
    library = _saved_library(state, config)
    if key in _SECRET_KEYS:
        credentials = Credentials.load()
        credentials.set(library.name, _SECRET_KEYS[key], None)
        credentials.save()
    elif key == "ca-bundle":
        library.ca_bundle = None
        config.save()
    elif key == "condor-service":
        library.condor_service = None
        config.save()
    else:
        raise UsageError(f"Cannot unset '{key}'.")
    state.reporter.success(f"Removed {key} from '{library.name}'.")


@config_app.command("path")
def config_path(ctx: typer.Context) -> None:
    """Print where the configuration and credentials are kept."""
    reporter = get_state(ctx).reporter
    reporter.result(
        {"config": str(Config.path()), "credentials": str(Credentials.path())},
        lambda: reporter.fields(
            {"config": str(Config.path()), "credentials": str(Credentials.path())}
        ),
    )


# ---------------------------------------------------------------------------
# login / logout
# ---------------------------------------------------------------------------


def login(ctx: typer.Context) -> None:
    """Store a sign-in (bearer) token for the active library and check it.

    The token is read from --token / --token-file, from stdin when piped, or
    prompted for. Only libraries that declare bearer authentication accept one.
    """
    state = get_state(ctx)
    config = Config.load()
    library = _saved_library(state, config)
    client = state.client()
    spec = client.spec
    if not spec.bearer_scheme:
        raise NotSupported(
            f"'{library.name}' does not use sign-in tokens.",
            hint=(
                "Store an API key instead: msalib config set api-key"
                if spec.api_key_scheme
                else None
            ),
        )
    opts = state.opts
    token = opts.token
    if not token and opts.token_file:
        token = Path(opts.token_file).read_text()
    if not token:
        note = spec.scheme_description(spec.bearer_scheme)
        if sys.stdin.isatty():
            if note:
                state.reporter.info(note)
            token = typer.prompt("Access token", hide_input=True)
        else:
            token = sys.stdin.read()
    token = token.strip()
    if not token:
        raise UsageError("No token given.")

    identity = None
    if spec.has("GET", "/v1/user"):
        check = state.client(attempts=1)
        check.settings = replace(state.settings, token=token, token_source="login")
        try:
            identity = check.call("GET", "/v1/user")
        finally:
            check.close()
    credentials = Credentials.load()
    credentials.set(library.name, "token", token)
    credentials.save()
    if state.reporter.json_mode:
        state.reporter.json({"library": library.name, "stored": True, "user": identity})
        return
    if isinstance(identity, dict):
        who = identity.get("requester") or identity.get("sub")
        state.reporter.success(
            f"Signed in to '{library.name}' as {who} "
            f"(can upload: {identity.get('can_upload')}, admin: {identity.get('is_admin')})."
        )
    else:
        state.reporter.success(f"Token stored for '{library.name}'.")


def logout(ctx: typer.Context) -> None:
    """Forget the stored sign-in token for the active library."""
    state = get_state(ctx)
    library = _saved_library(state, Config.load())
    credentials = Credentials.load()
    credentials.set(library.name, "token", None)
    credentials.save()
    state.reporter.success(f"Removed the stored token for '{library.name}'.")


# ---------------------------------------------------------------------------
# api: call any operation the library describes
# ---------------------------------------------------------------------------


def match_operation(spec: Spec, method: str, path: str) -> tuple[str, dict[str, str]]:
    """Map a concrete path onto one of the library's path templates."""
    if spec.has(method, path):
        return path, {}
    for operation in spec.operations():
        if operation.method != method.upper() or "{" not in operation.path:
            continue
        pattern = re.sub(r"\\\{(\w+)\\\}", r"(?P<\1>[^/]+)", re.escape(operation.path))
        found = re.fullmatch(pattern, path)
        if found:
            return operation.path, found.groupdict()
    spec.require(method, path)
    raise AssertionError("unreachable")


def _load_body(data: str | None) -> Any:
    if data is None:
        return None
    text = (
        sys.stdin.read()
        if data == "@-"
        else Path(data[1:]).read_text()
        if data.startswith("@")
        else data
    )
    try:
        return json.loads(text)
    except ValueError as exc:
        raise UsageError(f"The request body is not valid JSON: {exc}") from exc


def _spec_from_file(source: str) -> Spec:
    """An API description read from a file (or stdin), e.g. one a library's CI produced."""
    name = "standard input" if source == "-" else source
    try:
        text = sys.stdin.read() if source == "-" else Path(source).read_text()
    except OSError as exc:
        raise UsageError(f"Cannot read {name}: {exc.strerror or exc}") from exc
    try:
        return Spec(json.loads(text), origin=name)
    except ValueError as exc:
        raise UsageError(
            f"{name} is not an OpenAPI description: {exc}",
            hint="Give the library's openapi.json, as served at <library URL>/openapi.json.",
        ) from exc


def _check(state: State, spec: Spec) -> None:
    """Report how an API differs from the one this version of msalib was written for."""
    found = drift.compare(spec, baseline())
    data = found.as_data()
    log = state.reporter

    def render() -> None:
        if not log.for_people:
            rows = [
                *(["no command", r["method"], r["path"], r["summary"]] for r in data["no_command"]),
                *(
                    [kind.replace("_", " "), r["method"], r["path"], r["change"]]
                    for kind in ("incompatible", "new", "not_offered")
                    for r in data[kind]
                ),
            ]
            log.table(["kind", "method", "path", "detail"], rows)
            return
        sections = [
            (
                "Routes this library offers that msalib has no command for:",
                [(r["method"], r["path"], r["summary"]) for r in data["no_command"]],
            ),
            (
                "Routes msalib uses that have changed:",
                [(r["method"], r["path"], r["change"]) for r in data["incompatible"] + data["new"]],
            ),
            (
                "Routes msalib uses that this library does not offer in full:",
                [
                    (r["method"], r["path"], "" if r["change"] == "route" else r["change"])
                    for r in data["not_offered"]
                ],
            ),
        ]
        width = max([len(p) for _, rows in sections for _, p, _ in rows] or [0])
        for title, rows in sections:
            log.text(title)
            for method, path, detail in rows:
                log.text(f"  {method:<6} {path:<{width}}   {detail}".rstrip())
            if not rows:
                log.text("  (none)")

    log.result(data, render)
    if found.compatible:
        log.success("Nothing this version of msalib relies on has changed incompatibly.")
        return
    count = len(found.incompatible)
    log.error(
        f"{count} change{'s' if count != 1 else ''} this version of msalib cannot work with.",
        "Update msalib; until then those commands will stop with an explanation.",
    )
    raise typer.Exit(EXIT_ERROR)


def api(
    ctx: typer.Context,
    method: str | None = typer.Argument(None, help="HTTP method, e.g. GET."),
    path: str | None = typer.Argument(None, help="Path, e.g. /v1/stats."),
    data: str | None = typer.Option(
        None, "--data", "-d", help="JSON request body, @FILE, or @- for stdin."
    ),
    param: list[str] = typer.Option([], "--param", "-p", help="Query parameter as key=value."),
    list_operations: bool = typer.Option(
        False,
        "--list",
        help="List the operations this library offers, and whether msalib has a command for each.",
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Compare this library's API with the one this version of msalib was written for.",
    ),
    spec_file: str | None = typer.Option(
        None,
        "--spec",
        help="With --check: compare this openapi.json file (- for stdin) instead of asking a library. Needs no library or credential.",
    ),
) -> None:
    """Call any operation of the library directly, with the configured credential."""
    state = get_state(ctx)
    if spec_file is not None:
        if not check:
            raise UsageError("--spec goes with --check: msalib api --check --spec openapi.json")
        return _check(state, _spec_from_file(spec_file))
    client = state.client()
    if check:
        return _check(state, client.fetch_spec())
    spec = client.spec
    if list_operations or method is None:
        operations = spec.operations()
        known = {(o.method, o.path) for o in baseline().operations()} - drift.NOT_FOR_CLIENTS
        rows = [
            {
                "method": o.method,
                "path": o.path,
                "command": (o.method, o.path) in known,
                "summary": o.summary,
            }
            for o in operations
        ]
        state.reporter.result(
            rows,
            lambda: state.reporter.table(
                ["method", "path", "command", "summary"],
                [
                    [r["method"], r["path"], "yes" if r["command"] else "-", r["summary"]]
                    for r in rows
                ],
            ),
        )
        return
    if path is None:
        raise UsageError("Give a path, e.g. msalib api GET /v1/stats")
    params = {}
    for item in param:
        if "=" not in item:
            raise UsageError(f"--param takes key=value, got '{item}'")
        key, value = item.split("=", 1)
        params[key] = value
    template, path_params = match_operation(spec, method.upper(), path)
    result = client.call(
        method.upper(),
        template,
        path_params=path_params,
        params=params or None,
        json=_load_body(data),
        shape=False,
    )
    if isinstance(result, str):
        sys.stdout.write(result if result.endswith("\n") else result + "\n")
    elif result is not None:
        state.reporter.json(result)


# ---------------------------------------------------------------------------
# health / stats
# ---------------------------------------------------------------------------


def health(ctx: typer.Context) -> None:
    """Check that the library is up."""
    state = get_state(ctx)
    result = state.client().call("GET", "/healthz")
    state.reporter.result(
        result, lambda: state.reporter.text(f"{state.settings.url}: {result.get('status')}")
    )


def stats(ctx: typer.Context) -> None:
    """Library and usage counts."""
    state = get_state(ctx)
    result = state.client().call("GET", "/v1/stats")
    data = result.get("data", result) if isinstance(result, dict) else result
    state.reporter.result(result, lambda: state.reporter.fields(data))
