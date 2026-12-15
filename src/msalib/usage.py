"""Turning command-line mistakes into answers that say what to type instead.

The parser's own messages name a problem ("requires an argument") without
saying what would be accepted. These helpers find the command and option the
mistake is about and spell out the remedy from their definitions.
"""

from __future__ import annotations

import contextlib
import difflib
import sys
from typing import Any


def join_choices(values: list[str]) -> str:
    values = [str(v) for v in values]
    if len(values) <= 1:
        return "".join(values)
    return ", ".join(values[:-1]) + " or " + values[-1]


def find_command(root: Any, argv: list[str]) -> tuple[Any, list[str]]:
    """The deepest command the words on the command line name, and its path."""
    command, path = root, []
    for token in argv:
        if token == "--":
            break
        children = getattr(command, "commands", None)
        if children is None:
            break
        if not token.startswith("-") and token in children:
            command = children[token]
            path.append(token)
    return command, path


def help_context(root: Any, argv: list[str], prog_name: str) -> Any:
    """A context for printing the help of the command `argv` is about."""
    ctx = root.make_context(prog_name, [], resilient_parsing=True)
    command = root
    for name in find_command(root, argv)[1]:
        command = command.commands[name]
        ctx = command.make_context(name, [], parent=ctx, resilient_parsing=True)
    return ctx


def show_help(ctx: Any) -> None:
    """Print a command's usage and options on stderr."""
    if ctx is None:
        return
    with contextlib.suppress(Exception), contextlib.redirect_stdout(sys.stderr):
        text = ctx.get_help()
        if text:
            sys.stderr.write(text.rstrip() + "\n")
        sys.stderr.write("\n")


def _options(command: Any) -> dict[str, Any]:
    """Every option string of a command, mapped to its parameter."""
    found = {}
    for param in getattr(command, "params", []):
        for opt in [*getattr(param, "opts", []), *getattr(param, "secondary_opts", [])]:
            if opt.startswith("-"):
                found[opt] = param
    return found


def _choices(param: Any) -> list[str]:
    """The fixed set of values a parameter accepts, if it has one."""
    descriptor = getattr(param, "type_descriptor", None)
    if descriptor is None or not getattr(descriptor, "is_choice", False):
        return []
    return [str(getattr(c, "value", c)) for c in descriptor.choices or ()]


def _label(param: Any) -> str:
    """How a parameter is written on the command line."""
    longest = max(getattr(param, "opts", None) or [param.name], key=len)
    if getattr(param, "param_type_name", "") == "argument":
        return (getattr(param, "metavar", None) or param.name).upper()
    return longest


def _describe(param: Any) -> str:
    """What a parameter expects: its choices, or else its help text."""
    choices = _choices(param)
    if choices:
        return join_choices(choices)
    text = (getattr(param, "help", None) or "").strip()
    return text


def _takes_value(param: Any) -> bool:
    if getattr(param, "param_type_name", "") != "option":
        return False
    return not getattr(param, "is_flag", False) and not getattr(param, "count", False)


def option_missing_its_value(root: Any, argv: list[str]) -> str | None:
    """The first option that needs a value but is followed by none.

    "None" means the line ends there, or the next word is itself one of the
    command's options, which the parser would otherwise swallow as the value.
    """
    command = find_command(root, argv)[0]
    options = {**_options(root), **_options(command)}
    for index, token in enumerate(argv):
        if token == "--":
            break
        param = options.get(token)
        if param is None or not _takes_value(param):
            continue
        following = argv[index + 1] if index + 1 < len(argv) else None
        if following is None or following in options or following in ("-h", "--help"):
            return None if following in ("-h", "--help") else token
    return None


def explain(exc: Any, root: Any, argv: list[str]) -> tuple[str, str | None]:
    """A message and optional hint for an error raised by the parser."""
    kind = type(exc).__name__
    command = find_command(root, argv)[0]
    options = {**_options(root), **_options(command)}
    name = getattr(exc, "option_name", None)

    if kind == "NoSuchOption" and name:
        message = f"Unknown option {name}."
        close = difflib.get_close_matches(name, list(options), n=1, cutoff=0.75)
        return message, f"Did you mean {close[0]}?" if close else None

    if kind == "BadOptionUsage" and name and name in options:
        return explain_missing_value(name, root, argv)

    param = getattr(exc, "param", None)
    if kind == "MissingParameter" and param is not None:
        expects = _describe(param)
        return f"Missing {_label(param)}" + (f": {expects}" if expects else "."), None

    if kind == "BadParameter" and param is not None:
        if _choices(param):
            return f"{_label(param)} must be {join_choices(_choices(param))}.", None
        reason = str(getattr(exc, "message", "")).removeprefix("Value error, ")
        return f"{_label(param)}: {reason}", None
    return exc.format_message(), None


def explain_missing_value(option: str, root: Any, argv: list[str]) -> tuple[str, str | None]:
    """For an option typed without the value it needs."""
    command = find_command(root, argv)[0]
    param = {**_options(root), **_options(command)}.get(option)
    if param is None:
        return f"{option} needs a value.", None
    expects = _describe(param)
    if _choices(param):
        return f"{option} needs a value: {expects}.", f"For example: {option} {_choices(param)[0]}"
    return f"{option} needs a value" + (f": {expects}" if expects else "."), None


def tidy_help(root: Any) -> None:
    """Replace type names in help (`<bool>`, `<str>`) with what a person types.

    Flags take no value, so they show nothing; other options show a short
    placeholder or their choices; arguments are written in capitals.
    """
    placeholders = {"str": "TEXT", "Path": "PATH", "int": "N", "float": "N"}

    def placeholder(param: Any) -> str | None:
        if getattr(param, "param_type_name", "") == "argument":
            return None
        if getattr(param, "is_flag", False):
            return ""
        if _choices(param):
            return "|".join(_choices(param))
        kind = str(param.bare_type())
        many = kind.startswith("list[")
        kind = kind[5:-1] if many else kind
        if kind == "bool":
            return ""
        return placeholders.get(kind, "TEXT") + ("…" if many else "")

    def fix(command: Any) -> None:
        for param in getattr(command, "params", []):
            if getattr(param, "param_type_name", "") == "argument" and param.metavar is None:
                param.metavar = param.name.upper()
            with contextlib.suppress(Exception):
                shown = placeholder(param)
                param.display_type_rich = lambda ctx=None, _shown=shown: _shown

        # The help option is created on demand, so it is adjusted when asked for.
        original = command.get_help_option

        def help_option(ctx: Any, _original: Any = original) -> Any:
            option = _original(ctx)
            if option is not None:
                option.display_type_rich = lambda ctx=None: ""
            return option

        command.get_help_option = help_option
        for child in (getattr(command, "commands", None) or {}).values():
            fix(child)

    fix(root)
