"""Turning command-line mistakes into answers that say what to type instead.

The parser's own messages name a problem ("requires an argument") without
saying what would be accepted. These helpers find the command and option the
mistake is about and spell out the remedy from their definitions.
"""

from __future__ import annotations

import difflib
from typing import Any

from msalib.helptext import choices_of, label, takes_value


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


def stops_at_a_group(root: Any, argv: list[str]) -> bool:
    """True when the line names a command group but no command in it."""
    command, path = find_command(root, argv)
    if getattr(command, "commands", None) is None:
        return False
    return [a for a in argv if not a.startswith("-")] == path


def _options(command: Any) -> dict[str, Any]:
    """Every option string of a command, mapped to its parameter."""
    found = {}
    for param in getattr(command, "params", []):
        for opt in [*getattr(param, "opts", []), *getattr(param, "secondary_opts", [])]:
            if opt.startswith("-"):
                found[opt] = param
    return found


def _describe(param: Any) -> str:
    """What a parameter expects: its choices, or else its help text."""
    choices = choices_of(param)
    if choices:
        return join_choices(choices)
    return (getattr(param, "help", None) or "").strip()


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
        if param is None or not takes_value(param):
            continue
        following = argv[index + 1] if index + 1 < len(argv) else None
        if following is None or following in options:
            return token
    return None


def explain_missing_value(option: str, root: Any, argv: list[str]) -> tuple[str, str | None]:
    """For an option typed without the value it needs."""
    command = find_command(root, argv)[0]
    param = {**_options(root), **_options(command)}.get(option)
    if param is None:
        return f"{option} needs a value.", None
    expects = _describe(param)
    if choices_of(param):
        return (
            f"{option} needs a value: {expects}.",
            f"For example: {option} {choices_of(param)[0]}",
        )
    return f"{option} needs a value" + (f": {expects}" if expects else "."), None


def explain(exc: Any, root: Any, argv: list[str]) -> tuple[str, str | None]:
    """A message and optional hint for an error raised by the parser."""
    kind = type(exc).__name__
    command = find_command(root, argv)[0]
    options = {**_options(root), **_options(command)}
    name = getattr(exc, "option_name", None)

    if kind == "NoSuchOption" and name:
        close = difflib.get_close_matches(name, list(options), n=1, cutoff=0.75)
        return f"Unknown flag {name}.", f"Did you mean {close[0]}?" if close else None

    if kind == "BadOptionUsage" and name and name in options:
        return explain_missing_value(name, root, argv)

    param = getattr(exc, "param", None)
    if kind == "MissingParameter" and param is not None:
        expects = _describe(param)
        return f"Missing {label(param)}" + (f": {expects}" if expects else "."), None

    if kind == "BadParameter" and param is not None:
        if choices_of(param):
            return f"{label(param)} must be {join_choices(choices_of(param))}.", None
        reason = str(getattr(exc, "message", "")).removeprefix("Value error, ")
        return f"{label(param)}: {reason}", None
    return exc.format_message(), None
