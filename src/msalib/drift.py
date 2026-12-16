"""How a library's API differs from the one this version of msalib was written for.

The package carries the API description it was written against (the
baseline). Comparing it with what a library serves now tells the user, in
their own terms, that a route has changed, instead of leaving them with a
server error. Nothing here is used to talk to a library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from msalib.capabilities import Spec

INCOMPATIBLE = "incompatible"  # the route now needs something msalib does not do
NEW = "new"  # the library offers more than msalib knows about
NOT_OFFERED = "not offered"  # the library offers less, e.g. it is an older one

# Routes a library serves for browsers, not for a client like this one.
NOT_FOR_CLIENTS = frozenset(
    {
        ("GET", "/v1/device/{user_code}"),
        ("POST", "/v1/device/{user_code}/reject"),
    }
)


@dataclass(frozen=True)
class Change:
    method: str
    path: str
    kind: str
    what: str
    # The request field a now-required value belongs to, if that is the change.
    requires: str | None = None
    where: str | None = None  # "body" or "query"

    @property
    def route(self) -> str:
        return f"{self.method} {self.path}"


@dataclass
class Drift:
    no_command: list[tuple[str, str, str]] = field(default_factory=list)  # method, path, summary
    missing: list[tuple[str, str]] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)

    @property
    def incompatible(self) -> list[Change]:
        return [c for c in self.changes if c.kind == INCOMPATIBLE]

    @property
    def compatible(self) -> bool:
        return not self.incompatible

    def as_data(self) -> dict[str, Any]:
        def rows(kind: str) -> list[dict[str, str]]:
            return [
                {"method": c.method, "path": c.path, "change": c.what}
                for c in self.changes
                if c.kind == kind
            ]

        return {
            "compatible": self.compatible,
            "no_command": [
                {"method": m, "path": p, "summary": s} for m, p, s in sorted(self.no_command)
            ],
            "incompatible": rows(INCOMPATIBLE),
            "new": rows(NEW),
            "not_offered": [
                *({"method": m, "path": p, "change": "route"} for m, p in sorted(self.missing)),
                *rows(NOT_OFFERED),
            ],
        }


def _inputs(spec: Spec, method: str, path: str) -> dict[tuple[str, str], tuple[bool, dict]]:
    """Every value a request can carry: (where, name) -> (required, schema)."""
    found: dict[tuple[str, str], tuple[bool, dict]] = {}
    op = spec.operation(method, path) or {}
    for param in op.get("parameters") or []:
        if param.get("in") == "query":
            found[("query", param["name"])] = (
                bool(param.get("required")),
                spec._resolve(param.get("schema")),
            )
    schema = spec.body_schema(method, path) or {}
    required = set(schema.get("required") or [])
    for name, prop in (schema.get("properties") or {}).items():
        found[("body", name)] = (name in required, spec._resolve(prop))
    return found


def _enum(spec: Spec, schema: dict) -> list[Any]:
    if schema.get("type") == "array":
        schema = spec._resolve(schema.get("items"))
    return list(schema.get("enum") or [])


def _answer_fields(spec: Spec, method: str, path: str) -> set[str] | None:
    """Top-level fields of a successful JSON answer, if it is an object."""
    responses = (spec.operation(method, path) or {}).get("responses") or {}
    for status in ("200", "201", "202"):
        media = ((responses.get(status) or {}).get("content") or {}).get("application/json")
        if media:
            properties = spec._resolve(media.get("schema")).get("properties")
            return set(properties) if properties else None
    return None


def _listed(values: Any) -> str:
    return ", ".join(str(v) for v in values)


def operation_changes(
    live: Spec, baseline: Spec, method: str, path: str, *, answers: bool = False
) -> list[Change]:
    """Differences in one route that both descriptions have."""
    method = method.upper()
    if not (live.has(method, path) and baseline.has(method, path)):
        return []
    changes: list[Change] = []

    def add(kind: str, what: str, **more: Any) -> None:
        changes.append(Change(method, path, kind, what, **more))

    now, then = _inputs(live, method, path), _inputs(baseline, method, path)
    for (where, name), (required, schema) in now.items():
        if (where, name) not in then:
            if required:
                add(INCOMPATIBLE, f"now requires '{name}'", requires=name, where=where)
            else:
                thing = "field" if where == "body" else "parameter"
                add(NEW, f"new optional {thing}: {name}")
            continue
        was_required, was = then[(where, name)]
        if required and not was_required:
            add(
                INCOMPATIBLE,
                f"now requires '{name}' (it was optional)",
                requires=name,
                where=where,
            )
        if schema.get("type") and was.get("type") and schema["type"] != was["type"]:
            add(INCOMPATIBLE, f"'{name}' is now {schema['type']} (it was {was['type']})")
        allowed, was_allowed = _enum(live, schema), _enum(baseline, was)
        if allowed and was_allowed:
            gained = [v for v in allowed if v not in was_allowed]
            lost = [v for v in was_allowed if v not in allowed]
            if gained:
                add(NEW, f"'{name}' also accepts: {_listed(gained)}")
            if lost:
                add(NOT_OFFERED, f"'{name}' does not accept: {_listed(lost)}")
    gone = sorted(name for (where, name) in then if (where, name) not in now)
    if gone:
        add(NOT_OFFERED, f"does not accept: {_listed(gone)}")

    if answers:
        got, had = _answer_fields(live, method, path), _answer_fields(baseline, method, path)
        if got is not None and had is not None:
            if got - had:
                add(NEW, f"answer adds: {_listed(sorted(got - had))}")
            if had - got:
                add(NOT_OFFERED, f"answer lacks: {_listed(sorted(had - got))}")
    return changes


def compare(live: Spec, baseline: Spec) -> Drift:
    """Everything that differs between a library and the baseline."""
    drift = Drift()
    ours = {(o.method, o.path) for o in baseline.operations()}
    theirs = {(o.method, o.path): o for o in live.operations()}
    for key, op in theirs.items():
        if key not in ours and key not in NOT_FOR_CLIENTS:
            drift.no_command.append((op.method, op.path, op.summary))
    for key in sorted(ours - NOT_FOR_CLIENTS, key=lambda k: (k[1], k[0])):
        if key not in theirs:
            drift.missing.append(key)
        else:
            drift.changes.extend(operation_changes(live, baseline, *key, answers=True))
    return drift


def explain(changes: list[Change], method: str, path: str, *, sent: bool = True) -> tuple[str, str]:
    """The message and hint for a route that no longer matches what msalib does."""
    lines = [
        f"This library's {method.upper()} {path} has changed since this version of msalib "
        "was written:"
    ]
    for change in changes:
        suffix = ", which msalib does not send" if change.requires and not sent else ""
        lines.append(f"  - {change.what}{suffix}")
    how = "--param key=value" if method.upper() in ("GET", "DELETE") else "--data '{...}'"
    hint = (
        f"Update msalib, or call the route directly with: msalib api {method.upper()} {path} {how}"
    )
    return "\n".join(lines), hint
