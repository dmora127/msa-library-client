"""What a library offers, read from its own ``openapi.json``.

The spec decides which commands are available, which request fields may be
sent, and which kinds of credential the library accepts.
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from msalib.config import cache_dir
from msalib.errors import NotSupported, UsageError

SPEC_TTL_SECONDS = 3600
HTTP_METHODS = ("get", "post", "put", "patch", "delete")
# Request fields whose command-line option is not simply the field name.
FLAG_NAMES = {"artifact_types": "--artifact", "artifact_type": "--artifact", "q": "--search"}


@dataclass(frozen=True)
class Operation:
    method: str
    path: str
    summary: str
    tags: tuple[str, ...]


class Spec:
    def __init__(self, doc: dict[str, Any], *, origin: str = ""):
        if not isinstance(doc, dict) or not isinstance(doc.get("paths"), dict):
            raise ValueError("not an OpenAPI document (no 'paths')")
        self.doc = doc
        self.origin = origin

    # -- operations -----------------------------------------------------------
    def operation(self, method: str, path: str) -> dict[str, Any] | None:
        op = (self.doc["paths"].get(path) or {}).get(method.lower())
        return op if isinstance(op, dict) else None

    def has(self, method: str, path: str) -> bool:
        return self.operation(method, path) is not None

    def require(self, method: str, path: str) -> dict[str, Any]:
        op = self.operation(method, path)
        if op is None:
            where = f" ({self.origin})" if self.origin else ""
            raise NotSupported(
                f"{method.upper()} {path} is not supported by this library{where}.",
                hint="See what it offers with: msalib api --list",
            )
        return op

    def operations(self) -> list[Operation]:
        found = []
        for path, item in self.doc["paths"].items():
            for method in HTTP_METHODS:
                op = item.get(method) if isinstance(item, dict) else None
                if isinstance(op, dict):
                    found.append(
                        Operation(
                            method.upper(),
                            path,
                            str(op.get("summary") or ""),
                            tuple(op.get("tags") or ()),
                        )
                    )
        return found

    @property
    def title(self) -> str:
        info = self.doc.get("info") or {}
        return f"{info.get('title', 'unknown')} {info.get('version', '')}".strip()

    # -- authentication -------------------------------------------------------
    @property
    def _schemes(self) -> dict[str, dict[str, Any]]:
        return (self.doc.get("components") or {}).get("securitySchemes") or {}

    @property
    def bearer_scheme(self) -> str | None:
        """Name of the HTTP bearer scheme, if the library accepts bearer tokens."""
        for name, scheme in self._schemes.items():
            if scheme.get("type") == "http" and str(scheme.get("scheme", "")).lower() == "bearer":
                return name
        return None

    @property
    def api_key_scheme(self) -> str | None:
        for name, scheme in self._schemes.items():
            if scheme.get("type") == "apiKey" and scheme.get("in") == "header":
                return name
        return None

    @property
    def api_key_header(self) -> str | None:
        name = self.api_key_scheme
        return self._schemes[name].get("name") if name else None

    def scheme_description(self, name: str | None) -> str:
        return str(self._schemes.get(name or "", {}).get("description") or "")

    def declared_security(self, method: str, path: str) -> set[str] | None:
        """Scheme names an operation lists, or None if it declares none."""
        op = self.operation(method, path) or {}
        requirements = op.get("security", self.doc.get("security"))
        if not requirements:
            return None
        return {name for requirement in requirements for name in requirement}

    def accepts(self, method: str, path: str, scheme: str | None) -> bool:
        """Whether a credential of `scheme` may be sent to this operation."""
        if scheme is None:
            return False
        declared = self.declared_security(method, path)
        return True if declared is None else scheme in declared

    # -- request contracts ----------------------------------------------------
    def _resolve(self, schema: dict[str, Any] | None) -> dict[str, Any]:
        """Follow $ref and unwrap 'X | null' to the underlying schema."""
        seen = 0
        while isinstance(schema, dict) and seen < 20:
            seen += 1
            if "$ref" in schema:
                node: Any = self.doc
                for part in schema["$ref"].lstrip("#/").split("/"):
                    node = node.get(part, {}) if isinstance(node, dict) else {}
                schema = node
                continue
            options = schema.get("anyOf") or schema.get("oneOf")
            if options:
                real = [o for o in options if o.get("type") != "null"]
                if len(real) == 1:
                    schema = real[0]
                    continue
            break
        return schema if isinstance(schema, dict) else {}

    def body_schema(self, method: str, path: str) -> dict[str, Any] | None:
        op = self.operation(method, path) or {}
        content = (op.get("requestBody") or {}).get("content") or {}
        media = content.get("application/json")
        if not media:
            return None
        return self._resolve(media.get("schema"))

    def body_fields(self, method: str, path: str) -> set[str]:
        return set((self.body_schema(method, path) or {}).get("properties") or {})

    def query_params(self, method: str, path: str) -> set[str]:
        op = self.operation(method, path) or {}
        return {p["name"] for p in op.get("parameters") or [] if p.get("in") == "query"}

    def supports_field(self, method: str, path: str, name: str) -> bool:
        return name in self.body_fields(method, path)

    def prepare_body(
        self, method: str, path: str, values: dict[str, Any], explicit: set[str] | None = None
    ) -> dict[str, Any]:
        """Shape a request body to what this library's schema accepts.

        None values are dropped. A field the schema does not know is dropped
        silently unless the user asked for it by name (`explicit`), in which
        case sending the request would not do what they asked, so it is refused.
        """
        explicit = explicit or set()
        schema = self.body_schema(method, path)
        body = {k: v for k, v in values.items() if v is not None}
        if schema is None or not schema.get("properties"):
            return body
        properties = schema["properties"]
        shaped: dict[str, Any] = {}
        for key, value in body.items():
            if key not in properties:
                if key in explicit:
                    raise NotSupported(
                        f"This library does not accept '{key}' on {method.upper()} {path}.",
                        hint="It runs an API version that predates that option.",
                    )
                continue
            self._check_enum(key, value, self._resolve(properties[key]))
            shaped[key] = value
        missing = [k for k in schema.get("required") or [] if k not in shaped]
        if missing:
            raise UsageError(f"Missing required value(s): {', '.join(missing)}")
        return shaped

    def filter_params(
        self, method: str, path: str, values: dict[str, Any], explicit: set[str] | None = None
    ) -> dict[str, Any]:
        explicit = explicit or set()
        declared = {
            p["name"]: self._resolve(p.get("schema"))
            for p in (self.operation(method, path) or {}).get("parameters") or []
            if p.get("in") == "query"
        }
        known = set(declared)
        params = {}
        for key, value in values.items():
            if value is None:
                continue
            if key not in known:
                if key in explicit:
                    raise NotSupported(
                        f"This library does not accept '{key}' on {method.upper()} {path}."
                    )
                continue
            self._check_enum(key, value, declared[key])
            params[key] = str(value).lower() if isinstance(value, bool) else value
        return params

    def _check_enum(self, key: str, value: Any, schema: dict[str, Any]) -> None:
        allowed = schema.get("enum")
        if allowed and value not in allowed:
            flag = FLAG_NAMES.get(key, "--" + key.replace("_", "-"))
            options = ", ".join(str(a) for a in allowed[:-1]) + f" or {allowed[-1]}"
            raise UsageError(f"'{value}' is not valid for {flag}. Use {options}.")
        if schema.get("type") == "array" and isinstance(value, list):
            item_schema = self._resolve(schema.get("items"))
            for item in value:
                self._check_enum(key, item, item_schema)


@functools.cache
def baseline() -> Spec:
    """The API description this version of msalib was written against.

    Only ever compared with what a library serves; never used in its place.
    """
    path = Path(__file__).with_name("baseline.openapi.json")
    return Spec(json.loads(path.read_text()), origin="msalib")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def _cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.encode()).hexdigest()[:20]
    return cache_dir() / "specs" / f"{digest}.json"


def read_cached(url: str, *, max_age: float | None = SPEC_TTL_SECONDS) -> Spec | None:
    path = _cache_path(url)
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if payload.get("url") != url:
        return None
    if max_age is not None and time.time() - float(payload.get("fetched_at", 0)) > max_age:
        return None
    try:
        return Spec(payload["spec"], origin=url)
    except (KeyError, ValueError):
        return None


def write_cache(url: str, doc: dict[str, Any]) -> None:
    path = _cache_path(url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": url, "fetched_at": time.time(), "spec": doc}))
        tmp.replace(path)
    except OSError:
        pass  # the cache is an optimization only


def drop_cache(url: str) -> None:
    _cache_path(url).unlink(missing_ok=True)
