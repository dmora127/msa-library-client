"""Saved libraries, stored credentials, and per-invocation settings.

Nothing about a particular server is built in. A library is added with
``msalib configure <URL>`` and everything else is read from that library's
``openapi.json``.

Precedence for every value: command-line flag, then environment, then the
saved library, then the default.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from msalib.errors import ConfigError

ENV_PREFIX = "MSALIB_"


def config_dir() -> Path:
    override = os.environ.get("MSALIB_CONFIG_DIR")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "msalib"


def cache_dir() -> Path:
    override = os.environ.get("MSALIB_CACHE_DIR")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "msalib"


def normalize_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "https://" + url
    url = url.rstrip("/")
    if url.endswith("/openapi.json"):
        url = url[: -len("/openapi.json")]
    return url


def default_name(url: str) -> str:
    host = re.sub(r"^https?://", "", url).split("/")[0]
    return re.sub(r"[^A-Za-z0-9_.-]", "-", host)


# ---------------------------------------------------------------------------
# A minimal TOML writer: tables of strings / booleans / integers only.
# ---------------------------------------------------------------------------


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml_value(key)


def dump_toml(top: dict[str, object], tables: dict[str, dict[str, dict[str, object]]]) -> str:
    lines = [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in top.items() if v is not None]
    for group, members in tables.items():
        for name, values in members.items():
            lines.append("")
            lines.append(f"[{_toml_key(group)}.{_toml_key(name)}]")
            lines.extend(
                f"{_toml_key(k)} = {_toml_value(v)}" for k, v in values.items() if v is not None
            )
    return "\n".join(lines) + "\n"


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Saved libraries
# ---------------------------------------------------------------------------


@dataclass
class Library:
    name: str
    url: str
    insecure: bool = False
    ca_bundle: str | None = None
    condor_service: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "url": self.url,
            "insecure": self.insecure or None,
            "ca_bundle": self.ca_bundle,
            "condor_service": self.condor_service,
        }


@dataclass
class Config:
    default: str | None = None
    libraries: dict[str, Library] = field(default_factory=dict)

    @staticmethod
    def path() -> Path:
        return config_dir() / "config.toml"

    @classmethod
    def load(cls) -> Config:
        path = cls.path()
        if not path.exists():
            return cls()
        try:
            data = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Cannot read {path}: {exc}") from exc
        libraries = {}
        for name, raw in (data.get("libraries") or {}).items():
            if not isinstance(raw, dict) or not raw.get("url"):
                continue
            libraries[name] = Library(
                name=name,
                url=normalize_url(str(raw["url"])),
                insecure=bool(raw.get("insecure", False)),
                ca_bundle=raw.get("ca_bundle"),
                condor_service=raw.get("condor_service"),
            )
        return cls(default=data.get("default"), libraries=libraries)

    def save(self) -> None:
        text = dump_toml(
            {"default": self.default},
            {"libraries": {n: lib.to_dict() for n, lib in self.libraries.items()}},
        )
        _write_private(self.path(), text)

    def by_url(self, url: str) -> Library | None:
        return next((lib for lib in self.libraries.values() if lib.url == url), None)


# ---------------------------------------------------------------------------
# Stored credentials (one private file, keyed by library name)
# ---------------------------------------------------------------------------

CREDENTIAL_KEYS = ("api_key", "admin_key", "token")


@dataclass
class Credentials:
    entries: dict[str, dict[str, str]] = field(default_factory=dict)

    @staticmethod
    def path() -> Path:
        return config_dir() / "credentials.toml"

    @classmethod
    def load(cls) -> Credentials:
        path = cls.path()
        if not path.exists():
            return cls()
        try:
            data = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Cannot read {path}: {exc}") from exc
        entries = {
            name: {k: str(v) for k, v in raw.items() if k in CREDENTIAL_KEYS}
            for name, raw in (data.get("libraries") or {}).items()
            if isinstance(raw, dict)
        }
        return cls(entries=entries)

    def save(self) -> None:
        tables = {"libraries": {n: dict(v) for n, v in self.entries.items() if v}}
        _write_private(self.path(), dump_toml({}, tables))

    def get(self, library: str | None, key: str) -> str | None:
        if library is None:
            return None
        return self.entries.get(library, {}).get(key)

    def set(self, library: str, key: str, value: str | None) -> None:
        entry = self.entries.setdefault(library, {})
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value


# ---------------------------------------------------------------------------
# Per-invocation options and their resolution
# ---------------------------------------------------------------------------


@dataclass
class GlobalOptions:
    library: str | None = None
    url: str | None = None
    api_key: str | None = None
    token: str | None = None
    token_file: Path | None = None
    insecure: bool = False
    ca_bundle: Path | None = None
    output: str | None = None  # table, pretty, csv, tsv or json; None picks by terminal
    verbose: bool = False
    quiet: bool = False
    device_login: bool | None = None  # None: only when run in a terminal
    refresh_spec: bool = False


@dataclass
class Settings:
    name: str | None  # saved library name; None for an ad-hoc --url
    url: str
    verify: bool | str = True
    api_key: str | None = None
    admin_key: str | None = None
    token: str | None = None
    token_source: str | None = None

    @property
    def label(self) -> str:
        return f"{self.name} ({self.url})" if self.name else self.url


def _env(name: str) -> str | None:
    value = os.environ.get(ENV_PREFIX + name)
    return value if value else None


def _read_token_file(path: Path | str) -> str:
    try:
        token = Path(path).read_text().strip()
    except OSError as exc:
        raise ConfigError(f"Cannot read token file {path}: {exc}") from exc
    if not token:
        raise ConfigError(f"Token file {path} is empty")
    return token


def _condor_token(service: str | None) -> str | None:
    """A job's token from $_CONDOR_CREDS/<service>.use.

    Only read when the service name is set explicitly: sending some other
    service's credential to the library would leak it.
    """
    creds = os.environ.get("_CONDOR_CREDS")
    if not creds or not service:
        return None
    path = Path(creds) / f"{service}.use"
    if not path.is_file():
        return None
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def resolve_library(opts: GlobalOptions, config: Config) -> tuple[Library | None, str]:
    """Which saved library (if any) and which base URL this invocation targets."""
    url = opts.url or _env("URL")
    name = opts.library or _env("LIBRARY")
    if url:
        url = normalize_url(url)
        return config.by_url(url), url
    name = name or config.default
    if name:
        library = config.libraries.get(name)
        if library is None:
            known = ", ".join(sorted(config.libraries)) or "none"
            raise ConfigError(f"No library named '{name}' is configured (configured: {known}).")
        return library, library.url
    if len(config.libraries) == 1:
        library = next(iter(config.libraries.values()))
        return library, library.url
    raise ConfigError(
        "No library is configured.",
        hint="Add one with: msalib configure <library-url>   (or pass --url / set MSALIB_URL)",
    )


def resolve_settings(
    opts: GlobalOptions, config: Config | None = None, credentials: Credentials | None = None
) -> Settings:
    config = config if config is not None else Config.load()
    credentials = credentials if credentials is not None else Credentials.load()
    library, url = resolve_library(opts, config)
    name = library.name if library else None

    verify: bool | str = True
    ca_bundle = (
        str(opts.ca_bundle)
        if opts.ca_bundle
        else _env("CA_BUNDLE") or (library.ca_bundle if library else None)
    )
    insecure = (
        opts.insecure
        or (_env("INSECURE") or "").lower() in ("1", "true", "yes")
        or bool(library and library.insecure and not ca_bundle)
    )
    if ca_bundle and not opts.insecure:
        if not Path(ca_bundle).is_file():
            raise ConfigError(f"CA bundle not found: {ca_bundle}")
        verify = ca_bundle
    elif insecure:
        verify = False

    token: str | None = None
    token_source: str | None = None
    service = _env("CONDOR_SERVICE") or (library.condor_service if library else None)
    candidates = (
        ("--token", lambda: opts.token),
        ("--token-file", lambda: _read_token_file(opts.token_file) if opts.token_file else None),
        ("MSALIB_TOKEN", lambda: _env("TOKEN")),
        (
            "MSALIB_TOKEN_FILE",
            lambda: _read_token_file(_env("TOKEN_FILE")) if _env("TOKEN_FILE") else None,
        ),
        ("$_CONDOR_CREDS", lambda: _condor_token(service)),
        ("stored login", lambda: credentials.get(name, "token")),
    )
    for source, getter in candidates:
        value = getter()
        if value:
            token, token_source = value.strip(), source
            break

    return Settings(
        name=name,
        url=url,
        verify=verify,
        api_key=opts.api_key or _env("API_KEY") or credentials.get(name, "api_key"),
        admin_key=_env("ADMIN_KEY") or credentials.get(name, "admin_key"),
        token=token,
        token_source=token_source,
    )
