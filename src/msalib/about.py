"""What `msalib --version` reports: the facts a problem report needs.

Everything here is read locally. A fact that cannot be determined is
reported as "unknown" (or "not found"); none of this may ever fail a run.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

from msalib import __version__

DISTRIBUTION = "msa-library-client"
DEPENDENCIES = ("httpx", "typer", "rich")
UNKNOWN = "unknown"
CITE_URL = "https://doi.org/10.1145/3785462.3815874"
BIBTEX_URL = "https://github.com/dmora127/msa-library-client/blob/main/CITATION.bib"

PACKAGE = Path(__file__).resolve().parent


def _output(
    command: list[str],
    *,
    cwd: Path | None = None,
    timeout: float,
    env: dict[str, str] | None = None,
) -> str | None:
    try:
        done = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, **env} if env else None,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _checkout() -> Path | None:
    """The source tree this is running from, if it is a git checkout of this project."""
    root = PACKAGE.parent.parent
    if (root / ".git").exists() and (root / "pyproject.toml").is_file():
        return root
    return None


def _commit_from_checkout() -> tuple[str, bool] | None:
    root = _checkout()
    if root is None:
        return None
    head = _output(["git", "rev-parse", "HEAD"], cwd=root, timeout=2)
    if not head or not head.strip():
        return None
    changes = _output(["git", "status", "--porcelain"], cwd=root, timeout=2)
    return head.strip(), bool(changes and changes.strip())


def _commit_from_build() -> str | None:
    """The commit recorded when the package was built (see hatch_build.py)."""
    try:
        from msalib import _build
    except ImportError:
        return None
    return getattr(_build, "COMMIT", None) or None


def _commit_from_install() -> str | None:
    """The commit pip recorded for an install straight from a git URL."""
    try:
        text = metadata.distribution(DISTRIBUTION).read_text("direct_url.json")
        return json.loads(text or "{}").get("vcs_info", {}).get("commit_id") or None
    except (metadata.PackageNotFoundError, ValueError, AttributeError):
        return None


def commit() -> tuple[str, bool]:
    """(full commit hash or "unknown", whether the source has uncommitted changes)."""
    found = _commit_from_checkout()
    if found:
        return found
    return _commit_from_build() or _commit_from_install() or UNKNOWN, False


def pelican_version() -> str:
    binary = shutil.which(os.environ.get("MSALIB_PELICAN") or "pelican")
    if not binary:
        return "not found"
    text = _output([binary, "--version"], timeout=5)
    for line in (text or "").splitlines():
        name, _, value = line.partition(":")
        if name.strip().lower() == "version" and value.strip():
            return value.strip()
    return UNKNOWN


def system() -> str:
    machine = platform.machine() or UNKNOWN
    if platform.system() == "Darwin":
        release = platform.mac_ver()[0]
        if not release or release.startswith("10.16"):
            # Some Python builds are told "10.16" for every release since macOS 11.
            asked = _output(
                ["sw_vers", "-productVersion"], timeout=2, env={"SYSTEM_VERSION_COMPAT": "0"}
            )
            release = (asked or "").strip() or release or platform.release()
        return f"macOS {release} {machine}"
    return f"{platform.system() or UNKNOWN} {platform.release()} {machine}".replace("  ", " ")


def _dependency(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return UNKNOWN


def about() -> dict[str, Any]:
    revision, modified = commit()
    return {
        "msalib": __version__,
        "commit": revision,
        "modified": modified,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "pelican": pelican_version(),
        "platform": system(),
        "dependencies": {name: _dependency(name) for name in DEPENDENCIES},
        "cite": CITE_URL,
        "bibtex": BIBTEX_URL,
    }


def as_text(facts: dict[str, Any]) -> str:
    """One fact per line; the first line stays `msalib <version>` for scripts."""
    revision = facts["commit"] if facts["commit"] == UNKNOWN else facts["commit"][:12]
    rows = [
        ("commit", revision + (" (modified)" if facts["modified"] else "")),
        ("python", f"{facts['python']} ({facts['python_implementation']})"),
        ("pelican", facts["pelican"]),
        ("platform", facts["platform"]),
        *facts["dependencies"].items(),
        ("cite", facts["cite"]),
        ("bibtex", facts["bibtex"]),
    ]
    width = max(len(name) for name, _ in rows) + 3
    return "\n".join([f"msalib {facts['msalib']}", *(f"{n:<{width}}{v}" for n, v in rows)]) + "\n"
