"""Object transfer through the `pelican` command-line client."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from msalib.errors import PelicanError

OBJECT_SCHEMES = ("osdf://", "pelican://")


def is_object_uri(value: str) -> bool:
    return value.startswith(OBJECT_SCHEMES)


def binary() -> str:
    name = os.environ.get("MSALIB_PELICAN") or "pelican"
    found = shutil.which(name)
    if not found:
        raise PelicanError(
            f"The '{name}' command was not found.",
            hint="Install the Pelican client (https://docs.pelicanplatform.org/install) "
            "or point MSALIB_PELICAN at it.",
        )
    return found


def _run(args: list[str], timeout: float) -> None:
    try:
        done = subprocess.run(
            [binary(), *args], capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise PelicanError(f"pelican {' '.join(args[:2])} timed out after {timeout:.0f}s") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip().splitlines()
        tail = " | ".join(detail[-3:]) if detail else f"exit status {done.returncode}"
        raise PelicanError(f"pelican {' '.join(args[:2])} failed: {tail}")


def get(
    uri: str, dest: str | Path, *, token_file: str | Path | None = None, timeout: float = 900
) -> None:
    args = ["object", "get", uri, str(dest)]
    if token_file:
        args += ["--token", str(token_file)]
    _run(args, timeout)


def put(src: str | Path, uri: str, *, token_file: str | Path, timeout: float = 900) -> None:
    _run(["object", "put", str(src), uri, "--token", str(token_file)], timeout)
