from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from msalib import cli
from msalib.capabilities import Spec
from msalib.config import Config, Credentials, Library

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://library.test"

# Two generations of the library's API, kept as fixtures.
# "new" is the description the client was written against, shipped in the package.
SPEC_FILES = {
    "old": ROOT / "specs" / "prod.openapi.json",
    "new": ROOT / "src" / "msalib" / "baseline.openapi.json",
}


def load_spec_doc(generation: str) -> dict:
    return json.loads(SPEC_FILES[generation].read_text())


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Keep every test away from the real configuration, cache and environment."""
    monkeypatch.setenv("MSALIB_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("MSALIB_CACHE_DIR", str(tmp_path / "cache"))
    for name in (
        "URL",
        "LIBRARY",
        "TOKEN",
        "TOKEN_FILE",
        "API_KEY",
        "ADMIN_KEY",
        "INSECURE",
        "CA_BUNDLE",
        "CONDOR_SERVICE",
        "PELICAN",
        "NO_TLS_WARNING",
    ):
        monkeypatch.delenv(f"MSALIB_{name}", raising=False)
    monkeypatch.delenv("_CONDOR_CREDS", raising=False)
    return tmp_path


@pytest.fixture
def old_spec() -> Spec:
    return Spec(load_spec_doc("old"), origin=BASE)


@pytest.fixture
def new_spec() -> Spec:
    return Spec(load_spec_doc("new"), origin=BASE)


@pytest.fixture
def mock_api():
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


@pytest.fixture
def library(mock_api):
    """Save a configured library whose API is one of the fixture generations."""

    def make(
        generation: str = "new",
        *,
        api_key: str | None = None,
        token: str | None = None,
        admin_key: str | None = None,
        name: str = "lib",
    ) -> respx.Router:
        mock_api.get("/openapi.json").mock(
            return_value=httpx.Response(200, json=load_spec_doc(generation))
        )
        config = Config(default=name, libraries={name: Library(name=name, url=BASE)})
        config.save()
        credentials = Credentials()
        for key, value in (("api_key", api_key), ("token", token), ("admin_key", admin_key)):
            if value:
                credentials.set(name, key, value)
        credentials.save()
        return mock_api

    return make


@pytest.fixture
def run(capsys):
    """Run the CLI in-process; returns (exit code, stdout, stderr)."""

    def invoke(*argv: str) -> tuple[int, str, str]:
        code = cli.run([str(a) for a in argv])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return invoke
