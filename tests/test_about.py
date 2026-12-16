"""What `msalib --version` reports."""

from __future__ import annotations

import json
import stat
import sys
import types

import pytest

from msalib import __version__, about

from .conftest import ROOT

HASH = "131e0a38e1f11a528c4438f229d637802f9588d70e3cd1f5c317d10a742ea51d"
PELICAN_SAYS = "Version: 7.26.1\nBuild Date: 2026-09-01T17:15:06Z\nBuild Commit: 7e12c6\nBuilt By: goreleaser\n"


def fake_pelican(tmp_path, monkeypatch, body: str):
    script = tmp_path / "pelican-test"
    script.write_text(f"#!/bin/sh\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("MSALIB_PELICAN", str(script))


@pytest.fixture
def known(monkeypatch):
    """Pin the facts that depend on the machine running the tests."""
    monkeypatch.setattr(about, "commit", lambda: (HASH, False))
    monkeypatch.setattr(about, "pelican_version", lambda: "7.26.1")
    monkeypatch.setattr(about, "system", lambda: "Linux 6.8 x86_64")


def test_version_lists_one_fact_per_line(run, known, mock_api):
    code, out, err = run("--version")
    lines = out.splitlines()
    assert code == 0 and err == "" and lines[0] == f"msalib {__version__}"
    facts = dict(line.split(None, 1) for line in lines[1:])
    assert list(facts) == [
        "commit", "python", "pelican", "platform", "httpx", "typer", "rich", "cite", "bibtex",
    ]  # fmt: skip
    assert facts["commit"] == HASH[:12] and facts["pelican"] == "7.26.1"
    assert facts["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}.")
    assert facts["platform"] == "Linux 6.8 x86_64" and facts["httpx"][0].isdigit()
    assert facts["cite"] == "https://doi.org/10.1145/3785462.3815874"
    assert facts["bibtex"].endswith("/blob/main/CITATION.bib")
    assert not mock_api.calls  # nothing is looked up over the network


@pytest.mark.parametrize("flags", [("--json",), ("--format", "json"), ("--format=json",)])
def test_version_as_json(run, known, flags):
    code, out, _ = run("--version", *flags)
    data = json.loads(out)
    assert code == 0 and data["msalib"] == __version__ and data["commit"] == HASH
    assert data["modified"] is False and set(data["dependencies"]) == {"httpx", "typer", "rich"}
    assert run(*flags, "--version")[1] == out


def test_uncommitted_changes_and_an_unknown_commit_are_shown(run, known, monkeypatch):
    monkeypatch.setattr(about, "commit", lambda: (HASH, True))
    assert f"commit     {HASH[:12]} (modified)" in run("--version")[1]
    monkeypatch.setattr(about, "commit", lambda: (about.UNKNOWN, False))
    assert "commit     unknown\n" in run("--version")[1]


def test_commit_comes_from_the_checkout_first(monkeypatch):
    monkeypatch.setattr(about, "_commit_from_checkout", lambda: (HASH, True))
    monkeypatch.setattr(about, "_commit_from_build", lambda: "b" * 64)
    assert about.commit() == (HASH, True)


def test_commit_falls_back_to_the_build_stamp_then_the_install_record(monkeypatch):
    monkeypatch.setattr(about, "_commit_from_checkout", lambda: None)
    monkeypatch.setitem(sys.modules, "msalib._build", types.SimpleNamespace(COMMIT="b" * 64))
    assert about.commit() == ("b" * 64, False)

    monkeypatch.setitem(sys.modules, "msalib._build", None)  # as if it were not there
    record = types.SimpleNamespace(
        read_text=lambda name: json.dumps({"url": "x", "vcs_info": {"commit_id": "c" * 64}})
    )
    monkeypatch.setattr(about.metadata, "distribution", lambda name: record)
    assert about.commit() == ("c" * 64, False)

    monkeypatch.setattr(
        about.metadata, "distribution", lambda name: types.SimpleNamespace(read_text=lambda n: None)
    )
    assert about.commit() == (about.UNKNOWN, False)


def test_commit_is_read_from_a_real_checkout(tmp_path, monkeypatch):
    import subprocess

    repo = tmp_path / "repo"
    (repo / "src" / "msalib").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "one"], check=True)
    monkeypatch.setattr(about, "PACKAGE", repo / "src" / "msalib")
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert about.commit() == (head, False)
    (repo / "new.txt").write_text("x")
    assert about.commit() == (head, True)
    monkeypatch.setattr(about, "PACKAGE", tmp_path / "elsewhere" / "msalib")
    assert about._commit_from_checkout() is None


def test_pelican_version_is_read_from_the_binary(tmp_path, monkeypatch):
    fake_pelican(tmp_path, monkeypatch, f"printf '%s' '{PELICAN_SAYS}'")
    assert about.pelican_version() == "7.26.1"
    fake_pelican(tmp_path, monkeypatch, "exit 3")
    assert about.pelican_version() == about.UNKNOWN
    fake_pelican(tmp_path, monkeypatch, "echo something else")
    assert about.pelican_version() == about.UNKNOWN
    monkeypatch.setenv("MSALIB_PELICAN", str(tmp_path / "absent"))
    assert about.pelican_version() == "not found"


def test_a_pelican_that_hangs_is_not_waited_for(tmp_path, monkeypatch):
    fake_pelican(tmp_path, monkeypatch, "sleep 30")
    real = about._output
    monkeypatch.setattr(about, "_output", lambda cmd, **kw: real(cmd, **{**kw, "timeout": 0.2}))
    assert about.pelican_version() == about.UNKNOWN


def test_the_citation_files_match_what_is_printed():
    bib = (ROOT / "CITATION.bib").read_text()
    assert (
        about.CITE_URL in bib
        and "\r" not in bib
        and bib.startswith("@inbook{10.1145/3785462.3815874,")
    )
    assert about.BIBTEX_URL.endswith("CITATION.bib")
    cff = (ROOT / "CITATION.cff").read_text()
    assert 'doi: "10.1145/3785462.3815874"' in cff and "cff-version: 1.2.0" in cff
