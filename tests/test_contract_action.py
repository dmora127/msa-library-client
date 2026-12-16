"""The report the contract-check action writes for a library's CI."""

from __future__ import annotations

import importlib.util
import json

import pytest

from .conftest import ROOT

_spec = importlib.util.spec_from_file_location(
    "contract_report", ROOT / ".github" / "actions" / "contract-check" / "report.py"
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

BREAK = {"method": "POST", "path": "/v1/uploads/request", "change": "now requires 'project'"}
ROUTE = {"method": "GET", "path": "/v1/admin/quotas", "summary": "List Quotas"}


def data(**over) -> dict:
    return {
        "compatible": True,
        "no_command": [],
        "incompatible": [],
        "new": [],
        "not_offered": [],
        **over,
    }


@pytest.fixture
def action(tmp_path, monkeypatch, capsys):
    """Run the report as the action does; returns (exit code, stdout, summary, outputs)."""
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))

    def go(content, *, fail: str | None = None, stderr: str | None = None):
        for name in ("summary.md", "outputs"):
            (tmp_path / name).write_text("")
        if fail is None:
            monkeypatch.delenv("FAIL_ON_INCOMPATIBLE", raising=False)
        else:
            monkeypatch.setenv("FAIL_ON_INCOMPATIBLE", fail)
        path = tmp_path / "report.json"
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(content if isinstance(content, str) else json.dumps(content))
        args = ["report.py", str(path)]
        if stderr is not None:
            (tmp_path / "err.txt").write_text(stderr)
            args.append(str(tmp_path / "err.txt"))
        code = report.main(args)
        outputs = dict(
            line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines()
        )
        return code, capsys.readouterr().out, (tmp_path / "summary.md").read_text(), outputs

    return go


def test_a_compatible_api_passes_quietly(action):
    code, out, summary, outputs = action(data())
    assert code == 0 and "::" not in out
    assert "Nothing the msalib client relies on has changed incompatibly." in summary
    assert outputs["compatible"] == "true" and outputs["incompatible"] == "0"
    assert outputs["without-command"] == "0" and outputs["report"].endswith("report.json")


def test_additions_are_noted_but_not_a_problem(action):
    new = [{"method": "POST", "path": "/v1/query", "change": "new optional field: species"}]
    code, out, summary, outputs = action(data(no_command=[ROUTE, ROUTE], new=new))
    assert code == 0 and outputs["compatible"] == "true" and outputs["without-command"] == "2"
    assert out.splitlines()[0].startswith("::notice title=msalib contract::2 routes the msalib")
    assert "- `GET /v1/admin/quotas` List Quotas" in summary
    assert "- `POST /v1/query`: new optional field: species" in summary


def test_a_breaking_change_is_a_warning_by_default(action):
    code, out, summary, outputs = action(data(compatible=False, incompatible=[BREAK]))
    assert code == 0
    assert out.splitlines()[0] == (
        "::warning title=msalib contract::POST /v1/uploads/request now requires 'project'; "
        "the msalib client cannot work with this"
    )
    assert "**1 change(s) the msalib client cannot work with.** Advisory" in summary
    assert "- `POST /v1/uploads/request`: now requires 'project'" in summary
    assert outputs["compatible"] == "false" and outputs["incompatible"] == "1"
    assert action(data(compatible=False, incompatible=[BREAK]), fail="false")[0] == 0


def test_a_breaking_change_fails_when_asked_to(action):
    code, out, summary, _ = action(data(compatible=False, incompatible=[BREAK]), fail="true")
    assert code == 1 and out.startswith("::error title=msalib contract::POST")
    assert "This check fails because of them." in summary
    assert action(data(), fail="true")[0] == 0


def test_a_check_that_did_not_run_is_always_an_error(action):
    for content in (None, "", "error: nope", {"unexpected": 1}):
        code, out, _, outputs = action(content, stderr="error: Cannot read x.json\nmore")
        assert code == 1 and outputs == {}
        assert out.strip() == (
            "::error title=msalib contract::The contract check could not run. "
            "error: Cannot read x.json more"
        )


def test_routes_the_api_lacks_are_listed(action):
    gone = [
        {"method": "GET", "path": "/v1/entries", "change": "route"},
        {"method": "POST", "path": "/v1/query", "change": "does not accept: molecule_type"},
    ]
    code, out, summary, outputs = action(data(not_offered=gone))
    assert code == 0 and outputs["compatible"] == "true"
    assert "::notice title=msalib contract::1 route the msalib client uses is not offered" in out
    assert "- `GET /v1/entries`" in summary and "molecule_type" not in summary
