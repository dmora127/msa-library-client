"""The status block shown on the repository page."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime
from xml.dom import minidom

from .conftest import ROOT

_spec = importlib.util.spec_from_file_location(
    "status_script", ROOT / ".github" / "scripts" / "status.py"
)
status = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(status)

ROUTE = {"method": "GET", "path": "/v1/stats", "summary": "Stats"}


def listing(covered: int, uncovered: int = 0) -> list[dict]:
    return [{**ROUTE, "command": True}] * covered + [{**ROUTE, "command": False}] * uncovered


def check(**over) -> dict:
    return {
        "compatible": True,
        "no_command": [],
        "incompatible": [],
        "new": [],
        "not_offered": [],
        **over,
    }


def test_a_library_that_matches_is_compatible():
    lib = status.summarize("dev", check(), listing(46, uncovered=2))
    # the two uncovered routes are not for clients, so they do not count
    assert (lib["level"], lib["state"]) == (status.OK, "compatible")
    assert (lib["routes_with_command"], lib["routes"]) == (46, 46)


def test_an_older_library_is_compatible_and_says_what_it_lacks():
    missing = [{"method": "GET", "path": "/v1/entries", "change": "route"}]
    fields = [{"method": "POST", "path": "/v1/query", "change": "does not accept: molecule_type"}]
    lib = status.summarize("prod", check(not_offered=missing + fields), listing(27))
    assert lib["level"] == status.OK and lib["routes_not_offered"] == ["GET /v1/entries"]


def test_routes_without_a_command_need_attention_but_are_compatible():
    new = [{"method": m, "path": "/v1/admin/quotas", "summary": "s"} for m in ("GET", "POST")]
    lib = status.summarize("dev", check(no_command=new), listing(46, uncovered=2))
    assert (lib["level"], lib["state"]) == (status.ATTENTION, "2 routes without a command")
    assert (lib["routes_with_command"], lib["routes"]) == (46, 48)
    assert status.summarize("dev", check(no_command=new[:1]), listing(1))["state"] == (
        "1 route without a command"
    )


def test_an_incompatible_change_is_trouble():
    change = [{"method": "POST", "path": "/v1/uploads/request", "change": "now requires 'project'"}]
    lib = status.summarize("dev", check(compatible=False, incompatible=change), listing(46))
    assert (lib["level"], lib["state"]) == (status.BROKEN, "incompatible")
    assert lib["incompatible"] == ["POST /v1/uploads/request: now requires 'project'"]


def test_a_library_that_gave_no_answer_is_unreachable_and_one_without_an_address_is_not():
    assert status.summarize("dev", None, None)["state"] == "unreachable"
    assert status.summarize("dev", check(), None)["level"] == status.BROKEN
    skipped = status.summarize("dev", None, None, configured=False)
    assert (skipped["level"], skipped["state"]) == (status.UNKNOWN, "not configured")


def example(tmp_path, **files) -> dict:
    for name, content in files.items():
        (tmp_path / name).write_text(json.dumps(content))
    return status.build(
        tmp_path, ["prod", "dev", "next"], now=datetime(2026, 12, 16, 13, 17, tzinfo=UTC)
    )


def test_everything_is_rendered_and_well_formed(tmp_path):
    change = [{"method": "POST", "path": "/v1/a<b>&c", "change": "now requires 'x'"}]
    new = [{"method": "GET", "path": "/v1/admin/quotas", "summary": "s"}]
    built = example(
        tmp_path,
        **{
            "prod.check.json": check(),
            "prod.list.json": listing(27),
            "dev.check.json": check(compatible=False, incompatible=change, no_command=new),
            "dev.list.json": listing(46),
        },
    )
    assert [lib["state"] for lib in built["libraries"]] == [
        "compatible",
        "incompatible",
        "unreachable",
    ]
    assert built["version"] and built["pythons"] == ["3.11", "3.12", "3.13"]
    assert status.in_trouble(built) == ["dev", "next"]

    out = tmp_path / "out"
    status.write(built, out)
    assert sorted(p.name for p in out.iterdir()) == [
        "badge-dev.svg", "badge-next.svg", "badge-prod.svg", "badge-python.svg",
        "badge-version.svg", "status.json", "status.md", "table-dark.svg", "table-light.svg",
    ]  # fmt: skip
    for svg in out.glob("*.svg"):
        minidom.parse(str(svg))
    assert "incompatible" in (out / "badge-dev.svg").read_text()
    assert status.BADGE_COLORS[status.BROKEN] in (out / "badge-dev.svg").read_text()
    for theme in ("light", "dark"):
        text = (out / f"table-{theme}.svg").read_text()
        assert "27 / 27" in text and "46 / 47" in text and "✗ no" in text and "2026-12-16" in text
    report = (out / "status.md").read_text()
    assert "| prod | ✓ yes | 27 / 27 | none | 2026-12-16 |" in report
    assert "- `POST /v1/a<b>&c: now requires 'x'`" in report
    assert "- `GET /v1/admin/quotas`" in report and "## next: unreachable" in report
    assert json.loads((out / "status.json").read_text()) == built


def test_the_verdict_fails_only_for_trouble(tmp_path):
    fine = example(
        tmp_path,
        **{
            f"{n}.{k}.json": v
            for n in ("prod", "dev", "next")
            for k, v in (("check", check()), ("list", listing(3)))
        },
    )
    path = tmp_path / "status.json"
    path.write_text(json.dumps(fine))
    assert status.main(["--verdict", str(path)]) == 0
    fine["libraries"][0].update(level=status.BROKEN, state="unreachable")
    path.write_text(json.dumps(fine))
    assert status.main(["--verdict", str(path)]) == 1
    fine["libraries"][0].update(level=status.ATTENTION)
    path.write_text(json.dumps(fine))
    assert status.main(["--verdict", str(path)]) == 0


def test_special_characters_are_escaped_in_badges():
    minidom.parseString(status.badge("a<b", 'c&"d"', "#000"))
