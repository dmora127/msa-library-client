"""Noticing that a library's API is not the one this version was written for."""

from __future__ import annotations

import copy
import json

import httpx
import pytest

from msalib import drift
from msalib.capabilities import Spec, baseline

from .conftest import BASE, load_spec_doc
from .test_af3 import grant, job_dirs, objects  # noqa: F401 - objects is a fixture

SEQ = "MKTAYIAKQR"
UPLOAD = "/v1/uploads/request"


def changed_doc() -> dict:
    """The baseline, as a library that has since moved on."""
    doc = copy.deepcopy(load_spec_doc("new"))
    schemas = doc["components"]["schemas"]
    doc["paths"]["/v1/admin/quotas"] = {
        "get": {"summary": "List Quotas", "responses": {"200": {"description": "ok"}}},
        "post": {"summary": "Create Quota", "responses": {"201": {"description": "ok"}}},
    }
    schemas["QueryRequest"]["properties"]["species"] = {"type": "string"}
    schemas["UploadRequest"]["properties"]["project"] = {"type": "string"}
    schemas["UploadRequest"]["required"].append("project")
    doc["paths"]["/v1/entries"]["get"]["parameters"].append(
        {"name": "owner", "in": "query", "required": False, "schema": {"type": "string"}}
    )
    return doc


def additions_only_doc() -> dict:
    doc = changed_doc()
    upload = doc["components"]["schemas"]["UploadRequest"]
    upload["required"].remove("project")
    return doc


@pytest.fixture
def serve(library):
    """A configured library that serves the given API description."""

    def make(doc: dict, **credentials):
        api = library("new", **credentials)
        route = api.get("/openapi.json").mock(return_value=httpx.Response(200, json=doc))
        return api, route

    return make


def test_identical_descriptions_show_no_drift():
    found = drift.compare(Spec(load_spec_doc("new")), baseline())
    assert found.compatible and not (found.no_command or found.missing or found.changes)


def test_an_older_library_only_offers_less(old_spec):
    found = drift.compare(old_spec, baseline())
    assert found.compatible and not found.no_command
    assert ("GET", "/v1/entries") in found.missing
    assert {c.kind for c in found.changes} == {drift.NOT_OFFERED}
    query = [c.what for c in found.changes if c.path == "/v1/query"]
    assert any("molecule_type" in what for what in query)


def test_each_kind_of_change_is_classified():
    found = drift.compare(Spec(changed_doc()), baseline())
    assert [(m, p) for m, p, _ in sorted(found.no_command)] == [
        ("GET", "/v1/admin/quotas"),
        ("POST", "/v1/admin/quotas"),
    ]
    assert not found.missing
    by_kind = {(c.kind, c.route, c.what) for c in found.changes}
    assert by_kind == {
        (drift.INCOMPATIBLE, f"POST {UPLOAD}", "now requires 'project'"),
        (drift.NEW, "POST /v1/query", "new optional field: species"),
        (drift.NEW, "GET /v1/entries", "new optional parameter: owner"),
    }
    assert not found.compatible


def test_other_changes_are_classified():
    doc = copy.deepcopy(load_spec_doc("new"))
    upload = doc["components"]["schemas"]["UploadRequest"]
    optional = next(k for k in upload["properties"] if k not in upload["required"])
    upload["required"].append(optional)
    params = doc["paths"]["/v1/entries"]["get"]["parameters"]
    limit = next(p for p in params if p["name"] == "limit")
    limit["schema"] = {"type": "string"}
    state = doc["paths"]["/v1/admin/routes/downtime"]["get"]["parameters"][0]
    state["schema"] = {"enum": ["scheduled", "active", "paused"], "type": "string"}
    del doc["components"]["schemas"]["DowntimeList"]["properties"]["store"]
    whats = {c.what: c.kind for c in drift.compare(Spec(doc), baseline()).changes}
    assert whats == {
        f"now requires '{optional}' (it was optional)": drift.INCOMPATIBLE,
        "'limit' is now string (it was integer)": drift.INCOMPATIBLE,
        "'state' also accepts: paused": drift.NEW,
        "'state' does not accept: expired": drift.NOT_OFFERED,
        "answer lacks: store": drift.NOT_OFFERED,
    }


def test_a_command_stops_before_sending_what_the_library_now_rejects(serve, run, tmp_path):
    api, _ = serve(changed_doc(), token="t")
    request = api.post(UPLOAD).mock(return_value=grant(1))
    a3m = tmp_path / "x.a3m"
    a3m.write_text(f">q\n{SEQ}\n")
    code, out, err = run("upload", a3m, "--sequence", SEQ, "--db-version", "v1")
    assert code == 1 and out == "" and not request.called
    assert err.splitlines() == [
        f"error: This library's POST {UPLOAD} has changed since this version of msalib "
        "was written:",
        "  - now requires 'project', which msalib does not send",
        f"Update msalib, or call the route directly with: msalib api POST {UPLOAD} "
        "--data '{...}'",
    ]


def test_additions_do_not_get_in_the_way(serve, run):
    api, _ = serve(additions_only_doc())
    query = api.post("/v1/query").mock(
        return_value=httpx.Response(
            200, json={"results": [{"seq_hash": "a" * 64, "found": False, "hits": []}]}
        )
    )
    code, _, err = run("query", SEQ)
    assert code == 0 and query.called and "species" not in err
    code, _, err = run("query", SEQ, "--verbose")
    assert code == 0
    assert "POST /v1/query in this library: new optional field: species" in err


def test_a_rejection_on_a_changed_route_is_explained_after_a_fresh_look(serve, run):
    # The description cached an hour ago says nothing has changed ...
    api, spec_route = serve(load_spec_doc("new"))
    assert run("api", "--list")[0] == 0 and spec_route.call_count == 1
    # ... but the library has since made 'limit' text, and rejects the request.
    doc = copy.deepcopy(load_spec_doc("new"))
    params = doc["paths"]["/v1/entries"]["get"]["parameters"]
    next(p for p in params if p["name"] == "limit")["schema"] = {"type": "string"}
    spec_route.mock(return_value=httpx.Response(200, json=doc))
    api.get("/v1/entries").mock(
        return_value=httpx.Response(
            422, json={"detail": [{"loc": ["query", "limit"], "msg": "bad", "type": "x"}]}
        )
    )
    code, _, err = run("entries", "list")
    assert code == 1 and spec_route.call_count == 2
    assert "validation_error (HTTP 422)" in err
    assert "This library's GET /v1/entries has changed since this version of msalib" in err
    assert "  - 'limit' is now string (it was integer)" in err
    assert "msalib api GET /v1/entries --param key=value" in err


def test_a_rejection_on_an_unchanged_route_is_left_alone(serve, run):
    api, _ = serve(load_spec_doc("new"))
    api.get("/v1/entries").mock(
        return_value=httpx.Response(422, json={"detail": [{"loc": ["query", "q"], "msg": "bad"}]})
    )
    code, _, err = run("entries", "list")
    assert code == 1 and "has changed" not in err and "Update msalib" not in err


def test_an_older_library_is_never_called_drifted(library, run):
    api = library("old", api_key="k")
    api.post("/v1/query").mock(return_value=httpx.Response(422, json={"detail": "bad"}))
    code, _, err = run("query", SEQ)
    assert code == 1 and "has changed" not in err


def test_a_route_that_went_away_is_named(serve, run):
    api, spec_route = serve(load_spec_doc("new"))
    assert run("api", "--list")[0] == 0
    doc = copy.deepcopy(load_spec_doc("new"))
    del doc["paths"]["/v1/entries"]
    spec_route.mock(return_value=httpx.Response(200, json=doc))
    api.get("/v1/entries").mock(return_value=httpx.Response(404, json={"detail": "Not Found"}))
    code, _, err = run("entries", "list")
    assert code == 1 and "This library no longer offers GET /v1/entries." in err


def test_the_direct_route_is_not_second_guessed(serve, run):
    api, _ = serve(changed_doc(), token="t")
    request = api.post(UPLOAD).mock(return_value=grant(1))
    code, _, _ = run("api", "POST", UPLOAD, "--data", '{"project": "p"}')
    assert code == 0 and request.called


def test_check_lists_what_differs(serve, run):
    serve(changed_doc())
    code, out, err = run("api", "--check", "--table")
    assert code == 1
    lines = out.splitlines()
    assert lines[0] == "Routes this library offers that msalib has no command for:"
    assert lines[1].split() == ["GET", "/v1/admin/quotas", "List", "Quotas"]
    changed = lines[lines.index("Routes msalib uses that have changed:") + 1 :]
    assert changed[0].split(maxsplit=2) == ["POST", UPLOAD, "now requires 'project'"]
    assert changed[1].split(maxsplit=2) == ["GET", "/v1/entries", "new optional parameter: owner"]
    assert lines[-2:] == [
        "Routes msalib uses that this library does not offer in full:",
        "  (none)",
    ]
    assert "1 change this version of msalib cannot work with." in err

    code, out, _ = run("api", "--check", "--json")
    data = json.loads(out)
    assert code == 1 and data["compatible"] is False
    assert data["incompatible"] == [
        {"method": "POST", "path": UPLOAD, "change": "now requires 'project'"}
    ]
    assert len(data["no_command"]) == 2 and len(data["new"]) == 2

    code, out, _ = run("api", "--check", "--tsv")
    assert code == 1 and f"incompatible\tPOST\t{UPLOAD}\tnow requires 'project'" in out


def test_check_passes_for_additions_and_for_older_libraries(serve, library, run, mock_api):
    serve(additions_only_doc())
    code, _, err = run("api", "--check")
    assert code == 0 and "Nothing this version of msalib relies on" in err
    serve(load_spec_doc("old"))
    code, out, _ = run("api", "--check", "--json")
    data = json.loads(out)
    assert code == 0 and data["compatible"] and not data["no_command"]
    assert {"method": "GET", "path": "/v1/entries", "change": "route"} in data["not_offered"]


def test_check_always_reads_the_description_again(serve, run):
    _, spec_route = serve(load_spec_doc("new"))
    assert run("api", "--check")[0] == 0 and run("api", "--check")[0] == 0
    assert spec_route.call_count == 2


def test_list_says_which_routes_have_a_command(serve, run):
    serve(changed_doc())
    rows = {
        (r["method"], r["path"]): r["command"]
        for r in json.loads(run("api", "--list", "--json")[1])
    }
    assert rows[("GET", "/v1/entries")] is True
    assert rows[("GET", "/v1/admin/quotas")] is False
    assert rows[("GET", "/v1/device/{user_code}")] is False


def test_job_commands_stay_best_effort_on_a_changed_route(serve, run, objects, tmp_path):  # noqa: F811
    inputs, outputs = job_dirs(tmp_path)
    api, _ = serve(changed_doc(), token="t")
    request = api.post(UPLOAD).mock(return_value=grant(1))
    args = (
        "af3", "upload", "--af-input-dir", inputs, "--af-output-dir", outputs,
        "--db-version", "v1", "--work-dir", tmp_path / "w",
    )  # fmt: skip
    code, _, err = run(*args)
    assert code == 0 and not request.called
    assert "now requires 'project', which msalib does not send" in err
    assert run(*args, "--strict")[0] == 1


def test_the_baseline_is_what_the_tests_call_new():
    assert baseline().doc == load_spec_doc("new") and BASE


# ---------------------------------------------------------------------------
# checking a description from a file, as a library's CI does
# ---------------------------------------------------------------------------
@pytest.fixture
def nothing_configured(mock_api):
    """No saved library and no reachable server: any request would fail the test."""
    return mock_api


def test_check_reads_a_description_from_a_file(nothing_configured, run, tmp_path):
    same, changed = tmp_path / "same.json", tmp_path / "changed.json"
    same.write_text(json.dumps(load_spec_doc("new")))
    changed.write_text(json.dumps(changed_doc()))

    code, out, err = run("api", "--check", "--spec", same, "--table")
    assert code == 0 and "Nothing this version of msalib relies on" in err
    assert out.count("(none)") == 3

    code, out, _ = run("api", "--check", "--spec", changed, "--json")
    data = json.loads(out)
    assert code == 1 and data["compatible"] is False
    assert data["incompatible"] == [
        {"method": "POST", "path": UPLOAD, "change": "now requires 'project'"}
    ]
    assert len(data["no_command"]) == 2
    assert not nothing_configured.calls


def test_check_reads_a_description_from_stdin(nothing_configured, run, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(additions_only_doc())))
    code, out, _ = run("api", "--check", "--spec", "-", "--json")
    assert code == 0 and json.loads(out)["compatible"] is True


def test_a_file_that_cannot_be_checked_is_a_usage_mistake(nothing_configured, run, tmp_path):
    code, _, err = run("api", "--check", "--spec", tmp_path / "absent.json")
    assert code == 2 and "Cannot read" in err and "absent.json" in err
    text = tmp_path / "notes.json"
    text.write_text("not json")
    code, _, err = run("api", "--check", "--spec", text)
    assert code == 2 and "is not an OpenAPI description" in err
    text.write_text('{"hello": 1}')
    code, _, err = run("api", "--check", "--spec", text)
    assert code == 2 and "is not an OpenAPI description" in err
    code, _, err = run("api", "--spec", text)
    assert code == 2 and "--spec goes with --check" in err
