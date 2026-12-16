"""The commands, run in-process against a mocked library."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from msalib import drift, pelican
from msalib.cli import hoist_global_options
from msalib.config import Config, Credentials
from msalib.hashing import sequence_hash, sha256_bytes

from .conftest import BASE, ROOT, load_spec_doc

SEQ = "MKTAYIAKQR"
HASH = sequence_hash(SEQ)
A3M = f">query\n{SEQ}\n>hit\nMKTAYIAKQK\n"


def hit(**over) -> dict:
    base = {
        "seq_hash": HASH,
        "source": "OSG-Generated",
        "osdf_uri": f"osdf:///store/{HASH}.a3m",
        "db_version": "v1",
        "a3m_sha256": sha256_bytes(A3M.encode()),
        "a3m_size_bytes": len(A3M),
        "n_sequences": 2,
        "species": "Homo sapiens",
    }
    return {**base, **over}


def found(*hits: dict) -> dict:
    return {"results": [{"seq_hash": HASH, "found": bool(hits), "hits": list(hits)}]}


def body_of(route) -> dict:
    return json.loads(route.calls.last.request.content)


@pytest.fixture
def fake_pelican(monkeypatch):
    """Stand in for the pelican client: downloads write A3M, uploads are recorded."""
    calls = {"get": [], "put": []}

    def get(uri, dest, *, token_file=None, timeout=900):
        calls["get"].append(uri)
        Path(dest).write_text(A3M)

    def put(src, uri, *, token_file, timeout=900):
        calls["put"].append((Path(src).read_bytes(), uri, Path(token_file).read_text()))

    monkeypatch.setattr(pelican, "get", get)
    monkeypatch.setattr(pelican, "put", put)
    return calls


# ---------------------------------------------------------------------------
# global options, configure, config, login
# ---------------------------------------------------------------------------


def test_global_options_may_follow_the_command():
    argv = ["query", "MK", "--json", "--library", "dev", "--url=https://x", "--", "--json"]
    assert hoist_global_options(argv) == [
        "--json", "--library", "dev", "--url=https://x", "query", "MK", "--", "--json",
    ]  # fmt: skip


def test_configure_learns_the_library_from_its_description(mock_api, run):
    mock_api.get("/openapi.json").mock(return_value=httpx.Response(200, json=load_spec_doc("old")))
    code, out, _ = run("configure", "library.test", "--name", "main", "--json")
    assert code == 0
    summary = json.loads(out)
    assert summary["accepts"] == ["API key (X-API-Key header)"]
    assert summary["features"]["entries"] is False and summary["features"]["query"] is True
    config = Config.load()
    assert config.default == "main" and config.libraries["main"].url == BASE

    mock_api.get("/openapi.json").mock(return_value=httpx.Response(200, json=load_spec_doc("new")))
    code, out, _ = run("configure", "--json")  # refresh the active library
    assert code == 0 and "bearer token" in json.loads(out)["accepts"]


def test_configure_stops_on_an_untrusted_certificate(mock_api, run):
    mock_api.get("/openapi.json").mock(
        side_effect=httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    )
    code, _, err = run("configure", BASE)
    assert code == 1 and "--insecure" in err and "--ca-bundle" in err
    assert Config.load().libraries == {}


def test_insecure_choice_is_saved(mock_api, run):
    mock_api.get("/openapi.json").mock(return_value=httpx.Response(200, json=load_spec_doc("new")))
    code, _, err = run("configure", BASE, "--insecure")
    assert code == 0 and "verification is off" in err
    assert Config.load().libraries["library.test"].insecure is True


def test_commands_without_a_library_say_how_to_add_one(run):
    code, _, err = run("stats")
    assert code == 2 and "msalib configure" in err


def test_config_set_stores_secrets_privately(library, run):
    library("new")
    assert run("config", "set", "api-key", "s3cret")[0] == 0
    assert Credentials.load().get("lib", "api_key") == "s3cret"
    code, out, _ = run("config", "show")
    assert code == 0 and "api_key" in out and "s3cret" not in out
    assert run("config", "unset", "api-key")[0] == 0
    assert Credentials.load().get("lib", "api_key") is None


def test_login_checks_and_stores_the_token(library, run):
    api = library("new")
    user = api.get("/v1/user").mock(
        return_value=httpx.Response(
            200, json={"sub": "u1", "requester": "me@x", "can_upload": True, "is_admin": False}
        )
    )
    code, _, err = run("login", "--token", "tok123")
    assert code == 0 and "me@x" in err
    assert user.calls.last.request.headers["authorization"] == "Bearer tok123"
    assert Credentials.load().get("lib", "token") == "tok123"
    assert run("logout")[0] == 0
    assert Credentials.load().get("lib", "token") is None


def test_rejected_token_is_not_stored(library, run):
    api = library("new")
    api.get("/v1/user").mock(
        return_value=httpx.Response(
            401, json={"error": {"code": "unauthenticated", "message": "no"}}
        )
    )
    assert run("login", "--token", "bad")[0] == 1
    assert Credentials.load().get("lib", "token") is None


def test_login_is_refused_by_a_key_only_library(library, run):
    library("old")
    code, _, err = run("login", "--token", "tok")
    assert code == 1 and "config set api-key" in err


# ---------------------------------------------------------------------------
# help pages and usage mistakes
# ---------------------------------------------------------------------------


def sections(text: str) -> list[str]:
    """The section headings of a help page, in order."""
    return [line for line in text.splitlines() if line and not line.startswith(" ")][1:]


def test_help_page_has_the_standard_sections(run):
    code, out, _ = run("query", "--help")
    assert code == 0
    assert out.splitlines()[0] == "Look up cached alignments for one or more sequences."
    assert sections(out) == [
        "Usage", "Arguments", "Flags", "Global flags", "Examples", "Learn more",
    ]  # fmt: skip
    assert "  msalib query [sequence] [flags]" in out
    assert "  $ msalib query --fasta proteins.fa --pretty" in out


def test_a_command_describes_its_own_flags_and_only_names_the_shared_ones(run):
    out = run("query", "-h")[1]
    own, shared = out.split("Global flags")
    shared = shared.split("\nExamples")[0]
    assert "--fasta <file>" in own and "--similar" in own and "-h, --help" in own
    assert "--library" not in own and "--db-version" not in out
    # named, not described: three lines, however many there are
    assert "--library, --url, --api-key" in shared and "--install-completion" not in shared
    assert "Use `msalib --help` to read about them." in shared
    assert len(shared.strip().splitlines()) == 3 and "Saved library to use" not in out


def test_the_tool_describes_the_shared_flags_once_in_small_groups(run):
    out = run("--help")[1]
    assert [s for s in sections(out) if s.endswith("flags")] == [
        "Library flags", "Credential flags", "Output flags", "Other flags",
    ]  # fmt: skip
    assert "\nFlags\n" not in out
    library, credentials, output, other = (
        part.split("\n\n")[0] for part in out.split(" flags\n")[1:]
    )
    assert "--library <name>" in library and "--insecure" in library
    assert "--token-file <file>" in credentials and "--api-key <key>" in credentials
    assert "--format {table|pretty|csv|tsv|json}" in output and "--quiet" in output
    assert "Shorthands: --table, --pretty, --csv, --tsv, --json." in output
    assert "--version" in other and "--install-completion" in other and "-h, --help" in other
    # one entry for the output format, not one per shorthand
    assert len(output.splitlines()) == 5
    # a long flag does not push every description to the right
    assert "      --library <name>       Saved library to use" in out
    assert not any(line.endswith(" ") for line in out.splitlines())


def test_format_is_a_flag_of_every_command_that_returns_a_result(run):
    returning = (
        ["query"], ["fetch"], ["entries", "list"], ["user", "uploads"], ["stats"],
        ["upload-status"], ["claims", "create"], ["admin", "sources", "list"],
    )  # fmt: skip
    for command in returning:
        own, rest = run(*command, "-h")[1].split("Global flags")
        shared = rest.split("\nExamples")[0].split("\nLearn more")[0]
        assert "--format {table|pretty|csv|tsv|json}" in own, command
        assert "Shorthands: --table, --pretty, --csv, --tsv, --json." in " ".join(own.split())
        assert "--format" not in shared and "--pretty" not in shared
    # commands that set things up only name it, with the other shared flags
    for command in (["configure"], ["config", "show"], ["login"], ["af3", "lookup"]):
        own, shared = run(*command, "-h")[1].split("Global flags")
        assert "--format" not in own and "--format," in shared
    # and it is in the short page shown for a mistake
    err = run("entries", "list", "--bogus")[2]
    assert "--format {table|pretty|csv|tsv|json}" in err


def test_placeholders_follow_the_conventions(run):
    assert "  msalib upload <file> [flags]" in run("upload", "-h")[1]
    assert "  msalib upload-status <ingestion-id> [flags]" in run("upload-status", "-h")[1]
    assert (
        "  msalib admin config set <assignments>... [flags]"
        in run("admin", "config", "set", "-h")[1]
    )
    out = run("upload", "-h")[1]
    assert "--db-version <version>" in out and "(required)" in out
    assert "--timeout <number>" in out and "(default: 300)" in out
    assert "<bool>" not in out and "<str>" not in out
    assert "--visibility {public|private}" in out


def test_first_page_groups_the_commands(run):
    code, out, _ = run()
    assert code == 0
    assert sections(out) == [
        "Usage", "Core commands", "Setup commands", "Additional commands",
        "Library flags", "Credential flags", "Output flags", "Other flags",
        "Examples", "Learn more",
    ]  # fmt: skip
    core = out.split("Core commands")[1].split("Setup commands")[0]
    assert "  query " in core and "  entries " in core and "configure" not in core
    assert run("--help")[1] == out
    assert run("--version")[1].startswith("msalib ")


def test_a_command_group_on_its_own_lists_its_commands(run):
    code, out, err = run("admin", "sources")
    assert code == 0 and err == ""
    assert "  msalib admin sources <command> [flags]" in out
    assert sections(out)[:2] == ["Usage", "Commands"] and "  update " in out
    assert run("entries", "--json")[1] == run("entries", "-h")[1]


def test_shell_completion_still_answers(run, monkeypatch):
    monkeypatch.setenv("_MSALIB_COMPLETE", "complete_zsh")
    monkeypatch.setenv("_TYPER_COMPLETE_ARGS", "msalib qu")
    out = run()[1]
    assert '"query"' in out and "Usage" not in out
    monkeypatch.setenv("_TYPER_COMPLETE_ARGS", "msalib query --format ")
    out = run()[1]
    assert all(name in out for name in ("table", "pretty", "csv", "tsv", "json"))
    assert "Usage" not in out
    monkeypatch.setenv("_TYPER_COMPLETE_ARGS", "msalib admin sources ")
    assert '"update"' in run()[1]


def test_flags_that_act_without_a_command(run, monkeypatch):
    assert run("--version")[1].startswith("msalib ")
    # Handed to the completion installer rather than answered with the help page
    # (what it prints depends on the shell it detects).
    _, out, err = run("--show-completion")
    assert "Usage" not in out + err


def test_help_always_works_however_incomplete_the_line(run):
    assert run("upload", "--db-version", "-h")[0] == 0
    assert "msalib query [sequence]" in run("query", "MK", "--bogus", "--help")[1]


def test_incomplete_command_shows_its_own_help_then_the_problem(library, run):
    library("new")
    code, out, err = run("query")
    assert code == 2 and out == ""
    assert "  msalib query [sequence] [flags]" in err and "--fasta <file>" in err
    assert err.splitlines()[-1] == "error: Give a sequence, a FASTA file, or at least one hash."
    # brief: enough to correct the line, with a pointer to the rest
    assert "Global flags" not in err and "Examples" not in err
    assert "  Use `msalib query --help` for the full help." in err


def test_missing_argument_is_named_with_its_description(run):
    code, _, err = run("upload", "--db-version", "v1")
    assert code == 2 and "  msalib upload <file> [flags]" in err
    assert err.splitlines()[-1].startswith("error: Missing <file>: The .a3m alignment")
    code, _, err = run("af3", "upload", "--af-input-dir", "x")
    assert err.splitlines()[-1].startswith("error: Missing --af-output-dir: AlphaFold 3")


def test_unknown_flag_gets_a_suggestion(run):
    code, _, err = run("entries", "list", "--bogus")
    assert code == 2 and "  msalib entries list [flags]" in err
    assert err.splitlines()[-1] == "error: Unknown flag --bogus."
    assert run("query", "MK", "--libary", "x")[2].splitlines()[-2:] == [
        "error: Unknown flag --libary.", "Did you mean --library?",
    ]  # fmt: skip
    assert run("entries", "list", "--limt", "3")[2].splitlines()[-1] == "Did you mean --limit?"


def test_unknown_command_shows_the_available_commands(run):
    code, _, err = run("admin", "sources", "frobnicate")
    assert code == 2 and "  msalib admin sources <command> [flags]" in err and "  update " in err
    assert "frobnicate" in err.splitlines()[-1]


def test_flag_without_its_value_says_what_to_give(library, run, tmp_path):
    library("new")
    fasta = tmp_path / "in.fa"
    fasta.write_text(f">a\n{SEQ}\n")
    for argv in (["query", "--fasta", fasta, "--format"], ["query", "--format", "--fasta", fasta]):
        code, out, err = run(*argv)
        assert code == 2 and out == "" and "msalib query [sequence]" in err
        assert err.splitlines()[-2:] == [
            "error: --format needs a value: table, pretty, csv, tsv or json.",
            "For example: --format table",
        ]
    code, _, err = run("query", "MK", "--library")
    assert code == 2 and "--library needs a value" in err
    assert err.splitlines()[-1] == "Saved libraries: lib"
    code, _, err = run("query", "--fasta")
    assert (
        err.splitlines()[-1]
        == "error: --fasta needs a value: Look up every record of a FASTA file."
    )


def test_a_flag_is_never_taken_as_another_flags_value(library, run, tmp_path):
    library("new")
    a3m = tmp_path / "x.a3m"
    a3m.write_text(A3M)
    code, _, err = run("upload", a3m, "--sequence", SEQ, "--db-version", "--wait")
    assert code == 2 and err.splitlines()[-1].startswith("error: --db-version needs a value: ")


def test_bad_values_are_reported_against_the_flag(library, run, tmp_path):
    route = library("new").get("/v1/entries").mock(return_value=httpx.Response(200, json={}))
    code, _, err = run("query", "--fasta", tmp_path / "nofile.fa")
    assert code == 2 and "Traceback" not in err
    assert err.splitlines()[-1].startswith("error: --fasta: file ")
    assert run("entries", "list", "-n", "0")[2].splitlines()[-1].startswith("error: --limit: ")
    assert run("stats", "--format", "xml")[2].splitlines()[-1] == (
        "error: --format must be table, pretty, csv, tsv or json."
    )
    assert run("query", "MK", "-m", "lipid")[2].splitlines()[-1] == (
        "error: 'lipid' is not valid for --molecule-type. Use protein, rna or dna."
    )
    code, _, err = run("entries", "list", "--visibility", "secret")
    assert code == 2 and not route.called
    assert err.splitlines()[-1] == (
        "error: 'secret' is not valid for --visibility. Use public or private."
    )


def test_errors_that_are_not_about_usage_show_no_help(library, run):
    library("old")
    code, _, err = run("entries", "list")
    assert code == 1 and "Usage" not in err
    assert "Usage" not in run("stats", "--library", "nope")[2]


def test_unexpected_failures_are_reported_without_a_traceback(library, run, monkeypatch):
    library("new")

    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr("msalib.client.Client.call", boom)
    code, _, err = run("stats")
    assert code == 1 and "Traceback" not in err
    assert "Unexpected failure (RuntimeError): kaboom" in err and "--verbose" in err
    assert "Traceback" in run("stats", "--verbose")[2]


# ---------------------------------------------------------------------------
# confirmations
# ---------------------------------------------------------------------------


def test_risky_commands_need_confirming(library, run):
    api = library("new", token="t", admin_key="adm")
    publish = api.patch("/v1/entries/abc").mock(
        return_value=httpx.Response(200, json={"entry_id": "abc", "visibility": "public"})
    )
    flush = api.post("/v1/admin/auth/cache/flush").mock(
        return_value=httpx.Response(200, json={"removed": 2})
    )
    # No terminal to ask on: refused, with the way to go ahead.
    code, _, err = run("entries", "publish", "abc")
    assert code == 2 and not publish.called and err.splitlines()[-1] == "Pass --yes to go ahead."
    assert run("admin", "auth-cache", "flush")[0] == 2 and not flush.called
    assert run("entries", "publish", "abc", "--yes")[0] == 0 and publish.called
    assert run("admin", "auth-cache", "flush", "-y")[0] == 0 and flush.called


def test_confirmation_prompt_defaults_to_no(library, run, monkeypatch):
    api = library("new", token="t")
    publish = api.patch("/v1/entries/abc").mock(
        return_value=httpx.Response(200, json={"entry_id": "abc", "visibility": "public"})
    )
    asked = []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stderr.isatty", lambda: True)
    monkeypatch.setattr(
        "typer.confirm", lambda question, **kw: asked.append((question, kw["default"])) or False
    )
    code, _, err = run("entries", "publish", "abc")
    assert code == 1 and not publish.called and "Cancelled." in err
    assert asked == [("Make entry abc public? This cannot be undone.", False)]


# ---------------------------------------------------------------------------
# query / fetch
# ---------------------------------------------------------------------------


def test_query_single_sequence(library, run):
    route = (
        library("new", api_key="k")
        .post("/v1/query")
        .mock(return_value=httpx.Response(200, json=found(hit())))
    )
    code, out, _ = run("query", SEQ, "--json")
    assert code == 0 and json.loads(out)["results"][0]["found"] is True
    assert body_of(route) == {"sequence": SEQ}
    assert route.calls.last.request.headers["x-api-key"] == "k"


def test_similarity_uses_v2_and_plain_queries_do_not(library, run):
    api = library("new")
    v1 = api.post("/v1/query").mock(return_value=httpx.Response(200, json=found()))
    v2 = api.post("/v2/query").mock(return_value=httpx.Response(200, json=found()))
    assert run("query", SEQ)[0] == 0 and v1.called and not v2.called
    assert run("query", SEQ, "--similar", "-m", "protein")[0] == 0
    assert body_of(v2) == {
        "sequence": SEQ, "similarity_search": True, "molecule_type": "protein",
    }  # fmt: skip


def test_similarity_needs_v2(library, run):
    doc = load_spec_doc("old")
    del doc["paths"]["/v2/query"]
    api = library("old")
    api.get("/openapi.json").mock(return_value=httpx.Response(200, json=doc))
    code, _, err = run("query", SEQ, "--similar")
    assert code == 1 and "similarity" in err


def test_sign_in_prompt_is_not_waited_on_outside_a_terminal(library, run):
    prompt = "To continue, open this link and approve the request:\n\n  https://idp/device\n"
    library("new").post("/v1/query").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8", "cache-control": "no-store"},
            content=prompt,
        )
    )
    code, out, err = run("query", SEQ)
    assert code == 1 and "sign_in_required" in err and "msalib login" in err
    assert "idp/device" not in out + err


def test_query_fasta_is_batched_by_hash(library, run, tmp_path):
    fasta = tmp_path / "in.fa"
    fasta.write_text(f">a\n{SEQ}\n>b\nACDE\n>dup\n{SEQ.lower()}\n")
    route = (
        library("new").post("/v1/query").mock(return_value=httpx.Response(200, json=found(hit())))
    )
    code, out, _ = run("query", "--fasta", fasta, "--json", "--exit-code")
    assert code == 3  # one of the sequences missed
    assert body_of(route) == {"seq_hashes": [HASH, sequence_hash("ACDE")]}
    results = json.loads(out)["results"]
    assert [r["found"] for r in results] == [True, False, True]
    assert [r["name"] for r in results] == ["a", "b", "dup"]


def test_fasta_records_are_labelled_by_their_header(library, run, tmp_path):
    fasta = tmp_path / "in.fa"
    fasta.write_text(f">sp|P1|KIN_HUMAN some kinase\n{SEQ}\n>chainB\nACDE\n")
    library("new").post("/v1/query").mock(return_value=httpx.Response(200, json=found(hit())))
    code, out, _ = run("query", "ACDEFG", "--fasta", fasta, "--table")
    assert code == 0
    first_column = [line.split()[0] for line in out.splitlines()[1:]]
    assert first_column == [sequence_hash("ACDEFG")[:12] + "…", "sp|P1|KIN_HUMAN", "chainB"]


def two_sequences_one_with_two_hits(library, tmp_path):
    fasta = tmp_path / "in.fa"
    fasta.write_text(f">kinase\n{SEQ}\n>orphan\nACDE\n")
    library("new").post("/v1/query").mock(
        return_value=httpx.Response(
            200, json=found(hit(source="GDM", n_sequences=7), hit(source="OSG-Generated"))
        )
    )
    return fasta


def test_pretty_output_groups_the_hits_of_a_sequence(library, run, tmp_path):
    fasta = two_sequences_one_with_two_hits(library, tmp_path)
    code, out, _ = run("query", "--fasta", fasta, "--pretty")
    assert code == 0
    lines = [line.rstrip() for line in out.splitlines()]
    assert lines.count("✓ kinase  2 hits") == 1  # the sequence appears once, hits beneath it
    assert (
        lines.index("  1. GDM")
        < lines.index("  2. OSG-Generated")
        < lines.index("- orphan  no cached entry")
    )
    assert f"  hash  {HASH}" in lines


def test_csv_output_has_one_row_per_hit_with_full_values(library, run, tmp_path):
    import csv
    import io

    fasta = two_sequences_one_with_two_hits(library, tmp_path)
    code, out, _ = run("query", "--fasta", fasta, "--csv")
    assert code == 0
    rows = list(csv.DictReader(io.StringIO(out)))
    assert [(r["name"], r["found"], r["source"]) for r in rows] == [
        ("kinase", "True", "GDM"), ("kinase", "True", "OSG-Generated"), ("orphan", "False", ""),
    ]  # fmt: skip
    assert rows[0]["seq_hash"] == HASH and rows[0]["size_bytes"] == str(len(A3M))


def test_piped_output_is_tab_separated_and_complete(library, run, tmp_path):
    fasta = two_sequences_one_with_two_hits(library, tmp_path)
    default = run("query", "--fasta", fasta)[1]  # the test captures output: not a terminal
    assert default == run("query", "--fasta", fasta, "--tsv")[1]
    rows = [line.split("\t") for line in default.splitlines()]
    assert [r[:2] for r in rows] == [["kinase", "exact"], ["kinase", "exact"], ["orphan", "miss"]]
    assert all(len(r) == len(rows[0]) for r in rows)  # no header, same columns on every line
    assert str(len(A3M)) in rows[0] and "\x1b" not in default  # full values, no colour


def test_table_can_be_asked_for_and_formats_are_exclusive(library, run, tmp_path):
    fasta = two_sequences_one_with_two_hits(library, tmp_path)
    table = run("query", "--fasta", fasta, "--table")[1]
    assert table.splitlines()[0].split()[:2] == ["SEQUENCE", "MATCH"]
    assert table == run("query", "--fasta", fasta, "--format", "table")[1]
    code, _, err = run("query", "--fasta", fasta, "--csv", "--pretty")
    assert code == 2 and "one output format" in err
    assert run("query", "--fasta", fasta, "--format", "csv", "--csv")[0] == 0  # same choice twice


def test_other_commands_follow_the_chosen_format(library, run):
    api = library("new")
    api.get("/v1/stats").mock(return_value=httpx.Response(200, json={"data": {"species": 3}}))
    api.get("/v1/entries").mock(
        return_value=httpx.Response(
            200,
            json={
                "items": [
                    {"seq_hash": HASH, "source": "GDM", "created_at": "2026-01-02T03:04:05.678Z"}
                ],
                "next_cursor": None,
            },
        )
    )
    assert run("stats", "--csv")[1] == "field,value\nspecies,3\n"
    assert run("stats")[1] == "species\t3\n"
    assert run("--format=json", "stats")[1] == run("stats", "--json")[1]
    csv_out = run("entries", "list", "--csv")[1]
    assert csv_out.splitlines()[0].startswith("created,sequence,") and HASH in csv_out
    assert "2026-01-02T03:04:05.678Z" in csv_out  # exact timestamp for programs
    table = run("entries", "list", "--table")[1]
    assert "2026-01-02 03:04:05" in table and HASH not in table  # shortened for people
    pretty = run("entries", "list", "--pretty")[1]
    assert pretty.splitlines()[0] == "[1]" and "source" in pretty and "GDM" in pretty


def test_empty_lists_say_so(library, run):
    library("new").get("/v1/entries").mock(
        return_value=httpx.Response(200, json={"items": [], "next_cursor": None})
    )
    code, out, err = run("entries", "list", "--table")
    assert code == 0 and out == "" and err.strip() == "No entries match."
    assert run("entries", "list")[1:] == ("", "")  # nothing at all for a script
    assert run("entries", "list", "--csv")[1].count("\n") == 1  # just the header row


def test_query_options_newer_than_the_library_are_refused(library, run):
    route = library("old").post("/v1/query").mock(return_value=httpx.Response(200, json=found()))
    code, _, err = run("query", "ACGU", "--molecule-type", "rna")
    assert code == 1 and "molecule_type" in err and not route.called


def test_fetch_downloads_and_verifies(library, run, fake_pelican, tmp_path):
    library("new").post("/v1/query").mock(
        return_value=httpx.Response(200, json=found(hit(source="Other"), hit(source="GDM")))
    )
    out_file = tmp_path / "got.a3m"
    code, out, _ = run("fetch", SEQ, "-o", out_file, "--source", "GDM", "--source", "Other")
    assert code == 0 and out.strip() == str(out_file)
    assert out_file.read_text() == A3M


def test_fetch_rejects_a_corrupt_download(library, run, fake_pelican, tmp_path):
    library("new").post("/v1/query").mock(
        return_value=httpx.Response(200, json=found(hit(a3m_sha256="0" * 64)))
    )
    out_file = tmp_path / "got.a3m"
    code, _, err = run("fetch", HASH, "-o", out_file)
    assert code == 1 and "Checksum mismatch" in err and not out_file.exists()


def test_fetch_miss(library, run, fake_pelican):
    library("new").post("/v1/query").mock(return_value=httpx.Response(200, json=found()))
    assert run("fetch", SEQ)[0] == 3 and fake_pelican["get"] == []


def test_fetch_by_uri_needs_no_query(library, run, fake_pelican, tmp_path):
    api = library("new")
    code, _, _ = run("fetch", "osdf:///store/x.a3m", "-o", tmp_path / "x.a3m")
    assert code == 0 and fake_pelican["get"] == ["osdf:///store/x.a3m"]
    assert not any(call.request.url.path == "/v2/query" for call in api.calls)


# ---------------------------------------------------------------------------
# upload
# ---------------------------------------------------------------------------

GRANT = {
    "ingestion_id": "11111111-1111-1111-1111-111111111111",
    "osdf_uri": "osdf:///store/new.a3m",
    "osdf_namespace": "/store",
    "write_token": "scoped-write-token",
    "expires_at": "2030-01-01T00:00:00Z",
    "ttl_seconds": 1200,
    "max_upload_size_bytes": 10**9,
}


def upload_routes(api, complete_status="uploaded - pending verification"):
    request = api.post("/v1/uploads/request").mock(return_value=httpx.Response(200, json=GRANT))
    complete = api.post(f"/v1/uploads/{GRANT['ingestion_id']}/complete").mock(
        return_value=httpx.Response(
            202, json={"ingestion_id": GRANT["ingestion_id"], "status": complete_status}
        )
    )
    return request, complete


def test_upload_requests_puts_and_completes(library, run, fake_pelican, tmp_path):
    a3m = tmp_path / "x.a3m"
    a3m.write_text(A3M)
    request, complete = upload_routes(library("new", token="tok"))
    code, out, _ = run(
        "upload", a3m, "--sequence", SEQ, "--db-version", "v1", "--visibility", "private", "--json"
    )
    assert code == 0
    sent = body_of(request)
    assert sent["declared_sha256"] == sha256_bytes(A3M.encode())
    assert sent["declared_size_bytes"] == len(A3M) and sent["visibility"] == "private"
    assert "molecule_type" not in sent  # left to the library's default
    assert fake_pelican["put"] == [(A3M.encode(), GRANT["osdf_uri"], "scoped-write-token")]
    assert complete.called and json.loads(out)["outcome"] == "uploaded"
    assert "scoped-write-token" not in out


def test_upload_already_cached_sends_nothing(library, run, fake_pelican, tmp_path):
    a3m = tmp_path / "x.a3m"
    a3m.write_text(A3M)
    library("new").post("/v1/uploads/request").mock(
        return_value=httpx.Response(
            409,
            json={"error": {"code": "already_cached", "message": "x", "osdf_uri": "osdf:///old"}},
        )
    )
    code, out, _ = run("upload", a3m, "--sequence", SEQ, "--db-version", "v1")
    assert code == 0 and "osdf:///old" in out and fake_pelican["put"] == []


def test_upload_wait_polls_the_status_route(library, run, fake_pelican, tmp_path, monkeypatch):
    monkeypatch.setattr("msalib.library.time.sleep", lambda s: None)
    a3m = tmp_path / "x.a3m"
    a3m.write_text(A3M)
    api = library("new")
    upload_routes(api)
    status = api.get(f"/v1/uploads/{GRANT['ingestion_id']}").mock(
        side_effect=[
            httpx.Response(
                200, json={"ingestion_id": "i", "status": "uploaded - pending verification"}
            ),
            httpx.Response(
                200, json={"ingestion_id": "i", "status": "rejected", "reject_reason": "bad a3m"}
            ),
        ]
    )
    code, out, _ = run("upload", a3m, "--sequence", SEQ, "--db-version", "v1", "--wait")
    assert code == 1 and status.call_count == 2 and "bad a3m" in out


def test_upload_status_falls_back_to_complete_on_older_libraries(library, run):
    api = library("old", api_key="k")
    complete = api.post("/v1/uploads/abc/complete").mock(
        return_value=httpx.Response(200, json={"ingestion_id": "abc", "status": "available"})
    )
    code, out, _ = run("upload-status", "abc")
    assert code == 0 and "available" in out and complete.called


def test_private_upload_is_refused_by_a_library_without_visibility(library, run, tmp_path):
    a3m = tmp_path / "x.a3m"
    a3m.write_text(A3M)
    request, _ = upload_routes(library("old", api_key="k"))
    code, _, err = run(
        "upload", a3m, "--sequence", SEQ, "--db-version", "v1", "--visibility", "private"
    )
    assert code == 1 and "visibility" in err and not request.called


# ---------------------------------------------------------------------------
# entries / user / claims / api / admin
# ---------------------------------------------------------------------------


def test_entries_list_follows_cursors_up_to_the_limit(library, run):
    pages = [
        {"items": [{"entry_id": f"e{i}"} for i in range(200)], "next_cursor": "c1"},
        {"items": [{"entry_id": f"f{i}"} for i in range(50)], "next_cursor": "c2"},
    ]
    route = (
        library("new")
        .get("/v1/entries")
        .mock(side_effect=[httpx.Response(200, json=p) for p in pages])
    )
    code, out, _ = run("entries", "list", "-n", "250", "-q", "kinase", "--unclassified", "--json")
    assert code == 0
    result = json.loads(out)
    assert len(result["items"]) == 250 and result["next_cursor"] == "c2"
    first, second = (dict(call.request.url.params) for call in route.calls)
    assert first == {"q": "kinase", "classified": "false", "limit": "200"}
    assert second == {"q": "kinase", "classified": "false", "limit": "50", "cursor": "c1"}


def test_entries_not_supported_on_older_library(library, run):
    library("old")
    code, _, err = run("entries", "list")
    assert code == 1 and "not supported by this library" in err


def test_entries_publish(library, run):
    route = (
        library("new", token="t")
        .patch("/v1/entries/abc")
        .mock(return_value=httpx.Response(200, json={"entry_id": "abc", "visibility": "public"}))
    )
    assert run("entries", "publish", "abc", "--yes")[0] == 0
    assert body_of(route) == {"visibility": "public"}


def test_whoami_and_uploads(library, run):
    api = library("new", token="t")
    api.get("/v1/user").mock(
        return_value=httpx.Response(
            200,
            json={
                "sub": "s",
                "requester": "me@x",
                "groups": ["members"],
                "can_upload": False,
                "is_admin": False,
                "enrollment": {"url": "https://enrol", "message": "Join:"},
                "contributions": {"total": 1},
            },
        )
    )
    api.get("/v1/user/contributions").mock(
        return_value=httpx.Response(
            200,
            json={"items": [{"ingestion_id": "i1", "status": "available"}], "next_cursor": None},
        )
    )
    code, out, err = run("user", "whoami")
    assert code == 0 and "me@x" in out and "https://enrol" in err
    code, out, _ = run("user", "uploads")
    assert code == 0 and "i1" in out


def test_claims_lifecycle(library, run):
    api = library("new", token="t")
    create = api.post("/v1/in-flight/claims").mock(
        return_value=httpx.Response(
            200,
            json={"in_flight_claim_id": "c1", "seq_hash": HASH, "db_version": "v1", "others": []},
        )
    )
    beat = api.post("/v1/in-flight/claims/c1/heartbeat").mock(
        return_value=httpx.Response(200, json={"active": True})
    )
    release = api.delete("/v1/in-flight/claims/c1").mock(return_value=httpx.Response(204))
    assert run("claims", "create", SEQ, "--db-version", "v1", "--expected-seconds", "600")[0] == 0
    assert body_of(create) == {
        "sequence": SEQ, "db_version": "v1", "expected_duration_seconds": 600,
    }  # fmt: skip
    assert run("claims", "heartbeat", "c1", "--status", "running")[0] == 0
    assert body_of(beat) == {"status": "running"}
    assert run("claims", "release", "c1")[0] == 0 and release.called


def test_api_passthrough_matches_path_templates(library, run):
    api = library("new", admin_key="adm")
    route = api.get("/v1/admin/classification/jobs/j-1").mock(
        return_value=httpx.Response(200, json={"job_id": "j-1"})
    )
    code, out, _ = run("api", "GET", "/v1/admin/classification/jobs/j-1")
    assert code == 0 and json.loads(out) == {"job_id": "j-1"}
    assert route.calls.last.request.headers["x-api-key"] == "adm"
    code, out, _ = run("api", "--list", "--json")
    assert (
        code == 0
        and {"method": "GET", "path": "/v1/entries"}.items()
        <= json.loads(out)[[o["path"] for o in json.loads(out)].index("/v1/entries")].items()
    )
    assert run("api", "GET", "/v1/nope")[0] == 1


def test_admin_commands_send_the_admin_key(library, run):
    api = library("new", api_key="user", admin_key="adm")
    config = api.put("/v1/admin/config").mock(return_value=httpx.Response(200, json={}))
    source = api.put("/v1/admin/sources/GDM").mock(return_value=httpx.Response(200, json={}))
    sweep = api.post("/v1/admin/maintenance/sweep-ingestions").mock(
        return_value=httpx.Response(200, json={"dry_run": True, "items": []})
    )
    fasta = api.get("/v1/admin/classification/pending.fa").mock(
        return_value=httpx.Response(
            200, text=">1|abc\nMK\n", headers={"content-type": "text/x-fasta"}
        )
    )
    assert run("admin", "config", "set", "token_ttl_seconds=600")[0] == 0
    assert body_of(config) == {"token_ttl_seconds": 600}
    assert config.calls.last.request.headers["x-api-key"] == "adm"
    assert run("admin", "sources", "update", "GDM", "--disable", "--yes")[0] == 0
    assert body_of(source) == {"enabled": False}
    assert run("admin", "maintenance", "sweep-ingestions", "--dry-run", "--limit", "5")[0] == 0
    assert body_of(sweep) == {"dry_run": True, "limit": 5}
    code, out, _ = run("admin", "classification", "pending-fasta", "--limit", "1")
    assert code == 0 and out == ">1|abc\nMK\n"
    assert dict(fasta.calls.last.request.url.params) == {"limit": "1"}


def test_admin_setting_unknown_to_the_library_is_refused(library, run):
    route = (
        library("old", admin_key="adm")
        .put("/v1/admin/config")
        .mock(return_value=httpx.Response(200, json={}))
    )
    code, _, err = run("admin", "config", "set", "in_flight_max_age_hours=5")
    assert code == 1 and "in_flight_max_age_hours" in err and not route.called


# ---------------------------------------------------------------------------
# every operation the newer API describes has a command behind it
# ---------------------------------------------------------------------------


# Served for a web page's sign-in screen, not for API clients.
def test_every_operation_is_reachable_from_a_command(new_spec):
    source = "\n".join(p.read_text() for p in (ROOT / "src" / "msalib").rglob("*.py"))
    used = set(re.findall(r'"(GET|POST|PUT|PATCH|DELETE)",\s*"(/[^"]*)"', source))
    paths = set(re.findall(r'"(/v\d/[^"]*|/healthz)"', source))
    described = {(o.method, o.path) for o in new_spec.operations()} - drift.NOT_FOR_CLIENTS
    missing = {op for op in described if op not in used and op[1] not in paths}
    assert not missing, f"no command calls: {sorted(missing)}"


# ---------------------------------------------------------------------------
# admin downtime
# ---------------------------------------------------------------------------
def downtime(**over):
    return {
        "id": "dt-1",
        "match": {"path": "/v1/uploads/*", "methods": ["POST"]},
        "status_code": 503,
        "message": "Uploads are paused.",
        "retry_after_seconds": None,
        "starts_at": None,
        "ends_at": "2027-01-05T10:00:00Z",
        "allow_admins": False,
        "state": "active",
        "matched_routes": ["POST /v1/uploads/request"],
        **over,
    }


def test_downtime_list_shows_each_declaration_and_a_broken_file(library, run):
    api = library("new", admin_key="adm")
    route = api.get("/v1/admin/routes/downtime").mock(
        return_value=httpx.Response(
            200,
            json={"downtimes": [downtime()], "store": {"file": "/d.json", "error": "bad json"}},
        )
    )
    code, out, err = run("admin", "downtime", "list", "--state", "active", "--tsv")
    assert code == 0 and "the downtime file /d.json is invalid: bad json" in err
    assert out.split("\t")[:4] == ["dt-1", "active", "POST /v1/uploads/*", "503"]
    assert dict(route.calls.last.request.url.params) == {"state": "active"}
    assert route.calls.last.request.headers["x-api-key"] == "adm"
    code, out, _ = run("admin", "downtime", "list", "--json")
    assert json.loads(out)["downtimes"][0]["id"] == "dt-1"
    assert run("admin", "downtime", "list", "--state", "soon")[0] == 2

    route.mock(return_value=httpx.Response(200, json={"downtimes": [], "store": {"file": "f"}}))
    assert "No downtimes declared." in run("admin", "downtime", "list", "--table")[2]


def test_downtime_create_asks_first_and_sends_only_what_was_given(library, run):
    api = library("new", admin_key="adm")
    route = api.post("/v1/admin/routes/downtime").mock(
        return_value=httpx.Response(201, json=downtime())
    )
    args = ("admin", "downtime", "create", "/v1/uploads/*", "--message", "Uploads are paused.")
    code, _, err = run(*args)
    assert code == 2 and "Take any /v1/uploads/* down now, until it is ended?" in err
    assert not route.called

    code, out, err = run(*args, "--yes")
    assert code == 0 and "Declared downtime dt-1." in err and "POST /v1/uploads/request" in out
    assert body_of(route) == {"match": {"path": "/v1/uploads/*"}, "message": "Uploads are paused."}

    code, _, _ = run(
        *args, "--method", "post", "--status-code", "429", "--retry-after", "600",
        "--starts-at", "2027-01-05T08:00Z", "--ends-at", "2027-01-05T10:00:00+02:00",
        "--allow-admins", "--note", "disk swap", "--id", "swap", "-y",
    )  # fmt: skip
    assert code == 0 and body_of(route) == {
        "match": {"path": "/v1/uploads/*", "methods": ["POST"]},
        "message": "Uploads are paused.",
        "status_code": 429,
        "retry_after_seconds": 600,
        "starts_at": "2027-01-05T08:00:00Z",
        "ends_at": "2027-01-05T08:00:00Z",
        "allow_admins": True,
        "note": "disk swap",
        "id": "swap",
    }
    code, _, err = run(*args, "--ends-at", "tomorrow", "-y")
    assert code == 2 and "'tomorrow' is not a time --ends-at understands." in err


def test_downtime_times_can_be_offsets_from_now(library, run):
    from datetime import UTC, datetime

    api = library("new", admin_key="adm")
    route = api.post("/v1/admin/routes/downtime").mock(
        return_value=httpx.Response(201, json=downtime())
    )
    before = datetime.now(UTC)
    assert run("admin", "downtime", "create", "/x", "-m", "m", "--ends-at", "+2h", "-y")[0] == 0
    ends = datetime.fromisoformat(body_of(route)["ends_at"])
    assert 7190 <= (ends - before).total_seconds() <= 7210


def test_downtime_update_end_and_delete(library, run):
    api = library("new", admin_key="adm")
    patch = api.patch("/v1/admin/routes/downtime/dt-1").mock(
        return_value=httpx.Response(200, json=downtime(state="expired"))
    )
    delete = api.delete("/v1/admin/routes/downtime/dt-1").mock(return_value=httpx.Response(204))

    code, _, err = run(
        "admin", "downtime", "update", "dt-1", "--message", "Back soon.",
        "--no-allow-admins", "--clear", "ends-at", "--clear", "note",
    )  # fmt: skip
    assert code == 0 and "Updated downtime dt-1." in err
    assert body_of(patch) == {
        "message": "Back soon.",
        "allow_admins": False,
        "ends_at": None,
        "note": None,
    }
    assert run("admin", "downtime", "update", "dt-1")[0] == 2
    assert run("admin", "downtime", "update", "dt-1", "--clear", "message")[0] == 2
    assert run("admin", "downtime", "update", "dt-1", "--method", "GET")[0] == 2
    code, _, err = run("admin", "downtime", "update", "dt-1", "--note", "x", "--clear", "note")
    assert code == 2 and "contradicts" in err

    code, _, err = run("admin", "downtime", "end", "dt-1")
    assert code == 0 and "Ended downtime dt-1." in err
    assert list(body_of(patch)) == ["ends_at"] and body_of(patch)["ends_at"].endswith("Z")

    assert run("admin", "downtime", "delete", "dt-1")[0] == 2 and not delete.called
    code, _, err = run("admin", "downtime", "delete", "dt-1", "--yes")
    assert code == 0 and delete.called and "Deleted dt-1." in err


def test_downtime_is_refused_where_the_library_lacks_it(library, run):
    library("old", admin_key="adm")
    code, _, err = run("admin", "downtime", "list")
    assert code == 1 and "not supported" in err.lower()
    assert run("admin", "downtime", "create", "/x", "-m", "m", "-y")[0] == 1


def test_a_route_that_is_down_is_reported_at_once_with_its_message(library, run):
    api = library("new")
    route = api.get("/v1/stats").mock(
        return_value=httpx.Response(
            503,
            headers={"retry-after": "3600"},
            json={"error": {"code": "downtime", "message": "Back at 10:00."}},
        )
    )
    code, _, err = run("stats")
    assert code == 1 and route.call_count == 1
    assert "Back at 10:00." in err and "retry in 3600 s" in err
