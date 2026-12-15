"""The AlphaFold 3 job workflow: lookup and contribute."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from msalib import af3json, pelican
from msalib.errors import PelicanError
from msalib.hashing import sequence_hash, sha256_bytes

PROT_A = "MKTAYIAKQR"
PROT_B = "MSTNPKPQRK"
RNA = "ACGUACGU"
HASH_A, HASH_B, HASH_RNA = (sequence_hash(s) for s in (PROT_A, PROT_B, RNA))
USER_MSA = ">query\nMSTNPKPQRK\n"


def a3m_for(sequence: str) -> str:
    return f">query\n{sequence}\n>other\n{sequence[:-1]}A\n"


def af3_input() -> dict:
    return {
        "name": "job",
        "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": "A", "sequence": "mkta yiak\nqr"}},
            {"protein": {"id": "B", "sequence": PROT_B, "unpairedMsa": USER_MSA, "pairedMsa": ""}},
            {"protein": {"id": "C", "sequence": PROT_A}},
            {"rna": {"id": "R", "sequence": RNA}},
            {"dna": {"id": "D", "sequence": "ACGT"}},
            {"ligand": {"id": "L", "ccdCodes": ["ATP"]}},
        ],
        "dialect": "alphafold3",
        "version": 2,
    }


def hit(seq_hash: str, sequence: str, **over) -> dict:
    base = {
        "seq_hash": seq_hash,
        "source": "OSG-Generated",
        "osdf_uri": f"osdf:///store/{seq_hash}.a3m",
        "db_version": "v1",
        "a3m_sha256": sha256_bytes(a3m_for(sequence).encode()),
        "artifact_type": "msa",
    }
    return {**base, **over}


@pytest.fixture
def objects(monkeypatch):
    """A fake object store behind the pelican client."""
    store: dict[str, bytes] = {}
    puts: list[tuple[str, bytes]] = []

    def get(uri, dest, *, token_file=None, timeout=900):
        if uri not in store:
            raise PelicanError("pelican object get failed: not found")
        Path(dest).write_bytes(store[uri])

    def put(src, uri, *, token_file, timeout=900):
        puts.append((uri, Path(src).read_bytes()))

    monkeypatch.setattr(pelican, "get", get)
    monkeypatch.setattr(pelican, "put", put)
    monkeypatch.setattr("msalib.library.time.sleep", lambda s: None)
    return store, puts


def bodies(route) -> list[dict]:
    return [json.loads(call.request.content) for call in route.calls]


# ---------------------------------------------------------------------------
# reading and rewriting the JSON
# ---------------------------------------------------------------------------


def test_chains_needing_an_alignment():
    wanted = af3json.chains_needing_msa(af3_input())
    assert wanted == {("protein", HASH_A): PROT_A, ("rna", HASH_RNA): RNA}


def test_inject_never_touches_existing_alignments():
    data = af3_input()
    data["sequences"][2]["protein"]["templates"] = [{"mmcif": "x"}]
    changed = af3json.inject(
        data,
        {
            ("protein", HASH_A): "A3M-A",
            ("protein", HASH_B): "SHOULD-NOT-BE-USED",
            ("rna", HASH_RNA): "A3M-R",
        },
        {HASH_A: [{"mmcif": "cached"}]},
    )
    chain_a, chain_b, chain_c, rna = (
        data["sequences"][0]["protein"], data["sequences"][1]["protein"],
        data["sequences"][2]["protein"], data["sequences"][3]["rna"],
    )  # fmt: skip
    assert changed == 3
    assert chain_a["unpairedMsa"] == "A3M-A" and chain_a["pairedMsa"] == ""
    assert chain_a["templates"] == [{"mmcif": "cached"}]
    assert chain_b["unpairedMsa"] == USER_MSA
    assert chain_c["templates"] == [{"mmcif": "x"}]  # the user's templates are kept
    assert rna == {"id": "R", "sequence": RNA, "unpairedMsa": "A3M-R"}
    assert "unpairedMsa" not in data["sequences"][4]["dna"]


def test_inject_without_cached_templates_leaves_the_search_to_alphafold():
    data = af3_input()
    af3json.inject(data, {("protein", HASH_A): "A3M"})
    assert data["sequences"][0]["protein"]["templates"] is None


def test_a_chain_with_an_alignment_path_counts_as_having_one():
    data = {"sequences": [{"protein": {"id": "A", "sequence": PROT_A, "unpairedMsaPath": "a.a3m"}}]}
    assert af3json.chains_needing_msa(data) == {}


# ---------------------------------------------------------------------------
# af3 lookup
# ---------------------------------------------------------------------------


def test_lookup_fills_in_cached_alignments(library, run, objects, tmp_path):
    store, _ = objects
    store[f"osdf:///store/{HASH_A}.a3m"] = a3m_for(PROT_A).encode()
    store[f"osdf:///store/{HASH_RNA}.a3m"] = a3m_for(RNA).encode()
    api = library("new", token="t")
    route = api.post("/v1/query").mock(
        side_effect=[
            httpx.Response(200, json={"results": [
                {"seq_hash": HASH_A, "found": True, "hits": [hit(HASH_A, PROT_A)]}]}),
            httpx.Response(200, json={"results": [
                {"seq_hash": HASH_RNA, "found": True, "hits": [hit(HASH_RNA, RNA)]}]}),
        ]
    )  # fmt: skip
    path = tmp_path / "in.json"
    path.write_text(json.dumps(af3_input()))
    code, out, _ = run(
        "af3", "lookup", "--input-json", path, "--work-dir", tmp_path / "w", "--json"
    )
    assert code == 0
    assert json.loads(out) == {
        "input_json": str(path), "needed": 2, "injected": 3, "missed": 0, "claims": 0,
    }  # fmt: skip
    assert bodies(route) == [
        {"seq_hashes": [HASH_A], "molecule_type": "protein"},
        {"seq_hashes": [HASH_RNA], "molecule_type": "rna"},
    ]
    data = json.loads(path.read_text())
    assert data["sequences"][0]["protein"]["unpairedMsa"] == a3m_for(PROT_A)
    assert data["sequences"][1]["protein"]["unpairedMsa"] == USER_MSA
    assert data["sequences"][3]["rna"]["unpairedMsa"] == a3m_for(RNA)
    assert list((tmp_path / "w").iterdir()) == []  # downloads are cleaned up


def test_lookup_on_a_protein_only_library(library, run, objects, tmp_path):
    store, _ = objects
    store[f"osdf:///store/{HASH_A}.a3m"] = a3m_for(PROT_A).encode()
    old_hit = {k: v for k, v in hit(HASH_A, PROT_A).items() if k != "artifact_type"}
    route = (
        library("old", api_key="k")
        .post("/v1/query")
        .mock(
            return_value=httpx.Response(
                200, json={"results": [{"seq_hash": HASH_A, "found": True, "hits": [old_hit]}]}
            )
        )
    )
    path = tmp_path / "in.json"
    path.write_text(json.dumps(af3_input()))
    assert run("af3", "lookup", "--input-json", path, "--work-dir", tmp_path)[0] == 0
    assert bodies(route) == [{"seq_hashes": [HASH_A]}]  # no rna query, no newer fields
    data = json.loads(path.read_text())
    assert data["sequences"][0]["protein"]["unpairedMsa"] == a3m_for(PROT_A)
    assert "unpairedMsa" not in data["sequences"][3]["rna"]


def test_lookup_respects_preferred_sources(library, run, objects, tmp_path):
    library("old").post("/v1/query").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "seq_hash": HASH_A,
                        "found": True,
                        "hits": [hit(HASH_A, PROT_A, source="Unvetted")],
                    }
                ]
            },
        )
    )
    path = tmp_path / "in.json"
    original = json.dumps(af3_input())
    path.write_text(original)
    code, _, err = run(
        "af3", "lookup", "--input-json", path, "--work-dir", tmp_path,
        "--source", "OSG-Generated", "--source", "GDM",
    )  # fmt: skip
    assert code == 0 and "from the requested sources (available: Unvetted)" in err
    assert path.read_text() == original


def test_lookup_discards_a_corrupt_download(library, run, objects, tmp_path):
    store, _ = objects
    store[f"osdf:///store/{HASH_A}.a3m"] = b"truncated"
    library("old").post("/v1/query").mock(
        return_value=httpx.Response(
            200,
            json={"results": [{"seq_hash": HASH_A, "found": True, "hits": [hit(HASH_A, PROT_A)]}]},
        )
    )
    path = tmp_path / "in.json"
    original = json.dumps(af3_input())
    path.write_text(original)
    code, _, err = run("af3", "lookup", "--input-json", path, "--work-dir", tmp_path)
    assert code == 0 and "Checksum mismatch" in err and path.read_text() == original


def test_lookup_never_fails_the_job(library, run, objects, tmp_path, monkeypatch):
    monkeypatch.setattr("msalib.client.time.sleep", lambda s: None)
    library("old").post("/v1/query").mock(return_value=httpx.Response(503))
    path = tmp_path / "in.json"
    original = json.dumps(af3_input())
    path.write_text(original)
    args = ("af3", "lookup", "--input-json", path, "--work-dir", tmp_path, "--max-attempts", "1")
    code, _, err = run(*args)
    assert code == 0 and "skipped" in err and path.read_text() == original
    assert run(*args, "--strict")[0] == 1
    assert run("af3", "lookup", "--input-json", tmp_path / "missing.json")[0] == 0


def test_lookup_uses_cached_templates_when_asked(library, run, objects, tmp_path):
    store, _ = objects
    templates = [{"mmcif": "data_x", "queryIndices": [0], "templateIndices": [0]}]
    payload = json.dumps(templates).encode()
    store[f"osdf:///store/{HASH_A}.a3m"] = a3m_for(PROT_A).encode()
    store["osdf:///store/t.json"] = payload
    route = library("new").post("/v1/query").mock(
        side_effect=[
            httpx.Response(200, json={"results": [{"seq_hash": HASH_A, "found": True, "hits": [
                hit(HASH_A, PROT_A),
                hit(HASH_A, PROT_A, artifact_type="templates", osdf_uri="osdf:///store/t.json",
                    a3m_sha256=sha256_bytes(payload)),
            ]}]}),
            httpx.Response(200, json={"results": [{"seq_hash": HASH_RNA, "found": False, "hits": []}]}),
        ]
    )  # fmt: skip
    path = tmp_path / "in.json"
    path.write_text(json.dumps(af3_input()))
    assert (
        run(
            "af3", "lookup", "--input-json", path, "--work-dir", tmp_path, "--artifact", "templates"
        )[0]
        == 0
    )
    assert bodies(route)[0]["artifact_types"] == ["msa", "templates"]
    assert "artifact_types" not in bodies(route)[1]
    assert json.loads(path.read_text())["sequences"][0]["protein"]["templates"] == templates


def test_lookup_claims_what_it_missed(library, run, objects, tmp_path):
    api = library("new", token="t")
    api.post("/v1/query").mock(
        side_effect=[
            httpx.Response(
                200, json={"results": [{"seq_hash": HASH_A, "found": False, "hits": []}]}
            ),
            httpx.Response(
                200, json={"results": [{"seq_hash": HASH_RNA, "found": False, "hits": []}]}
            ),
        ]
    )
    claims = api.post("/v1/in-flight/claims").mock(
        side_effect=[
            httpx.Response(200, json={"in_flight_claim_id": "c-a", "seq_hash": HASH_A, "db_version": "v1"}),
            httpx.Response(200, json={"in_flight_claim_id": None, "reason": "disabled",
                                      "seq_hash": HASH_RNA, "db_version": "v1"}),
        ]
    )  # fmt: skip
    path = tmp_path / "in.json"
    path.write_text(json.dumps(af3_input()))
    code, out, _ = run(
        "af3", "lookup", "--input-json", path, "--work-dir", tmp_path,
        "--claim", "--db-version", "v1", "--json",
    )  # fmt: skip
    assert code == 0 and json.loads(out)["claims"] == 1
    assert bodies(claims)[0] == {"sequence": PROT_A, "molecule_type": "protein", "db_version": "v1"}
    assert json.loads((tmp_path / "msalib_claims.json").read_text()) == {f"protein:{HASH_A}": "c-a"}


# ---------------------------------------------------------------------------
# af3 upload
# ---------------------------------------------------------------------------


def job_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Inputs as they were after lookup, and the data-pipeline output."""
    inputs, outputs = tmp_path / "af_input", tmp_path / "af_output" / "job"
    inputs.mkdir()
    outputs.mkdir(parents=True)
    (inputs / "job.json").write_text(json.dumps(af3_input()))
    computed = af3_input()
    computed["sequences"][0]["protein"].update(
        unpairedMsa=a3m_for(PROT_A), pairedMsa="", templates=[]
    )
    computed["sequences"][2]["protein"].update(
        unpairedMsa=a3m_for(PROT_A), pairedMsa="", templates=[]
    )
    computed["sequences"][3]["rna"]["unpairedMsa"] = a3m_for(RNA)
    (outputs / "job_data.json").write_text(json.dumps(computed))
    return inputs, tmp_path / "af_output"


def grant(n: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={"ingestion_id": f"ing-{n}", "osdf_uri": f"osdf:///store/up-{n}.a3m",
              "osdf_namespace": "/store", "write_token": f"tok-{n}",
              "expires_at": "2030-01-01T00:00:00Z", "ttl_seconds": 1200,
              "max_upload_size_bytes": 10**9},
    )  # fmt: skip


def test_upload_uploads_only_what_the_job_computed(library, run, objects, tmp_path):
    _, puts = objects
    inputs, outputs = job_dirs(tmp_path)
    api = library("new", token="t")
    request = api.post("/v1/uploads/request").mock(side_effect=[grant(1), grant(2)])
    complete = api.post(path__regex=r"/v1/uploads/ing-\d/complete").mock(
        return_value=httpx.Response(
            202, json={"ingestion_id": "x", "status": "uploaded - pending verification"}
        )
    )
    work = tmp_path / "w"
    code, out, _ = run(
        "af3", "upload", "--af-input-dir", inputs, "--af-output-dir", outputs,
        "--db-version", "v1", "--requester", "me", "--work-dir", work, "--json",
    )  # fmt: skip
    assert code == 0
    summary = json.loads(out)
    assert (summary["uploaded"], summary["already_cached"], summary["skipped"]) == (2, 0, 0)
    sent = bodies(request)
    # chain B had a user-supplied alignment going in; chains A and C are one sequence
    assert [(b["sequence"], b["molecule_type"], b["artifact_type"]) for b in sent] == [
        (PROT_A, "protein", "msa"), (RNA, "rna", "msa"),
    ]  # fmt: skip
    assert all(b["db_version"] == "v1" and b["requester"] == "me" for b in sent)
    assert [data for _, data in puts] == [a3m_for(PROT_A).encode(), a3m_for(RNA).encode()]
    assert complete.call_count == 2
    assert list(work.iterdir()) == []


def test_upload_to_a_protein_only_library(library, run, objects, tmp_path):
    _, puts = objects
    inputs, outputs = job_dirs(tmp_path)
    api = library("old", api_key="k")
    request = api.post("/v1/uploads/request").mock(
        return_value=httpx.Response(
            409,
            json={"error": {"code": "already_cached", "message": "x", "osdf_uri": "osdf:///old"}},
        )
    )
    code, out, _ = run(
        "af3", "upload", "--af-input-dir", inputs, "--af-output-dir", outputs,
        "--db-version", "v1", "--work-dir", tmp_path / "w", "--json",
    )  # fmt: skip
    summary = json.loads(out)
    assert code == 0 and (summary["uploaded"], summary["already_cached"], summary["skipped"]) == (
        0,
        1,
        1,
    )
    assert len(bodies(request)) == 1 and "molecule_type" not in bodies(request)[0]
    assert puts == []


def test_upload_templates_and_fulfils_claims(library, run, objects, tmp_path):
    inputs, outputs = job_dirs(tmp_path)
    work = tmp_path / "w"
    work.mkdir()
    (work / "msalib_claims.json").write_text(
        json.dumps({f"protein:{HASH_A}": "c-a", f"protein:{HASH_B}": "c-unused"})
    )
    api = library("new", token="t")
    request = api.post("/v1/uploads/request").mock(side_effect=[grant(1), grant(2), grant(3)])
    api.post(path__regex=r"/v1/uploads/ing-\d/complete").mock(
        return_value=httpx.Response(202, json={"ingestion_id": "x", "status": "uploaded"})
    )
    released = api.delete("/v1/in-flight/claims/c-unused").mock(return_value=httpx.Response(204))
    kept = api.delete("/v1/in-flight/claims/c-a").mock(return_value=httpx.Response(204))
    code, _, _ = run(
        "af3", "upload", "--af-input-dir", inputs, "--af-output-dir", outputs,
        "--db-version", "v1", "--work-dir", work, "--artifact", "templates",
    )  # fmt: skip
    assert code == 0
    sent = bodies(request)
    assert [(b["artifact_type"], b.get("in_flight_claim_id")) for b in sent] == [
        ("msa", "c-a"), ("templates", None), ("msa", None),
    ]  # fmt: skip
    assert released.called and not kept.called
    assert not (work / "msalib_claims.json").exists()


def test_upload_never_fails_the_job(library, run, objects, tmp_path, monkeypatch):
    monkeypatch.setattr("msalib.client.time.sleep", lambda s: None)
    inputs, outputs = job_dirs(tmp_path)
    library("new").post("/v1/uploads/request").mock(
        return_value=httpx.Response(403, json={"error": {"code": "forbidden", "message": "no"}})
    )
    args = (
        "af3", "upload", "--af-input-dir", inputs, "--af-output-dir", outputs,
        "--db-version", "v1", "--work-dir", tmp_path / "w", "--max-attempts", "1",
    )  # fmt: skip
    code, _, err = run(*args)
    assert code == 0 and "2 skipped" in err
    assert run(*args, "--strict")[0] == 1
    assert run("af3", "upload", "--af-input-dir", inputs, "--af-output-dir",
               tmp_path / "nowhere", "--db-version", "v1")[0] == 0  # fmt: skip


# ---------------------------------------------------------------------------
# one vocabulary across the regular and af3 commands
# ---------------------------------------------------------------------------


def test_af3_commands_share_flags_and_wording_with_the_regular_ones(run):
    def flag_lines(*command: str) -> dict[str, str]:
        own = run(*command, "-h")[1].split("\nFlags\n")[1].split("\n\n")[0]
        found, last = {}, None
        for line in own.splitlines():
            name = next((w for w in line.split()[:2] if w.startswith("--")), None)
            if name:
                last = name.split("/")[0]
                found[last] = " ".join(line.split())
            elif last:  # a wrapped description continues the flag above it
                found[last] += " " + " ".join(line.split())
        return found

    lookup, fetch, query = flag_lines("af3", "lookup"), flag_lines("fetch"), flag_lines("query")
    af3_upload, upload = flag_lines("af3", "upload"), flag_lines("upload")
    assert lookup["--source"] == fetch["--source"]
    assert lookup["--artifact"] == query["--artifact"]
    for name in ("--db-version", "--requester", "--visibility"):
        assert af3_upload[name] == upload[name], name
    for page in (run("af3", "-h")[1], run("af3", "upload", "-h")[1], run("upload", "-h")[1]):
        assert "ontribut" not in page  # "upload" is the one word for it


def test_earlier_af3_names_are_still_accepted(library, run, objects, tmp_path):
    inputs, outputs = job_dirs(tmp_path)
    api = library("new", token="t")
    api.post("/v1/uploads/request").mock(side_effect=[grant(1), grant(2), grant(3)])
    api.post(path__regex=r"/v1/uploads/ing-\d/complete").mock(
        return_value=httpx.Response(202, json={"ingestion_id": "x", "status": "uploaded"})
    )
    code, out, _ = run(
        "af3", "contribute", "--af-input-dir", inputs, "--af-output-dir", outputs,
        "--db-version", "v1", "--work-dir", tmp_path / "w", "--templates", "--json",
    )  # fmt: skip
    assert code == 0 and json.loads(out)["uploaded"] == 3
    assert "contribute" not in run("af3", "-h")[1]

    api.post("/v1/query").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "seq_hash": HASH_A,
                        "found": True,
                        "hits": [hit(HASH_A, PROT_A, source="Unvetted")],
                    }
                ]
            },
        )
    )
    path = tmp_path / "in.json"
    path.write_text(json.dumps(af3_input()))
    err = run(
        "af3", "lookup", "--input-json", path, "--work-dir", tmp_path,
        "--preferred-sources", "OSG-Generated, GDM",
    )[2]  # fmt: skip
    assert "from the requested sources" in err


def test_misses_are_reported_in_the_same_words(library, run, objects, tmp_path):
    api = library("new")
    api.post("/v1/query").mock(
        return_value=httpx.Response(
            200, json={"results": [{"seq_hash": HASH_A, "found": False, "hits": []}]}
        )
    )
    path = tmp_path / "in.json"
    path.write_text(json.dumps({"sequences": [{"protein": {"id": "A", "sequence": PROT_A}}]}))
    lookup_err = run("af3", "lookup", "--input-json", path, "--work-dir", tmp_path)[2]
    fetch_err = run("fetch", PROT_A)[2]
    assert f"No cached entry for {HASH_A}; it will be computed." in lookup_err
    assert "No cached entry for that sequence." in fetch_err
