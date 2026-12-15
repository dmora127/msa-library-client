"""af3: use the library from inside an AlphaFold 3 job.

Both commands are best-effort. The library only saves compute time, so a
failure here must never fail the job: problems are logged and the command
exits 0 (pass --strict to get a non-zero status instead).
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
from pathlib import Path
from typing import Any

import typer

from msalib import af3json, library
from msalib.client import Client
from msalib.commands import wording
from msalib.errors import EXIT_ERROR, UsageError
from msalib.hashing import sha256_bytes
from msalib.output import short_hash
from msalib.state import State, get_state

app = typer.Typer(help="Use the library inside AlphaFold 3 jobs.", no_args_is_help=True)

JOB_BACKOFF = (15.0, 60.0)  # seconds between retries; jobs can afford to wait


def _job_client(state: State, max_attempts: int) -> Client:
    return state.client(
        attempts=max_attempts, backoff=JOB_BACKOFF, exponential=False, device_login=False
    )


def _finish(state: State, summary: dict[str, Any], strict: bool, failed: bool) -> None:
    if state.reporter.json_mode:
        state.reporter.json(summary)
    if failed and strict:
        raise typer.Exit(EXIT_ERROR)


def _artifacts(artifact: list[str], templates: bool) -> list[str]:
    """The artifact kinds asked for; alignments are always among them."""
    for kind in artifact:
        if kind not in wording.ARTIFACTS:
            raise UsageError(f"'{kind}' is not valid for --artifact. Use msa or templates.")
    kinds = ["msa", *artifact, *(["templates"] if templates else [])]
    return list(dict.fromkeys(kinds))


def _split(csv: str) -> list[str]:
    return [item.strip() for item in csv.split(",") if item.strip()]


def _load_claims(path: Path | None) -> dict[str, str]:
    if not path or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _claim_key(key: af3json.ChainKey) -> str:
    return f"{key[0]}:{key[1]}"


@app.command("lookup")
def lookup(
    ctx: typer.Context,
    input_json: Path = typer.Option(
        ..., "--input-json", help="AlphaFold 3 input JSON; rewritten in place on a hit."
    ),
    work_dir: Path = typer.Option(Path("."), "--work-dir", help="Where to download alignments."),
    source: list[str] = typer.Option([], "--source", "-s", help=wording.SOURCES_PREFERRED),
    artifact: list[str] = typer.Option([], "--artifact", "-a", help=wording.ARTIFACT_MANY),
    preferred_sources: str = typer.Option("", "--preferred-sources", hidden=True),
    templates: bool = typer.Option(False, "--templates", hidden=True),
    keep_files: bool = typer.Option(
        False, "--keep-files", help="Keep the downloaded files in the work dir."
    ),
    claim: bool = typer.Option(
        False,
        "--claim",
        help="Claim each miss, so other jobs can see it is being computed (needs --db-version).",
    ),
    db_version: str | None = typer.Option(
        None,
        "--db-version",
        help=wording.DB_VERSION_CLAIM + " For --claim.",
    ),
    claims_file: Path | None = typer.Option(
        None,
        "--claims-file",
        help="Where to record claim ids for 'af3 upload' (default: <work-dir>/msalib_claims.json).",
    ),
    requester: str | None = typer.Option(None, "--requester", help=wording.REQUESTER_CLAIM),
    max_attempts: int = typer.Option(4, "--max-attempts", min=1, help="Tries per library request."),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero on failure instead of 0."),
) -> None:
    """Look up every chain of an AlphaFold 3 input and fill in the cached entries.

    Each hit is downloaded and written into the input, so AlphaFold 3 skips
    the MSA search for that chain. Chains that already carry an alignment are
    left alone, and each miss is left for AlphaFold 3 to compute.
    """
    state = get_state(ctx)
    log = state.reporter
    summary: dict[str, Any] = {
        "input_json": str(input_json),
        "needed": 0,
        "injected": 0,
        "missed": 0,
        "claims": 0,
    }
    try:
        data = af3json.load(input_json)
        wanted = af3json.chains_needing_msa(data)
        summary["needed"] = len(wanted)
        if not wanted:
            log.info(f"No chains in {input_json.name} need an alignment; nothing to look up.")
            return _finish(state, summary, strict, False)

        client = _job_client(state, max_attempts)
        spec = client.spec
        path = library.query_path(client)
        typed = spec.supports_field("POST", path, "molecule_type")
        artifacts = _artifacts(artifact, templates)
        want_templates = "templates" in artifacts and spec.supports_field(
            "POST", path, "artifact_types"
        )
        sources = [*source, *_split(preferred_sources)]
        work_dir.mkdir(parents=True, exist_ok=True)

        msas: dict[af3json.ChainKey, str] = {}
        found_templates: dict[str, list[Any]] = {}
        missed: list[af3json.ChainKey] = []
        downloaded: list[Path] = []
        for molecule_type in af3json.MSA_CHAIN_TYPES:
            hashes = [h for (kind, h) in wanted if kind == molecule_type]
            if not hashes:
                continue
            if molecule_type != "protein" and not typed:
                log.verbose(
                    f"This library only holds protein alignments; skipping {len(hashes)} {molecule_type} chain(s)."
                )
                missed.extend((molecule_type, h) for h in hashes)
                continue
            with_templates = want_templates and molecule_type == "protein"
            results = library.query(
                client,
                hashes=hashes,
                molecule_type=molecule_type if typed else None,
                artifact_types=["msa", "templates"] if with_templates else None,
            )
            for result in results:
                key = (molecule_type, result["seq_hash"])
                label = short_hash(result["seq_hash"])
                hits = result.get("hits") or []
                hit = library.choose_hit(hits, sources, "msa")
                if hit is None:
                    missed.append(key)
                    waiting = len(result.get("in_flight") or [])
                    if any(h.get("artifact_type", "msa") == "msa" for h in hits):
                        have = ", ".join(sorted({str(h.get("source")) for h in hits}))
                        log.info(
                            wording.none_from_sources(label, "msa", have) + "; it will be computed."
                        )
                    else:
                        log.info(wording.no_entry(label, waiting) + "; it will be computed.")
                    continue
                try:
                    file = library.download(
                        hit["osdf_uri"],
                        work_dir / f"{result['seq_hash']}.a3m",
                        expected_sha256=hit.get("a3m_sha256"),
                    )
                    downloaded.append(file)
                    msas[key] = file.read_text()
                    log.info(f"Hit for {label} ({hit.get('source')}); downloaded.")
                except Exception as exc:  # noqa: BLE001 - any failure means "compute it"
                    missed.append(key)
                    log.warn(f"Could not download the cached entry for {label}: {exc}")
                    continue
                template_hit = (
                    library.choose_hit(hits, sources, "templates") if with_templates else None
                )
                if template_hit is not None:
                    try:
                        file = library.download(
                            template_hit["osdf_uri"],
                            work_dir / f"{result['seq_hash']}.templates.json",
                            expected_sha256=template_hit.get("a3m_sha256"),
                        )
                        downloaded.append(file)
                        parsed = json.loads(file.read_text())
                        if isinstance(parsed, list):
                            found_templates[result["seq_hash"]] = parsed
                    except Exception as exc:  # noqa: BLE001
                        log.warn(f"Could not download the cached templates for {label}: {exc}")

        if msas:
            summary["injected"] = af3json.inject(data, msas, found_templates)
            af3json.write_atomic(input_json, data)
            log.info(
                f"Filled in {summary['injected']} chain(s) of {input_json.name} from cached entries."
            )
        else:
            log.info(f"No cached entries used for {input_json.name}; every chain will be computed.")
        summary["missed"] = len(missed)
        if not keep_files:
            for file in downloaded:
                file.unlink(missing_ok=True)

        if claim and missed:
            summary["claims"] = _claim(
                state,
                client,
                missed,
                wanted,
                db_version,
                requester,
                claims_file or work_dir / "msalib_claims.json",
            )
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - never fail the job
        log.warn(f"Lookup skipped: {exc}")
        summary["error"] = str(exc)
        return _finish(state, summary, strict, True)
    _finish(state, summary, strict, False)


def _claim(
    state: State,
    client: Client,
    missed: list[af3json.ChainKey],
    sequences: dict[af3json.ChainKey, str],
    db_version: str | None,
    requester: str | None,
    claims_file: Path,
) -> int:
    log = state.reporter
    if not db_version:
        log.warn("--claim needs --db-version; no claims made.")
        return 0
    if not client.spec.has("POST", "/v1/in-flight/claims"):
        log.verbose("This library has no in-flight claims; none made.")
        return 0
    claims = _load_claims(claims_file)
    made = 0
    for key in missed:
        try:
            answer = client.call(
                "POST",
                "/v1/in-flight/claims",
                json={
                    "sequence": sequences[key],
                    "molecule_type": key[0],
                    "db_version": db_version,
                    "requester": requester,
                    "job_id": os.environ.get("MSALIB_JOB_ID"),
                },
            )
        except Exception as exc:  # noqa: BLE001
            log.verbose(f"Could not claim {short_hash(key[1])}: {exc}")
            continue
        claim_id = answer.get("in_flight_claim_id")
        if claim_id:
            claims[_claim_key(key)] = claim_id
            made += 1
    if claims:
        claims_file.write_text(json.dumps(claims, indent=2) + "\n")
    return made


@app.command("upload")
@app.command("contribute", hidden=True)  # earlier name, still accepted
def upload(
    ctx: typer.Context,
    af_input_dir: Path = typer.Option(
        ...,
        "--af-input-dir",
        help="Directory of the AlphaFold 3 inputs the job ran with (after 'af3 lookup').",
    ),
    af_output_dir: Path = typer.Option(
        ...,
        "--af-output-dir",
        help="AlphaFold 3 data-pipeline output directory (holds *_data.json).",
    ),
    db_version: str = typer.Option(..., "--db-version", help=wording.DB_VERSION),
    requester: str | None = typer.Option(None, "--requester", help=wording.REQUESTER),
    work_dir: Path = typer.Option(
        Path("."), "--work-dir", help="Scratch directory for files being uploaded."
    ),
    visibility: str | None = typer.Option(None, "--visibility", help=wording.VISIBILITY),
    artifact: list[str] = typer.Option([], "--artifact", "-a", help=wording.ARTIFACT_UPLOADS),
    templates: bool = typer.Option(False, "--templates", hidden=True),
    claims_file: Path | None = typer.Option(
        None,
        "--claims-file",
        help="Claim ids recorded by 'af3 lookup --claim' (default: <work-dir>/msalib_claims.json).",
    ),
    upload_retries: int = typer.Option(
        5, "--upload-retries", min=0, help="Retries per file upload after the first try."
    ),
    max_attempts: int = typer.Option(4, "--max-attempts", min=1, help="Tries per library request."),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero on failure instead of 0."),
) -> None:
    """Upload the alignments an AlphaFold 3 job just computed.

    Only chains that had no alignment going in are uploaded, so cached or
    user-supplied alignments are never uploaded back.
    """
    state = get_state(ctx)
    log = state.reporter
    summary: dict[str, Any] = {"uploaded": 0, "already_cached": 0, "skipped": 0}
    claims_path = claims_file or work_dir / "msalib_claims.json"
    try:
        templates = "templates" in _artifacts(artifact, templates)
        if not af_output_dir.is_dir():
            log.info(f"No AlphaFold 3 output directory at {af_output_dir}; nothing to upload.")
            return _finish(state, summary, strict, False)

        had_msa: set[af3json.ChainKey] = set()
        had_templates: set[str] = set()
        for path in sorted(glob.glob(os.path.join(af_input_dir, "*.json"))):
            with contextlib.suppress(Exception):
                for chain in af3json.chains(af3json.load(path)):
                    if chain.has_msa:
                        had_msa.add(chain.key)
                    if chain.has_templates:
                        had_templates.add(chain.seq_hash)

        # (key, sequence, artifact type, payload)
        plan: list[tuple[af3json.ChainKey, str, str, bytes]] = []
        seen: set[tuple[af3json.ChainKey, str]] = set()
        for path in sorted(
            glob.glob(os.path.join(af_output_dir, "**", "*_data.json"), recursive=True)
        ):
            try:
                computed = list(af3json.chains(af3json.load(path)))
            except Exception:  # noqa: BLE001
                continue
            for chain in computed:
                msa = chain.node.get("unpairedMsa")
                if (
                    isinstance(msa, str)
                    and msa.strip()
                    and chain.key not in had_msa
                    and (chain.key, "msa") not in seen
                ):
                    seen.add((chain.key, "msa"))
                    plan.append((chain.key, chain.sequence, "msa", msa.encode()))
                found = chain.node.get("templates")
                if (
                    templates
                    and chain.molecule_type == "protein"
                    and isinstance(found, list)
                    and chain.seq_hash not in had_templates
                    and (chain.key, "templates") not in seen
                ):
                    seen.add((chain.key, "templates"))
                    plan.append(
                        (chain.key, chain.sequence, "templates", json.dumps(found).encode())
                    )

        if not plan:
            log.info("No newly computed alignments to upload.")
            return _finish(state, summary, strict, False)
        log.info(f"Found {len(plan)} newly computed file(s) to upload.")

        client = _job_client(state, max_attempts)
        spec = client.spec
        request = ("POST", "/v1/uploads/request")
        typed = spec.supports_field(*request, "artifact_type")
        claims = _load_claims(claims_path)
        used_claims: set[str] = set()
        work_dir.mkdir(parents=True, exist_ok=True)

        for key, sequence, artifact_type, payload in plan:
            molecule_type, seq_hash = key
            label = f"{short_hash(seq_hash)} ({artifact_type})"
            if (artifact_type != "msa" or molecule_type != "protein") and not typed:
                log.verbose(f"This library only takes protein alignments; skipping {label}.")
                summary["skipped"] += 1
                continue
            suffix = "a3m" if artifact_type == "msa" else "templates.json"
            file = work_dir / f"upload_{seq_hash}.{suffix}"
            claim_id = claims.get(_claim_key(key)) if artifact_type == "msa" else None
            try:
                file.write_bytes(payload)
                result = library.upload(
                    client,
                    file,
                    db_version=db_version,
                    sequence=sequence,
                    molecule_type=molecule_type if typed else None,
                    artifact_type=artifact_type if typed else None,
                    visibility=visibility,
                    requester=requester,
                    in_flight_claim_id=claim_id,
                    explicit={"visibility"} if visibility else None,
                    put_attempts=upload_retries + 1,
                    put_wait=JOB_BACKOFF,
                    log=log.info,
                )
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the rest
                log.warn(f"Could not upload {label}: {exc}")
                summary["skipped"] += 1
                continue
            finally:
                file.unlink(missing_ok=True)
            if claim_id:
                used_claims.add(_claim_key(key))
            if result["outcome"] == "already_cached":
                log.info(wording.already_cached(label) + ".")
                summary["already_cached"] += 1
            else:
                log.info(f"Uploaded {label}: {result.get('status')}.")
                summary["uploaded"] += 1
            summary.setdefault("items", []).append(
                {
                    "seq_hash": seq_hash,
                    "artifact_type": artifact_type,
                    "sha256": sha256_bytes(payload),
                    **{k: result.get(k) for k in ("outcome", "status", "ingestion_id", "osdf_uri")},
                }
            )

        _release_unused(client, claims, used_claims, claims_path, log)
        log.info(
            f"Upload summary: {summary['uploaded']} uploaded, "
            f"{summary['already_cached']} already cached, {summary['skipped']} skipped."
        )
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - never fail the job
        log.warn(f"Upload skipped: {exc}")
        summary["error"] = str(exc)
        return _finish(state, summary, strict, True)
    _finish(state, summary, strict, summary["skipped"] > 0)


def _release_unused(
    client: Client, claims: dict[str, str], used: set[str], claims_path: Path, log
) -> None:
    """Drop claims this job made but did not fulfil, then forget the file."""
    if not claims:
        return
    if client.spec.has("DELETE", "/v1/in-flight/claims/{claim_id}"):
        for key, claim_id in claims.items():
            if key in used:
                continue
            try:
                client.call(
                    "DELETE", "/v1/in-flight/claims/{claim_id}", path_params={"claim_id": claim_id}
                )
            except Exception as exc:  # noqa: BLE001
                log.verbose(f"Could not release claim {claim_id}: {exc}")
    claims_path.unlink(missing_ok=True)
