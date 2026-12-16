"""admin: operate a library. Every command needs an admin credential."""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import typer

from msalib.errors import UsageError
from msalib.hashing import sha256_file
from msalib.output import human_size, short_hash, short_time
from msalib.state import State, confirm, get_state

app = typer.Typer(help="Administer a library (admin credential required).", no_args_is_help=True)
config_app = typer.Typer(help="Runtime settings.", no_args_is_help=True)
sources_app = typer.Typer(help="Alignment sources.", no_args_is_help=True)
maintenance_app = typer.Typer(help="Housekeeping runs.", no_args_is_help=True)
similarity_app = typer.Typer(help="Similarity-search indexes.", no_args_is_help=True)
classification_app = typer.Typer(help="Species / name classification.", no_args_is_help=True)
jobs_app = typer.Typer(help="Classification jobs.", no_args_is_help=True)
auth_cache_app = typer.Typer(help="The library's cache of verified tokens.", no_args_is_help=True)
claims_app = typer.Typer(help="In-flight claims, with their owners.", no_args_is_help=True)
downtime_app = typer.Typer(
    help="Take routes of the library down for a while, with a message.", no_args_is_help=True
)

app.add_typer(config_app, name="config")
app.add_typer(sources_app, name="sources")
app.add_typer(maintenance_app, name="maintenance")
app.add_typer(similarity_app, name="similarity")
app.add_typer(classification_app, name="classification")
classification_app.add_typer(jobs_app, name="jobs")
app.add_typer(auth_cache_app, name="auth-cache")
app.add_typer(claims_app, name="claims")
app.add_typer(downtime_app, name="downtime")


def _show(state: State, result: Any) -> None:
    """Print one object as fields, a list as JSON lines of fields, or JSON."""
    if state.reporter.json_mode or not isinstance(result, dict):
        state.reporter.json(result)
    else:
        state.reporter.fields(result)


def _call(ctx: typer.Context, method: str, path: str, **kwargs: Any) -> tuple[State, Any]:
    state = get_state(ctx)
    return state, state.client().call(method, path, admin=True, **kwargs)


# -- config -------------------------------------------------------------------


@config_app.command("get")
def config_get(ctx: typer.Context) -> None:
    """Show the runtime settings."""
    state, result = _call(ctx, "GET", "/v1/admin/config")
    _show(state, result)


@config_app.command("set")
def config_set(
    ctx: typer.Context,
    assignments: list[str] = typer.Argument(
        ..., help="One or more name=value, e.g. token_ttl_seconds=1200."
    ),
) -> None:
    """Change runtime settings. Names are the ones 'admin config get' shows."""
    body: dict[str, Any] = {}
    for item in assignments:
        if "=" not in item:
            raise UsageError(f"Expected name=value, got '{item}'")
        key, value = item.split("=", 1)
        body[key] = int(value) if value.lstrip("-").isdigit() else value
    state, result = _call(ctx, "PUT", "/v1/admin/config", json=body, explicit=set(body))
    _show(state, result)


# -- namespaces ---------------------------------------------------------------


@app.command("namespaces")
def namespaces(ctx: typer.Context) -> None:
    """Storage namespaces with usage, capacity and whether they accept uploads."""
    state, result = _call(ctx, "GET", "/v1/admin/namespaces")
    state.reporter.result(
        result,
        lambda: state.reporter.table(
            [
                "namespace",
                "enabled",
                "accepting",
                "used",
                "capacity",
                "headroom %",
                "entries",
                "in flight",
            ],
            [
                [
                    n.get("namespace"),
                    n.get("enabled"),
                    n.get("accepting"),
                    human_size(n.get("used_bytes")),
                    human_size(n.get("capacity_bytes")),
                    n.get("headroom_pct"),
                    n.get("available_count"),
                    n.get("inflight_count"),
                ]
                for n in result
            ],
        ),
    )


# -- sources ------------------------------------------------------------------


@sources_app.command("list")
def sources_list(ctx: typer.Context) -> None:
    """List sources and whether each is enabled."""
    state, result = _call(ctx, "GET", "/v1/admin/sources")
    state.reporter.result(
        result,
        lambda: state.reporter.table(
            ["name", "enabled", "idle ttl (days)", "notes"],
            [
                [s.get("name"), s.get("enabled"), s.get("idle_ttl_days"), s.get("notes")]
                for s in result
            ],
        ),
    )


@sources_app.command("update")
def sources_update(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Source name."),
    enabled: bool | None = typer.Option(
        None, "--enable/--disable", help="Show or hide the source's entries."
    ),
    idle_ttl_days: int | None = typer.Option(
        None, "--idle-ttl-days", help="Days without a query before an entry is retired."
    ),
    notes: str | None = typer.Option(None, "--notes", help="Free-text notes."),
    rename: str | None = typer.Option(None, "--rename", help="New name for the source."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Enable, disable or edit a source."""
    body = {"enabled": enabled, "idle_ttl_days": idle_ttl_days, "notes": notes, "name": rename}
    explicit = {key for key, value in body.items() if value is not None}
    if not explicit:
        raise UsageError("Nothing to change: give at least one of the flags.")
    if enabled is False:
        confirm(get_state(ctx), f"Hide every entry of source '{name}' from queries?", yes=yes)
    state, result = _call(
        ctx,
        "PUT",
        "/v1/admin/sources/{name}",
        path_params={"name": name},
        json=body,
        explicit=explicit,
    )
    _show(state, result)


# -- maintenance --------------------------------------------------------------


@maintenance_app.command("run")
def maintenance_run(
    ctx: typer.Context,
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Retire idle entries, then delete the objects of retired ones."""
    confirm(get_state(ctx), "Retire idle entries and delete the objects of retired ones?", yes=yes)
    state, result = _call(ctx, "POST", "/v1/admin/maintenance/run")
    _show(state, result)


@maintenance_app.command("sweep-ingestions")
def sweep_ingestions(
    ctx: typer.Context,
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report what would happen without changing anything."
    ),
    limit: int | None = typer.Option(None, "--limit", help="Most uploads to look at."),
    min_age_minutes: int | None = typer.Option(None, "--min-age-minutes"),
    max_age_hours: int | None = typer.Option(None, "--max-age-hours"),
    budget_seconds: int | None = typer.Option(None, "--budget-seconds"),
) -> None:
    """Re-check uploads that were never completed; expire the ones too old."""
    body = {
        "dry_run": dry_run,
        "limit": limit,
        "min_age_minutes": min_age_minutes,
        "max_age_hours": max_age_hours,
        "budget_seconds": budget_seconds,
    }
    state, result = _call(
        ctx, "POST", "/v1/admin/maintenance/sweep-ingestions", json=body, timeout=900
    )

    def render() -> None:
        state.reporter.fields({k: v for k, v in result.items() if k != "items"})
        if result.get("items"):
            state.reporter.table(
                ["id", "was", "age (s)", "outcome", "detail"],
                [
                    [
                        i.get("id"),
                        i.get("status_before"),
                        i.get("age_seconds"),
                        i.get("outcome"),
                        i.get("detail"),
                    ]
                    for i in result["items"]
                ],
            )

    state.reporter.result(result, render)


@maintenance_app.command("prune-in-flight")
def prune_in_flight(
    ctx: typer.Context,
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Count expired claims without deleting them."
    ),
) -> None:
    """Delete in-flight claims that have expired."""
    state, result = _call(
        ctx, "POST", "/v1/admin/maintenance/prune-in-flight", json={"dry_run": dry_run}
    )
    _show(state, result)


@maintenance_app.command("reclassify")
def maintenance_reclassify(
    ctx: typer.Context,
    limit: int | None = typer.Option(None, "--limit", help="Batch size."),
    after_id: int | None = typer.Option(None, "--after-id", help="Only entries with a larger id."),
) -> None:
    """Re-run classification on one batch of unclassified entries."""
    state, result = _call(
        ctx,
        "POST",
        "/v1/admin/maintenance/reclassify",
        params={"limit": limit, "after_id": after_id},
        timeout=900,
    )
    _show(state, result)


# -- ingest / reclassify ---------------------------------------------------------


@app.command("ingest")
def ingest(
    ctx: typer.Context,
    source: str = typer.Option(..., "--source", help="Source to publish under."),
    db_version: str = typer.Option(..., "--db-version"),
    file: Path | None = typer.Option(
        None,
        "--file",
        exists=True,
        dir_okay=False,
        help="Local copy of the object; its size and SHA-256 are declared.",
    ),
    size: int | None = typer.Option(None, "--size", help="Object size in bytes (without --file)."),
    sha256: str | None = typer.Option(None, "--sha256", help="Object SHA-256 (without --file)."),
    osdf_uri: str | None = typer.Option(
        None, "--osdf-uri", help="Where the object is (or will be)."
    ),
    sequence: str | None = typer.Option(None, "--sequence"),
    seq_hash: str | None = typer.Option(None, "--seq-hash"),
    seq_length: int | None = typer.Option(None, "--seq-length"),
    molecule_type: str | None = typer.Option(None, "--molecule-type", "-m"),
    artifact_type: str | None = typer.Option(None, "--artifact", "-a"),
    species: str | None = typer.Option(None, "--species"),
    query_name: str | None = typer.Option(None, "--query-name"),
    n_sequences: int | None = typer.Option(None, "--n-sequences"),
    requester: str | None = typer.Option(None, "--requester"),
    skip_verify: bool = typer.Option(
        False,
        "--skip-verify",
        help="Publish on the declared size and digest without fetching the object.",
    ),
) -> None:
    """Register an object that already is (or is about to be) on the origin."""
    if file:
        size, sha256 = file.stat().st_size, sha256_file(file)
    if not size or not sha256:
        raise UsageError("Give --file, or both --size and --sha256.")
    body = {
        "sequence": sequence,
        "seq_hash": seq_hash,
        "seq_length": seq_length,
        "molecule_type": molecule_type,
        "artifact_type": artifact_type,
        "source": source,
        "db_version": db_version,
        "osdf_uri": osdf_uri,
        "declared_size_bytes": size,
        "declared_sha256": sha256,
        "requester": requester,
        "species": species,
        "query_name": query_name,
        "n_sequences": n_sequences,
        "skip_verify": skip_verify or None,
    }
    explicit = {k for k in ("molecule_type", "artifact_type") if body[k] is not None}
    state, result = _call(ctx, "POST", "/v1/admin/ingest", json=body, explicit=explicit)
    _show(state, result)


@app.command("reclassify")
def reclassify(
    ctx: typer.Context,
    sequence_id: int = typer.Option(..., "--sequence-id"),
    sequence_hash: str = typer.Option(..., "--sequence-hash"),
    species: str = typer.Option(..., "--species"),
    query_name: str = typer.Option(..., "--query-name"),
    accession: str | None = typer.Option(None, "--accession"),
    taxon_id: int | None = typer.Option(None, "--taxon-id"),
) -> None:
    """Record the classification of one sequence."""
    body = {
        "sequence_id": sequence_id,
        "sequence_hash": sequence_hash,
        "species": species,
        "query_name": query_name,
        "accession": accession,
        "taxon_id": taxon_id,
    }
    state, result = _call(ctx, "POST", "/v1/admin/reclassify", json=body)
    _show(state, result)


# -- similarity ---------------------------------------------------------------


@similarity_app.command("status")
def similarity_status(ctx: typer.Context) -> None:
    """Similarity-search mode, thresholds and active index generations."""
    state, result = _call(ctx, "GET", "/v1/admin/similarity/status")
    _show(state, result)


@similarity_app.command("nightly-build")
def similarity_nightly(ctx: typer.Context) -> None:
    """Build and publish a new full index. Runs until done (can take long)."""
    state, result = _call(ctx, "POST", "/v1/admin/similarity/nightly-build", timeout=7200)
    _show(state, result)


@similarity_app.command("delta-refresh")
def similarity_delta(ctx: typer.Context) -> None:
    """Rebuild the index of sequences added since the last full build."""
    state, result = _call(ctx, "POST", "/v1/admin/similarity/delta-refresh", timeout=3600)
    _show(state, result)


# -- classification -----------------------------------------------------------


@classification_app.command("pending-fasta")
def pending_fasta(
    ctx: typer.Context,
    output: Path | None = typer.Option(
        None, "--output", "-o", help="File to write (default: stdout)."
    ),
    min_length: int | None = typer.Option(None, "--min-length"),
    max_length: int | None = typer.Option(None, "--max-length"),
    limit: int | None = typer.Option(None, "--limit"),
    molecule_type: str | None = typer.Option(None, "--molecule-type", "-m"),
) -> None:
    """Export the sequences still waiting for classification as FASTA."""
    params = {
        "min_length": min_length,
        "max_length": max_length,
        "limit": limit,
        "molecule_type": molecule_type,
    }
    state, result = _call(
        ctx,
        "GET",
        "/v1/admin/classification/pending.fa",
        params=params,
        explicit={"molecule_type"} if molecule_type else None,
        timeout=900,
    )
    text = result if isinstance(result, str) else ""
    if output:
        output.write_text(text)
        state.reporter.success(f"Wrote {text.count('>')} sequence(s) to {output}")
    else:
        sys.stdout.write(text)


def _job_table(state: State, jobs: list[dict[str, Any]]) -> None:
    state.reporter.table(
        ["job", "status", "kind", "sequences", "posted", "exit", "created", "last error"],
        [
            [
                j.get("job_id"),
                j.get("status"),
                j.get("molecule_type"),
                j.get("sequence_count"),
                j.get("posted_so_far"),
                j.get("exit_code"),
                short_time(j.get("created_at")),
                short_hash(j.get("last_error"), 40),
            ]
            for j in jobs
        ],
    )


@jobs_app.command("list")
def jobs_list(
    ctx: typer.Context,
    active: bool = typer.Option(False, "--active", help="Only queued or running jobs."),
    limit: int | None = typer.Option(None, "--limit", "-n"),
) -> None:
    """List classification jobs."""
    state, result = _call(
        ctx,
        "GET",
        "/v1/admin/classification/jobs",
        params={"active": active or None, "limit": limit},
    )
    state.reporter.result(result, lambda: _job_table(state, result))


@jobs_app.command("get")
def jobs_get(ctx: typer.Context, job_id: str = typer.Argument(...)) -> None:
    """Show one classification job."""
    state, result = _call(
        ctx, "GET", "/v1/admin/classification/jobs/{job_id}", path_params={"job_id": job_id}
    )
    _show(state, result)


@jobs_app.command("submit")
def jobs_submit(
    ctx: typer.Context,
    min_length: int | None = typer.Option(None, "--min-length"),
    max_length: int | None = typer.Option(None, "--max-length"),
    limit: int | None = typer.Option(None, "--limit"),
    molecule_type: str | None = typer.Option(None, "--molecule-type", "-m"),
) -> None:
    """Export the pending sequences and hand them to the classification pipeline."""
    body = {
        "min_length": min_length,
        "max_length": max_length,
        "limit": limit,
        "molecule_type": molecule_type,
    }
    state, result = _call(
        ctx,
        "POST",
        "/v1/admin/classification/jobs/submit",
        json=body if any(v is not None for v in body.values()) else None,
        explicit={"molecule_type"} if molecule_type else None,
        timeout=600,
    )
    _show(state, result)


@jobs_app.command("create")
def jobs_create(
    ctx: typer.Context,
    job_id: str = typer.Option(..., "--job-id"),
    input_name: str = typer.Option(..., "--input-name"),
    sequence_count: int = typer.Option(..., "--sequence-count"),
    residue_count: int | None = typer.Option(None, "--residue-count"),
    input_bytes: int | None = typer.Option(None, "--input-bytes"),
    molecule_type: str | None = typer.Option(None, "--molecule-type", "-m"),
) -> None:
    """Record a job that was submitted to the pipeline by other means."""
    body = {
        "job_id": job_id,
        "input_name": input_name,
        "sequence_count": sequence_count,
        "residue_count": residue_count,
        "input_bytes": input_bytes,
        "molecule_type": molecule_type,
    }
    state, result = _call(
        ctx,
        "POST",
        "/v1/admin/classification/jobs",
        json=body,
        explicit={"molecule_type"} if molecule_type else None,
    )
    _show(state, result)


@jobs_app.command("poll")
def jobs_poll(
    ctx: typer.Context,
    job_id: str | None = typer.Argument(None, help="One job; omit to poll every active job."),
) -> None:
    """Ask the pipeline for job status and store it."""
    if job_id:
        state, result = _call(
            ctx,
            "POST",
            "/v1/admin/classification/jobs/{job_id}/poll",
            path_params={"job_id": job_id},
            timeout=300,
        )
        state.reporter.result(result, lambda: _job_table(state, [result.get("job", {})]))
        return
    state, result = _call(ctx, "POST", "/v1/admin/classification/jobs/poll", timeout=600)

    def render() -> None:
        _job_table(state, [p.get("job", {}) for p in result.get("polled", [])])
        for failure in result.get("failed", []):
            state.reporter.warn(f"poll failed: {json.dumps(failure)}")

    state.reporter.result(result, render)


@jobs_app.command("set-status")
def jobs_set_status(
    ctx: typer.Context,
    job_id: str = typer.Argument(...),
    status_json: str = typer.Argument(
        ..., help="The pipeline's status report as JSON, @FILE, or @- for stdin."
    ),
) -> None:
    """Store one status report for a job, as the pipeline produced it."""
    text = (
        sys.stdin.read()
        if status_json == "@-"
        else Path(status_json[1:]).read_text()
        if status_json.startswith("@")
        else status_json
    )
    try:
        body = json.loads(text)
    except ValueError as exc:
        raise UsageError(f"Not valid JSON: {exc}") from exc
    state, result = _call(
        ctx,
        "PUT",
        "/v1/admin/classification/jobs/{job_id}/status",
        path_params={"job_id": job_id},
        json=body,
        shape=False,
    )
    _show(state, result)


# -- auth cache ---------------------------------------------------------------


@auth_cache_app.command("stats")
def auth_cache_stats(ctx: typer.Context) -> None:
    """How many verified tokens the library is holding."""
    state, result = _call(ctx, "GET", "/v1/admin/auth/cache")
    _show(state, result)


@auth_cache_app.command("flush")
def auth_cache_flush(
    ctx: typer.Context,
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Forget every cached token, so each is verified again on next use."""
    confirm(get_state(ctx), "Forget every cached token?", yes=yes)
    state, result = _call(ctx, "POST", "/v1/admin/auth/cache/flush")
    _show(state, result)


@auth_cache_app.command("evict")
def auth_cache_evict(
    ctx: typer.Context,
    sub: str | None = typer.Option(None, "--sub", help="Token subject to evict."),
    requester: str | None = typer.Option(None, "--requester", help="Requester name to evict."),
) -> None:
    """Forget the cached tokens of one user."""
    if not sub and not requester:
        raise UsageError("Give --sub or --requester.")
    state, result = _call(
        ctx, "POST", "/v1/admin/auth/cache/evict", json={"sub": sub, "requester": requester}
    )
    _show(state, result)


# -- in-flight claims ---------------------------------------------------------


@claims_app.command("list")
def claims_list(
    ctx: typer.Context,
    seq_hash: str | None = typer.Option(None, "--seq-hash", help="Only claims on this sequence."),
    include_expired: bool = typer.Option(False, "--include-expired"),
    limit: int | None = typer.Option(None, "--limit", "-n"),
) -> None:
    """List in-flight claims, oldest first, with requester and job id."""
    state, result = _call(
        ctx,
        "GET",
        "/v1/admin/in-flight/claims",
        params={"seq_hash": seq_hash, "include_expired": include_expired or None, "limit": limit},
    )
    state.reporter.result(
        result,
        lambda: state.reporter.table(
            [
                "id",
                "sequence",
                "kind",
                "status",
                "requester",
                "job",
                "age (s)",
                "expires",
                "expired",
            ],
            [
                [
                    c.get("id"),
                    short_hash(c.get("seq_hash")),
                    f"{c.get('molecule_type')}/{c.get('artifact_type')}",
                    c.get("status"),
                    c.get("requester"),
                    c.get("job_id"),
                    c.get("age_seconds"),
                    short_time(c.get("expires_at")),
                    c.get("expired"),
                ]
                for c in result
            ],
        ),
    )


@claims_app.command("delete")
def claims_delete(
    ctx: typer.Context,
    claim_id: str = typer.Argument(..., help="The claim id."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Delete one in-flight claim."""
    confirm(get_state(ctx), f"Delete claim {claim_id}?", yes=yes)
    state, _ = _call(
        ctx, "DELETE", "/v1/admin/in-flight/claims/{claim_id}", path_params={"claim_id": claim_id}
    )
    state.reporter.result(
        {"deleted": claim_id}, lambda: state.reporter.success(f"Deleted {claim_id}.")
    )


# -- downtime -----------------------------------------------------------------

DOWNTIME = "/v1/admin/routes/downtime"
DOWNTIME_ONE = "/v1/admin/routes/downtime/{downtime_id}"
WHEN = "An ISO time (local unless it carries a zone), 'now', or an offset such as +30m, +2h, +1d."
_OFFSET = re.compile(r"^\+(\d+)([smhd])$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}
CLEARABLE = {
    "retry-after": "retry_after_seconds",
    "starts-at": "starts_at",
    "ends-at": "ends_at",
    "note": "note",
}


def _when(value: str | None, flag: str) -> str | None:
    """A time given on the command line, as the UTC timestamp the library takes."""
    if value is None:
        return None
    text = value.strip()
    offset = _OFFSET.match(text)
    if text.lower() == "now":
        moment = datetime.now(UTC)
    elif offset:
        moment = datetime.now(UTC) + timedelta(**{_UNITS[offset[2]]: int(offset[1])})
    else:
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise UsageError(
                f"'{value}' is not a time {flag} understands.",
                hint="Use e.g. 2027-01-05T08:00, 2027-01-05T14:00Z, now or +2h.",
            ) from None
        moment = moment.astimezone(UTC)  # no zone given: the local one
    return moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _match(path: str | None, methods: list[str]) -> dict[str, Any] | None:
    if path is None:
        return None
    return {"path": path, **({"methods": [m.upper() for m in methods]} if methods else {})}


def _routes(downtime: dict[str, Any]) -> str:
    match = downtime.get("match") or {}
    methods = ",".join(match.get("methods") or []) or "any"
    return f"{methods} {match.get('path', '')}"


def _show_downtime(state: State, downtime: dict[str, Any], done: str) -> None:
    def render() -> None:
        state.reporter.success(done)
        state.reporter.fields({**downtime, "match": _routes(downtime)})

    state.reporter.result(downtime, render)


@downtime_app.command("list")
def downtime_list(
    ctx: typer.Context,
    only: str | None = typer.Option(
        None, "--state", help="Only downtimes in this state: scheduled, active or expired."
    ),
) -> None:
    """List the declared downtimes; the first active one matching a route wins."""
    state, result = _call(ctx, "GET", DOWNTIME, params={"state": only}, explicit={"state"})
    store = result.get("store") or {}
    if store.get("error"):
        state.reporter.warn(f"the downtime file {store.get('file')} is invalid: {store['error']}")
    downtimes = result.get("downtimes") or []
    state.reporter.result(
        result,
        lambda: state.reporter.table(
            ["id", "state", "routes", "answer", "starts", "ends", "admins pass", "message"],
            [
                [
                    d.get("id"),
                    d.get("state"),
                    _routes(d),
                    d.get("status_code"),
                    short_time(d.get("starts_at")),
                    short_time(d.get("ends_at")),
                    d.get("allow_admins"),
                    d.get("message"),
                ]
                for d in downtimes
            ],
            empty="No downtimes declared.",
        ),
    )


@downtime_app.command("create")
def downtime_create(
    ctx: typer.Context,
    path: str = typer.Argument(..., help="The route pattern to take down, e.g. '/v1/uploads/*'."),
    message: str = typer.Option(..., "--message", "-m", help="What callers are told."),
    method: list[str] = typer.Option(
        [], "--method", help="Only this HTTP method; repeat for more (default: every method)."
    ),
    status_code: int | None = typer.Option(
        None, "--status-code", min=400, max=599, help="HTTP status to answer with (default 503)."
    ),
    retry_after: int | None = typer.Option(
        None, "--retry-after", min=1, help="Seconds callers are told to wait before retrying."
    ),
    starts_at: str | None = typer.Option(
        None, "--starts-at", help=f"When it begins (default: now). {WHEN}"
    ),
    ends_at: str | None = typer.Option(
        None, "--ends-at", help=f"When it ends (default: until ended). {WHEN}"
    ),
    allow_admins: bool = typer.Option(
        False, "--allow-admins", help="Let admins through while it is active."
    ),
    note: str | None = typer.Option(None, "--note", help="A note for other admins."),
    downtime_id: str | None = typer.Option(
        None, "--id", help="An id of your choosing (default: the library picks one)."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Declare a downtime: matching routes answer with the message instead of working."""
    state = get_state(ctx)
    body = {
        "match": _match(path, method),
        "message": message,
        "status_code": status_code,
        "retry_after_seconds": retry_after,
        "starts_at": _when(starts_at, "--starts-at"),
        "ends_at": _when(ends_at, "--ends-at"),
        "allow_admins": allow_admins or None,
        "note": note,
        "id": downtime_id,
    }
    state.client().spec.require("POST", DOWNTIME)
    begins = f"from {body['starts_at']}" if body["starts_at"] else "now"
    until = f"until {body['ends_at']}" if body["ends_at"] else "until it is ended"
    confirm(state, f"Take {_routes(body)} down {begins}, {until}?", yes=yes)
    _, result = _call(ctx, "POST", DOWNTIME, json=body)
    _show_downtime(state, result, f"Declared downtime {result.get('id')}.")


@downtime_app.command("update")
def downtime_update(
    ctx: typer.Context,
    downtime_id: str = typer.Argument(..., help="The downtime id."),
    path: str | None = typer.Option(None, "--path", help="A new route pattern."),
    method: list[str] = typer.Option(
        [], "--method", help="With --path: only this HTTP method; repeat for more."
    ),
    message: str | None = typer.Option(None, "--message", "-m", help="What callers are told."),
    status_code: int | None = typer.Option(
        None, "--status-code", min=400, max=599, help="HTTP status to answer with."
    ),
    retry_after: int | None = typer.Option(
        None, "--retry-after", min=1, help="Seconds callers are told to wait before retrying."
    ),
    starts_at: str | None = typer.Option(None, "--starts-at", help=f"When it begins. {WHEN}"),
    ends_at: str | None = typer.Option(None, "--ends-at", help=f"When it ends. {WHEN}"),
    allow_admins: bool | None = typer.Option(
        None, "--allow-admins/--no-allow-admins", help="Whether admins are let through."
    ),
    note: str | None = typer.Option(None, "--note", help="A note for other admins."),
    clear: list[str] = typer.Option(
        [], "--clear", help="Unset a value: retry-after, starts-at, ends-at or note. Repeatable."
    ),
) -> None:
    """Change a downtime, e.g. extend it with --ends-at. Only what you give is changed."""
    if method and path is None:
        raise UsageError("--method needs --path: the two are replaced together.")
    body: dict[str, Any] = {
        "match": _match(path, method),
        "message": message,
        "status_code": status_code,
        "retry_after_seconds": retry_after,
        "starts_at": _when(starts_at, "--starts-at"),
        "ends_at": _when(ends_at, "--ends-at"),
        "allow_admins": allow_admins,
        "note": note,
    }
    body = {k: v for k, v in body.items() if v is not None}
    for name in clear:
        if name not in CLEARABLE:
            raise UsageError(
                f"'{name}' is not valid for --clear. Use {', '.join(CLEARABLE)}.",
            )
        if CLEARABLE[name] in body:
            raise UsageError(f"--clear {name} contradicts the new value given for it.")
        body[CLEARABLE[name]] = None
    if not body:
        raise UsageError("Nothing to change: give at least one flag.")
    state, result = _call(
        ctx, "PATCH", DOWNTIME_ONE, path_params={"downtime_id": downtime_id}, json=body, shape=False
    )
    _show_downtime(state, result, f"Updated downtime {downtime_id}.")


@downtime_app.command("end")
def downtime_end(
    ctx: typer.Context, downtime_id: str = typer.Argument(..., help="The downtime id.")
) -> None:
    """End a downtime now; it stays listed as expired."""
    state, result = _call(
        ctx,
        "PATCH",
        DOWNTIME_ONE,
        path_params={"downtime_id": downtime_id},
        json={"ends_at": _when("now", "")},
        shape=False,
    )
    _show_downtime(state, result, f"Ended downtime {downtime_id}.")


@downtime_app.command("delete")
def downtime_delete(
    ctx: typer.Context,
    downtime_id: str = typer.Argument(..., help="The downtime id."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Remove a downtime declaration altogether."""
    confirm(get_state(ctx), f"Delete downtime {downtime_id}?", yes=yes)
    state, _ = _call(ctx, "DELETE", DOWNTIME_ONE, path_params={"downtime_id": downtime_id})
    state.reporter.result(
        {"deleted": downtime_id}, lambda: state.reporter.success(f"Deleted {downtime_id}.")
    )
