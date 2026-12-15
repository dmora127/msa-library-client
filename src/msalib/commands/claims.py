"""claims: tell the library an alignment is being computed, so others can wait."""

from __future__ import annotations

import typer

from msalib.commands import wording
from msalib.errors import UsageError
from msalib.state import get_state

app = typer.Typer(
    help="In-flight claims: announce that you are computing an alignment.", no_args_is_help=True
)


@app.command("create")
def create(
    ctx: typer.Context,
    sequence: str | None = typer.Argument(None, help="The sequence being computed."),
    db_version: str = typer.Option(..., "--db-version", help=wording.DB_VERSION_CLAIM),
    seq_hash: str | None = typer.Option(
        None, "--seq-hash", help="Hash of the sequence, instead of the sequence."
    ),
    seq_length: int | None = typer.Option(
        None, "--seq-length", help="Sequence length, with --seq-hash."
    ),
    molecule_type: str | None = typer.Option(
        None, "--molecule-type", "-m", help="protein, rna or dna."
    ),
    artifact_type: str | None = typer.Option(None, "--artifact", "-a", help="msa or templates."),
    requester: str | None = typer.Option(None, "--requester", help=wording.REQUESTER_CLAIM),
    job_id: str | None = typer.Option(
        None, "--job-id", help="Your job's id, for your own reference."
    ),
    expected_duration: int | None = typer.Option(
        None, "--expected-seconds", help="How long the computation should take."
    ),
) -> None:
    """Claim a sequence. The answer lists anyone already computing it."""
    if (sequence is None) == (seq_hash is None):
        raise UsageError("Give the sequence or --seq-hash (not both).")
    state = get_state(ctx)
    claim = state.client().call(
        "POST",
        "/v1/in-flight/claims",
        json={
            "sequence": sequence,
            "seq_hash": seq_hash,
            "seq_length": seq_length,
            "molecule_type": molecule_type,
            "artifact_type": artifact_type,
            "db_version": db_version,
            "requester": requester,
            "job_id": job_id,
            "expected_duration_seconds": expected_duration,
        },
    )

    def render() -> None:
        state.reporter.fields(
            claim,
            ["in_flight_claim_id", "status", "reason", "seq_hash", "db_version", "expires_at"],
        )
        others = claim.get("others") or []
        if others:
            state.reporter.info(f"{len(others)} other claim(s) on this sequence:")
            state.reporter.table(
                ["status", "db version", "age (s)", "expected (s)", "expires"],
                [
                    [
                        o.get("status"),
                        o.get("db_version"),
                        o.get("age_seconds"),
                        o.get("expected_duration_seconds"),
                        o.get("expires_at"),
                    ]
                    for o in others
                ],
            )

    state.reporter.result(claim, render)


@app.command("heartbeat")
def heartbeat(
    ctx: typer.Context,
    claim_id: str = typer.Argument(..., help="The claim id."),
    status: str | None = typer.Option(None, "--status", help="claimed or running."),
    expected_duration: int | None = typer.Option(
        None, "--expected-seconds", help="Updated time estimate."
    ),
) -> None:
    """Keep a claim alive while the computation runs."""
    state = get_state(ctx)
    body = {"status": status, "expected_duration_seconds": expected_duration}
    result = state.client().call(
        "POST",
        "/v1/in-flight/claims/{claim_id}/heartbeat",
        path_params={"claim_id": claim_id},
        json=body if any(v is not None for v in body.values()) else None,
    )
    state.reporter.result(result, lambda: state.reporter.fields(result))


@app.command("release")
def release(ctx: typer.Context, claim_id: str = typer.Argument(..., help="The claim id.")) -> None:
    """Give up a claim (for example when the job failed)."""
    state = get_state(ctx)
    state.client().call(
        "DELETE", "/v1/in-flight/claims/{claim_id}", path_params={"claim_id": claim_id}
    )
    state.reporter.result(
        {"released": claim_id}, lambda: state.reporter.success(f"Released {claim_id}.")
    )
