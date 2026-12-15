"""upload and upload-status."""

from __future__ import annotations

from pathlib import Path

import typer

from msalib import library
from msalib.errors import EXIT_ERROR, UsageError
from msalib.hashing import read_fasta
from msalib.state import get_state


def register(app: typer.Typer) -> None:
    app.command()(upload)
    app.command("upload-status")(upload_status)


def upload(
    ctx: typer.Context,
    file: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="The .a3m alignment (or templates JSON) to contribute.",
    ),
    db_version: str = typer.Option(
        ..., "--db-version", help="Reference database version the file was computed against."
    ),
    sequence: str | None = typer.Option(
        None, "--sequence", help="The query sequence the file belongs to."
    ),
    fasta: Path | None = typer.Option(
        None,
        "--fasta",
        "-f",
        exists=True,
        dir_okay=False,
        help="Single-record FASTA holding that sequence.",
    ),
    seq_hash: str | None = typer.Option(
        None,
        "--seq-hash",
        help="Hash of the sequence, instead of the sequence (needs --seq-length).",
    ),
    seq_length: int | None = typer.Option(
        None, "--seq-length", help="Sequence length, with --seq-hash."
    ),
    molecule_type: str | None = typer.Option(
        None, "--molecule-type", "-m", help="protein, rna or dna (default: protein)."
    ),
    artifact_type: str | None = typer.Option(
        None, "--artifact", "-a", help="msa or templates (default: msa)."
    ),
    source: str | None = typer.Option(
        None, "--source", help="Source to publish under (default: the community source)."
    ),
    visibility: str | None = typer.Option(
        None, "--visibility", help="public or private (default: public)."
    ),
    requester: str | None = typer.Option(
        None, "--requester", help="Name to record the upload under."
    ),
    claim_id: str | None = typer.Option(
        None, "--claim-id", help="In-flight claim this upload fulfils."
    ),
    wait: bool = typer.Option(
        False, "--wait", help="Wait until the library has verified the upload."
    ),
    timeout: float = typer.Option(300, "--timeout", help="Seconds to wait with --wait."),
) -> None:
    """Contribute an alignment to the library (needs the `pelican` client).

    The library hands out a write token for this one object, the file is
    uploaded to OSDF, and the library then verifies and publishes it.
    """
    state = get_state(ctx)
    if fasta:
        records = list(read_fasta(fasta))
        if len(records) != 1:
            raise UsageError(f"{fasta} must hold exactly one sequence (found {len(records)}).")
        if sequence:
            raise UsageError("Give --sequence or --fasta, not both.")
        sequence = records[0][1]
    explicit = {
        name
        for name, value in (
            ("molecule_type", molecule_type),
            ("artifact_type", artifact_type),
            ("visibility", visibility),
            ("in_flight_claim_id", claim_id),
        )
        if value is not None
    }
    client = state.client()
    result = library.contribute(
        client,
        file,
        db_version=db_version,
        sequence=sequence,
        seq_hash=seq_hash,
        seq_length=seq_length,
        molecule_type=molecule_type,
        artifact_type=artifact_type,
        source=source,
        visibility=visibility,
        requester=requester,
        in_flight_claim_id=claim_id,
        explicit=explicit,
        log=state.reporter.info,
    )
    if result["outcome"] == "uploaded" and wait:
        state.reporter.info("Uploaded; waiting for the library to verify it …")
        final = library.wait_for_upload(client, result["ingestion_id"], timeout=timeout)
        result.update(final)

    def render() -> None:
        if result["outcome"] == "already_cached":
            state.reporter.text(
                f"Already cached, nothing uploaded: {result.get('osdf_uri', '(existing entry)')}"
            )
            return
        state.reporter.fields(
            result, ["ingestion_id", "status", "reject_reason", "osdf_uri", "visibility"]
        )
        if result.get("status") not in library.FINAL_UPLOAD_STATES:
            state.reporter.info(f"Check later with: msalib upload-status {result['ingestion_id']}")

    state.reporter.result(result, render)
    if result.get("status") == "rejected":
        raise typer.Exit(EXIT_ERROR)


def upload_status(
    ctx: typer.Context,
    ingestion_id: str = typer.Argument(..., help="The ingestion id an upload returned."),
    wait: bool = typer.Option(False, "--wait", help="Wait for a final verdict."),
    timeout: float = typer.Option(300, "--timeout", help="Seconds to wait with --wait."),
) -> None:
    """Show where an upload stands: pending, being verified, available or rejected."""
    state = get_state(ctx)
    client = state.client()
    result = (
        library.wait_for_upload(client, ingestion_id, timeout=timeout)
        if wait
        else library.upload_status(client, ingestion_id)
    )
    state.reporter.result(
        result,
        lambda: state.reporter.fields(
            result, ["ingestion_id", "status", "reject_reason", "osdf_uri"]
        ),
    )
    if result.get("status") == "rejected":
        raise typer.Exit(EXIT_ERROR)
