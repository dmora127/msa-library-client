"""user: who the library takes the caller to be, and their uploads."""

from __future__ import annotations

import typer

from msalib.commands.entries import paged
from msalib.output import short_hash, short_time
from msalib.state import get_state

app = typer.Typer(help="Your identity and your own uploads.", no_args_is_help=True)


@app.command("whoami")
def whoami(ctx: typer.Context) -> None:
    """Show your identity and what the library lets you do."""
    state = get_state(ctx)
    me = state.client().call("GET", "/v1/user")

    def render() -> None:
        counts = me.get("contributions") or {}
        state.reporter.fields(
            {
                "name": me.get("requester"),
                "subject": me.get("sub"),
                "issuer": me.get("issuer"),
                "groups": ", ".join(me.get("groups") or []) or "-",
                "can upload": me.get("can_upload"),
                "admin": me.get("is_admin"),
                "similarity search": me.get("can_use_similarity_search"),
                "uploads": ", ".join(f"{k}: {v}" for k, v in counts.items()) or "-",
            }
        )
        enrollment = me.get("enrollment")
        if enrollment:
            state.reporter.info(
                f"{enrollment.get('message', '')} {enrollment.get('url', '')}".strip()
            )

    state.reporter.result(me, render)


@app.command("uploads")
@app.command("contributions", hidden=True)  # the API's name for them, still accepted
def uploads(
    ctx: typer.Context,
    limit: int = typer.Option(50, "--limit", "-n", min=1, help="How many uploads to show."),
    all_pages: bool = typer.Option(False, "--all", help="Show every upload."),
    cursor: str | None = typer.Option(
        None, "--cursor", help="Continue from a previous page's cursor."
    ),
) -> None:
    """List your own uploads, newest first, including pending and rejected ones."""
    state = get_state(ctx)
    items, next_cursor = paged(
        state.client(),
        "/v1/user/contributions",
        {"cursor": cursor},
        explicit=set(),
        page_size=200 if all_pages else min(limit, 200),
        max_items=10**9 if all_pages else limit,
    )

    def render() -> None:
        state.reporter.table(
            [
                "requested",
                "status",
                "sequence",
                "kind",
                "visibility",
                "species",
                "ingestion id",
                "detail",
            ],
            [
                [
                    short_time(c.get("created_at")),
                    c.get("status"),
                    short_hash(c.get("seq_hash")),
                    f"{c.get('molecule_type', 'protein')}/{c.get('artifact_type', 'msa')}",
                    c.get("visibility"),
                    c.get("species"),
                    c.get("ingestion_id"),
                    c.get("reject_reason") or c.get("osdf_uri"),
                ]
                for c in items
            ],
        )
        if next_cursor:
            state.reporter.info(f"More follow. Continue with: --cursor {next_cursor}")

    state.reporter.result({"items": items, "next_cursor": next_cursor}, render)
