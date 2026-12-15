"""entries: browse the library without a sequence in hand."""

from __future__ import annotations

from typing import Any

import typer

from msalib.client import Client
from msalib.output import human_size, short_hash, short_time
from msalib.state import confirm, get_state

app = typer.Typer(help="Browse, search and publish library entries.", no_args_is_help=True)


def paged(
    client: Client,
    path: str,
    params: dict[str, Any],
    *,
    explicit: set[str],
    page_size: int,
    max_items: int | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Follow `next_cursor` until `max_items` are collected (None = one page)."""
    items: list[dict[str, Any]] = []
    cursor = params.get("cursor")
    while True:
        want = page_size if max_items is None else min(page_size, max_items - len(items))
        page = client.call(
            "GET", path, params={**params, "limit": want, "cursor": cursor}, explicit=explicit
        )
        items.extend(page.get("items") or [])
        cursor = page.get("next_cursor")
        if cursor is None or max_items is None or len(items) >= max_items:
            return items, cursor


@app.command("list")
def list_entries(
    ctx: typer.Context,
    search: str | None = typer.Option(
        None,
        "--search",
        "-q",
        help="Text in the name or species, or the start of a sequence hash (3+ characters).",
    ),
    species: str | None = typer.Option(None, "--species", help="Exact species."),
    source: str | None = typer.Option(None, "--source", help="Exact source."),
    visibility: str | None = typer.Option(
        None, "--visibility", help="public or private (your own)."
    ),
    classified: bool | None = typer.Option(
        None,
        "--classified/--unclassified",
        help="Only classified, or only not-yet-classified, entries.",
    ),
    molecule_type: str | None = typer.Option(
        None, "--molecule-type", "-m", help="protein, rna or dna."
    ),
    artifact: str | None = typer.Option(None, "--artifact", "-a", help="msa or templates."),
    limit: int = typer.Option(50, "--limit", "-n", min=1, help="How many entries to show."),
    all_pages: bool = typer.Option(False, "--all", help="Follow every page (can be very large)."),
    cursor: str | None = typer.Option(
        None, "--cursor", help="Continue from a previous page's cursor."
    ),
) -> None:
    """List entries, newest first."""
    state = get_state(ctx)
    params = {
        "q": search,
        "species": species,
        "source": source,
        "visibility": visibility,
        "classified": classified,
        "molecule_type": molecule_type,
        "artifact_type": artifact,
        "cursor": cursor,
    }
    explicit = {key for key, value in params.items() if value is not None}
    items, next_cursor = paged(
        state.client(),
        "/v1/entries",
        params,
        explicit=explicit,
        page_size=min(limit, 200) if not all_pages else 200,
        max_items=10**9 if all_pages else limit,
    )

    def render() -> None:
        state.reporter.table(
            [
                "created",
                "sequence",
                "kind",
                "source",
                "species",
                "name",
                "seqs",
                "size",
                "visibility",
                "entry id",
            ],
            [
                [
                    short_time(e.get("created_at")),
                    short_hash(e.get("seq_hash")),
                    f"{e.get('molecule_type', 'protein')}/{e.get('artifact_type', 'msa')}",
                    e.get("source"),
                    e.get("species"),
                    e.get("query_name"),
                    e.get("n_sequences"),
                    human_size(e.get("a3m_size_bytes")),
                    e.get("visibility", "public"),
                    e.get("entry_id"),
                ]
                for e in items
            ],
            empty="No entries match.",
        )
        if next_cursor:
            state.reporter.info(f"More entries follow. Continue with: --cursor {next_cursor}")

    state.reporter.result({"items": items, "next_cursor": next_cursor}, render)


@app.command("publish")
def publish(
    ctx: typer.Context,
    entry_id: str = typer.Argument(..., help="Id of one of your private entries."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Make one of your private entries public. This cannot be undone."""
    state = get_state(ctx)
    confirm(state, f"Make entry {entry_id} public? This cannot be undone.", yes=yes)
    entry = state.client().call(
        "PATCH",
        "/v1/entries/{entry_id}",
        path_params={"entry_id": entry_id},
        json={"visibility": "public"},
    )
    state.reporter.result(
        entry,
        lambda: state.reporter.fields(
            entry, ["entry_id", "visibility", "seq_hash", "source", "db_version", "osdf_uri"]
        ),
    )


@app.command("read-token")
def read_token(ctx: typer.Context, entry_id: str = typer.Argument(..., help="Entry id.")) -> None:
    """Get a short-lived token that can read one entry's object."""
    state = get_state(ctx)
    result = state.client().call(
        "POST", "/v1/entries/{entry_id}/read-token", path_params={"entry_id": entry_id}
    )
    state.reporter.result(result, lambda: state.reporter.text(result["read_token"]))
