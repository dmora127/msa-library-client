"""query and fetch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
from rich.text import Text

from msalib import library, pelican
from msalib.errors import EXIT_MISS, MsalibError, UsageError
from msalib.hashing import is_seq_hash, read_fasta
from msalib.output import (
    FOUND_STYLE,
    MISSING_STYLE,
    NEUTRAL_MARK,
    SUCCESS_MARK,
    Reporter,
    human_size,
    short_hash,
)
from msalib.state import get_state

MOLECULE_HELP = "protein, rna or dna (default: protein)."


def register(app: typer.Typer) -> None:
    app.command()(query)
    app.command()(fetch)


def _explicit(**named: Any) -> set[str]:
    """Names of the options the user actually set."""
    return {key for key, value in named.items() if value not in (None, [], (), False)}


def _hit_rows(results: list[dict[str, Any]]) -> list[list[Any]]:
    """One row per hit. The first column is the FASTA record's name when the
    sequence came from a FASTA file, otherwise the start of its hash."""
    rows = []
    for result in results:
        name = result.get("name")
        hits = result.get("hits") or []
        if not hits:
            waiting = len(result.get("in_flight") or [])
            note = f"miss ({waiting} being computed)" if waiting else "miss"
            rows.append([name or short_hash(result.get("seq_hash")), note, *[""] * 7])
            continue
        for hit in hits:
            similarity = hit.get("similarity")
            match = result.get("match_type") or "exact"
            if similarity:
                match = f"similar {similarity.get('percent_identity', 0):.1f}%"
            rows.append(
                [
                    name or short_hash(hit.get("seq_hash") or result.get("seq_hash")),
                    match,
                    hit.get("artifact_type", "msa"),
                    hit.get("source"),
                    hit.get("species"),
                    hit.get("n_sequences"),
                    human_size(hit.get("a3m_size_bytes")),
                    hit.get("visibility", "public"),
                    hit.get("osdf_uri"),
                ]
            )
    return rows


CSV_COLUMNS = [
    "name", "seq_hash", "found", "match", "percent_identity", "artifact_type", "source",
    "db_version", "species", "query_name", "n_sequences", "seq_length", "size_bytes",
    "sha256", "visibility", "entry_id", "osdf_uri",
]  # fmt: skip


def _match(result: dict[str, Any], hit: dict[str, Any]) -> str:
    return "similar" if hit.get("similarity") else (result.get("match_type") or "exact")


def _csv_rows(results: list[dict[str, Any]]) -> list[list[Any]]:
    """One row per hit, and one row for a sequence with none."""
    rows = []
    for result in results:
        lead = [result.get("name"), result.get("seq_hash")]
        hits = result.get("hits") or []
        if not hits:
            rows.append([*lead, False, *[None] * (len(CSV_COLUMNS) - 3)])
        for hit in hits:
            rows.append(
                [
                    *lead,
                    True,
                    _match(result, hit),
                    (hit.get("similarity") or {}).get("percent_identity"),
                    hit.get("artifact_type", "msa"),
                    hit.get("source"),
                    hit.get("db_version"),
                    hit.get("species"),
                    hit.get("query_name"),
                    hit.get("n_sequences"),
                    hit.get("seq_length"),
                    hit.get("a3m_size_bytes"),
                    hit.get("a3m_sha256"),
                    hit.get("visibility", "public"),
                    hit.get("entry_id"),
                    hit.get("osdf_uri"),
                ]
            )
    return rows


def _print_grouped(reporter: Reporter, results: list[dict[str, Any]]) -> None:
    """Each sequence once, with all of its hits listed together beneath it."""
    for number, result in enumerate(results):
        if number:
            reporter.out.print()
        hits = result.get("hits") or []
        seq_hash = result.get("seq_hash")
        label = result.get("name") or short_hash(seq_hash)
        waiting = len(result.get("in_flight") or [])
        if hits:
            count = f"{len(hits)} hit{'s' if len(hits) != 1 else ''}"
        else:
            count = "no cached entry" + (f" ({waiting} being computed)" if waiting else "")
        style, mark = (FOUND_STYLE, SUCCESS_MARK) if hits else (MISSING_STYLE, NEUTRAL_MARK)
        reporter.out.print(
            Text.assemble((mark, style), " ", (label, "bold"), "  ", (count, style)),
            highlight=False,
        )
        if result.get("name"):
            reporter.record({"hash": seq_hash}, indent=2)
        for index, hit in enumerate(hits, 1):
            similarity = hit.get("similarity") or {}
            match = _match(result, hit)
            if similarity:
                match += (
                    f", {similarity.get('percent_identity', 0):.1f}% identity"
                    f", {similarity.get('query_coverage', 0):.0%} of query covered"
                )
            reporter.record(
                {
                    "match": match,
                    "kind": f"{hit.get('molecule_type', 'protein')} {hit.get('artifact_type', 'msa')}",
                    "name": hit.get("query_name"),
                    "species": hit.get("species"),
                    "db version": hit.get("db_version"),
                    "sequences": hit.get("n_sequences"),
                    "size": human_size(hit.get("a3m_size_bytes")),
                    "visibility": hit.get("visibility", "public"),
                    "matched hash": hit.get("seq_hash") if similarity else None,
                    "entry id": hit.get("entry_id"),
                    "uri": hit.get("osdf_uri"),
                },
                title=f"{index}. {hit.get('source')}",
                indent=2,
            )


def query(
    ctx: typer.Context,
    sequence: str | None = typer.Argument(None, help="A sequence to look up."),
    fasta: Path | None = typer.Option(
        None,
        "--fasta",
        "-f",
        exists=True,
        dir_okay=False,
        help="Look up every record of a FASTA file.",
    ),
    hashes: list[str] = typer.Option([], "--hash", help="Look up by sequence hash (repeatable)."),
    molecule_type: str | None = typer.Option(None, "--molecule-type", "-m", help=MOLECULE_HELP),
    artifact: list[str] = typer.Option(
        [], "--artifact", "-a", help="What to return: msa and/or templates (repeatable)."
    ),
    source: list[str] = typer.Option([], "--source", "-s", help="Only these sources (repeatable)."),
    similar: bool = typer.Option(
        False, "--similar", help="On an exact miss, search for near-identical sequences."
    ),
    exit_code: bool = typer.Option(
        False, "--exit-code", help=f"Exit with status {EXIT_MISS} if any sequence has no hit."
    ),
) -> None:
    """Look up cached alignments for one or more sequences."""
    state = get_state(ctx)
    sequences = [sequence] if sequence else []
    names: list[str | None] = [None] * len(sequences)
    if fasta:
        for header, seq in read_fasta(fasta):
            sequences.append(seq)
            # The record's identifier: the header up to the first space.
            names.append(header.split()[0] if header.strip() else None)
    results = library.query(
        state.client(),
        sequences=sequences,
        hashes=hashes,
        molecule_type=molecule_type,
        artifact_types=artifact,
        sources=source,
        similar=similar,
        explicit=_explicit(
            molecule_type=molecule_type, artifact_types=artifact, similarity_search=similar
        ),
    )
    if len(results) == len(sequences) + len(hashes):  # one result per input, in order
        # Copies: two records with the same sequence share one result.
        labels = names + [None] * len(hashes)
        results = [
            {"name": name, **result} if name else result
            for result, name in zip(results, labels, strict=True)
        ]
    reporter = state.reporter
    if reporter.format == "pretty":
        _print_grouped(reporter, results)
    elif reporter.format == "csv":
        reporter.csv(CSV_COLUMNS, _csv_rows(results))
    else:
        reporter.result(
            {"results": results},
            lambda: reporter.table(
                [
                    "sequence",
                    "match",
                    "kind",
                    "source",
                    "species",
                    "seqs",
                    "size",
                    "visibility",
                    "uri",
                ],
                _hit_rows(results),
            ),
        )
    if exit_code and any(not r.get("found") for r in results):
        raise typer.Exit(EXIT_MISS)


def fetch(
    ctx: typer.Context,
    target: str = typer.Argument(
        ..., help="An object URI (osdf://…), a sequence, or a sequence hash."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="File to write (default: named after the object)."
    ),
    molecule_type: str | None = typer.Option(None, "--molecule-type", "-m", help=MOLECULE_HELP),
    artifact: str = typer.Option("msa", "--artifact", "-a", help="msa or templates."),
    source: list[str] = typer.Option(
        [], "--source", "-s", help="Acceptable sources, most preferred first (repeatable)."
    ),
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Check the download's SHA-256."),
) -> None:
    """Download a cached alignment (needs the `pelican` client)."""
    state = get_state(ctx)
    if artifact not in ("msa", "templates"):
        raise UsageError("--artifact is msa or templates.")
    expected: str | None = None
    hit: dict[str, Any] | None = None
    if pelican.is_object_uri(target):
        uri = target
        dest = output or Path(uri.rstrip("/").rsplit("/", 1)[-1])
    else:
        is_hash = is_seq_hash(target)
        results = library.query(
            state.client(),
            sequences=[] if is_hash else [target],
            hashes=[target] if is_hash else [],
            molecule_type=molecule_type,
            artifact_types=[artifact] if artifact != "msa" else None,
            explicit=_explicit(molecule_type=molecule_type, artifact_types=artifact != "msa"),
        )
        hits = results[0].get("hits") if results else []
        if not hits:
            state.reporter.error("No cached entry for that sequence.")
            raise typer.Exit(EXIT_MISS)
        hit = library.choose_hit(hits, source, artifact)
        if hit is None:
            have = ", ".join(sorted({str(h.get("source")) for h in hits}))
            raise MsalibError(
                f"No {artifact} entry from the requested sources (available: {have})."
            )
        uri = hit["osdf_uri"]
        expected = hit.get("a3m_sha256") if verify else None
        suffix = "json" if artifact == "templates" else "a3m"
        dest = output or Path(f"{hit.get('seq_hash') or results[0]['seq_hash']}.{suffix}")
    path = library.download(uri, dest, expected_sha256=expected)
    summary = {"path": str(path), "osdf_uri": uri, "verified": bool(expected), "hit": hit}
    state.reporter.result(summary, lambda: state.reporter.text(str(path)))
