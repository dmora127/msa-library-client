"""query and fetch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from msalib import library, pelican
from msalib.errors import EXIT_MISS, MsalibError, UsageError
from msalib.hashing import is_seq_hash, read_fasta
from msalib.output import human_size, short_hash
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


def query(
    ctx: typer.Context,
    sequence: str | None = typer.Argument(None, help="A sequence to look up."),
    fasta: Path | None = typer.Option(
        None, "--fasta", "-f", help="Look up every record of a FASTA file."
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
    state.reporter.result(
        {"results": results},
        lambda: state.reporter.table(
            ["sequence", "match", "kind", "source", "species", "seqs", "size", "visibility", "uri"],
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
