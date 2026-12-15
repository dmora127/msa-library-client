"""Reading and rewriting AlphaFold 3 input / data JSON files."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from msalib.hashing import normalize_sequence, sequence_hash

# AlphaFold 3 chain kinds that carry an unpaired MSA. DNA chains have none.
MSA_CHAIN_TYPES = ("protein", "rna")

ChainKey = tuple[str, str]  # (molecule type, sequence hash)


@dataclass
class Chain:
    molecule_type: str
    sequence: str  # normalized
    seq_hash: str
    node: dict[str, Any]  # the chain's object inside the document

    @property
    def key(self) -> ChainKey:
        return (self.molecule_type, self.seq_hash)

    @property
    def has_msa(self) -> bool:
        """True when the chain already carries an alignment (inline or by path)."""
        msa = self.node.get("unpairedMsa")
        if isinstance(msa, str) and msa.strip():
            return True
        path = self.node.get("unpairedMsaPath")
        return isinstance(path, str) and bool(path.strip())

    @property
    def has_templates(self) -> bool:
        return isinstance(self.node.get("templates"), list)


def load(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not an AlphaFold 3 JSON object")
    return data


def chains(
    data: dict[str, Any], molecule_types: tuple[str, ...] = MSA_CHAIN_TYPES
) -> Iterator[Chain]:
    for entry in data.get("sequences") or []:
        if not isinstance(entry, dict):
            continue
        for molecule_type in molecule_types:
            node = entry.get(molecule_type)
            if not isinstance(node, dict):
                continue
            raw = node.get("sequence")
            if not isinstance(raw, str):
                continue
            sequence = normalize_sequence(raw)
            if sequence:
                yield Chain(molecule_type, sequence, sequence_hash(sequence), node)


def chains_needing_msa(
    data: dict[str, Any], molecule_types: tuple[str, ...] = MSA_CHAIN_TYPES
) -> dict[ChainKey, str]:
    """Unique chains without an alignment, as {(type, hash): sequence}."""
    wanted: dict[ChainKey, str] = {}
    for chain in chains(data, molecule_types):
        if not chain.has_msa:
            wanted.setdefault(chain.key, chain.sequence)
    return wanted


def inject(
    data: dict[str, Any],
    msas: dict[ChainKey, str],
    templates: dict[str, list[Any]] | None = None,
) -> int:
    """Put cached alignments (and optionally templates) into the document.

    A chain that already has an alignment is never touched. For a protein
    chain the paired MSA is set empty and, unless the chain already lists
    templates, `templates` is set from the cache or left null so AlphaFold 3
    searches for them itself. Returns the number of chains changed.
    """
    templates = templates or {}
    changed = 0
    for chain in chains(data):
        if chain.has_msa or chain.key not in msas:
            continue
        node = chain.node
        node["unpairedMsa"] = msas[chain.key]
        if chain.molecule_type == "protein":
            paired = node.get("pairedMsa")
            if not (isinstance(paired, str) and paired.strip()) and not node.get("pairedMsaPath"):
                node["pairedMsa"] = ""
            if not chain.has_templates:
                node["templates"] = templates.get(chain.seq_hash)
        changed += 1
    return changed


def write_atomic(path: str | Path, data: dict[str, Any]) -> None:
    """Replace the file in one step, so a reader never sees a partial write."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent.resolve())
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
