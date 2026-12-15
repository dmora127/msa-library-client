"""Sequence normalization and hashing.

This must stay byte-identical to the library server: a sequence is identified
by the SHA-256 of its whitespace-stripped, upper-cased letters. Any drift here
silently turns every cache hit into a miss.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

_HEX = frozenset("0123456789abcdef")


def normalize_sequence(raw: str) -> str:
    return "".join(raw.split()).upper()


def sequence_hash(raw: str) -> str:
    return hashlib.sha256(normalize_sequence(raw).encode()).hexdigest()


def is_seq_hash(value: str) -> bool:
    return len(value) == 64 and all(c in _HEX for c in value)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Yield (header, normalized sequence) for each record of a FASTA file.

    A file with no '>' line is read as one unnamed sequence.
    """
    name: str | None = None
    parts: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if parts:
                    yield name or "", normalize_sequence("".join(parts))
                name, parts = line[1:].strip(), []
            else:
                parts.append(line)
    if parts:
        yield name or "", normalize_sequence("".join(parts))
