"""Shared wording, so the same thing is called the same everywhere.

The vocabulary, used by every command and message:

  look up     ask the library whether it has something for a sequence
  hit / miss  the answer to a lookup; a hit is a "cached entry"
  download    fetch a cached entry's file
  upload      give a file to the library (never "contribute", "submit", "push")
  source      where an entry came from
  claim       a note that a sequence is being computed
"""

from __future__ import annotations

MOLECULE = "protein, rna or dna (default: protein)."
ARTIFACT_ONE = "msa or templates (default: msa)."
ARTIFACT_MANY = "What to return: msa and/or templates (repeatable; default: msa)."
ARTIFACT_UPLOADS = "What to upload: msa and/or templates (repeatable; default: msa)."
SOURCES_ONLY = "Only these sources (repeatable)."
SOURCES_PREFERRED = "Acceptable sources, most preferred first (repeatable; default: any)."
DB_VERSION = "Reference database version the file was computed against."
DB_VERSION_CLAIM = "Reference database version the sequence is being computed against."
REQUESTER = "Name to record the upload under."
REQUESTER_CLAIM = "Name to record the claim under."
VISIBILITY = "public or private (default: public)."
CLAIM_ID = "In-flight claim this upload fulfils."

ARTIFACTS = ("msa", "templates")


def no_entry(label: str, waiting: int = 0) -> str:
    """A miss, in the same words wherever it is reported."""
    note = f" ({waiting} being computed)" if waiting else ""
    return f"No cached entry for {label}{note}"


def none_from_sources(label: str, artifact: str, available: str) -> str:
    return f"No {artifact} entry for {label} from the requested sources (available: {available})"


def already_cached(what: str) -> str:
    return f"Already cached, nothing uploaded: {what}"
