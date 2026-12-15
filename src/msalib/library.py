"""Library operations shared by the commands: query, download, contribute."""

from __future__ import annotations

import contextlib
import os
import random
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from msalib import pelican
from msalib.client import Client
from msalib.errors import ApiError, MsalibError, NotSupported, PelicanError, UsageError
from msalib.hashing import is_seq_hash, sequence_hash, sha256_file

QUERY_BATCH = 100
FINAL_UPLOAD_STATES = ("available", "rejected")


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


def query_path(client: Client, *, similar: bool = False) -> str:
    """The query route to use.

    /v2/query only adds similarity search, and a library may ask for more
    (a sign-in) there than on /v1/query, so it is used only when needed.
    """
    spec = client.spec
    if similar:
        if not spec.has("POST", "/v2/query"):
            raise NotSupported("This library does not offer similarity search.")
        return "/v2/query"
    return "/v1/query" if spec.has("POST", "/v1/query") else "/v2/query"


def query(
    client: Client,
    *,
    sequences: Sequence[str] = (),
    hashes: Sequence[str] = (),
    molecule_type: str | None = None,
    artifact_types: Sequence[str] | None = None,
    sources: Sequence[str] | None = None,
    similar: bool = False,
    explicit: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Per-sequence results, in the order asked (sequences first, then hashes)."""
    for value in hashes:
        if not is_seq_hash(value):
            raise UsageError(f"Not a sequence hash (64 lowercase hex characters): {value}")
    if not sequences and not hashes:
        raise UsageError("Give a sequence, a FASTA file, or at least one hash.")
    path = query_path(client, similar=similar)
    common = {
        "molecule_type": molecule_type,
        "artifact_types": list(artifact_types) if artifact_types else None,
        "sources": list(sources) if sources else None,
    }

    def send(extra: dict[str, Any]) -> list[dict[str, Any]]:
        answer = client.call("POST", path, json={**common, **extra}, explicit=explicit)
        return list(answer.get("results") or [])

    if similar:
        if hashes:
            raise UsageError("Similarity search needs the sequence itself, not a hash.")
        results: list[dict[str, Any]] = []
        for sequence in sequences:
            results.extend(send({"sequence": sequence, "similarity_search": True}))
        return results
    if len(sequences) == 1 and not hashes:
        return send({"sequence": sequences[0]})

    wanted = [sequence_hash(s) for s in sequences] + list(hashes)
    unique = list(dict.fromkeys(wanted))
    by_hash: dict[str, dict[str, Any]] = {}
    for start in range(0, len(unique), QUERY_BATCH):
        for result in send({"seq_hashes": unique[start : start + QUERY_BATCH]}):
            by_hash[result.get("seq_hash", "")] = result
    return [by_hash.get(h, {"seq_hash": h, "found": False, "hits": []}) for h in wanted]


def choose_hit(
    hits: Sequence[dict[str, Any]],
    preferred_sources: Sequence[str] = (),
    artifact_type: str = "msa",
) -> dict[str, Any] | None:
    """The hit to use: best-ranked preferred source, or the first when no
    preference is given. Returns None when hits exist but none is preferred."""
    usable = [
        h for h in hits if h.get("osdf_uri") and h.get("artifact_type", "msa") == artifact_type
    ]
    if not usable:
        return None
    if not preferred_sources:
        return usable[0]
    ranked = [
        (preferred_sources.index(h["source"]), i, h)
        for i, h in enumerate(usable)
        if h.get("source") in preferred_sources
    ]
    return min(ranked, key=lambda item: item[:2])[2] if ranked else None


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def download(
    uri: str,
    dest: str | Path,
    *,
    expected_sha256: str | None = None,
    token_file: str | Path | None = None,
) -> Path:
    """Fetch one object and check it against the library's recorded digest."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        pelican.get(uri, dest, token_file=token_file)
    except PelicanError:
        dest.unlink(missing_ok=True)
        raise
    if expected_sha256:
        actual = sha256_file(dest)
        if actual != expected_sha256:
            dest.unlink(missing_ok=True)
            raise MsalibError(
                f"Checksum mismatch for {uri}: expected {expected_sha256[:12]}…, got {actual[:12]}…"
            )
    return dest


# ---------------------------------------------------------------------------
# contribute
# ---------------------------------------------------------------------------


def contribute(
    client: Client,
    file_path: str | Path,
    *,
    db_version: str,
    sequence: str | None = None,
    seq_hash: str | None = None,
    seq_length: int | None = None,
    molecule_type: str | None = None,
    artifact_type: str | None = None,
    source: str | None = None,
    visibility: str | None = None,
    requester: str | None = None,
    in_flight_claim_id: str | None = None,
    explicit: set[str] | None = None,
    put_attempts: int = 3,
    put_wait: tuple[float, float] = (2.0, 10.0),
    log: Callable[[str], None] = lambda message: None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Upload one file: request a scoped write token, put the object, report it.

    Returns the library's completion answer plus ``outcome``: ``uploaded`` or
    ``already_cached`` (nothing was sent; the existing entry is in the result).
    """
    file_path = Path(file_path)
    if (sequence is None) == (seq_hash is None):
        raise UsageError("Give exactly one of the sequence or its hash.")
    if seq_hash is not None and not seq_length:
        raise UsageError("The sequence length is required when only the hash is given.")
    size = file_path.stat().st_size
    if size == 0:
        raise UsageError(f"{file_path} is empty.")
    body = {
        "sequence": sequence,
        "seq_hash": seq_hash,
        "seq_length": seq_length,
        "molecule_type": molecule_type,
        "artifact_type": artifact_type,
        "source": source,
        "db_version": db_version,
        "declared_size_bytes": size,
        "declared_sha256": sha256_file(file_path),
        "requester": requester,
        "visibility": visibility,
        "in_flight_claim_id": in_flight_claim_id,
    }
    try:
        grant = client.call("POST", "/v1/uploads/request", json=body, explicit=explicit)
    except ApiError as exc:
        if exc.status == 409 and exc.code == "already_cached":
            return {"outcome": "already_cached", "status": "already_cached", **exc.extra}
        raise

    ingestion_id = grant["ingestion_id"]
    uri = grant["osdf_uri"]
    # Each grant carries its own write token, valid for this one object only.
    fd, token_path = tempfile.mkstemp(prefix=".msalib-token-", suffix=".jwt")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(grant["write_token"])
        for attempt in range(1, put_attempts + 1):
            try:
                pelican.put(file_path, uri, token_file=token_path)
                break
            except PelicanError as exc:
                if attempt == put_attempts or "was not found" in exc.message:
                    raise
                wait = random.uniform(*put_wait)
                log(f"upload attempt {attempt}/{put_attempts} failed; retrying in {wait:.0f}s")
                sleep(wait)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(token_path)

    done = client.call(
        "POST",
        "/v1/uploads/{ingestion_id}/complete",
        path_params={"ingestion_id": ingestion_id},
        json={"requester": requester} if requester else None,
    )
    result = dict(done) if isinstance(done, dict) else {}
    result.setdefault("ingestion_id", ingestion_id)
    result.setdefault("osdf_uri", uri)
    result["outcome"] = "uploaded"
    if grant.get("visibility"):
        result.setdefault("visibility", grant["visibility"])
    return result


def upload_status(client: Client, ingestion_id: str) -> dict[str, Any]:
    """Where an upload stands. Older libraries are asked through `complete`,
    which answers with the stored verdict once one exists."""
    params = {"ingestion_id": ingestion_id}
    if client.spec.has("GET", "/v1/uploads/{ingestion_id}"):
        return client.call("GET", "/v1/uploads/{ingestion_id}", path_params=params)
    return client.call("POST", "/v1/uploads/{ingestion_id}/complete", path_params=params)


def wait_for_upload(
    client: Client,
    ingestion_id: str,
    *,
    timeout: float = 300,
    interval: float = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        status = upload_status(client, ingestion_id)
        if status.get("status") in FINAL_UPLOAD_STATES or time.monotonic() >= deadline:
            return status
        sleep(interval)
