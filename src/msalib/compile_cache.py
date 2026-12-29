#!/usr/bin/env python3
"""Reuse compiled AlphaFold 3 model code from the Library inside a job.

Standard library only, so it runs under the model container's own Python with
nothing installed: ship this file and compile_probe.py with the job.

    # before the model runs
    eval "$(python compile_cache.py prepare --cache-dir "$PWD/jax_cache" \\
              --af3-options "$EXTRA_FLAGS")"
    python run_alphafold.py ... $AF3_COMPILE_CACHE_FLAGS 2> >(tee af3.log >&2)

    # after it ran
    python compile_cache.py report --cache-dir "$PWD/jax_cache" --log af3.log

`prepare` describes the container and GPU, asks the Library which compiled
entries exist for them, fetches those into the cache directory (checking
size, SHA-256 and, when keys are pinned, the builder's signature) and prints
the shell settings that make JAX use the directory. `report` tells the
Library what happened, which is how entries that are wanted get built.

Best effort throughout: the cache only saves compile time (about a minute per
job), so nothing here may fail or delay a job. Every problem is a line on
standard error and exit status 0; `prepare` then prints no settings and the
job runs exactly as it would have.

An entry is executable code. It is only ever taken from the Library's
answer, and only loaded by JAX if its name carries the key JAX computed for
this job. Pin the builder's public key (--trusted-key, or
MSALIB_COMPILE_TRUSTED_KEYS) to require a valid signature as well.

The library and credentials come from the environment, as for msalib:
MSALIB_URL, and MSALIB_API_KEY or MSALIB_TOKEN / MSALIB_TOKEN_FILE.
`prepare` needs no credential; `report` does.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

try:
    from msalib import compile_probe
except ImportError:  # run as a plain file next to compile_probe.py
    import compile_probe

STATE_VERSION = 1
MAX_ENTRY_BYTES = 128 * 1024 * 1024
DEFAULT_OPTIONS = {
    "num_recycles": 10,
    "num_diffusion_samples": 5,
    "flash_attention_implementation": "triton",
}
JAX_LOG_MODULES = "jax._src.compiler,jax._src.compilation_cache"
OSDF_DIRECTOR = "https://osdf-director.osg-htc.org"

RE_ENTRY = re.compile(r"^jit_[A-Za-z0-9_]{1,96}-([0-9a-f]{64})-cache$")
RE_HEX64 = re.compile(r"^[0-9a-f]{64}$")
RE_HIT = re.compile(r"Persistent compilation cache hit for '([^']+)' with key '([^']+)'")
RE_MISS = re.compile(r"PERSISTENT COMPILATION CACHE MISS for '([^']+)' with key '([^']+)'")
RE_WRITE = re.compile(r"Writing (\S+) to persistent compilation cache with key '([^']+)'")
RE_XLA_COMPILE = re.compile(r"Finished XLA compilation of jit\(([^)]+)\) in ([0-9.eE+-]+) sec")
RE_BUCKET = re.compile(r"Got bucket size (\d+) for input with (\d+) tokens")
RE_INFERENCE = re.compile(
    r"Running model inference (?:with|for) seed \d+ took\s+([0-9.]+) seconds"
)


def note(message):
    sys.stderr.write(f"compile-cache: {message}\n")


# --- what the job runs with --------------------------------------------------------


def model_options(af3_options="", **given):
    """The three options that are part of an entry's identity: explicit
    values, else what the model's command line says, else its defaults."""
    out = dict(DEFAULT_OPTIONS)
    names = {
        "--num_recycles": ("num_recycles", int),
        "--num_diffusion_samples": ("num_diffusion_samples", int),
        "--flash_attention_implementation": ("flash_attention_implementation", str),
    }
    words = shlex.split(af3_options or "")
    for i, word in enumerate(words):
        flag, eq, value = word.partition("=")
        if flag in names:
            if not eq and i + 1 < len(words):
                value = words[i + 1]
            key, cast = names[flag]
            out[key] = cast(value)
    for key, value in given.items():
        if value is not None:
            out[key] = value
    return out


def manifest_json(sha256, size_bytes, entry_name, jax_cache_key):
    """The text the builder signed, rebuilt from the Library's answer."""
    return compile_probe.canonical_json(
        {"manifest_version": 1, "sha256": sha256, "size_bytes": size_bytes,
         "entry_name": entry_name, "jax_cache_key": jax_cache_key}
    )


def parse_trusted_keys(values):
    """`id=base64` pairs (each value may hold several, comma-separated)."""
    keys = {}
    for value in values:
        for part in (p.strip() for p in value.split(",")):
            if not part:
                continue
            key_id, eq, b64 = part.partition("=")
            raw = base64.b64decode(b64.strip(), validate=True) if eq else b""
            if not key_id.strip() or len(raw) != 32:
                raise ValueError(
                    f"not a `key_id=base64` Ed25519 public key: {part[:40]!r}"
                )
            keys[key_id.strip()] = raw
    return keys


# Ed25519 signature VERIFICATION in plain Python, so that a pinned key can be
# enforced in a container that has no cryptography package. Follows the
# reference code of RFC 8032, section 6. Verification handles no secret, so
# its timing does not matter. Used only when `cryptography` is not there.
_P = 2**255 - 19
_Q = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y, sign):
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_GY = 4 * pow(5, _P - 2, _P) % _P
_GX = _recover_x(_GY, 0)
_G = (_GX, _GY, 1, _GX * _GY % _P)


def _point_add(a, b):
    f1, f2 = (a[1] - a[0]) * (b[1] - b[0]) % _P, (a[1] + a[0]) * (b[1] + b[0]) % _P
    f3, f4 = 2 * a[3] * b[3] * _D % _P, 2 * a[2] * b[2] % _P
    e, f, g, h = f2 - f1, f4 - f3, f4 + f3, f2 + f1
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _point_mul(scalar, point):
    result = (0, 1, 1, 0)
    while scalar > 0:
        if scalar & 1:
            result = _point_add(result, point)
        point = _point_add(point, point)
        scalar >>= 1
    return result


def _point_decompress(raw):
    if len(raw) != 32:
        return None
    y = int.from_bytes(raw, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % _P)


def ed25519_verify_plain(public, message, signature):
    """True if `signature` (64 bytes) is `public`'s (32 bytes) over `message`."""
    if len(public) != 32 or len(signature) != 64:
        return False
    a = _point_decompress(public)
    r = _point_decompress(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _Q:
        return False
    h = int.from_bytes(
        hashlib.sha512(signature[:32] + public + message).digest(), "little"
    ) % _Q
    left = _point_mul(s, _G)
    right = _point_add(r, _point_mul(h, a))
    return ((left[0] * right[2] - right[0] * left[2]) % _P == 0
            and (left[1] * right[2] - right[1] * left[2]) % _P == 0)


def ed25519_verify(public, message, signature):
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        return ed25519_verify_plain(public, message, signature)
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(signature, message)
    except (InvalidSignature, ValueError):
        return False
    return True


def signature_problem(bundle, trusted):
    """None if `bundle` is signed by a pinned key."""
    key = trusted.get(bundle.get("signing_key_id") or "")
    if not bundle.get("signature") or key is None:
        return "not signed by a pinned builder key"
    text = manifest_json(bundle["sha256"], bundle["size_bytes"], bundle["entry_name"],
                         bundle["jax_cache_key"])
    try:
        raw = base64.b64decode(bundle["signature"], validate=True)
    except ValueError:
        return "the signature does not verify"
    if not ed25519_verify(key, text.encode("utf-8"), raw):
        return "the signature does not verify"
    return None


def bundle_problem(bundle):
    """Is the Library's description of an entry something we will act on?"""
    name, key = str(bundle.get("entry_name")), str(bundle.get("jax_cache_key"))
    m = RE_ENTRY.match(name)
    if not m or m.group(1) != key:
        return "its name is not a JAX cache entry name for its key"
    if not RE_HEX64.match(str(bundle.get("sha256"))):
        return "it has no SHA-256"
    size = bundle.get("size_bytes")
    if not isinstance(size, int) or not 0 < size <= MAX_ENTRY_BYTES:
        return "its size is missing or too large"
    if not str(bundle.get("osdf_uri", "")).startswith(("osdf://", "pelican://")):
        return "it is not an OSDF object"
    return None


# --- talking to the Library and to OSDF --------------------------------------------


def credentials(environ=None):
    environ = os.environ if environ is None else environ
    if environ.get("MSALIB_API_KEY"):
        return {"X-API-Key": environ["MSALIB_API_KEY"].strip()}
    token = environ.get("MSALIB_TOKEN", "").strip()
    path = environ.get("MSALIB_TOKEN_FILE")
    if not token and path:
        try:
            with open(path, encoding="utf-8") as fh:
                token = fh.read().strip()
        except OSError:
            token = ""
    return {"Authorization": f"Bearer {token}"} if token else {}


def post_json(url, body, headers, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "msalib-compile-cache/1",
                 **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https URL
        return json.loads(resp.read().decode("utf-8"))


def https_url(osdf_uri):
    """Where plain HTTPS finds an OSDF object: the federation's director
    redirects to a cache."""
    scheme, _, rest = osdf_uri.partition("://")
    if scheme == "osdf":
        return OSDF_DIRECTOR + "/" + rest.lstrip("/")
    host, _, path = rest.partition("/")
    return f"https://{host}/{path}"


def download(osdf_uri, dest, timeout, pelican=None):
    """Fetch one object to `dest`: with the pelican client when there is
    one, else over HTTPS."""
    pelican = shutil.which("pelican") if pelican is None else pelican
    if pelican:
        proc = subprocess.run([pelican, "object", "get", osdf_uri, dest], capture_output=True,
                              text=True, timeout=timeout, check=False)
        if proc.returncode == 0 and os.path.isfile(dest):
            return
        note(f"pelican could not fetch it ({proc.stderr.strip()[-160:]}); trying HTTPS")
    req = urllib.request.Request(https_url(osdf_uri),
                                 headers={"User-Agent": "msalib-compile-cache/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:  # noqa: S310
        copied = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            copied += len(chunk)
            if copied > MAX_ENTRY_BYTES:
                raise OSError("the object is larger than any cache entry")
            out.write(chunk)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bundle(bundle, cache_dir, trusted, timeout, fetch=download):
    """Place one entry in the cache directory under its JAX name. Returns
    None on success, else why the entry was not used. The file appears only
    after every check passed."""
    problem = bundle_problem(bundle)
    if problem is None and trusted:
        problem = signature_problem(bundle, trusted)
    if problem:
        return problem
    final = os.path.join(cache_dir, bundle["entry_name"])
    part = os.path.join(cache_dir, f".{bundle['sha256'][:16]}.part")
    try:
        fetch(bundle["osdf_uri"], part, timeout)
        if os.path.getsize(part) != bundle["size_bytes"]:
            return "the object is not the size the Library gave"
        if sha256_file(part) != bundle["sha256"]:
            return "the object's SHA-256 is not the one the Library gave"
        os.replace(part, final)
        return None
    except Exception as e:  # noqa: BLE001 - a fetch problem is never the job's problem
        return f"could not fetch it: {e.__class__.__name__}: {e}"[:300]
    finally:
        if os.path.exists(part):
            os.unlink(part)


def cache_entries(cache_dir):
    """{file name: key} of the JAX entries in the directory."""
    try:
        names = sorted(os.listdir(cache_dir))
    except OSError:
        return {}
    return {n: RE_ENTRY.match(n).group(1) for n in names if RE_ENTRY.match(n)}


def state_path(cache_dir, given=None):
    # Beside the directory, not in it: everything in it is JAX's.
    return given or os.path.normpath(cache_dir) + ".state.json"


def entry_scripts(args):
    """Where the model's entry script is, when not at its usual place."""
    path = getattr(args, "entry_script", None) or os.environ.get("MSALIB_COMPILE_ENTRY_SCRIPT")
    return [path] if path else None


# --- prepare -----------------------------------------------------------------------


# The only settings taken from the Library's answer, and the values allowed.
ALLOWED_ENV = {"JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": re.compile(r"^[a-z_,]{1,64}$")}


def prepare(args, describe=compile_probe.describe, post=post_json, fetch=download,
            clock=time.monotonic, headers=None):
    """Returns the shell lines to print (empty when the cache is not used)."""
    url = (args.url or os.environ.get("MSALIB_URL") or "").rstrip("/")
    if not url:
        note("no library URL (--url or MSALIB_URL); not using the compilation cache")
        return []
    trusted = parse_trusted_keys(
        [*(args.trusted_key or []), os.environ.get("MSALIB_COMPILE_TRUSTED_KEYS", "")]
    )
    described = describe(args.model, entry_scripts=entry_scripts(args))
    if described.get("problems"):
        note("cannot describe this container and GPU: " + "; ".join(described["problems"]))
        return []
    spec = {k: described[k] for k in
            ("schema_version", "environment", "environment_doc", "node_class", "xla_flags")}
    spec["model_options"] = model_options(
        args.af3_options, num_recycles=args.num_recycles,
        num_diffusion_samples=args.num_diffusion_samples,
        flash_attention_implementation=args.flash_attention,
    )
    if described.get("node"):
        spec["node"] = described["node"]
    if args.image:
        spec["image"] = args.image

    deadline = clock() + args.budget_seconds
    body = dict(spec)
    if args.bucket:
        body["token_buckets"] = sorted(set(args.bucket))
    state = {"version": STATE_VERSION, "url": url, "spec": spec, "status": "error",
             "reason": None, "bundles": [], "asked_buckets": body.get("token_buckets")}
    cache_dir = os.path.abspath(args.cache_dir)
    lines = []
    try:
        os.makedirs(cache_dir, exist_ok=True)
        answer = post(url + "/v1/compilations/query", body,
                      credentials() if headers is None else headers,
                      max(1.0, min(15.0, deadline - clock())))
        state["status"], state["reason"] = answer.get("status"), answer.get("reason")
        if answer.get("status") != "ok":
            note(f"the Library has no entries for this job ({answer.get('status')}: "
                 f"{answer.get('reason')})")
        for bundle in answer.get("bundles") or []:
            row = {k: bundle.get(k) for k in
                   ("token_bucket", "status", "fingerprint", "entry_name", "jax_cache_key")}
            row.update(fetched=False, fetch_seconds=None, problem=None)
            state["bundles"].append(row)
            if bundle.get("status") != "available":
                continue
            remaining = deadline - clock()
            if remaining <= 1:
                row["problem"] = "out of time"
                continue
            started = clock()
            row["problem"] = fetch_bundle(bundle, cache_dir, trusted, remaining, fetch)
            row["fetched"] = row["problem"] is None
            row["fetch_seconds"] = round(clock() - started, 2)
            if row["problem"]:
                note(f"bucket {row['token_bucket']}: entry not used: {row['problem']}")
        if answer.get("status") == "ok":
            got = [str(b["token_bucket"]) for b in state["bundles"] if b["fetched"]]
            note("fetched compiled entries for bucket(s) " + ", ".join(got) if got
                 else "no compiled entry is available yet; this job compiles as usual")
            env = (answer.get("settings") or {}).get("env") or {}
            for name, value in sorted(env.items()):
                allowed = ALLOWED_ENV.get(name)
                if allowed is not None and allowed.match(str(value)):
                    lines.append(f"export {name}={shlex.quote(str(value))}")
            if not args.no_jax_logging:
                lines.append('export JAX_DEBUG_LOG_MODULES="${JAX_DEBUG_LOG_MODULES:-'
                             + JAX_LOG_MODULES + '}"')
            lines.append(f"export AF3_COMPILE_CACHE_DIR={shlex.quote(cache_dir)}")
            lines.append("export AF3_COMPILE_CACHE_FLAGS="
                         + shlex.quote(f"--jax_compilation_cache_dir={cache_dir}"))
    except Exception as e:  # noqa: BLE001
        state["reason"] = f"{e.__class__.__name__}: {e}"[:300]
        note(f"could not ask the Library ({state['reason']}); this job compiles as usual")
        lines = []
    state["files_after_prepare"] = sorted(cache_entries(cache_dir))
    try:
        with open(state_path(cache_dir, args.state), "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
    except OSError as e:
        note(f"could not write the state file: {e}")
    return lines


# --- report ------------------------------------------------------------------------


def outcomes(state, log_text, cache_dir, buckets=None):
    """One (token_bucket, outcome) per bucket the model used."""
    seen = [int(m.group(1)) for m in RE_BUCKET.finditer(log_text)]
    buckets = list(dict.fromkeys(buckets or seen))
    hits = {m.group(2) for m in RE_HIT.finditer(log_text)}
    logged_misses = [m.group(2) for m in RE_MISS.finditer(log_text)]
    logged_misses += [m.group(2) for m in RE_WRITE.finditer(log_text)]
    before = set(state.get("files_after_prepare") or [])
    new_keys = [k for n, k in cache_entries(cache_dir).items() if n not in before]
    compiled = list(dict.fromkeys([*new_keys, *logged_misses]))
    compile_secs = [float(m.group(2)) for m in RE_XLA_COMPILE.finditer(log_text)]
    inference = [float(x) for x in RE_INFERENCE.findall(log_text)]
    delivered = {b.get("token_bucket"): b for b in state.get("bundles") or []}
    default_status = state.get("status") if state.get("status") != "ok" else "missing"
    if default_status not in ("missing", "unsupported", "disabled", "error"):
        default_status = "error"
    single = len(buckets) == 1
    out = []
    for bucket in buckets:
        b = delivered.get(bucket) or {}
        o = {"library_status": b.get("status") or default_status}
        if b:
            o["fetched"] = bool(b.get("fetched"))
            if b.get("fetch_seconds") is not None:
                o["fetch_seconds"] = b["fetch_seconds"]
        if b.get("fetched") and b.get("jax_cache_key") in hits:
            o["jax_hit"], o["jax_cache_key"] = True, b["jax_cache_key"]
        elif single and compiled:
            # With several buckets in one run a compile cannot be attributed.
            o["jax_hit"] = False
            if len(compiled) == 1:
                o["jax_cache_key"] = compiled[0]
        if single:
            if compile_secs and o.get("jax_hit") is False:
                o["compile_seconds"] = max(compile_secs)
            if inference:
                o["inference_seconds"] = inference[0]
        out.append((bucket, o))
    return out


def report(args, post=post_json, headers=None):
    """Number of reports the Library recorded."""
    cache_dir = os.path.abspath(args.cache_dir)
    try:
        with open(state_path(cache_dir, args.state), encoding="utf-8") as fh:
            state = json.load(fh)
    except (OSError, ValueError):
        note("`prepare` left no state for this cache directory; nothing to report")
        return 0
    headers = credentials() if headers is None else headers
    if not headers:
        note("no credential (MSALIB_API_KEY or MSALIB_TOKEN); the outcome is not reported")
        return 0
    text = ""
    for path in args.log or []:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text += fh.read() + "\n"
        except OSError as e:
            note(f"cannot read {path}: {e}")
    rows = outcomes(state, text, cache_dir, args.bucket)
    if not rows:
        note("the log does not say which token bucket the model used; nothing to report")
        return 0
    recorded = 0
    for bucket, outcome in rows:
        body = dict(state["spec"], token_bucket=bucket, outcome=outcome)
        job_id = args.job_id or os.environ.get("MSALIB_JOB_ID")
        if job_id:
            body["job_id"] = job_id[:128]
        try:
            answer = post(state["url"] + "/v1/compilations/reports", body, headers, 20.0)
        except Exception as e:  # noqa: BLE001
            note(f"the report for bucket {bucket} was not accepted: {e.__class__.__name__}: {e}")
            continue
        if answer.get("recorded"):
            recorded += 1
        else:
            note(f"the report for bucket {bucket} was not recorded: {answer.get('reason')}")
    return recorded


# --- command line ------------------------------------------------------------------


ENTRY_HELP = "the model's entry script, when not at its usual place in the container"


def parser():
    ap = argparse.ArgumentParser(
        prog="compile_cache.py", description=__doc__.split("\n\n")[0],
        epilog="Problems never fail a job: exit status is 0 unless --strict is given.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("describe", help="print how the Library identifies this container and GPU")
    p.add_argument("--model", default="alphafold3")
    p.add_argument("--no-gpu", action="store_true", help="environment only (does not import jax)")
    p.add_argument("--entry-script", help=ENTRY_HELP)

    p = sub.add_parser("prepare", help="fetch compiled entries and print the settings to use them")
    p.add_argument("--cache-dir", required=True, help="directory to give JAX (created)")
    p.add_argument("--url", help="library URL (default: MSALIB_URL)")
    p.add_argument("--model", default="alphafold3")
    p.add_argument("--bucket", type=int, action="append",
                   help="token bucket to ask for (repeatable; default: every available one)")
    p.add_argument("--af3-options", default="",
                   help="the extra options the model is run with, as one string")
    p.add_argument("--num-recycles", type=int)
    p.add_argument("--num-diffusion-samples", type=int)
    p.add_argument("--flash-attention", help="flash_attention_implementation")
    p.add_argument("--image", help="the image the job was submitted with (shown to admins)")
    p.add_argument("--entry-script", help=ENTRY_HELP)
    p.add_argument("--budget-seconds", type=float, default=45.0,
                   help="most time to spend asking and fetching (default 45)")
    p.add_argument("--trusted-key", action="append", metavar="ID=BASE64",
                   help="builder public key; with any, only signed entries are used")
    p.add_argument("--no-jax-logging", action="store_true",
                   help="do not turn on the JAX log lines `report` reads")
    p.add_argument("--state", help="state file (default: <cache-dir>.state.json)")
    p.add_argument("--strict", action="store_true")

    p = sub.add_parser("report", help="tell the Library what happened")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--log", action="append", help="the model's log (repeatable)")
    p.add_argument("--bucket", type=int, action="append",
                   help="token bucket used, when the log does not say")
    p.add_argument("--job-id")
    p.add_argument("--state")
    p.add_argument("--strict", action="store_true")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    strict = getattr(args, "strict", False)
    try:
        if args.command == "describe":
            result = compile_probe.describe(args.model, gpu=not args.no_gpu,
                                            entry_scripts=entry_scripts(args))
            sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
            return 1 if result["problems"] else 0
        if args.command == "prepare":
            lines = prepare(args)
            if lines:
                sys.stdout.write("\n".join(lines) + "\n")
            return 1 if strict and not lines else 0
        recorded = report(args)
        return 1 if strict and recorded == 0 else 0
    except Exception as e:  # noqa: BLE001 - never a job's failure
        note(f"unexpected problem, ignored: {e.__class__.__name__}: {e}")
        return 1 if strict else 0


if __name__ == "__main__":
    sys.exit(main())
