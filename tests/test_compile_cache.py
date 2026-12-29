"""af3 compile-cache: describing a job, fetching compiled entries, reporting.

The golden values are the ones the Library's own tests pin
(tests/test_compile_spec.py there): if hashing here drifts from the server,
every lookup silently becomes a miss.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from msalib import compile_cache, compile_probe

DOC = {
    "model": "alphafold3:3.0.2",
    "packages": {
        "jax": "0.9.1", "jaxlib": "0.9.1", "dm-haiku": "0.0.13", "tokamax": "0.0.9",
        "jax-triton": None, "triton": None, "numpy": "2.1.3",
    },
    "source": "4be1" + "0" * 60,
    "token_version": 1,
}
GOLDEN_TOKEN = "fd9d0a2437a67c62238fbb52fbb52f45f8da6bfe09cc02030ed383175015fb2c"
GOLDEN_MANIFEST_SHA = "764d3fc7f30b4d2f443c992c5c9281c103d8d23e1b116feed44c4f52cf5e062d"
GOLDEN_SOURCE = "033ea7cbd5bc03537b5660e8524466bfda94525ae70699f165513923c9f37d70"
NODE_CLASS = hashlib.sha256(b"NVIDIA L40S").hexdigest()
URL = "https://library.test"
KEY = "70d5026306c2" + "a" * 52
ENTRY = b"\x28\xb5\x2f\xfd compiled model code " * 40
NAME = f"jit_apply_fn-{KEY}-cache"
URI = "osdf:///af3-msa-library/compilations/objects/ab/cd/" + hashlib.sha256(ENTRY).hexdigest()


def described(**over):
    d = {"schema_version": 1, "environment": GOLDEN_TOKEN, "environment_doc": DOC,
         "node_class": NODE_CLASS, "node": {"gpu_name": "NVIDIA L40S"},
         "xla_flags": "", "problems": []}
    d.update(over)
    def describe(model="alphafold3", **kw):
        d["asked_with"] = kw
        return d

    return describe


def bundle(bucket=1024, data=ENTRY, **over):
    b = {"token_bucket": bucket, "status": "available", "fingerprint": "f" * 64,
         "osdf_uri": URI, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
         "entry_name": NAME, "jax_cache_key": KEY, "signature": None, "signing_key_id": None}
    b.update(over)
    return b


def answer(*bundles, status="ok", reason=None):
    return {"status": status, "reason": reason, "family": "e" * 64, "bundles": list(bundles),
            "settings": {"env": {"JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}}}


def prep_args(tmp_path, **over):
    base = dict(
        url=URL, cache_dir=str(tmp_path / "jax_cache"), bucket=None, model="alphafold3",
        af3_options="", num_recycles=None, num_diffusion_samples=None, flash_attention=None,
        image=None, budget_seconds=45.0, trusted_key=None, no_jax_logging=False, state=None,
    )
    base.update(over)
    return argparse.Namespace(**base)


class Library:
    """Records what was posted and answers from a script."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, url, body, headers, timeout):
        self.calls.append((url, body, headers))
        result = self.answers.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def store(objects=None):
    objects = {URI: ENTRY} if objects is None else objects

    def fetch(uri, dest, timeout):
        Path(dest).write_bytes(objects[uri])

    return fetch


def state_of(tmp_path):
    return json.loads((tmp_path / "jax_cache.state.json").read_text())


# --- hashing -----------------------------------------------------------------------


def test_hashing_matches_the_library():
    assert compile_probe.environment_token(DOC) == GOLDEN_TOKEN
    manifest = compile_cache.manifest_json(
        "3c9a" + "0" * 60, 2560870, "jit_apply_fn-70d5026306c2" + "a" * 52 + "-cache",
        "70d5026306c2" + "a" * 52,
    )
    assert hashlib.sha256(manifest.encode()).hexdigest() == GOLDEN_MANIFEST_SHA


def test_source_hash(tmp_path):
    pkg = tmp_path / "site" / "alphafold3"
    (pkg / "model").mkdir(parents=True)
    (pkg / "__pycache__").mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "model" / "model.py").write_text("x = 1\n")
    (pkg / "__pycache__" / "junk.py").write_text("ignored\n")
    (pkg / "notes.txt").write_text("ignored\n")
    script = tmp_path / "run_alphafold.py"
    script.write_text("print('af3')\n")
    assert compile_probe.source_hash(str(pkg), [str(script)]) == GOLDEN_SOURCE
    script.write_text("print('patched')\n")
    assert compile_probe.source_hash(str(pkg), [str(script)]) != GOLDEN_SOURCE


def test_runs_as_plain_files_without_msalib(tmp_path):
    """What a job does: two files next to each other, the container's Python."""
    src = Path(compile_cache.__file__).parent
    for name in ("compile_cache.py", "compile_probe.py"):
        (tmp_path / name).write_bytes((src / name).read_bytes())
    site = tmp_path / "site"
    (site / "alphafold3").mkdir(parents=True)
    (site / "alphafold3" / "__init__.py").write_text("")
    info = site / "alphafold3-3.0.2.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: alphafold3\nVersion: 3.0.2\n")
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(site)}
    # -S: no site-packages, so msalib (and everything it needs) cannot be imported
    out = subprocess.run(
        [sys.executable, "-S", "compile_cache.py", "describe", "--no-gpu"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    got = json.loads(out.stdout)
    assert "entry script not found" in got["problems"][0]  # no /app/alphafold here
    out = subprocess.run(
        [sys.executable, "-S", "compile_cache.py", "prepare", "--cache-dir", "jc"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    assert out.returncode == 0 and out.stdout == "" and "no library URL" in out.stderr


# --- options -----------------------------------------------------------------------


def test_entry_script_elsewhere(tmp_path, monkeypatch):
    describe = described()
    compile_cache.prepare(prep_args(tmp_path), describe, Library(answer()), store())
    assert describe.__closure__ and describe("alphafold3")["asked_with"] == {}
    seen = []

    def spy(model="alphafold3", **kw):
        seen.append(kw)
        return describe(model)

    compile_cache.prepare(prep_args(tmp_path), spy, Library(answer()), store())
    args = prep_args(tmp_path, entry_script="/opt/af3/run_alphafold.py")
    compile_cache.prepare(args, spy, Library(answer()), store())
    assert seen == [{"entry_scripts": None}, {"entry_scripts": ["/opt/af3/run_alphafold.py"]}]
    monkeypatch.setenv("MSALIB_COMPILE_ENTRY_SCRIPT", "/from/env.py")
    assert compile_cache.entry_scripts(prep_args(tmp_path)) == ["/from/env.py"]


def test_the_plain_file_entry_point_runs_every_command(tmp_path, monkeypatch, capsys):
    """`python compile_cache.py report` must report whether or not --strict is given."""
    ran = []
    monkeypatch.setattr(compile_cache, "report", lambda args: ran.append("report") or 1)
    monkeypatch.setattr(compile_cache, "prepare",
                        lambda args: ran.append("prepare") or ["export X=1"])
    assert compile_cache.main(["report", "--cache-dir", str(tmp_path)]) == 0
    assert compile_cache.main(["report", "--cache-dir", str(tmp_path), "--strict"]) == 0
    assert compile_cache.main(["prepare", "--cache-dir", str(tmp_path)]) == 0
    assert ran == ["report", "report", "prepare"] and capsys.readouterr().out == "export X=1\n"
    monkeypatch.setattr(compile_cache, "report", lambda args: 0)
    assert compile_cache.main(["report", "--cache-dir", str(tmp_path)]) == 0
    assert compile_cache.main(["report", "--cache-dir", str(tmp_path), "--strict"]) == 1

    def boom(args):
        raise RuntimeError("anything")

    monkeypatch.setattr(compile_cache, "prepare", boom)
    assert compile_cache.main(["prepare", "--cache-dir", str(tmp_path)]) == 0  # never a job's failure
    assert "ignored: RuntimeError" in capsys.readouterr().err


def test_model_options():
    opts = compile_cache.model_options
    assert opts() == {"num_recycles": 10, "num_diffusion_samples": 5,
                      "flash_attention_implementation": "triton"}
    got = opts("--flash_attention_implementation=xla --num_recycles 3 --buckets 256,512")
    assert got == {"num_recycles": 3, "num_diffusion_samples": 5,
                   "flash_attention_implementation": "xla"}
    assert opts("--num_recycles=3", num_recycles=7)["num_recycles"] == 7
    assert opts("--num_recycles=3", num_recycles=None)["num_recycles"] == 3


@pytest.mark.parametrize(
    "change",
    [
        {"entry_name": "../../../home/user/.bashrc"},
        {"entry_name": f"jit_apply_fn-{KEY}-cache/../x"},
        {"entry_name": "jit_apply_fn-" + "b" * 64 + "-cache"},  # not its key
        {"sha256": "XYZ"},
        {"size_bytes": 0},
        {"size_bytes": compile_cache.MAX_ENTRY_BYTES + 1},
        {"osdf_uri": "file:///etc/passwd"},
        {"osdf_uri": "https://evil.example/entry"},
    ],
)
def test_a_description_that_is_not_an_entry_is_never_fetched(tmp_path, change):
    fetched = []
    args = prep_args(tmp_path)
    lib = Library(answer(bundle(**change)))
    compile_cache.prepare(args, described(), lib, lambda *a: fetched.append(a))
    assert fetched == [] and state_of(tmp_path)["bundles"][0]["fetched"] is False
    assert list((tmp_path / "jax_cache").iterdir()) == []


# --- prepare -----------------------------------------------------------------------


def test_prepare_fetches_and_prints_the_settings(tmp_path, capsys):
    lib = Library(answer(bundle(), bundle(1536, status="building", osdf_uri=None)))
    args = prep_args(tmp_path, bucket=[1536, 1024], image="osdf:///images/v6.sif",
                     af3_options="--flash_attention_implementation=xla")
    lines = compile_cache.prepare(args, described(xla_flags="--a=1"), lib, store(),
                                  headers={"X-API-Key": "k"})
    cache = tmp_path / "jax_cache"
    assert (cache / NAME).read_bytes() == ENTRY and [p.name for p in cache.iterdir()] == [NAME]
    assert lines == [
        "export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none",
        'export JAX_DEBUG_LOG_MODULES="${JAX_DEBUG_LOG_MODULES:-'
        'jax._src.compiler,jax._src.compilation_cache}"',
        f"export AF3_COMPILE_CACHE_DIR={cache}",
        f"export AF3_COMPILE_CACHE_FLAGS=--jax_compilation_cache_dir={cache}",
    ]
    url, body, headers = lib.calls[0]
    assert url == URL + "/v1/compilations/query" and headers == {"X-API-Key": "k"}
    assert body == {
        "schema_version": 1, "environment": GOLDEN_TOKEN, "environment_doc": DOC,
        "node_class": NODE_CLASS, "xla_flags": "--a=1", "node": {"gpu_name": "NVIDIA L40S"},
        "model_options": {"num_recycles": 10, "num_diffusion_samples": 5,
                          "flash_attention_implementation": "xla"},
        "image": "osdf:///images/v6.sif", "token_buckets": [1024, 1536],
    }
    state = state_of(tmp_path)
    assert state["status"] == "ok" and state["files_after_prepare"] == [NAME]
    assert [(b["token_bucket"], b["status"], b["fetched"]) for b in state["bundles"]] == [
        (1024, "available", True), (1536, "building", False)]
    assert "fetched compiled entries for bucket(s) 1024" in capsys.readouterr().err


def test_prepare_without_buckets_asks_for_everything(tmp_path):
    lib = Library(answer())
    lines = compile_cache.prepare(prep_args(tmp_path), described(), lib, store())
    assert "token_buckets" not in lib.calls[0][1]
    # nothing to fetch, but the directory is still used: the report then
    # carries the key this job computed
    assert any("AF3_COMPILE_CACHE_FLAGS" in line for line in lines)
    assert compile_cache.prepare(prep_args(tmp_path, no_jax_logging=True), described(),
                                 Library(answer()), store())[1].startswith(
        "export AF3_COMPILE_CACHE_DIR")


@pytest.mark.parametrize(
    ("library", "describe", "says"),
    [
        (Library(answer(status="unsupported", reason="not on the allowlist")), described(),
         "unsupported: not on the allowlist"),
        (Library(answer(status="disabled", reason="off")), described(), "disabled"),
        (Library(OSError("connection refused")), described(), "could not ask the Library"),
        (Library(), described(problems=["node_class: RuntimeError: JAX sees no GPU"]),
         "JAX sees no GPU"),
    ],
)
def test_prepare_changes_nothing_when_the_cache_cannot_be_used(
    tmp_path, capsys, library, describe, says
):
    assert compile_cache.prepare(prep_args(tmp_path), describe, library, store()) == []
    assert says in capsys.readouterr().err


def test_prepare_takes_only_known_settings_from_the_library(tmp_path):
    reply = answer()
    reply["settings"]["env"] = {
        "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none; rm -rf ~",
        "LD_PRELOAD": "/tmp/evil.so", "XLA_FLAGS": "--anything", "PATH": "/tmp",
    }
    lines = compile_cache.prepare(prep_args(tmp_path), described(), Library(reply), store())
    assert [line.split("=")[0] for line in lines] == [
        "export JAX_DEBUG_LOG_MODULES", "export AF3_COMPILE_CACHE_DIR",
        "export AF3_COMPILE_CACHE_FLAGS"]


def test_prepare_quotes_the_directory(tmp_path):
    args = prep_args(tmp_path, cache_dir=str(tmp_path / "my jobs; echo x" / "jax_cache"))
    lines = compile_cache.prepare(args, described(), Library(answer()), store())
    out = subprocess.run(["bash", "-c", "\n".join(lines) + '\necho "$AF3_COMPILE_CACHE_DIR"'],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == args.cache_dir


@pytest.mark.parametrize(
    ("stored", "says"),
    [(ENTRY[:-1] + b"X", "SHA-256"), (ENTRY + b"more", "not the size")],
)
def test_bytes_that_are_not_what_the_library_described_are_discarded(tmp_path, stored, says):
    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())),
                          store({URI: stored}))
    row = state_of(tmp_path)["bundles"][0]
    assert row["fetched"] is False and says in row["problem"]
    assert list((tmp_path / "jax_cache").iterdir()) == []  # nothing left for JAX to load


def test_fetch_failures_and_the_time_budget(tmp_path):
    def broken(uri, dest, timeout):
        raise OSError("no route to host")

    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())), broken)
    assert "no route to host" in state_of(tmp_path)["bundles"][0]["problem"]
    ticks = iter([0, 0, 50, 50, 50, 50])
    lines = compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())),
                                  store(), clock=lambda: next(ticks))
    assert state_of(tmp_path)["bundles"][0]["problem"] == "out of time"
    assert lines and not (tmp_path / "jax_cache" / NAME).exists()


# RFC 8032, section 7.1, TEST 1 and TEST 2.
RFC_VECTORS = [
    ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
     "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
     "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
]


@pytest.mark.parametrize("verify", [compile_cache.ed25519_verify_plain,
                                    compile_cache.ed25519_verify])
def test_ed25519_verification(verify):
    for public, message, signature in RFC_VECTORS:
        pub, msg, sig = bytes.fromhex(public), bytes.fromhex(message), bytes.fromhex(signature)
        assert verify(pub, msg, sig) is True
        assert verify(pub, msg + b"x", sig) is False
        for i in (0, 31, 32, 63):
            bad = bytearray(sig)
            bad[i] ^= 1
            assert verify(pub, msg, bytes(bad)) is False, i
        assert verify(pub, msg, sig[:63]) is False and verify(pub[:31], msg, sig) is False
    other, _, _ = RFC_VECTORS[1]
    pub, msg, sig = (bytes.fromhex(x) for x in RFC_VECTORS[0])
    assert verify(bytes.fromhex(other), msg, sig) is False
    # s must be below the group order: the same signature with s + L is refused
    s_plus_l = (int.from_bytes(sig[32:], "little") + compile_cache._Q).to_bytes(32, "little")
    assert verify(pub, msg, sig[:32] + s_plus_l) is False


def _signed(monkeypatch):
    """A bundle signed with RFC 8032's first test key over ITS manifest is
    not something we can make without a signer, so the manifest text is
    pinned to the vector's (empty) message instead."""
    public, _, signature = RFC_VECTORS[0]
    monkeypatch.setattr(compile_cache, "manifest_json", lambda *a: "")
    good = bundle(signature=base64.b64encode(bytes.fromhex(signature)).decode(),
                  signing_key_id="builder-1")
    return good, base64.b64encode(bytes.fromhex(public)).decode()


def test_pinned_keys_require_a_valid_signature(tmp_path, monkeypatch):
    good, pub = _signed(monkeypatch)
    other = base64.b64encode(bytes.fromhex(RFC_VECTORS[1][0])).decode()

    def used(b, *keys):
        d = tmp_path / f"t{len(list(tmp_path.iterdir()))}"
        compile_cache.prepare(prep_args(d, trusted_key=list(keys)), described(),
                              Library(answer(b)), store())
        return (d / "jax_cache" / NAME).exists(), state_of(d)["bundles"][0]["problem"]

    assert used(good, f"builder-1={pub}") == (True, None)
    assert used(good, f"other={other},builder-1={pub}") == (True, None)
    assert used(good) == (True, None)  # nothing pinned: the Library's word and the hash
    assert used(bundle(), f"builder-1={pub}") == (False, "not signed by a pinned builder key")
    assert used(good, f"builder-1={other}") == (False, "the signature does not verify")
    assert used(good, f"someone-else={pub}") == (False, "not signed by a pinned builder key")
    assert used(dict(good, signature="%%%"), f"builder-1={pub}")[0] is False
    with pytest.raises(ValueError):
        compile_cache.parse_trusted_keys(["builder-1=AAAA"])


def test_a_signature_covers_the_facts_of_the_entry(monkeypatch):
    """Changing any signed fact changes the text that is verified."""
    texts = {compile_cache.manifest_json("a" * 64, 10, NAME, KEY)}
    texts.add(compile_cache.manifest_json("b" * 64, 10, NAME, KEY))
    texts.add(compile_cache.manifest_json("a" * 64, 11, NAME, KEY))
    texts.add(compile_cache.manifest_json("a" * 64, 10, NAME + "x", KEY))
    texts.add(compile_cache.manifest_json("a" * 64, 10, NAME, "c" * 64))
    assert len(texts) == 5


def test_https_location_of_an_osdf_object():
    assert compile_cache.https_url("osdf:///ns/compilations/objects/ab/cd/x") == (
        "https://osdf-director.osg-htc.org/ns/compilations/objects/ab/cd/x")
    assert compile_cache.https_url("pelican://fed.example/ns/x") == "https://fed.example/ns/x"


# --- report ------------------------------------------------------------------------

HIT_LOG = (
    "Got bucket size 1024 for input with 811 tokens\n"
    f"Persistent compilation cache hit for 'jit_apply_fn' with key '{KEY}'\n"
    "Running model inference with seed 1 took 14.20 seconds.\n"
)


def miss_log(key, bucket=1024):
    return (
        f"Got bucket size {bucket} for input with 811 tokens\n"
        f"PERSISTENT COMPILATION CACHE MISS for 'jit_apply_fn' with key '{key}'\n"
        "Finished XLA compilation of jit(apply_fn) in 52.31 sec\n"
        f"Writing jit_apply_fn to persistent compilation cache with key '{key}'\n"
        "Running model inference with seed 1 took 66.00 seconds.\n"
    )


def report_args(tmp_path, log_text, **over):
    log = tmp_path / "af3.log"
    log.write_text(log_text)
    base = dict(cache_dir=str(tmp_path / "jax_cache"), log=[str(log)], bucket=None,
                job_id="12909367.0", state=None)
    base.update(over)
    return argparse.Namespace(**base)


def test_report_a_hit(tmp_path):
    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())), store())
    lib = Library({"recorded": True, "fingerprint": "f" * 64})
    assert compile_cache.report(report_args(tmp_path, HIT_LOG), lib, {"X-API-Key": "k"}) == 1
    url, body, headers = lib.calls[0]
    assert url == URL + "/v1/compilations/reports" and headers == {"X-API-Key": "k"}
    assert body["token_bucket"] == 1024 and body["job_id"] == "12909367.0"
    assert body["environment"] == GOLDEN_TOKEN and body["environment_doc"] == DOC
    outcome = body["outcome"]
    assert outcome.pop("fetch_seconds") >= 0
    assert outcome == {"library_status": "available", "fetched": True, "jax_hit": True,
                       "jax_cache_key": KEY, "inference_seconds": 14.2}


def test_report_a_miss_names_the_key_the_job_computed(tmp_path):
    other = "8b4140559cb7" + "b" * 52
    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer()), store())
    # JAX compiled and wrote its own entry; the log has no JAX lines at all
    (tmp_path / "jax_cache" / f"jit_apply_fn-{other}-cache").write_bytes(b"x")
    lib = Library({"recorded": True})
    log = "Got bucket size 1536 for input with 1300 tokens\n"
    assert compile_cache.report(report_args(tmp_path, log), lib, {"X-API-Key": "k"}) == 1
    assert lib.calls[0][1]["token_bucket"] == 1536
    assert lib.calls[0][1]["outcome"] == {
        "library_status": "missing", "jax_hit": False, "jax_cache_key": other}

    # an entry was delivered and JAX did not take it: the mismatch the Library counts
    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())), store())
    lib = Library({"recorded": True})
    compile_cache.report(report_args(tmp_path, miss_log(other)), lib, {"X-API-Key": "k"})
    outcome = lib.calls[0][1]["outcome"]
    assert outcome["library_status"] == "available" and outcome["fetched"] is True
    assert outcome["jax_hit"] is False and outcome["jax_cache_key"] == other
    assert outcome["compile_seconds"] == 52.31 and outcome["inference_seconds"] == 66.0


def test_report_several_buckets_claims_only_what_it_can_tell(tmp_path):
    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())), store())
    lib = Library({"recorded": True}, {"recorded": False, "reason": "disabled"})
    log = HIT_LOG + miss_log("c" * 64, 2048)
    assert compile_cache.report(report_args(tmp_path, log), lib, {"X-API-Key": "k"}) == 1
    first, second = (c[1] for c in lib.calls)
    assert (first["token_bucket"], first["outcome"]["jax_hit"]) == (1024, True)
    assert second["token_bucket"] == 2048 and second["outcome"] == {"library_status": "missing"}


def test_report_does_nothing_it_cannot_do(tmp_path, capsys, monkeypatch):
    lib = Library()
    args = report_args(tmp_path, HIT_LOG)
    assert compile_cache.report(args, lib, {"X-API-Key": "k"}) == 0  # prepare never ran
    compile_cache.prepare(prep_args(tmp_path), described(), Library(answer(bundle())), store())
    assert compile_cache.report(args, lib) == 0  # no credential in the environment
    assert compile_cache.report(report_args(tmp_path, "no bucket line\n"), lib,
                                {"X-API-Key": "k"}) == 0
    assert lib.calls == []
    err = capsys.readouterr().err
    assert "nothing to report" in err and "no credential" in err and "token bucket" in err
    args = report_args(tmp_path, HIT_LOG)
    assert compile_cache.report(args, Library(OSError("down")), {"X-API-Key": "k"}) == 0
    monkeypatch.setenv("MSALIB_API_KEY", "from-env")
    lib = Library({"recorded": True})
    assert compile_cache.report(args, lib) == 1 and lib.calls[0][2] == {"X-API-Key": "from-env"}


def test_an_unsupported_environment_is_reported_as_such(tmp_path):
    compile_cache.prepare(prep_args(tmp_path), described(),
                          Library(answer(status="unsupported", reason="r")), store())
    lib = Library({"recorded": False, "reason": "not on the allowlist"})
    compile_cache.report(report_args(tmp_path, HIT_LOG), lib, {"X-API-Key": "k"})
    assert lib.calls[0][1]["outcome"]["library_status"] == "unsupported"


# --- the msalib commands ------------------------------------------------------------


def test_cli_passes_the_configured_library_and_credential(run, monkeypatch, tmp_path):
    seen = {}

    def fake_prepare(args, headers=None):
        seen.update(vars(args), headers=headers)
        return ["export AF3_COMPILE_CACHE_FLAGS=--jax_compilation_cache_dir=/x"]

    monkeypatch.setattr(compile_cache, "prepare", fake_prepare)
    monkeypatch.setenv("MSALIB_URL", URL)
    monkeypatch.setenv("MSALIB_API_KEY", "job-key")
    code, out, _ = run("af3", "compile-cache", "prepare", "--cache-dir", tmp_path / "jc",
                       "--bucket", "1024", "--af3-options", "--num_recycles=3",
                       "--trusted-key", "b=AAAA")
    assert code == 0 and out.strip().startswith("export AF3_COMPILE_CACHE_FLAGS")
    assert seen["url"] == URL and seen["headers"] == {"X-API-Key": "job-key"}
    assert seen["bucket"] == [1024] and seen["af3_options"] == "--num_recycles=3"
    assert seen["trusted_key"] == ["b=AAAA"] and seen["budget_seconds"] == 45.0

    monkeypatch.setattr(compile_cache, "prepare", lambda args, headers=None: [])
    code, out, _ = run("af3", "compile-cache", "prepare", "--cache-dir", tmp_path / "jc")
    assert code == 0 and out == ""  # best effort: nothing printed, nothing failed
    code, _, _ = run("af3", "compile-cache", "prepare", "--cache-dir", tmp_path / "jc",
                     "--strict")
    assert code != 0

    monkeypatch.setattr(compile_cache, "report",
                        lambda args, headers=None: seen.update(report=vars(args)) or 1)
    code, _, _ = run("af3", "compile-cache", "report", "--cache-dir", tmp_path / "jc",
                     "--log", tmp_path / "af3.log", "--job-id", "1.0", "--strict")
    assert code == 0 and seen["report"]["log"] == [str(tmp_path / "af3.log")]

    code, out, _ = run("af3", "compile-cache", "describe", "--no-gpu")
    assert code != 0 and "problems" in json.loads(out)  # no model installed here
