#!/usr/bin/env python3
"""Describe the software and GPU of the container this runs in, the way the
Library's compilation cache identifies them.

Standard library only, Python 3.9+, so it runs under the model container's own
Python with nothing installed. It prints one JSON object:

    {"schema_version": 1,
     "environment": "<64 hex>",        SHA-256 of environment_doc
     "environment_doc": {"model": "alphafold3:3.0.2", "packages": {...},
                         "source": "<64 hex>", "token_version": 1},
     "node_class": "<64 hex>",         JAX's accelerator ingredient of the cache key
     "node": {"gpu_name": "...", ...}, labels only, never hashed
     "xla_flags": "<XLA_FLAGS as set>",
     "problems": [...]}                what could not be determined

This file is a copy of scripts/compile_probe.py in the Library's repository,
where the trusted builder's job uses it. Keep the two identical apart from
this paragraph: the hashing must stay byte-for-byte what the Library does
(app/core/compile_spec.py). tests/test_compile_cache.py pins it to the same
golden values the Library's tests use.

    python compile_probe.py                    # everything
    python compile_probe.py --no-gpu           # environment only (no JAX import)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

SCHEMA_VERSION = 1
TOKEN_VERSION = 1

# Per model: the distribution whose version names it, the import package whose
# source is hashed, its entry script(s), and the third-party packages its
# model code imports while it is traced.
MODELS = {
    "alphafold3": {
        "distribution": "alphafold3",
        "package": "alphafold3",
        "entry_scripts": ["/app/alphafold/run_alphafold.py"],
        "packages": ["jax", "jaxlib", "dm-haiku", "tokamax", "jax-triton", "triton", "numpy"],
    },
}


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def environment_token(doc):
    """SHA-256 of the canonical JSON of the environment document."""
    return sha256_hex(canonical_json(doc))


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_lines(package_dir, entry_scripts=()):
    """One `relative/path:sha256` line per *.py file of the package (paths
    start with the package's own directory name, `/` separators) and per
    entry script (by file name), sorted."""
    package_dir = os.path.abspath(package_dir)
    parent = os.path.dirname(package_dir)
    lines = []
    for root, dirs, files in os.walk(package_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in files:
            if not name.endswith(".py"):
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, parent).replace(os.sep, "/")
            lines.append(f"{rel}:{_file_sha256(full)}")
    for script in entry_scripts:
        lines.append(f"{os.path.basename(script)}:{_file_sha256(script)}")
    return sorted(lines)


def source_hash(package_dir, entry_scripts=()):
    """SHA-256 of the sorted lines, each ended by a newline."""
    return sha256_hex("".join(line + "\n" for line in source_lines(package_dir, entry_scripts)))


def _version(distribution):
    from importlib import metadata

    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _package_dir(package):
    from importlib import util

    spec = util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def environment_doc(model="alphafold3", entry_scripts=None, package_dir=None):
    """The document the token is the hash of. Raises RuntimeError when the
    model package or its entry script is not there: a partial description
    would be a different, meaningless token."""
    rule = MODELS[model]
    version = _version(rule["distribution"])
    if version is None:
        raise RuntimeError("{} is not installed in this Python".format(rule["distribution"]))
    package_dir = package_dir or _package_dir(rule["package"])
    if not package_dir or not os.path.isdir(package_dir):
        raise RuntimeError("cannot find the {} package directory".format(rule["package"]))
    scripts = list(rule["entry_scripts"] if entry_scripts is None else entry_scripts)
    missing = [s for s in scripts if not os.path.isfile(s)]
    if missing:
        raise RuntimeError("entry script not found: {}".format(", ".join(missing)))
    return {
        "model": f"{model}:{version}",
        "packages": {name: _version(name) for name in rule["packages"]},
        "source": source_hash(package_dir, scripts),
        "token_version": TOKEN_VERSION,
    }


def node_class():
    """The accelerator ingredient of JAX's cache key, asked of JAX itself:
    SHA-256 of the serialized device topology (jax 0.4-0.9), or of the
    8-byte topology fingerprint where JAX has one. Imports jax and
    initialises the GPU backend."""
    import jax
    from jax._src.lib import xla_client

    devices = jax.local_devices(backend="gpu")
    if not devices:
        raise RuntimeError("JAX sees no GPU")
    topology = xla_client.get_topology_for_devices(list(devices))
    if hasattr(topology, "fingerprint"):
        raw = int(topology.fingerprint()).to_bytes(8, byteorder="big")
    else:
        raw = topology.serialize()
    return hashlib.sha256(raw).hexdigest()


_AD_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _machine_ad(path):
    ad = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = _AD_LINE.match(line)
                if m:
                    value = m.group(2)
                    if len(value) >= 2 and value[0] == value[-1] == '"':
                        value = value[1:-1]
                    ad[m.group(1).lower()] = value
    except OSError:
        pass
    return ad


def _clean(value, limit):
    if value is None:
        return None
    text = "".join(c for c in str(value) if c.isprintable()).strip()
    return text[:limit] or None


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _nvidia_smi():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    if not out:
        return {}
    parts = [p.strip() for p in out[0].split(",")]
    if len(parts) != 3:
        return {}
    return {"gpu_name": parts[0], "gpu_memory_mb": parts[1], "nvidia_driver": parts[2]}


def node_info(machine_ad_path=None):
    """Labels for people: GPU name, memory, capability, driver, CUDA level,
    CPU model. From the HTCondor machine ad when there is one, else
    nvidia-smi. Nothing here is hashed."""
    path = machine_ad_path or os.environ.get("_CONDOR_MACHINE_AD", "")
    ad = _machine_ad(path) if path else {}
    smi = _nvidia_smi() if not ad.get("gpus_devicename") else {}
    info = {
        "gpu_name": _clean(ad.get("gpus_devicename") or smi.get("gpu_name"), 128),
        "gpu_capability": _clean(ad.get("gpus_capability"), 16),
        "nvidia_driver": _clean(ad.get("gpus_nvidiadriver") or smi.get("nvidia_driver"), 32),
        "cuda_version": _clean(ad.get("gpus_driverversion"), 16),
        "cpu_model": _clean(_cpu_model(), 128),
    }
    memory = ad.get("gpus_globalmemorymb") or smi.get("gpu_memory_mb")
    try:
        info["gpu_memory_mb"] = int(float(memory)) if memory else None
    except ValueError:
        info["gpu_memory_mb"] = None
    return {k: v for k, v in info.items() if v is not None}


def describe(model="alphafold3", gpu=True, entry_scripts=None):
    """Everything a query needs except the model options, with `problems`
    listing what could not be determined (the caller then skips the cache)."""
    out = {"schema_version": SCHEMA_VERSION, "xla_flags": os.environ.get("XLA_FLAGS", ""),
           "problems": []}
    try:
        doc = environment_doc(model, entry_scripts=entry_scripts)
        out["environment_doc"] = doc
        out["environment"] = environment_token(doc)
    except Exception as e:  # noqa: BLE001 - reported, never raised into a job
        out["problems"].append(f"environment: {e}")
    if gpu:
        try:
            out["node_class"] = node_class()
        except Exception as e:  # noqa: BLE001
            out["problems"].append(f"node_class: {e.__class__.__name__}: {e}")
    out["node"] = node_info()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="alphafold3", choices=sorted(MODELS))
    ap.add_argument("--entry-script", action="append", default=None,
                    help="path of the model's entry script (default: the model's usual one)")
    ap.add_argument("--no-gpu", action="store_true",
                    help="skip the node class (does not import jax)")
    ap.add_argument("--out", default="-", help="file to write (default: standard output)")
    args = ap.parse_args(argv)
    result = describe(args.model, gpu=not args.no_gpu, entry_scripts=args.entry_script)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out == "-":
        sys.stdout.write(text)
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
