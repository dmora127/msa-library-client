"""af3 compile-cache: reuse compiled AlphaFold 3 model code from the library.

The work is in msalib/compile_cache.py, which needs nothing but Python's
standard library so that a job can run it as a plain file under the model
container's own Python (the container has no msalib). These commands are the
same three steps for where msalib is installed, with the library and
credentials taken from msalib's configuration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import typer

from msalib import compile_cache, compile_probe
from msalib.errors import EXIT_ERROR
from msalib.state import State, get_state

app = typer.Typer(
    help="Reuse compiled model code (the JAX compilation cache) in AlphaFold 3 jobs.",
    no_args_is_help=True,
)

MODEL = typer.Option("alphafold3", "--model", help="Which model's rules to describe with.")
CACHE_DIR = typer.Option(..., "--cache-dir", help="The directory given to JAX.")
STATE = typer.Option(None, "--state", help="State file (default: <cache-dir>.state.json).")
STRICT = typer.Option(False, "--strict", help="Exit non-zero on failure instead of 0.")
ENTRY_SCRIPT = typer.Option(
    None, "--entry-script",
    help="The model's entry script, when not at its usual place in the container.",
)


def _headers(state: State) -> dict[str, str]:
    settings = state.settings
    if settings.token:
        return {"Authorization": f"Bearer {settings.token}"}
    if settings.api_key:
        return {"X-API-Key": settings.api_key}
    return {}


@app.command("describe")
def describe(
    ctx: typer.Context,
    model: str = MODEL,
    no_gpu: bool = typer.Option(
        False, "--no-gpu", help="Environment only; does not import jax or need a GPU."
    ),
    entry_script: Path | None = ENTRY_SCRIPT,
) -> None:
    """Print how the library identifies this container and GPU.

    Run it inside the model's container. The `environment` value is what an
    admin allowlists; `node_class` is what tells one GPU model from another.
    """
    get_state(ctx)
    result = compile_probe.describe(
        model, gpu=not no_gpu, entry_scripts=[str(entry_script)] if entry_script else None
    )
    typer.echo(json.dumps(result, indent=2, sort_keys=True))
    if result["problems"]:
        raise typer.Exit(EXIT_ERROR)


@app.command("prepare")
def prepare(
    ctx: typer.Context,
    cache_dir: Path = CACHE_DIR,
    bucket: list[int] = typer.Option(
        [], "--bucket", help="Token bucket to ask for (default: every available one)."
    ),
    af3_options: str = typer.Option(
        "", "--af3-options", help="The extra options the model is run with, as one string."
    ),
    num_recycles: int | None = typer.Option(None, "--num-recycles"),
    num_diffusion_samples: int | None = typer.Option(None, "--num-diffusion-samples"),
    flash_attention: str | None = typer.Option(
        None, "--flash-attention", help="flash_attention_implementation."
    ),
    image: str | None = typer.Option(
        None, "--image", help="The image the job was submitted with (shown to admins)."
    ),
    budget_seconds: float = typer.Option(
        45.0, "--budget-seconds", min=1.0, help="Most time to spend asking and fetching."
    ),
    trusted_key: list[str] = typer.Option(
        [], "--trusted-key", metavar="ID=BASE64",
        help="Builder public key. With any, only entries signed by one are used.",
    ),
    no_jax_logging: bool = typer.Option(
        False, "--no-jax-logging", help="Do not turn on the JAX log lines 'report' reads."
    ),
    model: str = MODEL,
    entry_script: Path | None = ENTRY_SCRIPT,
    state_file: Path | None = STATE,
    strict: bool = STRICT,
) -> None:
    """Fetch the compiled entries for this job and print the settings to use them.

    Prints shell lines for `eval`: they export AF3_COMPILE_CACHE_FLAGS (add it
    to the model's command line) and the JAX settings an entry was built with.
    Prints nothing when the cache cannot be used; the job then runs as usual.
    """
    state = get_state(ctx)
    args = argparse.Namespace(
        url=state.settings.url, cache_dir=str(cache_dir), bucket=bucket, model=model,
        af3_options=af3_options, num_recycles=num_recycles,
        num_diffusion_samples=num_diffusion_samples, flash_attention=flash_attention,
        image=image, budget_seconds=budget_seconds, trusted_key=trusted_key,
        no_jax_logging=no_jax_logging, state=str(state_file) if state_file else None,
        entry_script=str(entry_script) if entry_script else None,
    )
    try:
        lines = compile_cache.prepare(args, headers=_headers(state))
    except Exception as exc:  # noqa: BLE001 - never a job's failure
        compile_cache.note(f"unexpected problem, ignored: {exc.__class__.__name__}: {exc}")
        lines = []
    if lines:
        typer.echo("\n".join(lines))
    elif strict:
        raise typer.Exit(EXIT_ERROR)


@app.command("report")
def report(
    ctx: typer.Context,
    cache_dir: Path = CACHE_DIR,
    log: list[Path] = typer.Option([], "--log", help="The model's log (repeatable)."),
    bucket: list[int] = typer.Option(
        [], "--bucket", help="Token bucket used, when the log does not say."
    ),
    job_id: str | None = typer.Option(None, "--job-id", help="The scheduler's id for this job."),
    state_file: Path | None = STATE,
    strict: bool = STRICT,
) -> None:
    """Tell the library what happened: this is how wanted entries get built.

    Needs a credential (a token or the API key). Reads what 'prepare' left
    beside the cache directory and the model's log.
    """
    state = get_state(ctx)
    args = argparse.Namespace(
        cache_dir=str(cache_dir), log=[str(p) for p in log], bucket=bucket, job_id=job_id,
        state=str(state_file) if state_file else None,
    )
    try:
        recorded = compile_cache.report(args, headers=_headers(state))
    except Exception as exc:  # noqa: BLE001
        compile_cache.note(f"unexpected problem, ignored: {exc.__class__.__name__}: {exc}")
        recorded = 0
    if strict and not recorded:
        raise typer.Exit(EXIT_ERROR)
