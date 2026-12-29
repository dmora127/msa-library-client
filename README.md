# msa-library-client

<p>
  <a href="https://github.com/dmora127/msa-library-client/actions/workflows/ci.yml"><img src="https://github.com/dmora127/msa-library-client/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/dmora127/msa-library-client/blob/main/pyproject.toml"><img src="https://raw.githubusercontent.com/dmora127/msa-library-client/status/badge-version.svg" alt="msalib version"></a>
  <a href="https://github.com/dmora127/msa-library-client/actions/workflows/ci.yml"><img src="https://raw.githubusercontent.com/dmora127/msa-library-client/status/badge-python.svg" alt="Python versions tested"></a>
  <a href="https://github.com/dmora127/msa-library-client/blob/status/status.md"><img src="https://raw.githubusercontent.com/dmora127/msa-library-client/status/badge-prod.svg" alt="Compatibility with the prod library"></a>
  <a href="https://github.com/dmora127/msa-library-client/blob/status/status.md"><img src="https://raw.githubusercontent.com/dmora127/msa-library-client/status/badge-dev.svg" alt="Compatibility with the dev library"></a>
</p>

<a href="https://github.com/dmora127/msa-library-client/blob/status/status.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/dmora127/msa-library-client/status/table-dark.svg">
    <img src="https://raw.githubusercontent.com/dmora127/msa-library-client/status/table-light.svg" alt="Whether this client matches each library, and how many of its routes have a command. Select for the details.">
  </picture>
</a>

`msalib` is a command-line client for the MSA Library: a service that caches
AlphaFold 3 alignments (and templates) on OSDF so jobs can reuse them instead of
recomputing them.

With it you can look up and download cached alignments, upload new ones,
browse the library, plug the library into AlphaFold 3 jobs, and administer a
library.

## Install

Requires Python 3.11+. Downloading and uploading objects also needs the
[`pelican`](https://docs.pelicanplatform.org/install) client on `PATH`.

```bash
pip install git+https://github.com/dmora127/msa-library-client      # or: pipx install git+https://...

# with uv, from a clone (uv cannot fetch this repository itself: it uses
# SHA-256 object names, which uv's git fetch does not handle yet)
git clone https://github.com/dmora127/msa-library-client
uv tool install ./msa-library-client

# or, to work on it
cd msa-library-client && uv sync && uv run msalib --help
```

### Tab completion

```bash
msalib --install-completion    # then open a new shell
```

## Configure

The client knows nothing about any particular library until you give it a URL.
It then reads that library's `openapi.json` and learns from it which operations
exist, which options each accepts, and which credentials the library takes.

```bash
msalib configure https://library.example.org --name main
```

`configure` prints what it found: the API version, the credentials the library
accepts, and which command groups are available. The description is cached for
an hour; `msalib configure` with no URL refreshes it, as does `--refresh-spec`
on any command.

Several libraries can be saved side by side:

```bash
msalib configure https://dev.example.org --name dev
msalib config show            # list saved libraries
msalib config use dev         # change the default
msalib stats --library main   # or pick one per command
```

For one-off use, or in jobs, no saved configuration is needed:

```bash
msalib --url https://library.example.org stats
MSALIB_URL=https://library.example.org msalib stats
```

### TLS

Certificates are verified by default. If a library uses a private certificate
authority, `configure` stops and asks you to choose one of:

```bash
msalib configure https://library.example.org --ca-bundle /path/to/ca.crt   # verify against its CA
msalib configure https://library.example.org --insecure                    # do not verify
```

The choice is saved for that library. With `--insecure` a warning is printed on
every run (silence it with `MSALIB_NO_TLS_WARNING=1`).

### Credentials

Which of these apply depends on what the library declares.

| Credential | How to provide it |
| --- | --- |
| Bearer token | `msalib login` (stores and checks it), `--token`, `--token-file`, `MSALIB_TOKEN`, `MSALIB_TOKEN_FILE` |
| Token in an HTCondor job | `msalib configure … --condor-service NAME` (or `MSALIB_CONDOR_SERVICE`) reads `$_CONDOR_CREDS/NAME.use` |
| API key | `msalib config set api-key`, `--api-key`, `MSALIB_API_KEY` |
| Admin API key | `msalib config set admin-key`, `MSALIB_ADMIN_KEY` (sent only to admin operations) |

Order of precedence: command-line flag, environment, job credential, stored
value. A bearer token is preferred over an API key where the library accepts
both, and a token is never sent to a library that does not declare bearer
authentication. Stored secrets live in a private file (`msalib config path`).

**Interactive sign-in.** Some libraries answer a request that needs an identity
with a sign-in link and wait for you to approve it. In a terminal, `msalib`
shows the link and continues once you approve. Outside a terminal (scripts,
jobs) it fails at once with `sign_in_required` instead of waiting; use
`--device-login` / `--no-device-login` to force either behaviour.

## Everyday use

```bash
# Look up
msalib query MKTAYIAKQR
msalib query --fasta proteins.fa                 # one batched request
msalib query --hash <sha256> --hash <sha256>
msalib query MKTAYIAKQR --similar                # near-identical sequences on a miss
msalib query ACGU --molecule-type rna --artifact msa --artifact templates
msalib query MKTAYIAKQR --exit-code              # exit 3 on a miss

# Download (verifies the SHA-256 the library recorded)
msalib fetch MKTAYIAKQR -o chainA.a3m
msalib fetch <sha256> --source "OSG-Generated" --source "GDM"   # preferred order
msalib fetch osdf:///namespace/object.a3m

# Upload
msalib upload chainA.a3m --sequence MKTAYIAKQR --db-version "<reference DB version>"
msalib upload chainA.a3m --fasta chainA.fa --db-version "…" --visibility private --wait
msalib upload-status <ingestion-id>

# Browse
msalib entries list --search kinase --limit 20
msalib entries list --visibility private
msalib entries publish <entry-id>                # private -> public, one-way

# You
msalib user whoami
msalib user uploads

# In-flight claims: tell others an alignment is being computed
msalib claims create MKTAYIAKQR --db-version "…" --expected-seconds 3600
msalib claims heartbeat <claim-id> --status running
msalib claims release <claim-id>

msalib health
msalib stats
```

### Output formats

| Flag | Output |
| --- | --- |
| `--table` | aligned columns; the default in a terminal |
| `--pretty` | one readable block per record; `query` lists each sequence once with all of its hits together beneath it |
| `--tsv` | tab-separated, no header row, full values; the default when the output is piped or redirected |
| `--csv` | comma-separated with a header row and full values |
| `--json` | the library's answer as JSON |

`--format {table|pretty|csv|tsv|json}` does the same by name.

```bash
msalib query --fasta proteins.fa --pretty
msalib query --fasta proteins.fa | cut -f1,2        # tab-separated when piped
msalib query --fasta proteins.fa --csv > hits.csv
```

In a terminal, values are shortened for reading (hashes, sizes, timestamps) and
coloured: green for found or available, yellow for missing or pending, red for
rejected, cyan for hashes and ids, blue for object URIs. Every state is also
written out in words or marked (`✓`, `-`, `!`), so nothing depends on colour;
`NO_COLOR=1` turns colour off. Piped output is never coloured or shortened.

With `--fasta`, results are labelled by each record's name (the header up to
the first space) rather than by hash.

### Help and mistakes

`msalib <command> --help` has the same sections for every command: usage,
arguments, its own flags, examples. The flags every command shares (which
library, credentials, output format) are only named there; `msalib --help`
describes them once, in small groups. Placeholders read `<required>`,
`[optional]`, `{one|of|these}` and `repeatable...`.

A command that is incomplete or mistyped is answered with its usage and flags
and a line saying what to change, for example:

```
error: --format needs a value: table, pretty, csv, tsv or json.
For example: --format table
```

Commands that are hard to undo ask first (`entries publish`, `config remove`,
and the destructive `admin` commands). `--yes` answers in advance, and is
required where there is no terminal to ask on.

### When a library is older than the client

A command or option the configured library does not describe is refused with a
clear message rather than sent:

```
$ msalib entries list --library main
error: GET /v1/entries is not supported by this library (https://library.example.org).
$ msalib query ACGU --molecule-type rna --library main
error: This library does not accept 'molecule_type' on POST /v1/query.
```

Options left at their default are simply omitted for such a library.

### Calling the API directly

Anything the library describes can be called, including operations newer than
this client:

```bash
msalib api --list
msalib api GET /v1/stats
msalib api POST /v1/query -d '{"sequence": "MKTAYIAKQR"}'
msalib api GET /v1/entries -p limit=5 -p species="Homo sapiens"
```

## In AlphaFold 3 jobs

Two commands wrap the library around the AlphaFold 3 data pipeline. Both are
**best-effort**: the library only saves compute time, so any failure is logged
and the command still exits 0 (`--strict` turns failures into a non-zero exit).

```bash
# Before the data pipeline: fill the input with cached alignments.
msalib af3 lookup --input-json af_input/job.json --work-dir msa_cache

# ... run AlphaFold 3's data pipeline ...

# Afterwards: upload what this job had to compute.
msalib af3 upload --af-input-dir af_input --af-output-dir af_output \
    --db-version "<reference DB version>" --requester "$USER"
```

`af3 lookup`

- looks up every protein and RNA chain that has no alignment yet (one batched
  request per molecule type), downloads and checksum-verifies the hit, and
  rewrites the input JSON in a single atomic step;
- never touches a chain that already carries an alignment;
- for a protein chain sets `unpairedMsa`, an empty `pairedMsa`, and leaves
  `templates` for AlphaFold 3 to search (or fills them from the library with
  `--artifact templates`);
- `--source A --source B` restricts hits to those sources, in that order (the
  same flag as `fetch`); by default the first hit is used;
- `--claim --db-version "…"` registers an in-flight claim for each miss.

`af3 upload`

- uploads only alignments the job computed itself: chains that had no alignment
  in `--af-input-dir`;
- reports `already cached` instead of uploading duplicates;
- `--artifact templates` also uploads the templates found for protein chains;
- fulfils claims made by `af3 lookup --claim` and releases unused ones.

Both retry transient failures with a 15–60 s pause (`--max-attempts`,
`--upload-retries`) and never wait on an interactive sign-in.

### Compiled model code (compilation cache)

Every AlphaFold 3 inference job recompiles the model with JAX, about a minute
on a GPU. A library that keeps compiled entries lets a job on the same
software and GPU model load one instead. Three steps around the model run:

```bash
# Before the model runs: fetch matching entries, get the settings to use them.
eval "$(msalib af3 compile-cache prepare --cache-dir "$PWD/jax_cache" \
          --af3-options "$EXTRA_FLAGS")"
python run_alphafold.py ... $AF3_COMPILE_CACHE_FLAGS 2> >(tee af3.log >&2)

# Afterwards: tell the library what happened.
msalib af3 compile-cache report --cache-dir "$PWD/jax_cache" --log af3.log
```

The AlphaFold 3 container has no `msalib`, and the job must be described from
inside it (installed package versions, a hash of the model's source, and the
GPU as JAX sees it). So the work is in two files that need only Python's
standard library, `src/msalib/compile_cache.py` and `compile_probe.py`. Ship
both with the job and run them with the container's Python:

```bash
eval "$(MSALIB_URL=https://library.example.org python compile_cache.py prepare \
          --cache-dir "$PWD/jax_cache")"
```

- `prepare` asks which entries exist for this container, GPU model, XLA flags
  and model options (`--num_recycles`, `--num_diffusion_samples`,
  `--flash_attention_implementation`, read from `--af3-options`), and fetches
  them with `pelican` when it is there, else over HTTPS. Without `--bucket` it
  takes every available token bucket, about 2.5 MB each. It prints `export`
  lines, or nothing at all when the cache cannot be used; the job then runs
  exactly as before. It spends at most `--budget-seconds` (45) on the network.
- An entry is executable code. A fetched file is kept only if its size and
  SHA-256 are what the library gave, and JAX loads it only if its name carries
  the key JAX computed for this job. `--trusted-key ID=BASE64` (or
  `MSALIB_COMPILE_TRUSTED_KEYS`) pins a builder's public key: entries without
  a valid Ed25519 signature by a pinned key are then not used. Without a
  pinned key you are trusting the library's answer.
- `report` needs a credential (`MSALIB_API_KEY` or a token). It says whether an
  entry was offered, fetched and loaded, or which key the job computed when it
  had to compile. Reports are how entries that are wanted get built; a job
  can never start a build itself.
- `describe` prints the `environment` token and `node_class` of a container:
  what an admin needs to allowlist an image.
- Like the other `af3` commands these never fail a job: problems are a line on
  standard error and exit status 0 (`--strict` for a non-zero status).

These three commands talk to the library with Python's own HTTP client, not
msalib's: `--ca-bundle` and `--insecure` do not apply to them.

### Replacing the shell helpers

`scripts/cache_lookup.sh` and `scripts/cache_upload.sh` are the earlier
job-side helpers, kept for reference. The equivalents:

| Shell helper | `msalib` |
| --- | --- |
| `cache_lookup.sh --input_json F --api_key K --api_url U/v1/query --work_dir D` | `msalib --url U --api-key K af3 lookup --input-json F --work-dir D` |
| `--preferred_sources "A, B"` | `--source A --source B` (default is now: any source) |
| `cache_upload.sh --af_input_dir I --af_output_dir O --api_key K --api_base_url U --db_version V --requester R` | `msalib --url U --api-key K af3 upload --af-input-dir I --af-output-dir O --db-version V --requester R` |
| `--upload_retries N` | `--upload-retries N` |
| `-v` / `-s` | `--verbose` / `--quiet` |

Differences: `--db-version` has no built-in default; RNA chains, templates,
private uploads and claims are supported where the library offers them; one
request covers all chains instead of one request per chain.

## Administration

`msalib admin` needs an admin credential (an admin API key, or a signed-in
admin).

```bash
msalib admin config get
msalib admin config set token_ttl_seconds=1200
msalib admin namespaces
msalib admin sources list
msalib admin sources update "GDM" --disable
msalib admin maintenance run
msalib admin maintenance sweep-ingestions --dry-run
msalib admin maintenance prune-in-flight --dry-run
msalib admin similarity status
msalib admin classification pending-fasta -o pending.fa
msalib admin classification jobs list --active
msalib admin auth-cache stats
msalib admin claims list
msalib admin downtime list
msalib admin downtime create '/v1/uploads/*' --message "Uploads are paused." --ends-at +2h
msalib admin downtime end <id>
msalib admin ingest --source "GDM" --db-version "…" --file x.a3m --sequence MKT… --osdf-uri osdf:///…
```

`msalib admin --help` lists everything.

## When the library changes

`msalib` carries the API description it was written against and compares it
with what the library serves now.

**On the command you run.** If a route now needs something this version of
`msalib` does not send, the command stops before sending anything and says
what changed:

```
$ msalib upload x.a3m --sequence MKT... --db-version v1
error: This library's POST /v1/uploads/request has changed since this version of msalib was written:
  - now requires 'project', which msalib does not send
Update msalib, or call the route directly with: msalib api POST /v1/uploads/request --data '{...}'
```

The same explanation is added when the library rejects a request (404, 405 or
422) on a route that has changed. Additions that break nothing, such as a new
optional field, are only mentioned with `--verbose`.

**The whole picture.** Run this after deploying a library:

```bash
msalib api --check
```

It lists the routes the library offers that `msalib` has no command for, the
routes `msalib` uses that have changed, and what an older library does not
offer. It exits 1 only when a change is one `msalib` cannot work with.
`msalib api --list` marks, per route, whether there is a command for it.

**Before deploying.** `msalib api --check --spec openapi.json` runs the same
comparison on a file, with no library, credential or network. That is what a
library's CI uses; see the next section.

**Catching the client up.** Replace `src/msalib/baseline.openapi.json` with the
library's current `openapi.json` and run the tests: they fail until every new
route has a command. Until then, new routes are reachable with
`msalib api <METHOD> <PATH>`.

## Checking a library change against the client

A library's own CI can ask, on each pull request, whether the change still
matches this client. This repository provides a GitHub Action for it. The
library's workflow writes its API description to a file and hands it over:

```yaml
- name: Describe the API
  # with the same settings the library's tests use, so the app can be imported
  env:
    TOKEN_ISSUER_IMPL: stub
  run: uv run python -c "import json; from app.main import app; print(json.dumps(app.openapi()))" > openapi.json

- name: Client contract (advisory)
  uses: dmora127/msa-library-client/.github/actions/contract-check@main
  with:
    spec: openapi.json
```

The step writes a summary to the run and annotates the pull request:

- a **warning** for each change the client cannot work with, e.g.
  `POST /v1/uploads/request now requires 'project'`;
- a **notice** when there are routes the client has no command for yet, or
  routes the client uses that the API no longer offers.

It is **advisory**: the step stays green whatever it finds, and only fails if
the comparison itself could not run (for example the file is missing).

| Input | Default | |
| --- | --- | --- |
| `spec` | required | Path to the `openapi.json` to check |
| `fail-on-incompatible` | `false` | `true` fails the step on a change the client cannot work with |
| `client-version` | empty | Empty: the client at the ref the action is called with (`@main`). A version number: that release from PyPI, once the client is published there |

Outputs: `compatible` (`true` / `false`), `incompatible` and `without-command`
(counts), `report` (path to the full comparison as JSON).

The client version checked is the one after the `@`. To check several
released clients later, call the action in a matrix over `client-version`.

Outside GitHub Actions the same check is two commands:

```bash
pip install git+https://github.com/dmora127/msa-library-client
msalib api --check --spec openapi.json      # exit 1 on an incompatible change
```

## Version and citing

`msalib --version` prints what a problem report needs: the client version and
the commit it was built from, the Python and `pelican` versions, the platform,
and the versions of its dependencies. `msalib --version --json` gives the same
as data. Nothing is looked up over the network.

If you use this client or the MSA Library in your work, please cite:

> Morales, D. A., Lin, B., Rynge, M., Koch, C. L., Bockelman, B., and Livny, M.
> (2026). Running AlphaFold3 on Distributed High-Throughput Computing
> Infrastructure: Scaling Workloads and Enabling Ultra-Large Predictions. In
> *Practice and Experience in Advanced Research Computing 2026*. ACM.
> <https://doi.org/10.1145/3785462.3815874>

BibTeX is in [`CITATION.bib`](CITATION.bib).

## Exit codes

| Code | Meaning                                              |
|------|------------------------------------------------------|
| 0    | success                                              |
| 1    | the library refused the request, or something failed |
| 2    | wrong usage, or no library configured                |
| 3    | no cached entry (`fetch`, and `query --exit-code`)   |

## Environment variables

`MSALIB_URL`, `MSALIB_LIBRARY`, `MSALIB_TOKEN`, `MSALIB_TOKEN_FILE`,
`MSALIB_API_KEY`, `MSALIB_ADMIN_KEY`, `MSALIB_CONDOR_SERVICE`,
`MSALIB_CA_BUNDLE`, `MSALIB_INSECURE`, `MSALIB_NO_TLS_WARNING`,
`MSALIB_PELICAN` (path to the pelican client), `MSALIB_CONFIG_DIR`,
`MSALIB_CACHE_DIR`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Every push and pull request runs the linter, the tests on Python 3.11 to 3.13
(Linux, plus macOS on 3.13) and a build-and-install of the package; see
`.github/workflows/ci.yml`. None of that contacts a library.

A second workflow, `.github/workflows/drift.yml`, runs `msalib api --check`
against the live libraries on every push to `main`, once a day, and on demand
(Actions → Library drift → Run workflow, or `gh workflow run drift.yml`). It
only reads each library's `openapi.json`, and fails when a library cannot be
reached or has changed in a way this client cannot work with. The addresses
come from the repository secrets `MSALIB_PROD_URL` and `MSALIB_DEV_URL`; a
library with no secret is shown as not configured.

The badges and table at the top of this page come from that workflow:
`.github/scripts/status.py` renders them and the workflow replaces the
`status` branch with the result. That branch holds only generated files;
nothing automated writes to `main`. GitHub caches the images for a few
minutes, so a change takes about that long to show.

`src/msalib/baseline.openapi.json` is the API description this version was
written against (see "When the library changes"). `specs/prod.openapi.json` is
an older generation, kept as a test fixture. Neither is ever used in place of
what a library serves.
