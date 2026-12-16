"""Turn `msalib api --check --json` into a run summary, annotations and outputs.

    python report.py REPORT.json [STDERR.txt]

Reads FAIL_ON_INCOMPATIBLE, and writes to the files GitHub Actions names in
GITHUB_STEP_SUMMARY and GITHUB_OUTPUT when they are set. Standard library only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TITLE = "msalib contract"


def _clean(text: str) -> str:
    """One line, safe inside a workflow command."""
    return text.replace("%", "%25").replace("\r", " ").replace("\n", " ")


def annotation(level: str, message: str) -> str:
    return f"::{level} title={TITLE}::{_clean(message)}"


def _routes(rows: list[dict], key: str) -> list[str]:
    return [f"- `{r['method']} {r['path']}` {r.get(key) or ''}".rstrip() for r in rows]


def summary(data: dict, *, failing: bool) -> str:
    incompatible, without = data["incompatible"], data["no_command"]
    lines = ["## Client contract (msalib)", ""]
    if incompatible:
        effect = (
            "This check fails because of them."
            if failing
            else "Advisory: this check does not fail the build."
        )
        lines += [
            f"**{len(incompatible)} change(s) the msalib client cannot work with.** {effect}",
            "",
            *(f"- `{r['method']} {r['path']}`: {r['change']}" for r in incompatible),
            "",
            "Users of the current client would get an error on these routes until the client "
            "is updated.",
        ]
    else:
        lines.append("Nothing the msalib client relies on has changed incompatibly.")
    if without:
        lines += [
            "",
            "**Routes the client has no command for yet**",
            "",
            *_routes(without, "summary"),
        ]
    if data["new"]:
        lines += ["", "**Additions the client does not use yet**", ""]
        lines += [f"- `{r['method']} {r['path']}`: {r['change']}" for r in data["new"]]
    gone = [r for r in data["not_offered"] if r["change"] == "route"]
    if gone:
        lines += [
            "",
            "**Routes the client uses that this API does not offer**",
            "",
            *_routes(gone, ""),
        ]
    return "\n".join(lines) + "\n"


def annotations(data: dict, *, failing: bool) -> list[str]:
    level = "error" if failing else "warning"
    found = [
        annotation(
            level,
            f"{r['method']} {r['path']} {r['change']}; the msalib client cannot work with this",
        )
        for r in data["incompatible"]
    ]
    count = len(data["no_command"])
    if count:
        found.append(
            annotation(
                "notice",
                f"{count} route{'s' if count != 1 else ''} the msalib client has no command for "
                "yet; see the run summary",
            )
        )
    gone = sum(1 for r in data["not_offered"] if r["change"] == "route")
    if gone:
        found.append(
            annotation(
                "notice",
                f"{gone} route{'s' if gone != 1 else ''} the msalib client uses "
                f"{'are' if gone != 1 else 'is'} not offered by this API; see the run summary",
            )
        )
    return found


def main(argv: list[str]) -> int:
    failing = os.environ.get("FAIL_ON_INCOMPATIBLE", "false").strip().lower() == "true"
    report = Path(argv[1])
    try:
        data = json.loads(report.read_text())
        counts = (len(data["incompatible"]), len(data["no_command"]))
    except (OSError, ValueError, KeyError, TypeError):
        # The comparison itself did not run; that is never "advisory".
        detail = ""
        if len(argv) > 2 and Path(argv[2]).exists():
            detail = Path(argv[2]).read_text().strip()
        print(annotation("error", f"The contract check could not run. {detail}".strip()))
        return 1

    print("\n".join(annotations(data, failing=failing)))
    text = summary(data, failing=failing)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as handle:
            handle.write(text)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write(
                f"compatible={'false' if counts[0] else 'true'}\n"
                f"incompatible={counts[0]}\nwithout-command={counts[1]}\nreport={report}\n"
            )
    return 1 if failing and counts[0] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
