"""Render the repository's status block: badges, a table and a text report.

Reads, for each library, what `msalib api --check --json` and
`msalib api --list --json` printed, and writes SVG badges, a light and a dark
SVG table, status.md and status.json. Standard library only.

    python status.py --in DIR --out DIR --libraries prod dev
    python status.py --verdict DIR/status.json     # exit 1 if a library is in trouble
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]

OK, ATTENTION, BROKEN, UNKNOWN = "ok", "attention", "broken", "unknown"
BADGE_COLORS = {OK: "#2da44e", ATTENTION: "#bf8700", BROKEN: "#cf222e", UNKNOWN: "#6e7781"}
THEMES = {
    "light": {
        "bg": "#ffffff", "head": "#f6f8fa", "line": "#d0d7de", "text": "#1f2328",
        "muted": "#59636e", OK: "#1a7f37", ATTENTION: "#9a6700", BROKEN: "#cf222e",
        UNKNOWN: "#59636e",
    },
    "dark": {
        "bg": "#0d1117", "head": "#161b22", "line": "#30363d", "text": "#e6edf3",
        "muted": "#9198a1", OK: "#3fb950", ATTENTION: "#d29922", BROKEN: "#f85149",
        UNKNOWN: "#9198a1",
    },
}  # fmt: skip
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
MARKS = {OK: "✓", ATTENTION: "!", BROKEN: "✗", UNKNOWN: "?"}


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


# ---------------------------------------------------------------------------
# What the checks found
# ---------------------------------------------------------------------------
def summarize(
    name: str, check: dict | None, listing: list | None, *, configured: bool = True
) -> dict:
    """One library's state, from the two JSON documents (None if they were not obtained)."""
    if not configured:
        return {"name": name, "level": UNKNOWN, "state": "not configured"}
    if not isinstance(check, dict) or not isinstance(listing, list):
        return {"name": name, "level": BROKEN, "state": "unreachable"}
    without = check.get("no_command") or []
    incompatible = check.get("incompatible") or []
    not_offered = check.get("not_offered") or []
    covered = sum(1 for route in listing if route.get("command"))
    summary = {
        "name": name,
        "routes": covered + len(without),
        "routes_with_command": covered,
        "routes_without_command": [f"{r['method']} {r['path']}" for r in without],
        "incompatible": [f"{r['method']} {r['path']}: {r['change']}" for r in incompatible],
        "routes_not_offered": [
            f"{r['method']} {r['path']}" for r in not_offered if r.get("change") == "route"
        ],
        "new": [f"{r['method']} {r['path']}: {r['change']}" for r in check.get("new") or []],
    }
    if incompatible:
        summary.update(level=BROKEN, state="incompatible")
    elif without:
        summary.update(level=ATTENTION, state=f"{plural(len(without), 'route')} without a command")
    else:
        summary.update(level=OK, state="compatible")
    return summary


def in_trouble(status: dict) -> list[str]:
    return [lib["name"] for lib in status["libraries"] if lib["level"] == BROKEN]


# ---------------------------------------------------------------------------
# Badges
# ---------------------------------------------------------------------------
def _width(text: str, size: float) -> float:
    """A serviceable estimate of rendered width; exact metrics are not available."""
    narrow, wide = "iljtf.,:;|!'()[] ", "mwMW@"
    units = sum(0.32 if c in narrow else 0.9 if c in wide else 0.6 for c in text)
    return units * size


def badge(label: str, message: str, color: str) -> str:
    left, right = round(_width(label, 11) + 12), round(_width(message, 11) + 12)
    total = left + right
    title = escape(f"{label}: {message}")
    spoken = escape(f"{label}: {message}", {'"': "&quot;"})
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="20" role="img" '
        f'aria-label="{spoken}"><title>{title}</title>'
        f'<clipPath id="r"><rect width="{total}" height="20" rx="3"/></clipPath>'
        f'<g clip-path="url(#r)"><rect width="{left}" height="20" fill="#555"/>'
        f'<rect x="{left}" width="{right}" height="20" fill="{color}"/></g>'
        f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'font-size="11"><text x="{left / 2}" y="14">{escape(label)}</text>'
        f'<text x="{left + right / 2}" y="14">{escape(message)}</text></g></svg>\n'
    )


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------
COLUMNS = ("Library", "Compatible", "Routes with a command", "Not offered by it", "Checked")


def rows_of(status: dict) -> list[tuple[str, list[str]]]:
    """(level, cells) per library."""
    day = status["checked"][:10]
    rows = []
    for lib in status["libraries"]:
        mark = MARKS[lib["level"]]
        if "routes" not in lib:
            rows.append((lib["level"], [lib["name"], f"{mark} {lib['state']}", "-", "-", day]))
            continue
        verdict = "no" if lib["level"] == BROKEN else "yes"
        missing = len(lib["routes_not_offered"])
        rows.append(
            (
                lib["level"],
                [
                    lib["name"],
                    f"{mark} {verdict}",
                    f"{lib['routes_with_command']} / {lib['routes']}",
                    plural(missing, "route") if missing else "none",
                    day,
                ],
            )
        )
    return rows


def table(status: dict, theme: str) -> str:
    c = THEMES[theme]
    rows = rows_of(status)
    size, pad, row_h = 14, 16, 36
    widths = [
        round(
            max(_width(text, size) for text in [head, *(cells[i] for _, cells in rows)]) + 2 * pad
        )
        for i, head in enumerate(COLUMNS)
    ]
    checked = status["checked"][:16].replace("T", " ")
    footer = (
        f"msalib {status['version']} · Python {', '.join(status['pythons'])} · "
        f"checked {checked} UTC"
    )
    width = max(sum(widths), round(_width(footer, 12) + 2 * pad))
    widths[-1] += width - sum(widths)
    height = row_h * (len(rows) + 1) + 30
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width + 2}" height="{height + 2}" '
        f'role="img" aria-label="Client status by library" font-family="{FONT}" '
        f'font-size="{size}">',
        "<title>Client status by library</title>",
        f'<rect x="1" y="1" width="{width}" height="{row_h * (len(rows) + 1)}" rx="6" '
        f'fill="{c["bg"]}" stroke="{c["line"]}"/>',
        f'<path d="M1 {row_h + 1}V7a6 6 0 0 1 6-6h{width - 12}a6 6 0 0 1 6 6v{row_h - 6}z" '
        f'fill="{c["head"]}"/>',
    ]
    for r in range(1, len(rows) + 1):
        y = r * row_h + 1
        out.append(f'<path d="M1 {y}h{width}" stroke="{c["line"]}"/>')
    x = 1
    for i, head in enumerate(COLUMNS):
        out.append(
            f'<text x="{x + pad}" y="{row_h / 2 + 6}" fill="{c["text"]}" font-weight="600">'
            f"{escape(head)}</text>"
        )
        for r, (level, cells) in enumerate(rows, 1):
            fill = c[level] if i == 1 else c["text"]
            weight = ' font-weight="600"' if i == 0 else ""
            out.append(
                f'<text x="{x + pad}" y="{r * row_h + row_h / 2 + 6}" fill="{fill}"{weight}>'
                f"{escape(cells[i])}</text>"
            )
        x += widths[i]
    out.append(
        f'<text x="{pad}" y="{row_h * (len(rows) + 1) + 22}" fill="{c["muted"]}" font-size="12">'
        f"{escape(footer)}</text></svg>\n"
    )
    return "".join(out)


# ---------------------------------------------------------------------------
# The text report
# ---------------------------------------------------------------------------
def markdown(status: dict) -> str:
    lines = [
        "# msalib status",
        "",
        f"msalib {status['version']} · Python {', '.join(status['pythons'])} · "
        f"checked {status['checked'][:16].replace('T', ' ')} UTC",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
        *("| " + " | ".join(cells) + " |" for _, cells in rows_of(status)),
    ]
    sections = (
        ("incompatible", "Changes msalib cannot work with"),
        ("routes_without_command", "Routes with no msalib command"),
        ("new", "Additions msalib does not use yet"),
        ("routes_not_offered", "Routes this library does not offer"),
    )
    for lib in status["libraries"]:
        lines += ["", f"## {lib['name']}: {lib['state']}"]
        for key, title in sections:
            if lib.get(key):
                lines += ["", f"**{title}**", "", *(f"- `{item}`" for item in lib[key])]
    lines += [
        "",
        "Generated by the Library drift workflow from `msalib api --check`. "
        "This branch holds only generated files and is replaced on every run.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def client_facts() -> tuple[str, list[str]]:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    matrix = re.search(r"python:\s*\[([^\]]+)\]", workflow)
    pythons = re.findall(r"\d+\.\d+", matrix.group(1)) if matrix else []
    return version, pythons


def _load(path: Path) -> object | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def build(source: Path, libraries: list[str], *, now: datetime | None = None) -> dict:
    version, pythons = client_facts()
    return {
        "version": version,
        "pythons": pythons,
        "checked": (now or datetime.now(UTC)).replace(microsecond=0).isoformat(),
        "libraries": [
            summarize(
                name,
                _load(source / f"{name}.check.json"),
                _load(source / f"{name}.list.json"),
                configured=not (source / f"{name}.skipped").exists(),
            )
            for name in libraries
        ],
    }


def write(status: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    (out / "status.md").write_text(markdown(status))
    (out / "badge-version.svg").write_text(badge("msalib", status["version"], "#0969da"))
    (out / "badge-python.svg").write_text(
        badge("python", " | ".join(status["pythons"]) or "unknown", "#0969da")
    )
    for lib in status["libraries"]:
        (out / f"badge-{lib['name']}.svg").write_text(
            badge(lib["name"], lib["state"], BADGE_COLORS[lib["level"]])
        )
    for theme in THEMES:
        (out / f"table-{theme}.svg").write_text(table(status, theme))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--libraries", nargs="+", default=[])
    parser.add_argument("--verdict", type=Path)
    args = parser.parse_args(argv)
    if args.verdict:
        troubled = in_trouble(json.loads(args.verdict.read_text()))
        if troubled:
            print(f"In trouble: {', '.join(troubled)}. See the summary.", file=sys.stderr)
        return 1 if troubled else 0
    if not (args.source and args.out and args.libraries):
        parser.error("give --in, --out and --libraries, or --verdict")
    write(build(args.source, args.libraries), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
