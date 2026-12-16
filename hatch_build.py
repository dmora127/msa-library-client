"""Build hook: record the commit a package is built from.

Writes src/msalib/_build.py so an installed msalib can report its commit
(`msalib --version`) without a git checkout. Building from something that is
not a checkout, such as an sdist, keeps the stamp already there.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

STAMP = "src/msalib/_build.py"


class CommitStamp(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        stamp = root / STAMP
        if (root / ".git").exists():
            try:
                commit = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=root, capture_output=True, text=True, timeout=10, check=True,
                ).stdout.strip()  # fmt: skip
            except (OSError, subprocess.SubprocessError):
                commit = ""
            if commit:
                stamp.write_text(
                    '"""Written when the package is built; not kept in git."""\n\n'
                    f'COMMIT = "{commit}"\n'
                )
        if stamp.exists():
            # Git-ignored, so it has to be named to be packaged.
            build_data["artifacts"].append(STAMP)
