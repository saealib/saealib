#!/usr/bin/env python3
"""Build the documentation of every final release tag for both languages."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_TAG = re.compile(r"^v\d+\.\d+\.\d+$")


def _run(command: list[str], *, cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def _release_tags(repo: Path) -> list[str]:
    result = subprocess.run(
        ["git", "tag", "-l", "v*"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    tags = [tag for tag in result.stdout.splitlines() if _TAG.fullmatch(tag)]
    return sorted(tags, key=lambda tag: tuple(int(part) for part in tag[1:].split(".")))


def main() -> int:
    """Build every final release tag into the output directory."""
    repo = Path(__file__).resolve().parents[1]
    output = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "docs" / "_build" / "html"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "ja").mkdir(parents=True, exist_ok=True)

    tags = _release_tags(repo)
    if not tags:
        print("No final release tags yet (pre-1.0) — skipping snapshot builds.")
        return 0

    scratch = Path(tempfile.mkdtemp(prefix="saealib-release-docs-"))
    try:
        for tag in tags:
            worktree = scratch / tag
            added = False
            try:
                _run(
                    ["git", "worktree", "add", "--detach", str(worktree), tag], cwd=repo
                )
                added = True
                _run(
                    [
                        sys.executable,
                        "-m",
                        "sphinx",
                        "-b",
                        "html",
                        "-c",
                        "docs",
                        "-D",
                        f"smv_current_version={tag}",
                        "-D",
                        f"release={tag[1:]}",
                        "docs/en",
                        str(output / tag),
                    ],
                    cwd=worktree,
                )
                _run(
                    [
                        sys.executable,
                        "-m",
                        "sphinx",
                        "-b",
                        "html",
                        "-c",
                        "docs",
                        "-D",
                        "language=ja",
                        "-D",
                        f"smv_current_version={tag}",
                        "-D",
                        f"release={tag[1:]}",
                        "docs/ja",
                        str(output / "ja" / tag),
                    ],
                    cwd=worktree,
                )
            finally:
                if added:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", str(worktree)],
                        cwd=repo,
                        check=False,
                    )
        subprocess.run(["git", "worktree", "prune"], cwd=repo, check=False)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
