"""Assemble the files of the Hugging Face Space into a folder, ready to push.

Usage:
    python scripts/prepare_hf_space.py --out ../askdb-space
    cd ../askdb-space && git add -A && git commit -m "Deploy" && git push

`--out` should be a clone of the Space repository (see deploy/README.md). The
script copies ONLY files tracked by git in this repo, so .env, data/ and
anything else that is local-only can never be uploaded by accident. It then
puts deploy/hf-space/README.md at the root, because Spaces read their
settings (sdk: docker, app_port) from the README's header.

Existing files in --out are replaced; its .git folder is kept.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What the container needs (see Dockerfile). Everything else stays out of the Space.
INCLUDE = (
    "Dockerfile",
    ".dockerignore",
    "requirements.txt",
    "pyproject.toml",
    "app.py",
    "LICENSE",
    "askdb/",
    ".streamlit/config.toml",  # theme; must not set server.port
)
CARD = "deploy/hf-space/README.md"


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return [f for f in out.splitlines() if f == CARD or any(f == i or f.startswith(i) for i in INCLUDE)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="clone of the Space repository")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == ROOT or ROOT in out.parents:
        parser.error("--out must be outside this repository")
    out.mkdir(parents=True, exist_ok=True)

    for child in out.iterdir():  # start clean, but keep the Space's git history
        if child.name != ".git":
            shutil.rmtree(child) if child.is_dir() else child.unlink()

    files = tracked_files()
    if CARD not in files:
        print(f"{CARD} is not tracked by git; commit it first", file=sys.stderr)
        return 1
    for rel in files:
        dest = out / ("README.md" if rel == CARD else rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    print(f"Copied {len(files)} files to {out}:")
    for rel in sorted(files):
        print("  " + ("README.md  (from " + CARD + ")" if rel == CARD else rel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
