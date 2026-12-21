"""Select a fixed 100-question subset of the BIRD dev set.

Usage:
    python scripts/select_bird_subset.py                  # reads data/bird/dev/dev.json
    python scripts/select_bird_subset.py --dev-json path/to/dev.json --size 100 --seed 42

BIRD (https://bird-bench.github.io/, CC BY-SA 4.0) dev set: 1,534 questions over
11 SQLite databases, each tagged simple / moderate / challenging. Download the
dev archive from the BIRD site and unzip it so that these exist:
    data/bird/dev/dev.json
    data/bird/dev/dev_databases/<db_id>/<db_id>.sqlite

Selection method (deterministic, so every run evaluates the same questions):
  1. Stratify by difficulty, so the subset has the same easy/hard mix as the
     full dev set. Quotas per difficulty are proportional to the dev set,
     rounded with the largest-remainder method so they sum exactly to --size.
  2. Inside each difficulty, sort by question_id and draw with
     random.Random(seed).sample.
  3. Write evals/bird/subset.json with the questions plus the seed, quotas and the
     SHA-256 of dev.json, so a different copy of the dev set is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

DIFFICULTIES = ("simple", "moderate", "challenging")
KEEP = ("question_id", "db_id", "question", "evidence", "SQL", "difficulty")


def quotas(counts: Counter, size: int) -> dict[str, int]:
    """Split `size` across difficulties in proportion to `counts` (largest remainder)."""
    total = sum(counts.values())
    exact = {d: size * counts[d] / total for d in counts}
    out = {d: int(x) for d, x in exact.items()}
    for d in sorted(exact, key=lambda d: exact[d] - out[d], reverse=True)[: size - sum(out.values())]:
        out[d] += 1
    return out


def select(questions: list[dict], size: int, seed: int) -> tuple[list[dict], dict[str, int]]:
    by_diff: dict[str, list[dict]] = {}
    for q in questions:
        by_diff.setdefault(q["difficulty"], []).append(q)
    quota = quotas(Counter({d: len(qs) for d, qs in by_diff.items()}), size)
    rng = random.Random(seed)  # one generator, strata in a fixed order -> reproducible
    picked: list[dict] = []
    for diff in sorted(by_diff, key=lambda d: DIFFICULTIES.index(d) if d in DIFFICULTIES else 99):
        pool = sorted(by_diff[diff], key=lambda q: q["question_id"])
        picked += rng.sample(pool, quota[diff])
    picked.sort(key=lambda q: q["question_id"])
    return [{k: q.get(k, "") for k in KEEP} for q in picked], quota


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev-json", type=Path, default=Path("data/bird/dev/dev.json"))
    parser.add_argument("--out", type=Path, default=Path("evals/bird/subset.json"))
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.dev_json.is_file():
        parser.error(f"{args.dev_json} not found; see the download steps in this script's docstring")

    raw = args.dev_json.read_bytes()
    questions = json.loads(raw)
    for i, q in enumerate(questions):  # older releases have no question_id: use position
        q.setdefault("question_id", i)
    subset, quota = select(questions, args.size, args.seed)

    meta = {
        "source": "BIRD dev set (https://bird-bench.github.io/), CC BY-SA 4.0",
        "dev_json_sha256": hashlib.sha256(raw).hexdigest(),
        "dev_questions": len(questions),
        "seed": args.seed,
        "size": len(subset),
        "quota_by_difficulty": quota,
        "databases": dict(sorted(Counter(q["db_id"] for q in subset).items())),
        "method": "stratified by difficulty (largest-remainder quotas), random.Random(seed).sample per stratum",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "questions": subset}, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"Wrote {len(subset)} questions to {args.out}: {quota}")
    print(f"Databases: {meta['databases']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
