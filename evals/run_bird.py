"""Execution-accuracy eval of AskDB on the BIRD dev 100-question subset.

Usage:
    python evals/run_bird.py --agent oracle                      # pipeline check, no LLM
    python evals/run_bird.py --models gemini: --modes single,self --repeats 3
    python evals/run_bird.py --models "gemini:,openai:gpt-x" --limit 10

Prerequisites: scripts/select_bird_subset.py (writes evals/bird/subset.json),
scripts/load_bird.py (loads the BIRD databases into Postgres), and in .env:
BIRD_DATABASE_URL (read-only role, database "bird") plus the LLM keys and the
LLM_PRICE_* / USD_TO_INR values of the model being run (see .env.example).

For every (model, mode, repeat) and every question:
  1. Point AskDB at the question's BIRD database (DB_SCHEMA=<db_id>) and set
     LLM_PROVIDER / LLM_MODEL and MAX_RETRIES for the mode:
         single  MAX_RETRIES=0   one attempt, no self-correction
         self    MAX_RETRIES=3   (or --self-retries) verifier may send it back
  2. ask(question + BIRD's evidence hint, approve=True). The eval pre-approves
     the human-in-the-loop step, otherwise expensive queries would never run.
  3. Re-run the agent's final SQL on Postgres (read-only role, through the guard
     with a high row limit) and the gold SQL on the original SQLite file.
  4. Score with evals/compare.py: ex_set (BIRD's official metric) and ex_strict.

Agents:
  askdb   the real agent (askdb.ask).
  oracle  answers with the gold SQL translated to Postgres by sqlglot. Not a
          model result: it measures the harness itself. Anything below 100%
          is loss from the SQLite->Postgres copy or translation, i.e. the
          ceiling the real agent can reach on this setup.

Outputs (timestamped, never overwritten):
  evals/results/bird_<ts>.csv          one row per (agent, model, mode, repeat)
  evals/results/bird_<ts>.md           mean ± std over repeats, for the README
  evals/results/raw/bird_<ts>.jsonl    one row per question (gitignored)
Numbers in these files come only from real runs; nothing is filled in by hand.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script from the repo root

from askdb import guard
from askdb.agent import Answer
from askdb.config import get_settings
from evals import oracle
from evals.compare import compare, has_top_level_order_by

RESULTS = Path("evals/results")
GOLD_TIMEOUT_S = 60
EVAL_ROW_LIMIT = 1_000_000  # above any BIRD dev answer (largest seen: 228,765 rows, q384), so scoring is never cut


@dataclass(frozen=True)
class RunSpec:
    agent: str  # "askdb" | "oracle"
    provider: str
    model: str  # "" = provider default
    mode: str  # "single" | "self"
    repeat: int

    @property
    def label(self) -> str:
        return "oracle" if self.agent == "oracle" else f"{self.provider}:{self.model or 'default'}"


# ---------------------------------------------------------------- execution


def run_gold(sqlite_path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + GOLD_TIMEOUT_S
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)  # nonzero aborts
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def run_pred(sql: str, schema: str, url: str, timeout_ms: int) -> list[tuple]:
    """Execute the agent's SQL the safe way: guard first, then the read-only role."""
    checked = guard.check(sql, default_limit=EVAL_ROW_LIMIT)
    if not checked.allowed:
        raise ValueError(f"guard blocked: {checked.reason}")
    options = f"-c search_path={schema} -c statement_timeout={timeout_ms} -c default_transaction_read_only=on"
    with psycopg.connect(url, options=options) as conn, conn.cursor() as cur:
        cur.execute(checked.normalized_sql)
        return cur.fetchall()


# ---------------------------------------------------------------- agents


def configure(spec: RunSpec, schema: str, bird_url: str, self_retries: int) -> None:
    """Point AskDB's settings at this run and question. Settings are cached, so clear them."""
    os.environ.update(
        DATABASE_URL=bird_url,
        DB_SCHEMA=schema,
        LLM_PROVIDER=spec.provider,
        LLM_MODEL=spec.model,
        MAX_RETRIES=str(0 if spec.mode == "single" else self_retries),
    )
    get_settings.cache_clear()


def column_types(url: str, schema: str, cache: dict) -> dict[str, dict[str, str]]:
    """{table: {column: data_type}} of one loaded BIRD schema, read once per schema."""
    if schema not in cache:
        with psycopg.connect(url) as conn:
            rows = conn.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = %s",
                (schema,),
            ).fetchall()
        cache[schema] = {}
        for table, column, dtype in rows:
            cache[schema].setdefault(table, {})[column] = dtype
    return cache[schema]


def oracle_answer(item: dict, types: dict[str, dict[str, str]]) -> Answer:
    """Gold SQL translated to Postgres (see evals/oracle.py)."""
    return Answer(insight="", chart=None, sql=oracle.translate(item["SQL"], types), cost={"inr": 0.0}, ok=True)


def retries_used(answer: Answer) -> int | None:
    """SQL attempts beyond the first, counted from the step log (None if not logged)."""
    writes = [s for s in answer.steps if isinstance(s, dict) and s.get("step") == "sql_writer"]
    return max(len(writes) - 1, 0) if writes else None


def answer_failure(answer: Answer) -> tuple[str, str] | None:
    """(status, reason) when the agent produced no usable SQL, else None.

    A failed run must never be scored as an empty prediction: that would hide
    an LLM or setup problem inside an ordinary "wrong answer".
      agent_error  ok=False: gave up, refused, asked to clarify, or the LLM call failed
      no_sql       ok=True but no SQL to score
    """
    if answer.pending_approval:
        return "agent_error", "paused for approval (the eval passes approve=True)"
    if not answer.ok:
        step_errors = [s["error"] for s in answer.steps if isinstance(s, dict) and s.get("error")]
        reason = answer.clarification or (step_errors[-1] if step_errors else "") or answer.insight
        return "agent_error", str(reason or "agent returned ok=False without a reason")
    if not (answer.sql or "").strip():
        return "no_sql", str(answer.insight or "agent returned no SQL")
    return None


def question_text(item: dict) -> str:
    hint = (item.get("evidence") or "").strip()
    return f"{item['question']}\nHint: {hint}" if hint else item["question"]


# ---------------------------------------------------------------- resume

QUOTA_ERROR = re.compile(r"\b429\b|RESOURCE_EXHAUSTED|rate.?limit", re.IGNORECASE)
PROVIDER_ERROR = re.compile(r"call failed.*(\b(429|5\d\d)\b|RESOURCE_EXHAUSTED|UNAVAILABLE)", re.IGNORECASE)
MAX_QUOTA_FAILURES = 2  # in a row: each one already waited out the per-minute limit, so the quota is used up


class QuotaExhausted(Exception):
    """The provider keeps refusing calls; the run should stop and be resumed later."""


def is_provider_error(row: dict) -> bool:
    """True when the provider was unavailable, so the row says nothing about the agent's accuracy."""
    return row["status"] == "agent_error" and bool(PROVIDER_ERROR.search(row.get("error") or ""))


def row_key(row: dict) -> tuple:
    return row["run"], row["mode"], row["repeat"], row["question_id"]


def load_finished(path: Path) -> dict[tuple, dict]:
    """Rows of an earlier raw file by key. Provider errors are left out, so a resumed run asks them again."""
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    return {row_key(r): r for r in rows if not is_provider_error(r)}


def evaluate_resumable(spec: RunSpec, items: list[dict], args, gold_cache: dict, finished: dict, save) -> list[dict]:
    """Run each unfinished question and save its row at once. Raises QuotaExhausted when calls keep being refused."""
    rows, refused = [], 0
    for n, item in enumerate(items, 1):
        row = finished.get((spec.label, spec.mode, spec.repeat, item["question_id"]))
        if row is None:
            print(f"[{n}/{len(items)}]", end="", flush=True)
            row = evaluate(spec, [item], args, gold_cache)[0]
            save(row)
            refused = refused + 1 if is_provider_error(row) and QUOTA_ERROR.search(row["error"]) else 0
            if refused >= MAX_QUOTA_FAILURES:
                raise QuotaExhausted
        rows.append(row)
    return rows


# ---------------------------------------------------------------- main loop


def evaluate(spec: RunSpec, items: list[dict], args, gold_cache: dict) -> list[dict]:
    rows = []
    type_cache: dict = {}
    for n, item in enumerate(items, 1):
        db_id = item["db_id"]
        rec: dict[str, Any] = {
            "run": spec.label,
            "mode": spec.mode,
            "repeat": spec.repeat,
            "question_id": item["question_id"],
            "db_id": db_id,
            "difficulty": item["difficulty"],
        }
        key = item["question_id"]
        if key not in gold_cache:
            try:
                gold_cache[key] = run_gold(args.databases_dir / db_id / f"{db_id}.sqlite", item["SQL"])
            except Exception as exc:  # gold failing is a dataset problem: record and skip
                gold_cache[key] = exc
        gold = gold_cache[key]
        if isinstance(gold, Exception):
            rows.append({**rec, "status": "gold_error", "error": str(gold)})
            continue

        started = time.perf_counter()
        try:
            if spec.agent == "oracle":
                answer = oracle_answer(item, column_types(args.bird_url, db_id, type_cache))
            else:
                from askdb import ask  # imported late: --agent oracle works before the agent exists

                configure(spec, db_id, args.bird_url, args.self_retries)
                answer = ask(question_text(item), approve=True)
        except Exception as exc:
            rows.append({**rec, "status": "agent_error", "error": "".join(traceback.format_exception_only(exc))})
            continue
        latency_ms = answer.cost.get("latency_ms") or (time.perf_counter() - started) * 1000

        rec |= {
            "sql": answer.sql,
            "agent_ok": answer.ok,
            # Unpriced runs report a lower bound (often 0): record unknown, never a fake ₹0.
            "cost_inr": answer.cost.get("inr") if answer.cost.get("priced", True) else None,
            "input_tokens": answer.cost.get("input_tokens"),
            "output_tokens": answer.cost.get("output_tokens"),
            "latency_ms": round(latency_ms, 1),
            "retries": retries_used(answer),
        }
        failure = answer_failure(answer)
        if failure:
            status, reason = failure
            rows.append({**rec, "status": status, "error": reason.splitlines()[0][:500], "ex_set": False})
            print(f"  [{spec.label} {spec.mode} r{spec.repeat}] {n}/{len(items)} q{key}: {status}", flush=True)
            continue
        try:
            pred = run_pred(answer.sql, db_id, args.bird_url, args.timeout_ms)
            score = compare(pred, gold, ordered=has_top_level_order_by(item["SQL"]))
            rows.append({**rec, "status": "ok", **score})
        except Exception as exc:
            rows.append({**rec, "status": "pred_error", "error": str(exc).splitlines()[0], "ex_set": False})
        print(f"  [{spec.label} {spec.mode} r{spec.repeat}] {n}/{len(items)} q{key}: {rows[-1]['status']}", flush=True)
    return rows


def summarize_run(spec: RunSpec, rows: list[dict]) -> dict:
    scored = [r for r in rows if r["status"] != "gold_error"]  # dataset faults don't count against the agent
    n = len(scored)

    def mean(key):
        vals = [r[key] for r in scored if isinstance(r.get(key), int | float)]
        return statistics.fmean(vals) if vals else None

    lat = sorted(r["latency_ms"] for r in scored if r.get("latency_ms") is not None)
    return {
        "agent": spec.agent,
        "run": spec.label,
        "mode": spec.mode,
        "repeat": spec.repeat,
        "questions": n,
        "ex_set": sum(bool(r.get("ex_set")) for r in scored) / n if n else None,
        "ex_strict": sum(bool(r.get("ex_strict")) for r in scored) / n if n else None,
        # agent_errors: no usable SQL (LLM/setup failures, give-ups, no_sql).
        # sql_errors: the agent's SQL failed to run. Both count as wrong in EX.
        "agent_errors": sum(r["status"] in ("agent_error", "no_sql") for r in scored),
        "sql_errors": sum(r["status"] == "pred_error" for r in scored),
        "gold_errors": len(rows) - n,
        "cost_inr_per_query": mean("cost_inr"),
        "latency_ms_mean": mean("latency_ms"),
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "retries_mean": mean("retries"),
    }


def setup_warnings(summaries: list[dict], threshold: float = 0.5) -> list[str]:
    """One line per run where most questions never produced SQL: usually an LLM or config fault."""
    out = []
    for s in summaries:
        if s["questions"] and s["agent_errors"] / s["questions"] > threshold:
            out.append(
                f"WARNING: {s['run']} {s['mode']} r{s['repeat']}: {s['agent_errors']}/{s['questions']} questions "
                "were agent errors. Check the LLM setup (key, model, provider) before reading the accuracy."
            )
    return out


def fmt(x, pct=False, digits=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.{digits}f}"


def markdown(summaries: list[dict], meta: dict) -> str:
    groups: dict[tuple, list[dict]] = {}
    for s in summaries:
        groups.setdefault((s["run"], s["mode"]), []).append(s)
    lines = [
        f"# BIRD dev subset: execution accuracy ({meta['timestamp']})",
        "",
        f"{meta['questions']} questions, seed {meta['subset_seed']}, repeats {meta['repeats']}. "
        "EX (set) is BIRD's official metric; EX (strict) also checks duplicates and ORDER BY. "
        "± is the sample standard deviation over repeats.",
        "",
        "| Model | Mode | EX (set) | EX (strict) | ₹ / query | Latency p50 (ms) | Retries / query "
        "| Agent errors | SQL errors |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (run, mode), ss in groups.items():

        def agg(key, pct=False, ss=ss):
            vals = [s[key] for s in ss if s[key] is not None]
            if not vals:
                return "n/a"
            m = statistics.fmean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else None
            return fmt(m, pct) + (f" ± {fmt(sd, pct)}" if sd is not None else "")

        lines.append(
            f"| {run} | {mode} | {agg('ex_set', True)} | {agg('ex_strict', True)} | "
            f"{agg('cost_inr_per_query')} | {agg('latency_ms_p50')} | {agg('retries_mean')} | "
            f"{agg('agent_errors')} | {agg('sql_errors')} |"
        )
    if any(s["agent"] == "oracle" for s in summaries):
        lines += ["", "_oracle = gold SQL translated to Postgres: a harness check, not a model result._"]
    return "\n".join(lines) + "\n"


def main() -> int:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")  # the ₹ sign breaks Windows' default console encoding
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agent", choices=("askdb", "oracle"), default="askdb")
    p.add_argument("--models", default="gemini:", help="comma list of provider:model (empty model = default)")
    p.add_argument("--modes", default="single,self", help="comma list of single,self")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--self-retries", type=int, default=3)
    p.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    p.add_argument("--resume", type=Path, help="raw .jsonl of an unfinished run: keep its rows, ask only the rest")
    p.add_argument("--subset", type=Path, default=Path("evals/bird/subset.json"))
    p.add_argument("--databases-dir", type=Path, default=Path("data/bird/dev/dev_databases"))
    p.add_argument("--bird-url", default=os.environ.get("BIRD_DATABASE_URL"))
    p.add_argument("--timeout-ms", type=int, default=30_000)
    args = p.parse_args()
    if not args.bird_url:
        p.error("set BIRD_DATABASE_URL in .env or pass --bird-url")

    subset = json.loads(args.subset.read_text("utf-8"))
    items = subset["questions"][: args.limit] if args.limit else subset["questions"]
    if args.agent == "oracle":
        specs = [RunSpec("oracle", "", "", "single", r) for r in range(1, args.repeats + 1)]
    else:
        models = [m.split(":", 1) if ":" in m else (m, "") for m in args.models.split(",") if m]
        specs = [
            RunSpec("askdb", prov.strip(), model.strip(), mode.strip(), r)
            for prov, model in models
            for mode in args.modes.split(",")
            for r in range(1, args.repeats + 1)
        ]

    finished = load_finished(args.resume) if args.resume else {}
    ts = args.resume.stem.removeprefix("bird_") if args.resume else datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
    raw_path = args.resume or RESULTS / "raw" / f"bird_{ts}.jsonl"
    gold_cache: dict = {}
    summaries = []
    with raw_path.open("a", encoding="utf-8") as raw:

        def save(row: dict) -> None:
            raw.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
            raw.flush()

        try:
            for spec in specs:
                rows = evaluate_resumable(spec, items, args, gold_cache, finished, save)
                summaries.append(summarize_run(spec, rows))
        except QuotaExhausted:
            print(f"\nLLM quota used up. Finished questions are saved; continue later with --resume {raw_path}")
            return 2

    with (RESULTS / f"bird_{ts}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    meta = {
        "timestamp": ts,
        "questions": len(items),
        "subset_seed": subset["meta"]["seed"],
        "repeats": args.repeats,
    }
    md = markdown(summaries, meta)
    (RESULTS / f"bird_{ts}.md").write_text(md, "utf-8")
    print("\n" + md + f"\nWrote evals/results/bird_{ts}.csv, .md and {raw_path}")
    for line in setup_warnings(summaries):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
