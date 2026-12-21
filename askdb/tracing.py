"""JSONL tracing: one record per agent step.

Each ``ask()`` run gets its own file, ``<trace_dir>/<run_id>.jsonl``, with one
JSON object per line. JSONL is append-only and line-oriented: a crash mid-run
leaves every earlier line intact, files can be tailed live, and pandas or
``jq`` read them without a schema.

Tracing must never break an answer. A failure to *write* a trace is logged
and swallowed; only programmer errors (an unsafe run_id) raise.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

log = logging.getLogger(__name__)

# "feedback" records a user's thumbs up/down on an answer (from the UI).
Step = Literal["planner", "sql_writer", "executor", "verifier", "answer", "tool", "approval", "feedback"]

# run_id becomes a file name, so it is restricted to a safe alphabet; this
# rules out path traversal like "../../etc/x". uuid4 strings match.
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# A single step must not bloat the trace (e.g. a detail holding 1000 rows).
MAX_LINE_BYTES = 64 * 1024

# Appends from different threads (Streamlit runs sessions on threads) must
# not interleave within one line.
_lock = threading.Lock()


class TraceRecord(TypedDict):
    """One line in traces/<run_id>.jsonl."""

    run_id: str  # uuid4 per ask() call
    ts: str  # ISO-8601 UTC timestamp
    step: Step
    attempt: int  # 0-based retry counter
    provider: str | None  # LLM provider, None for non-LLM steps
    model: str | None
    input_tokens: int
    output_tokens: int
    cost_inr: float  # ₹ cost of this step
    latency_ms: float
    ok: bool
    error: str | None
    detail: dict  # step-specific payload (sql, tool name/args, row count...)


def _trace_dir() -> Path:
    """Imported lazily so the module works (and tests run) without config."""
    from askdb.config import get_settings

    return Path(get_settings().trace_dir)


def _trace_path(run_id: str) -> Path:
    if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
        raise ValueError(f"unsafe run_id for a trace file name: {run_id!r}")
    return _trace_dir() / f"{run_id}.jsonl"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def make_record(
    run_id: str,
    step: Step,
    *,
    attempt: int = 0,
    provider: str | None = None,
    model: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_inr: float = 0.0,
    latency_ms: float = 0.0,
    ok: bool = True,
    error: str | None = None,
    detail: dict | None = None,
) -> TraceRecord:
    """Build a complete TraceRecord with sensible defaults and the current time.

    Saves every caller from repeating the 13 fields; non-LLM steps only need
    run_id, step and whatever is relevant.
    """
    return TraceRecord(
        run_id=run_id,
        ts=now_iso(),
        step=step,
        attempt=attempt,
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_inr=cost_inr,
        latency_ms=latency_ms,
        ok=ok,
        error=error,
        detail=detail or {},
    )


def _serialise(rec: TraceRecord) -> str:
    # default=str: details may hold Decimals, dates or other DB values.
    line = json.dumps(rec, ensure_ascii=False, default=str)
    if len(line.encode("utf-8")) <= MAX_LINE_BYTES:
        return line
    # Keep the accounting fields; drop the oversized payload but say so.
    slim = dict(rec, detail={"_truncated": True, "keys": sorted(map(str, rec.get("detail", {})))})
    return json.dumps(slim, ensure_ascii=False, default=str)


def record(rec: TraceRecord) -> None:
    """Append `rec` as one JSON line to the run's trace file."""
    path = _trace_path(rec["run_id"])
    line = _serialise(rec) + "\n"
    try:
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        # Disk full, read-only filesystem, etc. Losing a trace line is better
        # than failing the user's question.
        log.warning("could not write trace for run %s", rec["run_id"], exc_info=True)


def read(run_id: str) -> list[TraceRecord]:
    """All records of a run, in write order. Malformed lines (e.g. a line cut
    short by a crash) are skipped with a warning. Missing run -> []."""
    path = _trace_path(run_id)
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping malformed trace line %d in %s", n, path)
    return records


def summarize(run_id: str) -> dict:
    """Totals for a run: {"input_tokens", "output_tokens", "cost_inr", "latency_ms", "steps"}.

    Also returns ``errors`` (failed steps), ``attempts`` (highest attempt + 1)
    and ``by_step`` (the same totals per step name) for finding the slow or
    expensive part of a run. ``latency_ms`` is the sum of step latencies, not
    wall-clock time.
    """
    totals: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "cost_inr": 0.0, "latency_ms": 0.0, "steps": 0}
    by_step: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "input_tokens": 0, "output_tokens": 0, "cost_inr": 0.0, "latency_ms": 0.0}
    )
    errors = 0
    max_attempt = -1

    for rec in read(run_id):
        s = by_step[str(rec.get("step", "unknown"))]
        s["count"] += 1
        totals["steps"] += 1
        for key in ("input_tokens", "output_tokens", "cost_inr", "latency_ms"):
            value = rec.get(key) or 0
            totals[key] += value
            s[key] += value
        if not rec.get("ok", True):
            errors += 1
        max_attempt = max(max_attempt, int(rec.get("attempt") or 0))

    # Float sums pick up noise like 0.30000000000000004; round for display.
    totals["cost_inr"] = round(totals["cost_inr"], 6)
    totals["latency_ms"] = round(totals["latency_ms"], 1)
    for s in by_step.values():
        s["cost_inr"] = round(s["cost_inr"], 6)
        s["latency_ms"] = round(s["latency_ms"], 1)

    totals["errors"] = errors
    totals["attempts"] = max_attempt + 1
    totals["by_step"] = dict(by_step)
    return totals
