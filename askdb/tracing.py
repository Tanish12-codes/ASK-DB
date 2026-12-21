"""JSONL tracing: one record per agent step."""

from __future__ import annotations

from typing import Literal, TypedDict

Step = Literal["planner", "sql_writer", "executor", "verifier", "answer", "tool", "approval"]


class TraceRecord(TypedDict):
    """One line in traces/<run_id>.jsonl."""

    run_id: str               # uuid4 per ask() call
    ts: str                   # ISO-8601 UTC timestamp
    step: Step
    attempt: int              # 0-based retry counter
    provider: str | None      # LLM provider, None for non-LLM steps
    model: str | None
    input_tokens: int
    output_tokens: int
    cost_inr: float           # ₹ cost of this step
    latency_ms: float
    ok: bool
    error: str | None
    detail: dict              # step-specific payload (sql, tool name/args, row count...)


def record(rec: TraceRecord) -> None:
    """Append `rec` as one JSON line to the run's trace file."""
    raise NotImplementedError


def summarize(run_id: str) -> dict:
    """Totals for a run: {"input_tokens", "output_tokens", "cost_inr", "latency_ms", "steps"}."""
    raise NotImplementedError
