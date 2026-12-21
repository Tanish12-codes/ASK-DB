"""LangGraph agent: planner -> sql_writer -> executor -> verifier -> answer.

verifier routes back to sql_writer on error/suspicious result (attempt < max_retries).
executor pauses for human approval (LangGraph interrupt) when the EXPLAIN estimate
exceeds Settings.approval_row_estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    run_id: str
    question: str
    plan: str                          # planner's step-by-step approach
    schema_notes: str                  # what tool exploration found (tables, columns, joins)
    messages: list[dict[str, Any]]     # LLM conversation incl. tool calls/results
    sql: str                           # current candidate SQL
    result: dict[str, Any] | None      # mcp_server.QueryResult of last execution
    error: str | None                  # last guard/DB/verifier error fed back to sql_writer
    attempt: int                       # 0..max_retries
    needs_approval: bool
    approved: bool | None              # None = not asked yet
    verdict: Literal["ok", "retry", "give_up"] | None
    insight: str
    chart: dict | None
    steps: list[dict[str, Any]]        # human-readable step log for the UI


@dataclass
class Answer:
    insight: str                       # plain-English answer for a non-technical user
    chart: dict | None                 # Plotly figure JSON, or None
    sql: str                           # final SQL that produced the answer
    steps: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, float] = field(default_factory=dict)  # {"inr", "input_tokens", "output_tokens", "latency_ms"}
    run_id: str = ""
    ok: bool = True                    # False if gave up after max retries / refused / not approved


def build_graph():
    """Compile and return the LangGraph StateGraph (with a checkpointer for HITL interrupts)."""
    raise NotImplementedError


def ask(question: str, *, approve: bool | None = None) -> Answer:
    """Answer `question` end-to-end. `approve` pre-answers the HITL prompt
    (None = surface it to the caller; the UI resumes the graph)."""
    raise NotImplementedError
