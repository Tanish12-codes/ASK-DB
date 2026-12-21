"""LangGraph agent: planner -> sql_writer -> executor -> verifier -> answer.

verifier routes back to sql_writer on error/suspicious result (attempt < max_retries).
executor pauses for human approval (LangGraph interrupt) when the EXPLAIN estimate
exceeds Settings.approval_row_estimate or Settings.approval_cost_threshold.

Why a graph instead of one big prompt or a free-running tool loop: each step
has one job and a fixed place in the flow, so the expensive or risky parts
(running SQL, retrying, asking a human) happen only where the graph allows
them, and every step is traced on its own.

    planner ──> sql_writer ──> executor ──> verifier ──> answer
                    ^           │    ^          │
                    │           v    │ yes      │
                    │          approval ── no ──┤
                    └──── retry (with feedback)─┘

* planner     explores the schema with tools and writes a plan.
* sql_writer  writes one query; on retries it sees what went wrong before.
* executor    gets an EXPLAIN estimate; if it is expensive, hands over to
              approval; otherwise runs the query (always through the guard).
* approval    pauses the run (LangGraph interrupt) until a human decides.
* verifier    deterministic checks: DB/guard error, a join that multiplies
              rows, empty result, all-NULL columns. No LLM call, so checking
              costs nothing.
* answer      turns the result into a plain-English insight and a chart, or
              says honestly why there is no answer.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from askdb import llm, prompts, tracing
from askdb import mcp_server as db
from askdb.config import get_settings
from askdb.llm import LLMError, LLMResponse, ToolCall


class AgentState(TypedDict, total=False):
    run_id: str
    question: str
    plan: str  # planner's step-by-step approach
    schema_notes: str  # what tool exploration found (tables, columns, joins)
    messages: list[dict[str, Any]]  # LLM conversation incl. tool calls/results
    sql: str  # current candidate SQL
    result: dict[str, Any] | None  # mcp_server.QueryResult of last execution
    error: str | None  # last guard/DB/verifier error fed back to sql_writer
    attempt: int  # 0..max_retries
    needs_approval: bool
    approved: bool | None  # None = not asked yet
    verdict: Literal["ok", "retry", "give_up"] | None
    insight: str
    chart: dict | None
    steps: list[dict[str, Any]]  # human-readable step log for the UI
    # Conversation context and extras for the chat UI.
    history: list[dict[str, str]]  # earlier turns: {"question", "sql", "insight"}, capped
    interpretation: str  # planner's one-line plain-English reading of the question
    clarification: str | None  # planner's clarifying question; nothing runs
    rephrasings: list[str]  # questions to try when this one can't be answered
    follow_ups: list[str]  # suggested next questions from the answer step


@dataclass
class Answer:
    insight: str  # plain-English answer for a non-technical user
    chart: dict | None  # Plotly figure JSON, or None
    sql: str  # final SQL that produced the answer
    steps: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, float] = field(default_factory=dict)  # {"inr", "input_tokens", "output_tokens", "latency_ms"}
    run_id: str = ""
    ok: bool = True  # False if gave up after max retries / refused / not approved
    # Set while the run is paused for approval: {"sql", "rows", "total_cost", "reasons"}.
    # Resume with resume(run_id, approved=True/False).
    pending_approval: dict | None = None
    result: dict | None = None  # the QueryResult behind the answer (already fetched), when ok
    interpretation: str = ""  # one line: how the question was read
    follow_ups: list[str] = field(default_factory=list)  # 0-3 suggested next questions
    clarification: str | None = None  # set when the agent needs the user to clarify (ok=False)
    rephrasings: list[str] = field(default_factory=list)  # set when the question can't be answered


# Tool rounds per LLM step. Enough to describe a few tables and peek at values;
# a cap keeps a confused model from exploring forever.
PLANNER_TOOL_ROUNDS = 6
SQL_WRITER_TOOL_ROUNDS = 2
MAX_TOOL_RESULT_CHARS = 8_000
ANSWER_RESULT_ROWS = 50  # rows shown to the answer step
# Conversation context: only the last few turns, and only short text from them.
MAX_HISTORY_TURNS = 4
MAX_HISTORY_SQL_CHARS = 1500
MAX_HISTORY_INSIGHT_CHARS = 400
MAX_FOLLOW_UPS = 3
# Joins estimated to multiply rows more than this are flagged as suspicious.
# Generous on purpose: estimates are rough, and a legitimate many-to-many join
# can be accepted by the writer returning the same query.
MAX_JOIN_FANOUT = 10.0

EXPLORATION_TOOLS = [
    {
        "name": "describe_table",
        "description": "Columns of a table with type, nullability, primary key and foreign key (table.column).",
        "parameters": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Table name"}},
            "required": ["table"],
        },
    },
    {
        "name": "sample_rows",
        "description": "First rows of a table (max 20), to see real values and formats.",
        "parameters": {
            "type": "object",
            "properties": {
                "table": {"type": "string", "description": "Table name"},
                "n": {"type": "integer", "description": "Number of rows, 1-20", "default": 5},
            },
            "required": ["table"],
        },
    },
]


# --- small helpers ----------------------------------------------------------


def _trace(state: AgentState, step: str, **kw: Any) -> None:
    tracing.record(tracing.make_record(state["run_id"], step, attempt=state.get("attempt", 0), **kw))


def _trace_llm(state: AgentState, step: str, resp: LLMResponse, **detail: Any) -> None:
    _trace(
        state,
        step,
        provider=resp.provider,
        model=resp.model,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        cost_inr=resp.cost_inr,
        latency_ms=resp.latency_ms,
        detail={"priced": resp.priced, "llm_retries": getattr(resp, "retries", 0), **detail},
    )


def _step(state: AgentState, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Steps list with one more entry (nodes return the whole list)."""
    return [*state.get("steps", []), {"attempt": state.get("attempt", 0), **entry}]


def _run_tool(call: ToolCall) -> Any:
    """Execute one exploration tool call. Errors are returned, not raised, so
    the model can read them and try something else."""
    try:
        if call.name == "describe_table":
            return db.describe_table(str(call.args["table"]))
        if call.name == "sample_rows":
            return db.sample_rows(str(call.args["table"]), int(call.args.get("n", 5)))
        return {"error": f"unknown tool {call.name!r}"}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _clip(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + " ...(truncated)"
    return text


def _chat_with_tools(
    state: AgentState, step: str, system: str, messages: list[dict[str, Any]], max_rounds: int
) -> tuple[LLMResponse, list[dict[str, Any]]]:
    """Call the LLM, running any tool calls it makes, until it replies in text.

    After ``max_rounds`` rounds of tool use the model is told to stop
    exploring. Tools stay declared on that last call because some providers
    reject a conversation containing tool calls when no tools are declared.
    """
    messages = list(messages)
    for round_no in range(max_rounds + 1):
        if round_no == max_rounds:
            messages.append({"role": "user", "content": "Stop using tools now and give your final reply."})
        resp = llm.chat(messages, tools=EXPLORATION_TOOLS, system=system)
        _trace_llm(state, step, resp, round=round_no, tool_calls=[c.name for c in resp.tool_calls])
        if not resp.tool_calls or round_no == max_rounds:
            return resp, messages
        turn = {"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls}
        if resp.provider_parts:
            turn["provider_parts"] = resp.provider_parts  # e.g. Gemini thought signatures
        messages.append(turn)
        for call in resp.tool_calls:
            started = time.perf_counter()
            result = _run_tool(call)
            ok = not (isinstance(result, dict) and result.get("error"))
            _trace(
                state,
                "tool",
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                ok=ok,
                error=None if ok else str(result.get("error")),
                detail={"tool": call.name, "args": call.args},
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": _clip(result)})
    raise AssertionError("unreachable")  # the loop always returns


_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    """The query from a model reply: the first ``` block, else the whole text."""
    match = _SQL_BLOCK.search(text or "")
    sql = match.group(1) if match else (text or "")
    return sql.strip().rstrip(";").strip()


def _same_sql(a: str | None, b: str | None) -> bool:
    return " ".join((a or "").lower().split()) == " ".join((b or "").lower().split())


def suspicion(result: dict[str, Any] | None, join_fanout: float = 1.0) -> str | None:
    """Why a successful result looks wrong, or None if it looks fine.

    Deliberately simple and cheap. Each check catches a common text-to-SQL
    mistake: a join that multiplies rows (planner estimate, see
    mcp_server.plan_fanout), a filter on a misspelled value (no rows), or a
    join or column that matched nothing (a column that is entirely NULL).
    """
    if not result or result.get("error"):
        return None
    if join_fanout > MAX_JOIN_FANOUT:
        return (
            f"a join is estimated to multiply rows about {join_fanout:,.0f}x; check the join keys "
            "(missing condition, or a many-to-many join that counts rows more than once)"
        )
    if result.get("row_count", 0) == 0:
        return "the query returned no rows; check filter values and their exact spelling/format"
    rows = result.get("rows") or []
    for i, col in enumerate(result.get("columns") or []):
        if all(r[i] is None for r in rows):
            return f"column {col!r} is NULL in every row; check the join or the column choice"
    return None


# --- nodes ------------------------------------------------------------------


def planner(state: AgentState) -> AgentState:
    try:
        tables = db.list_tables()
    except Exception as exc:
        err = f"could not read the database schema: {type(exc).__name__}: {exc}"
        _trace(state, "planner", ok=False, error=err)
        return {"error": err, "verdict": "give_up", "steps": _step(state, {"step": "planner", "error": err})}

    user = prompts.planner_user(state["question"], tables, state.get("history"))
    messages = [{"role": "user", "content": user}]
    try:
        resp, messages = _chat_with_tools(state, "planner", prompts.PLANNER_SYSTEM, messages, PLANNER_TOOL_ROUNDS)
    except LLMError as exc:
        _trace(state, "planner", ok=False, error=str(exc))
        return {"error": str(exc), "verdict": "give_up", "steps": _step(state, {"step": "planner", "error": str(exc)})}

    parsed = parse_plan(resp.text)
    entry = {"step": "planner", "summary": resp.text.strip()}
    if parsed["clarify"]:
        # Ambiguous question: stop before any SQL is written or run.
        return {
            "clarification": parsed["clarify"],
            "verdict": "give_up",
            "error": None,
            "messages": messages,
            "steps": _step(state, {**entry, "outcome": "clarify"}),
        }
    if parsed["cannot"]:
        return {
            "error": parsed["cannot"],
            "rephrasings": parsed["try"],
            "verdict": "give_up",
            "messages": messages,
            "steps": _step(state, {**entry, "outcome": "cannot_answer"}),
        }
    return {
        "plan": parsed["plan"],
        "schema_notes": parsed["notes"],
        "interpretation": parsed["interpretation"],
        "messages": messages,
        "steps": _step(state, entry),
    }


_SECTION = re.compile(r"^\s*(INTERPRETATION|PLAN|SCHEMA NOTES|CLARIFY|CANNOT ANSWER|TRY)\s*:\s*", re.MULTILINE)


def parse_plan(text: str) -> dict[str, Any]:
    """Split the planner's reply into its labelled sections.

    Returns {"interpretation", "plan", "notes", "clarify", "cannot", "try"}.
    Labels are matched at line starts, case-sensitively, so the words
    "plan" or "try" inside a sentence don't split it. A reply with no labels
    is treated as the whole plan.
    """
    text = (text or "").strip()
    sections: dict[str, str] = {}
    matches = list(_SECTION.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[m.group(1)] = text[m.end() : end].strip()
    tries = [
        re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip() for line in sections.get("TRY", "").splitlines() if line.strip()
    ]
    return {
        "interpretation": sections.get("INTERPRETATION", "").splitlines()[0].strip()
        if sections.get("INTERPRETATION")
        else "",
        "plan": sections.get("PLAN") or ("" if matches else text),
        "notes": sections.get("SCHEMA NOTES", ""),
        "clarify": sections.get("CLARIFY", "").strip() or None,
        "cannot": sections.get("CANNOT ANSWER", "").strip() or None,
        "try": [t for t in tries if t][:MAX_FOLLOW_UPS],
    }


def _feedback(state: AgentState) -> list[str]:
    """What went wrong in earlier attempts, oldest first, from the step log."""
    out = []
    for s in state.get("steps", []):
        if s.get("step") == "verifier" and s.get("verdict") == "retry":
            line = f"Attempt {s['attempt'] + 1}: {s['sql']} -> {s['problem']}"
            if hint := prompts.error_hint(s.get("problem")):
                line += f"\n  Fix: {hint}"
            out.append(line)
    return out


def sql_writer(state: AgentState) -> AgentState:
    plan = state.get("plan", "")
    if state.get("schema_notes"):
        plan = f"{plan}\n\nSCHEMA NOTES:\n{state['schema_notes']}"
    user = prompts.sql_writer_user(state["question"], plan, _feedback(state), state.get("history"))
    messages = [{"role": "user", "content": user}]
    try:
        resp, messages = _chat_with_tools(
            state, "sql_writer", prompts.SQL_WRITER_SYSTEM, messages, SQL_WRITER_TOOL_ROUNDS
        )
    except LLMError as exc:
        # Retrying with feedback can't fix a provider outage; stop here.
        _trace(state, "sql_writer", ok=False, error=str(exc))
        return {
            "error": str(exc),
            "verdict": "give_up",
            "steps": _step(state, {"step": "sql_writer", "error": str(exc)}),
        }
    sql = extract_sql(resp.text)
    return {"sql": sql, "messages": messages, "steps": _step(state, {"step": "sql_writer", "sql": sql})}


def _approved_before(state: AgentState, sql: str) -> bool:
    """Approval is for one specific query: a retry with different SQL asks again."""
    return any(
        s.get("step") == "approval" and s.get("approved") and _same_sql(s.get("sql"), sql)
        for s in state.get("steps", [])
    )


def _current_estimate(state: AgentState, sql: str) -> dict[str, Any] | None:
    """The estimate already recorded for `sql` in this attempt, if any.

    Looks back only as far as the latest sql_writer step, so a retry always
    gets a fresh EXPLAIN.
    """
    for s in reversed(state.get("steps", [])):
        if s.get("step") == "sql_writer":
            return None
        if s.get("step") == "estimate" and _same_sql(s.get("sql"), sql):
            return s
    return None


def _approval_reasons(est: dict[str, Any]) -> list[str]:
    settings = get_settings()
    reasons = []
    if est["rows"] > settings.approval_row_estimate:
        reasons.append(f"about {est['rows']:,.0f} rows estimated (limit {settings.approval_row_estimate:,})")
    if est["total_cost"] > settings.approval_cost_threshold:
        reasons.append(f"planner cost {est['total_cost']:,.0f} (limit {settings.approval_cost_threshold:,.0f})")
    return reasons


def executor(state: AgentState) -> AgentState:
    """Estimate, then run, the current SQL.

    If the estimate needs approval, this node stops and routes to the
    ``approval`` node instead of running. The estimate is saved in the step
    log first, so coming back after approval reuses it rather than running
    EXPLAIN again.
    """
    sql = state.get("sql", "")
    est = _current_estimate(state, sql)
    if est is None:
        started = time.perf_counter()
        explained = db.explain(sql)
        _trace(
            state,
            "executor",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            ok=explained["error"] is None,
            error=explained["error"],
            detail={"phase": "explain", "sql": sql, **{k: v for k, v in explained.items() if k != "error"}},
        )
        est = {
            "step": "estimate",
            "sql": sql,
            "rows": explained["rows"],
            "total_cost": explained["total_cost"],
            "join_fanout": explained.get("join_fanout", 1.0),
            "error": explained["error"],
        }
        state = {**state, "steps": _step(state, est)}

    if est["error"]:
        # The guard or the planner already rejected it; running it would only
        # hit the same error, so report this one.
        result = db.QueryResult(columns=[], rows=[], row_count=0, truncated=False, error=est["error"])
        return {
            "result": result,
            "error": est["error"],
            "needs_approval": False,
            "steps": _step(state, {"step": "executor", "sql": sql, "error": est["error"]}),
        }

    reasons = _approval_reasons(est)
    if reasons and not _approved_before(state, sql):
        # Hand over to the approval node; nothing runs until a human decides.
        return {"needs_approval": True, "approved": None, "result": None, "steps": state["steps"]}

    started = time.perf_counter()
    result = db.run_sql(sql)
    _trace(
        state,
        "executor",
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
        ok=result["error"] is None,
        error=result["error"],
        detail={"phase": "run", "sql": sql, "row_count": result["row_count"], "truncated": result["truncated"]},
    )
    entry = {"step": "executor", "sql": sql, "row_count": result["row_count"], "error": result["error"]}
    return {
        "result": result,
        "error": result["error"],
        "needs_approval": False,
        "approved": True if reasons else state.get("approved"),
        "steps": _step(state, entry),
    }


def approval(state: AgentState) -> AgentState:
    """Pause for a human decision on the current, expensive query.

    This node does nothing but interrupt, because LangGraph re-runs an
    interrupted node from the top on resume: keeping the EXPLAIN in the
    executor (which already finished) means it is not repeated.
    """
    from langgraph.types import interrupt

    sql = state.get("sql", "")
    est = _current_estimate(state, sql) or {"rows": 0.0, "total_cost": 0.0}
    reasons = _approval_reasons(est)
    decision = interrupt({"sql": sql, "rows": est["rows"], "total_cost": est["total_cost"], "reasons": reasons})
    approved = bool(decision)
    _trace(state, "approval", ok=approved, detail={"sql": sql, "approved": approved, "reasons": reasons})
    return {
        "approved": approved,
        "needs_approval": False,
        "steps": _step(state, {"step": "approval", "sql": sql, "approved": approved, "reasons": reasons}),
    }


def _fanout(state: AgentState) -> float:
    est = _current_estimate(state, state.get("sql", ""))
    return float(est.get("join_fanout", 1.0)) if est else 1.0


def verifier(state: AgentState) -> AgentState:
    settings = get_settings()
    attempt = state.get("attempt", 0)
    sql = state.get("sql", "")

    if state.get("approved") is False and state.get("result") is None:
        verdict, problem = "give_up", "the query was not approved"
    else:
        result = state.get("result") or {}
        problem = result.get("error") or suspicion(result, _fanout(state))
        previous = [s for s in state.get("steps", []) if s.get("step") == "verifier"]
        if problem and not result.get("error") and previous and _same_sql(previous[-1].get("sql"), sql):
            # The writer saw the warning and kept the query on purpose: accept it
            # (the answer step still passes the caveat on to the user).
            verdict, problem = "ok", None
        elif not problem:
            verdict = "ok"
        elif attempt < settings.max_retries:
            verdict = "retry"
        elif result.get("error"):
            verdict = "give_up"
        else:
            verdict = "ok"  # suspicious but valid, out of retries: answer with a caveat

    _trace(state, "verifier", ok=verdict == "ok", error=problem, detail={"verdict": verdict, "sql": sql})
    update: AgentState = {
        "verdict": verdict,
        "error": problem,
        "steps": _step(state, {"step": "verifier", "verdict": verdict, "sql": sql, "problem": problem}),
    }
    if verdict == "retry":
        update["attempt"] = attempt + 1
    return update


def answer(state: AgentState) -> AgentState:
    question = state["question"]
    result = state.get("result") or {}

    if state.get("clarification"):
        insight = state["clarification"]
    elif state.get("approved") is False and not result:
        insight = "I didn't run the query because it wasn't approved. Ask a narrower question to get a cheaper query."
    elif any(s.get("outcome") == "cannot_answer" for s in state.get("steps", [])):
        insight = f"I can't answer that from this data: {state.get('error')}"
    elif state.get("verdict") != "ok":
        tries = state.get("attempt", 0) + 1
        insight = (
            f"Sorry, I couldn't answer this reliably after {tries} attempt{'s' if tries != 1 else ''}. "
            f"The last problem was: {state.get('error') or 'unknown error'}"
        )
    else:
        insight, follow_ups = _insight(state, question, result)
        chart = None
        if result.get("rows"):
            try:
                chart = db.make_chart(result["columns"], result["rows"], kind="auto", title=question[:80])
            except Exception as exc:  # a failed chart must not lose the answer
                _trace(state, "answer", ok=False, error=f"chart failed: {exc}")
        return {
            "insight": insight,
            "chart": chart,
            "follow_ups": follow_ups,
            "steps": _step(state, {"step": "answer", "summary": insight}),
        }

    _trace(state, "answer", ok=False, error=state.get("error"))
    return {"insight": insight, "chart": None, "steps": _step(state, {"step": "answer", "summary": insight})}


def parse_answer(text: str) -> tuple[str, list[str]]:
    """The answer step's JSON reply as (insight, follow_ups).

    Fails soft: anything that isn't the expected JSON becomes the insight as
    plain text, with no follow-ups, so a model that ignores the format still
    gives the user an answer.
    """
    raw = (text or "").strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return raw, []
    if not isinstance(data, dict) or not isinstance(data.get("insight"), str) or not data["insight"].strip():
        return raw, []
    follow_ups = data.get("follow_ups")
    clean = []
    if isinstance(follow_ups, list):
        for f in follow_ups:
            if isinstance(f, str) and f.strip() and len(f) <= 160 and f.strip() not in clean:
                clean.append(f.strip())
    return data["insight"].strip(), clean[:MAX_FOLLOW_UPS]


def _insight(state: AgentState, question: str, result: dict[str, Any]) -> tuple[str, list[str]]:
    caveat_parts = []
    if result.get("truncated"):
        caveat_parts.append(f"only the first {result['row_count']} rows were returned")
    if (warn := suspicion(result, _fanout(state))) is not None:
        caveat_parts.append(warn)
    caveat = "; ".join(caveat_parts) or None
    shown = {
        "columns": result.get("columns"),
        "rows": (result.get("rows") or [])[:ANSWER_RESULT_ROWS],
        "row_count": result.get("row_count"),
    }
    message = prompts.answer_user(question, json.dumps(shown, default=str), caveat)
    try:
        resp = llm.chat([{"role": "user", "content": message}], system=prompts.ANSWER_SYSTEM)
    except LLMError as exc:
        _trace(state, "answer", ok=False, error=str(exc))
        # The data is still good; fall back to a plain statement about it.
        return f"The query returned {result.get('row_count', 0)} row(s); see the chart and SQL for details.", []
    _trace_llm(state, "answer", resp)
    return parse_answer(resp.text)


# --- routing ----------------------------------------------------------------


def _after_llm_step(state: AgentState) -> str:
    return "answer" if state.get("verdict") == "give_up" else "next"


def _after_executor(state: AgentState) -> str:
    return "approval" if state.get("needs_approval") else "verifier"


def _after_approval(state: AgentState) -> str:
    # Approved: back to the executor, which now runs the query.
    # Rejected: the verifier turns it into an honest "not approved" answer.
    return "executor" if state.get("approved") else "verifier"


def _after_verifier(state: AgentState) -> str:
    return "sql_writer" if state.get("verdict") == "retry" else "answer"


def build_graph(checkpointer=None):
    """Compile and return the LangGraph StateGraph (with a checkpointer for HITL interrupts)."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(AgentState)
    g.add_node("planner", planner)
    g.add_node("sql_writer", sql_writer)
    g.add_node("executor", executor)
    g.add_node("approval", approval)
    g.add_node("verifier", verifier)
    g.add_node("answer", answer)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", _after_llm_step, {"next": "sql_writer", "answer": "answer"})
    g.add_conditional_edges("sql_writer", _after_llm_step, {"next": "executor", "answer": "answer"})
    g.add_conditional_edges("executor", _after_executor, {"approval": "approval", "verifier": "verifier"})
    g.add_conditional_edges("approval", _after_approval, {"executor": "executor", "verifier": "verifier"})
    g.add_conditional_edges("verifier", _after_verifier, {"sql_writer": "sql_writer", "answer": "answer"})
    g.add_edge("answer", END)
    # In-memory checkpoints are enough for one process (the Streamlit app);
    # a paused run lives until the process restarts.
    if checkpointer is None:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        # Tool-call turns (ToolCall objects) live in the checkpointed state;
        # allow exactly that type rather than any module.
        serde = JsonPlusSerializer(allowed_msgpack_modules=[("askdb.llm", "ToolCall")])
        checkpointer = InMemorySaver(serde=serde)
    return g.compile(checkpointer=checkpointer)


_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def _config(run_id: str) -> dict:
    # Each node visit is one "step" for LangGraph's recursion limit; 3 retries
    # need ~16, so 50 leaves headroom without allowing a runaway loop.
    return {"configurable": {"thread_id": run_id}, "recursion_limit": 50}


def _cost(run_id: str) -> dict[str, float]:
    s = tracing.summarize(run_id)
    llm_steps = [r for r in tracing.read(run_id) if r.get("provider")]
    return {
        "inr": s["cost_inr"],
        "input_tokens": s["input_tokens"],
        "output_tokens": s["output_tokens"],
        "latency_ms": s["latency_ms"],
        # False when any LLM step had no prices configured: "inr" is then a
        # lower bound (often 0), not the real cost.
        "priced": bool(llm_steps) and all(r["detail"].get("priced") for r in llm_steps),
    }


def _run(run_id: str, payload: Any, approve: bool | None) -> Answer:
    from langgraph.types import Command

    graph = _get_graph()
    config = _config(run_id)
    graph.invoke(payload, config)
    while True:
        snapshot = graph.get_state(config)
        if not snapshot.interrupts:
            break
        if approve is None:
            # Pause: hand the decision to the caller (the UI).
            pending = snapshot.interrupts[0].value
            values = snapshot.values
            reasons = "; ".join(pending["reasons"])
            return Answer(
                insight=f"This query needs your approval before it runs: {reasons}.",
                chart=None,
                sql=pending["sql"],
                steps=values.get("steps", []),
                cost=_cost(run_id),
                run_id=run_id,
                ok=False,
                pending_approval=pending,
            )
        graph.invoke(Command(resume=approve), config)

    final = graph.get_state(config).values
    ok = final.get("verdict") == "ok" and final.get("approved") is not False
    return Answer(
        insight=final.get("insight", ""),
        chart=final.get("chart"),
        sql=final.get("sql", ""),
        steps=final.get("steps", []),
        cost=_cost(run_id),
        run_id=run_id,
        ok=ok,
        # The rows the executor already fetched; never a second query.
        result=final.get("result") if ok else None,
        interpretation=final.get("interpretation", ""),
        follow_ups=list(final.get("follow_ups") or []) if ok else [],
        clarification=final.get("clarification"),
        rephrasings=list(final.get("rephrasings") or []),
    )


def _clip_history(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Keep the last few turns, and only short question / sql / insight text.

    Anything else a caller passes (result rows, charts) is dropped, so data
    never reaches the prompt this way. History only informs the prompts:
    every SQL the agent writes still goes through the guard, EXPLAIN and
    approval exactly as for a first question.
    """
    clipped = []
    for turn in (history or [])[-MAX_HISTORY_TURNS:]:
        if not isinstance(turn, dict) or not str(turn.get("question", "")).strip():
            continue
        clipped.append(
            {
                "question": str(turn.get("question", ""))[:500],
                "sql": str(turn.get("sql") or "")[:MAX_HISTORY_SQL_CHARS],
                "insight": str(turn.get("insight") or "")[:MAX_HISTORY_INSIGHT_CHARS],
            }
        )
    return clipped


def ask(question: str, *, approve: bool | None = None, history: list[dict[str, Any]] | None = None) -> Answer:
    """Answer `question` end-to-end. `approve` pre-answers the HITL prompt
    (None = surface it to the caller; the UI resumes the graph).

    `history`: earlier turns of the conversation, as dicts with "question",
    "sql" and "insight", so follow-ups like "now only for 2018" work. Only
    the last few turns and those three fields are used.
    """
    run_id = uuid.uuid4().hex
    initial: AgentState = {
        "run_id": run_id,
        "question": question,
        "attempt": 0,
        "approved": None,
        "needs_approval": False,
        "verdict": None,
        "steps": [],
        "messages": [],
        "history": _clip_history(history),
    }
    return _run(run_id, initial, approve)


def resume(run_id: str, approved: bool) -> Answer:
    """Continue a run paused for approval (Answer.pending_approval was set)."""
    from langgraph.types import Command

    # approve=None: the decision covers this query only. If a retry produces a
    # different expensive query, the run pauses again and asks.
    return _run(run_id, Command(resume=approved), approve=None)
