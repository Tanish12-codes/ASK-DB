"""AskDB chat UI: ask questions about the store's data in plain English.

Run with:  streamlit run app.py

Layout (one conversation at a time):
- empty state: a short welcome and starter questions
- each answer: the insight, how the question was read, a chart/table toggle,
  CSV download, the SQL and the agent's steps (both collapsed), tables used,
  feedback and suggested follow-ups
- expensive queries: a plain-language approval card with Run / Cancel

Streamlit re-runs this whole script on every interaction, so the conversation
lives in ``st.session_state.messages``. A run paused for approval is kept by
the agent itself (in its checkpointer); a message only remembers its run id.

The agent may return optional extras (interpretation, follow-ups, a
clarifying question, rephrasings, the result rows). They are read with
``getattr`` so the UI works with and without them.
"""

from __future__ import annotations

import inspect
import re
import uuid
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from askdb import agent, guard, tracing
from askdb import mcp_server as db

GITHUB_URL = "https://github.com/Tanish12-codes/ASK-DB"

WELCOME = "Ask anything about the store's orders, customers, products and reviews."

STARTERS = {
    ":material/map: Customers by state": "Which 5 states have the most customers?",
    ":material/calendar_month: Orders per month": "How many orders were placed each month in 2017?",
    ":material/sell: Top categories": "What are the top 10 product categories by revenue?",
    ":material/star: Reviews by payment": "What is the average review score by payment type?",
    ":material/local_shipping: Delivery times": "How many days does delivery take on average, by state?",
}

# Shown when a question can't be answered and the agent offers no rephrasings.
REPHRASE_TIPS = [
    "Name the measure you want, for example number of orders, revenue or review score.",
    "Add a time period, for example 'in 2018' or 'per month'.",
    "Ask about one thing at a time.",
]


# --- state ------------------------------------------------------------------


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("chat_id", uuid.uuid4().hex)


def _new_chat() -> None:
    st.session_state.messages = []
    st.session_state.chat_id = uuid.uuid4().hex  # fresh keys for starter chips


def _history() -> list[dict[str, str]]:
    """Earlier turns in the shape the agent's optional `history` argument takes."""
    turns = []
    for m in st.session_state.messages:
        a = m.get("answer")
        if m["role"] == "assistant" and a is not None and a.ok:
            turns.append({"question": m["question"], "sql": a.sql, "insight": a.insight})
    return turns


def _ask_agent(question: str) -> agent.Answer:
    # Pass conversation context only if this agent version accepts it.
    if "history" in inspect.signature(agent.ask).parameters:
        return agent.ask(question, history=_history())
    return agent.ask(question)


def _result_rows(answer: agent.Answer) -> dict[str, Any] | None:
    """Result rows for the table view and CSV download.

    Uses the agent's own result when it provides one. Otherwise the final
    SQL is run again through the same guarded, read-only run_sql the agent
    uses, so no unchecked query is ever executed.
    """
    result = getattr(answer, "result", None)
    if result is not None:
        return result
    if not (answer.ok and answer.sql) or answer.pending_approval:
        return None
    try:
        result = db.run_sql(answer.sql)
    except Exception:
        return None
    return None if result.get("error") else result


def _assistant_message(question: str, answer: agent.Answer) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "question": question,
        "answer": answer,
        "result": _result_rows(answer),
    }


def _resume(msg_id: str, approved: bool) -> None:
    """Approval card buttons: continue the paused run and replace its answer."""
    for m in st.session_state.messages:
        if m["id"] == msg_id:
            answer = agent.resume(m["answer"].run_id, approved=approved)
            m.update(answer=answer, result=_result_rows(answer))
            return


def _log_feedback(msg_id: str) -> None:
    rating = st.session_state.get(f"feedback_{msg_id}")
    msg = next((m for m in st.session_state.messages if m["id"] == msg_id), None)
    if msg is None or rating is None:
        return
    tracing.record(
        tracing.make_record(
            msg["answer"].run_id,
            "answer",
            detail={"event": "feedback", "rating": "up" if rating == 1 else "down", "question": msg["question"]},
        )
    )


# --- small text helpers -----------------------------------------------------


def _interpretation(answer: agent.Answer) -> str | None:
    """One line on how the question was read.

    Prefers the agent's own interpretation; otherwise uses the first step of
    the planner's plan.
    """
    own = getattr(answer, "interpretation", None)
    if own:
        return own
    plan = next((s.get("summary", "") for s in answer.steps if s.get("step") == "planner"), "")
    plan = plan.split("SCHEMA NOTES:")[0].replace("PLAN:", "")
    for line in plan.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip()
        if line:
            return line[:160]
    return None


def _tables_used(answer: agent.Answer) -> list[str]:
    if not answer.sql:
        return []
    verdict = guard.check(answer.sql)
    return verdict.tables if verdict.allowed else []


def _plain_problem(problem: str | None) -> str:
    """Translate an agent/database error into a sentence for a business user."""
    p = (problem or "").lower()
    if "not approved" in p:
        return "you chose not to run the query."
    if "blocked by sql guard" in p:
        return "answering would need something other than reading data, which isn't allowed here."
    if "querycanceled" in p or "timeout" in p:
        return "the query took too long to finish."
    if "no rows" in p:
        return "nothing in the data matched the question."
    if "llm" in p or "call failed" in p:
        return "the assistant service didn't respond."
    if "schema" in p or "database_url" in p or "connect" in p:
        return "I couldn't reach the data."
    return "I couldn't write a query that works for this question."


def _fmt_rows(n: float) -> str:
    if n >= 1_000_000:
        return f"about {n / 1_000_000:,.1f} million rows"
    if n >= 1_000:
        return f"about {n / 1_000:,.0f} thousand rows"
    return f"about {n:,.0f} rows"


# --- rendering --------------------------------------------------------------


def render_timeline(msg: dict[str, Any]) -> None:
    """The agent's steps as a simple timeline, in plain words."""
    answer: agent.Answer = msg["answer"]
    tables = _tables_used(answer)
    events: list[tuple[str, str, str]] = []  # (label, detail, state)
    for s in answer.steps:
        kind = s.get("step")
        if kind == "planner":
            events.append(("Understood your question", _interpretation(answer) or "", "complete"))
            if tables:
                events.append(("Checked the tables", ", ".join(tables), "complete"))
        elif kind == "sql_writer" and s.get("sql"):
            label = "Wrote a query" if s.get("attempt", 0) == 0 else "Wrote a corrected query"
            events.append((label, "", "complete"))
        elif kind == "estimate":
            if s.get("error"):
                events.append(("Safety check stopped the query", _plain_problem(s["error"]).capitalize(), "error"))
            else:
                events.append(("Safety check passed", "Read-only, one statement, size estimated first", "complete"))
        elif kind == "approval":
            events.append(("You approved running it" if s.get("approved") else "You chose not to run it", "", "complete"))
        elif kind == "executor" and "row_count" in s:
            if s.get("error"):
                events.append(("The database reported a problem", "", "error"))
            else:
                n = s.get("row_count", 0)
                events.append(("Ran it", f"{n} row{'s' if n != 1 else ''} returned", "complete"))
        elif kind == "verifier" and s.get("verdict") == "retry":
            events.append(("Spotted a problem and retried", s.get("problem") or "", "complete"))
    for label, detail, state in events:
        with st.status(label, type="step", state=state):
            if detail:
                st.caption(detail)


def render_result(msg: dict[str, Any]) -> None:
    answer: agent.Answer = msg["answer"]
    result = msg.get("result")
    chart = answer.chart
    is_chart = bool(chart) and any(t.get("type") != "table" for t in chart.get("data", []))
    df = pd.DataFrame(result["rows"], columns=result["columns"]) if result else None

    view = "Chart" if is_chart else "Table"
    if is_chart and df is not None:
        view = st.segmented_control(
            "View",
            ["Chart", "Table"],
            default="Chart",
            required=True,
            key=f"view_{msg['id']}",
            label_visibility="collapsed",
        )
    if view == "Chart" and is_chart:
        st.plotly_chart(go.Figure(chart), key=f"chart_{msg['id']}", alt=answer.insight)
    elif df is not None:
        st.dataframe(df, hide_index=True, key=f"table_{msg['id']}", alt=answer.insight)
    elif chart:  # the agent's table-style figure, when rows aren't available
        st.plotly_chart(go.Figure(chart), key=f"chart_{msg['id']}", alt=answer.insight)

    if df is not None:
        if result.get("truncated"):
            st.caption(f"Showing the first {len(df):,} rows.")
        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="askdb_result.csv",
            mime="text/csv",
            icon=":material/download:",
            key=f"csv_{msg['id']}",
        )


def render_details(answer: agent.Answer) -> None:
    cost = answer.cost or {}
    with st.expander("Details", icon=":material/info:"):
        price = f"₹{cost.get('inr', 0):.4f}" if cost.get("priced") else "Not priced"
        st.caption(
            f"Cost: {price} · Time: {cost.get('latency_ms', 0) / 1000:.1f} s · "
            f"Tokens: {int(cost.get('input_tokens', 0)):,} in, {int(cost.get('output_tokens', 0)):,} out"
        )


def render_approval(msg: dict[str, Any], is_latest: bool) -> None:
    pending = msg["answer"].pending_approval
    with st.container(border=True):
        st.markdown("**This will scan a lot of data. Run it anyway?**")
        st.caption(f"It could read {_fmt_rows(pending.get('rows', 0))} and take a while.")
        if is_latest:
            with st.container(horizontal=True):
                st.button(
                    "Run",
                    type="primary",
                    icon=":material/play_arrow:",
                    key=f"run_{msg['id']}",
                    on_click=_resume,
                    args=(msg["id"], True),
                )
                st.button("Cancel", key=f"cancel_{msg['id']}", on_click=_resume, args=(msg["id"], False))
        else:
            st.caption("Not run.")


def render_cannot_answer(answer: agent.Answer) -> None:
    last_problem = next((s.get("problem") for s in reversed(answer.steps) if s.get("problem")), None)
    reason = _plain_problem(last_problem or answer.insight)
    if "not approved" in (last_problem or "") or "wasn't approved" in answer.insight:
        st.markdown("Okay, I didn't run it. Try a narrower question, for example one year or one state.")
        return
    st.markdown(f"Sorry, I couldn't answer that: {reason}")
    rephrasings = getattr(answer, "rephrasings", None) or []
    if rephrasings:
        st.markdown("You could try:")
        for r in rephrasings[:3]:
            st.markdown(f"- {r}")
    else:
        st.markdown("Some things that often help:")
        for tip in REPHRASE_TIPS:
            st.markdown(f"- {tip}")


def render_assistant(msg: dict[str, Any], is_latest: bool) -> None:
    if msg.get("error"):
        st.markdown(f"Sorry, I couldn't get started: {_plain_problem(msg['error'])} Please try again in a moment.")
        return
    answer: agent.Answer = msg["answer"]

    if clarification := getattr(answer, "clarification", None):
        st.markdown(clarification)
        return
    if answer.pending_approval:
        render_approval(msg, is_latest)
        return

    if answer.ok:
        st.markdown(answer.insight)
        if line := _interpretation(answer):
            st.caption(f"**How I read your question:** {line}")
        render_result(msg)
    else:
        render_cannot_answer(answer)

    if answer.sql:
        with st.expander("Show SQL", icon=":material/code:"):
            st.code(answer.sql, language="sql")
    with st.expander("How I got this", icon=":material/route:"):
        render_timeline(msg)

    if answer.ok and (tables := _tables_used(answer)):
        with st.container(horizontal=True, gap="small"):
            st.caption("Tables used")
            for t in tables:
                st.badge(t, icon=":material/table:", color="gray")

    st.feedback("thumbs", key=f"feedback_{msg['id']}", on_change=_log_feedback, args=(msg["id"],))
    render_details(answer)


def render_sidebar() -> None:
    with st.sidebar:
        st.subheader("About")
        st.markdown(
            "AskDB answers questions about the store's data in plain English. "
            "It writes a database query, checks it for safety, runs it read-only "
            "and explains the result."
        )
        st.link_button("View on GitHub", GITHUB_URL, icon=":material/code:", width="stretch")


# --- page -------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="AskDB: ask your data", page_icon=":material/forum:", layout="centered")
    _init_state()
    render_sidebar()

    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("AskDB", width="stretch")
        if st.session_state.messages:
            st.button("New chat", icon=":material/edit_square:", on_click=_new_chat, key="new_chat")

    followup_slot = st.bottom.empty()  # before chat_input, so follow-ups sit above it
    prompt = st.chat_input("Ask a question about the store's data", submit_mode="disable")
    st.bottom.caption(":material/lock: Read-only · every query is safety-checked")

    messages = st.session_state.messages
    if not messages:
        welcome = st.empty()
        with welcome.container():
            st.markdown(WELCOME)
            picked = st.pills(
                "Try asking",
                list(STARTERS),
                key=f"starters_{st.session_state.chat_id}",
                label_visibility="collapsed",
            )
        if picked and not prompt:
            prompt = STARTERS[picked]
        if prompt:
            welcome.empty()

    latest = messages[-1] if messages else None
    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant(msg, is_latest=msg is latest)

    # Follow-up chips for the latest answer, only when the agent suggests some.
    follow_ups = getattr(latest.get("answer"), "follow_ups", None) if latest and latest["role"] == "assistant" else None
    if not prompt and follow_ups:
        key = f"followup_{latest['id']}"
        if picked := st.session_state.get(key):
            prompt = picked
        else:
            with followup_slot.container():
                st.pills("Follow up", list(follow_ups)[:3], key=key, label_visibility="collapsed")

    if prompt:
        question = prompt.strip()
        if not question:
            return
        messages.append({"id": uuid.uuid4().hex, "role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.status(":shimmer[Looking into it]", type="compact") as status:
            try:
                answer = _ask_agent(question)
                messages.append(_assistant_message(question, answer))
            except Exception as exc:  # agent errors are handled inside; this is setup (DB/config)
                messages.append(
                    {"id": uuid.uuid4().hex, "role": "assistant", "question": question, "error": str(exc)}
                )
            status.update(label="Done", state="complete")
        st.rerun()


main()
