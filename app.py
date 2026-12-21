"""Streamlit UI: question box, approval prompt, insight, chart, SQL and step trace.

Run with:  streamlit run app.py

Streamlit re-runs this whole script on every interaction, so anything that
must survive a click (the current answer, a run paused for approval) lives
in ``st.session_state``. The agent keeps the paused run itself in its
in-memory checkpointer; the UI only remembers the run id.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from askdb import agent
from askdb.config import get_settings

EXAMPLES = [
    "Which 5 states have the most customers?",
    "How did the number of orders change month by month in 2017?",
    "What are the top 10 product categories by revenue?",
    "What is the average review score by payment type?",
]


def _ask(question: str) -> None:
    with st.spinner("Thinking: exploring the schema, writing and checking SQL..."):
        st.session_state.answer = agent.ask(question)
    st.session_state.question = question


def _resume(approved: bool) -> None:
    run_id = st.session_state.answer.run_id
    with st.spinner("Running the query..." if approved else "Cancelling..."):
        st.session_state.answer = agent.resume(run_id, approved=approved)


def render_approval(answer: agent.Answer) -> None:
    pending = answer.pending_approval
    st.warning("This query looks expensive, so it needs your approval before it runs.")
    for reason in pending["reasons"]:
        st.markdown(f"- {reason}")
    st.code(pending["sql"], language="sql")
    approve, reject = st.columns(2)
    approve.button("Approve and run", type="primary", on_click=_resume, args=(True,), key="approve")
    reject.button("Don't run it", on_click=_resume, args=(False,), key="reject")


def render_cost(cost: dict) -> None:
    inr, tokens, latency = st.columns(3)
    if cost.get("priced"):
        inr.metric("Cost", f"₹{cost.get('inr', 0):.4f}")
    else:
        # Without configured prices the ₹ figure would be 0, which reads as "free".
        inr.metric("Cost", "not priced", help="Set LLM_PRICE_* and USD_TO_INR to see ₹ cost.")
    tokens.metric("Tokens (in / out)", f"{cost.get('input_tokens', 0):,} / {cost.get('output_tokens', 0):,}")
    latency.metric("Step time", f"{cost.get('latency_ms', 0) / 1000:.1f} s")


def render_steps(steps: list[dict]) -> None:
    rows = []
    for s in steps:
        detail = s.get("problem") or s.get("error") or s.get("summary") or s.get("sql") or ""
        if s.get("step") == "executor" and s.get("error") is None:
            detail = f"{s.get('row_count', 0)} rows"
        if s.get("step") == "approval":
            detail = "approved" if s.get("approved") else "rejected"
        rows.append(
            {
                "attempt": s.get("attempt", 0) + 1,
                "step": s.get("step"),
                "verdict": s.get("verdict") or "",
                "detail": str(detail)[:300],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_answer(answer: agent.Answer) -> None:
    if answer.pending_approval:
        render_approval(answer)
    elif answer.ok:
        st.success(answer.insight)
    else:
        st.error(answer.insight)

    if answer.chart:
        st.plotly_chart(go.Figure(answer.chart), use_container_width=True)
    if answer.sql and not answer.pending_approval:
        with st.expander("SQL", expanded=False):
            st.code(answer.sql, language="sql")
    with st.expander("Agent steps", expanded=not answer.ok and not answer.pending_approval):
        render_steps(answer.steps)
    render_cost(answer.cost)


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Settings")
        try:
            s = get_settings()
        except ValueError as exc:  # bad .env value: show it instead of a traceback
            st.error(f"Configuration error: {exc}")
            return
        st.markdown(
            f"- **Model:** {s.llm_provider} / {s.llm_model or 'default'}\n"
            f"- **Schema:** `{s.db_schema}`\n"
            f"- **Retries:** {s.max_retries}\n"
            f"- **Row limit:** {s.row_limit:,}\n"
            f"- **Approval above:** {s.approval_row_estimate:,} rows or cost {s.approval_cost_threshold:,.0f}"
        )
        st.caption("Every query is checked by a read-only SQL guard and runs as a read-only database user.")


def main() -> None:
    st.set_page_config(page_title="AskDB", layout="wide")
    st.title("AskDB")
    st.caption("Ask a question about the data in plain English.")
    render_sidebar()

    with st.form("ask"):
        question = st.text_input("Your question", placeholder=EXAMPLES[0], key="question_input")
        submitted = st.form_submit_button("Ask", type="primary")
    st.caption("Examples: " + " · ".join(EXAMPLES))

    if submitted:
        if question.strip():
            try:
                _ask(question.strip())
            except Exception as exc:  # e.g. missing DATABASE_URL; agent errors are already handled inside
                st.session_state.pop("answer", None)
                st.error(f"Something went wrong before the agent could start: {type(exc).__name__}: {exc}")
        else:
            st.warning("Type a question first.")

    answer = st.session_state.get("answer")
    if answer is not None:
        st.subheader(st.session_state.get("question", ""))
        render_answer(answer)


main()
