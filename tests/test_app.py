"""UI tests with Streamlit's AppTest; the agent is replaced by a fake."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from askdb import agent
from askdb.agent import Answer

APP = str(Path(__file__).resolve().parents[1] / "app.py")

STEPS = [
    {"attempt": 0, "step": "planner", "summary": "PLAN: count"},
    {"attempt": 0, "step": "sql_writer", "sql": "SELECT 1"},
    {"attempt": 0, "step": "executor", "sql": "SELECT 1", "row_count": 2, "error": None},
    {"attempt": 0, "step": "verifier", "verdict": "ok", "sql": "SELECT 1", "problem": None},
    {"attempt": 0, "step": "answer", "summary": "SP leads."},
]
COST = {"inr": 0.75, "input_tokens": 30, "output_tokens": 15, "latency_ms": 1200.0, "priced": True}
CHART = {"data": [{"type": "bar", "x": ["SP", "RJ"], "y": [40, 12]}], "layout": {}}


def done(**kw):
    base = {
        "insight": "SP has the most customers (40).",
        "chart": CHART,
        "sql": "SELECT 1",
        "steps": STEPS,
        "cost": COST,
        "run_id": "r1",
        "ok": True,
    }
    return Answer(**{**base, **kw})


PENDING = Answer(
    insight="This query needs your approval before it runs: about 50,000,000 rows estimated.",
    chart=None,
    sql="SELECT * FROM a, b",
    steps=STEPS[:2],
    cost=COST,
    run_id="r2",
    ok=False,
    pending_approval={
        "sql": "SELECT * FROM a, b",
        "rows": 5e7,
        "total_cost": 10.0,
        "reasons": ["about 50,000,000 rows estimated (limit 1,000,000)"],
    },
)


@pytest.fixture
def calls(monkeypatch):
    log = {"ask": [], "resume": []}
    replies = {"ask": done()}

    def fake_ask(question, *, approve=None):
        log["ask"].append(question)
        return replies["ask"]

    def fake_resume(run_id, approved):
        log["resume"].append((run_id, approved))
        return done(run_id=run_id) if approved else done(run_id=run_id, ok=False, insight="Not approved.", chart=None)

    monkeypatch.setattr(agent, "ask", fake_ask)
    monkeypatch.setattr(agent, "resume", fake_resume)
    log["replies"] = replies
    return log


def ask(question):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input(key="question_input").input(question)
    at.button[0].click().run()  # the form's Ask button
    return at


def test_initial_page(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "AskDB"
    assert calls["ask"] == []


def test_answer_is_rendered(calls):
    at = ask("Which state has the most customers?")
    assert not at.exception
    assert calls["ask"] == ["Which state has the most customers?"]
    assert at.success[0].value == "SP has the most customers (40)."
    assert at.code[0].value == "SELECT 1"
    assert at.metric[0].value == "₹0.7500"
    assert len(at.dataframe[0].value) == 5  # one row per step


def test_unpriced_cost_is_not_shown_as_zero(calls):
    calls["replies"]["ask"] = done(cost={**COST, "inr": 0.0, "priced": False})
    at = ask("q")
    assert at.metric[0].value == "not priced"


def test_failure_is_shown_as_error(calls):
    calls["replies"]["ask"] = done(ok=False, insight="Sorry, I couldn't answer this reliably.", chart=None)
    at = ask("q")
    assert at.error[0].value.startswith("Sorry")


def test_approval_flow(calls):
    calls["replies"]["ask"] = PENDING
    at = ask("everything joined with everything")
    assert "needs your approval" in at.warning[0].value
    assert at.code[0].value == "SELECT * FROM a, b"

    at.button(key="approve").click().run()
    assert calls["resume"] == [("r2", True)]
    assert at.success[0].value == "SP has the most customers (40)."


def test_rejection(calls):
    calls["replies"]["ask"] = PENDING
    at = ask("q")
    at.button(key="reject").click().run()
    assert calls["resume"] == [("r2", False)]
    assert at.error[0].value == "Not approved."


def test_empty_question(calls):
    at = ask("   ")
    assert calls["ask"] == []
    assert at.warning[0].value == "Type a question first."


def test_agent_crash_is_reported(calls, monkeypatch):
    def boom(question, *, approve=None):
        raise RuntimeError("DATABASE_URL is not set")

    monkeypatch.setattr(agent, "ask", boom)
    at = ask("q")
    assert not at.exception
    assert "DATABASE_URL is not set" in at.error[0].value
