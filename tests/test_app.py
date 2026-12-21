"""UI tests with Streamlit's AppTest; the agent is replaced by a fake."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from askdb import agent, tracing
from askdb.agent import Answer

APP = str(Path(__file__).resolve().parents[1] / "app.py")

SQL = "SELECT customer_state, count(*) AS n FROM customers GROUP BY 1"
STEPS = [
    {"attempt": 0, "step": "planner", "summary": "INTERPRETATION: Customers per state\nPLAN: 1. count"},
    {"attempt": 0, "step": "sql_writer", "sql": SQL},
    {"attempt": 0, "step": "estimate", "rows": 10.0, "total_cost": 5.0, "error": None},
    {"attempt": 0, "step": "executor", "sql": SQL, "row_count": 2, "error": None},
    {"attempt": 0, "step": "verifier", "verdict": "ok", "sql": SQL, "problem": None},
    {"attempt": 0, "step": "answer", "summary": "SP leads."},
]
COST = {"inr": 0.75, "input_tokens": 30, "output_tokens": 15, "latency_ms": 1200.0, "priced": True}
CHART = {"data": [{"type": "bar", "x": ["SP", "RJ"], "y": [40, 12]}], "layout": {}}
RESULT = {
    "columns": ["state", "n"],
    "rows": [["SP", 40], ["RJ", 12]],
    "row_count": 2,
    "truncated": False,
    "error": None,
}


def done(**kw):
    base = {
        "insight": "SP has the most customers (40).",
        "chart": CHART,
        "sql": SQL,
        "steps": STEPS,
        "cost": COST,
        "run_id": "r1",
        "ok": True,
        "result": RESULT,
        "interpretation": "Customers per state",
        "follow_ups": ["And by city?", "Over time?"],
    }
    return Answer(**{**base, **kw})


PENDING = Answer(
    insight="needs approval",
    chart=None,
    sql="SELECT * FROM customers, orders",
    steps=STEPS[:3],
    cost=COST,
    run_id="r2",
    ok=False,
    pending_approval={"sql": "SELECT * FROM customers, orders", "rows": 5e7, "total_cost": 10.0, "reasons": ["x"]},
)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    log = {"ask": [], "resume": [], "replies": [done()]}

    def ask(question, *, approve=None, history=None):
        log["ask"].append({"question": question, "history": history})
        replies = log["replies"]
        return replies.pop(0) if len(replies) > 1 else replies[0]

    def resume(run_id, approved):
        log["resume"].append((run_id, approved))
        return (
            done()
            if approved
            else done(
                ok=False, insight="I didn't run the query because it wasn't approved.", result=None, follow_ups=[]
            )
        )

    monkeypatch.setattr(agent, "ask", ask)
    monkeypatch.setattr(agent, "resume", resume)
    monkeypatch.setattr(tracing, "_trace_dir", lambda: tmp_path / "traces")
    return log


def run(at=None):
    at = at or AppTest.from_file(APP, default_timeout=30)
    return at.run()


def texts(at):
    return " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)


def test_empty_state_has_welcome_and_starters(fake):
    at = run()
    assert not at.exception
    assert "Ask anything about the store" in texts(at)
    assert len(at.pills[0].options) >= 4
    assert not at.button  # no "New chat" before a conversation
    assert "Read-only" in texts(at)


def test_no_technical_config_is_shown(fake):
    at = run()
    at.chat_input[0].set_value("Customers by state?").run()
    page = texts(at)
    for word in ("gemini", "openai", "retries", "row limit", "threshold", "schema"):
        assert word not in page.lower()


def test_answer_layout(fake):
    at = run()
    at.chat_input[0].set_value("Customers by state?").run()
    assert not at.exception
    assert fake["ask"][0]["question"] == "Customers by state?"
    page = texts(at)
    assert "SP has the most customers (40)." in page
    assert "How I read your question:** Customers per state" in page
    labels = [e.label for e in at.expander]
    assert labels[:3] == ["Show SQL", "How I got this", "Details"]
    assert at.code[0].value == SQL
    assert ":gray-badge[:material/table: customers]" in page
    assert at.get("download_button")
    assert at.segmented_control[0].value == "Chart"
    assert "₹0.7500" in page
    statuses = [s.label for s in at.status]
    assert "Safety check passed" in statuses and "Ran it" in statuses


def test_table_toggle(fake):
    at = run()
    at.chat_input[0].set_value("q").run()
    at.segmented_control[0].set_value("Table").run()
    assert at.dataframe[0].value.shape == (2, 2)


def test_follow_up_chip_sends_with_history(fake):
    at = run()
    at.chat_input[0].set_value("Customers by state?").run()
    chips = at.pills[-1]
    assert chips.options == ["And by city?", "Over time?"]
    chips.set_value("And by city?").run()
    assert fake["ask"][1]["question"] == "And by city?"
    assert fake["ask"][1]["history"] == [
        {"question": "Customers by state?", "sql": SQL, "insight": "SP has the most customers (40)."}
    ]


def test_starter_chip_asks(fake):
    at = run()
    at.pills[0].set_value(at.pills[0].options[0]).run()
    assert len(fake["ask"]) == 1


def test_new_chat_clears(fake):
    at = run()
    at.chat_input[0].set_value("q").run()
    at.button(key="new_chat").click().run()
    assert at.session_state.messages == []
    assert "Ask anything about the store" in texts(at)


def test_clarifying_question_is_a_plain_reply(fake):
    fake["replies"] = [done(ok=False, clarification="By revenue or by orders?", sql="", result=None, follow_ups=[])]
    at = run()
    at.chat_input[0].set_value("Best products?").run()
    assert "By revenue or by orders?" in texts(at)
    assert not at.expander and not at.get("feedback")


def test_cannot_answer_offers_rephrasings(fake):
    fake["replies"] = [
        done(ok=False, sql="", result=None, follow_ups=[], insight="no weather", rephrasings=["Orders per month?"])
    ]
    at = run()
    at.chat_input[0].set_value("Rain?").run()
    page = texts(at)
    assert "Sorry, I couldn't answer that" in page and "Orders per month?" in page


def test_approval_card_run(fake):
    fake["replies"] = [PENDING]
    at = run()
    at.chat_input[0].set_value("everything").run()
    assert "This will scan a lot of data. Run it anyway?" in texts(at)
    at.button(key=next(b.key for b in at.button if b.label == "Run")).click().run()
    assert fake["resume"] == [("r2", True)]
    assert "SP has the most customers (40)." in texts(at)


def test_approval_card_cancel(fake):
    fake["replies"] = [PENDING]
    at = run()
    at.chat_input[0].set_value("everything").run()
    at.button(key=next(b.key for b in at.button if b.label == "Cancel")).click().run()
    assert fake["resume"] == [("r2", False)]
    assert "I didn't run it" in texts(at)


def test_feedback_is_traced(fake, tmp_path):
    at = run()
    at.chat_input[0].set_value("q").run()
    at.get("feedback")[0].set_value(1).run()
    recs = [r for r in tracing.read("r1") if r["step"] == "feedback"]
    assert recs and recs[0]["detail"]["rating"] == "up"


def test_setup_error_is_friendly(fake, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("could not connect to server")

    monkeypatch.setattr(agent, "ask", boom)
    at = run()
    at.chat_input[0].set_value("q").run()
    assert not at.exception
    assert "I couldn't reach the data" in texts(at)
