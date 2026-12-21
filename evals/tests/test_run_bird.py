"""Tests for how the BIRD harness classifies and summarises agent answers (no DB, no LLM)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

import askdb
from askdb.agent import Answer
from evals import run_bird

ITEMS = [
    {"question_id": i, "db_id": "db", "difficulty": "simple", "question": f"q{i}", "evidence": "", "SQL": "SELECT 1"}
    for i in range(4)
]
GOLD = {i: [(1,)] for i in range(4)}  # gold rows prefilled, so no SQLite file is needed
ARGS = SimpleNamespace(databases_dir=Path("unused"), bird_url="postgresql://unused", self_retries=3, timeout_ms=1000)
SPEC = run_bird.RunSpec("askdb", "gemini", "", "self", 1)


@pytest.fixture
def harness(monkeypatch):
    """Run evaluate() with a fake ask(); returns the rows. run_pred records what it was asked to run."""
    executed = []
    monkeypatch.setattr(run_bird, "configure", lambda *a, **k: None)
    monkeypatch.setattr(run_bird, "run_pred", lambda sql, *a: executed.append(sql) or [(1,)])

    def run(fake_ask):
        monkeypatch.setattr(askdb, "ask", fake_ask)
        return run_bird.evaluate(SPEC, ITEMS, ARGS, dict(GOLD)), executed

    return run


def failed(**kw):
    return Answer(insight=kw.pop("insight", ""), chart=None, sql=kw.pop("sql", ""), ok=False, **kw)


def test_ok_false_is_an_agent_error_not_a_scored_empty_answer(harness):
    steps = [{"step": "planner", "error": "LLMError: gemini 400 INVALID_ARGUMENT"}]
    rows, executed = harness(lambda q, approve: failed(steps=steps))
    assert {r["status"] for r in rows} == {"agent_error"}
    assert rows[0]["error"] == "LLMError: gemini 400 INVALID_ARGUMENT"
    assert executed == []  # nothing was run against the database


def test_failure_reason_falls_back_to_clarification_then_insight(harness):
    rows, _ = harness(lambda q, approve: failed(clarification="Which year?"))
    assert rows[0]["error"] == "Which year?"
    rows, _ = harness(lambda q, approve: failed(insight="I could not answer that."))
    assert rows[0]["error"] == "I could not answer that."


def test_ok_with_empty_sql_is_no_sql(harness):
    rows, executed = harness(lambda q, approve: Answer(insight="done", chart=None, sql="  ", ok=True))
    assert {r["status"] for r in rows} == {"no_sql"} and executed == []


def test_paused_for_approval_is_an_agent_error(harness):
    paused = Answer(insight="", chart=None, sql="SELECT 1", ok=True, pending_approval={"sql": "SELECT 1"})
    rows, _ = harness(lambda q, approve: paused)
    assert rows[0]["status"] == "agent_error" and "approval" in rows[0]["error"]


def test_exception_in_ask_is_an_agent_error(harness):
    def boom(q, approve):
        raise RuntimeError("no API key")

    rows, _ = harness(boom)
    assert rows[0]["status"] == "agent_error" and "no API key" in rows[0]["error"]


def test_good_answer_is_scored(harness):
    rows, executed = harness(lambda q, approve: Answer(insight="", chart=None, sql="SELECT 1", ok=True))
    assert {r["status"] for r in rows} == {"ok"} and all(r["ex_set"] for r in rows)
    assert executed == ["SELECT 1"] * 4


def test_summary_counts_agent_errors_apart_from_sql_errors(harness):
    answers = iter(
        [
            failed(),  # agent_error
            Answer(insight="", chart=None, sql="", ok=True),  # no_sql
            Answer(insight="", chart=None, sql="SELECT 1", ok=True),  # scored, correct
            Answer(insight="", chart=None, sql="SELECT 1", ok=True),
        ]
    )
    rows, _ = harness(lambda q, approve: next(answers))
    rows[3] = {**rows[3], "status": "pred_error", "ex_set": False}  # as if its SQL had failed to run
    summary = run_bird.summarize_run(SPEC, rows)
    assert summary["agent_errors"] == 2 and summary["sql_errors"] == 1
    assert summary["ex_set"] == 0.25
    md = run_bird.markdown([summary], {"timestamp": "t", "questions": 4, "subset_seed": 42, "repeats": 1})
    assert "| Agent errors | SQL errors |" in md and "| 2.00 | 1.00 |" in md


def test_setup_warning_only_above_half(harness):
    rows, _ = harness(lambda q, approve: failed())
    warnings = run_bird.setup_warnings([run_bird.summarize_run(SPEC, rows)])
    assert len(warnings) == 1 and "LLM setup" in warnings[0]
    ok = Answer(insight="", chart=None, sql="SELECT 1", ok=True)
    rows, _ = harness(lambda q, approve: ok)
    assert run_bird.setup_warnings([run_bird.summarize_run(SPEC, rows)]) == []
