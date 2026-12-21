"""Tests for JSONL tracing."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from decimal import Decimal

import pytest

from askdb import tracing
from askdb.tracing import make_record, read, record, summarize


@pytest.fixture(autouse=True)
def trace_dir(tmp_path, monkeypatch):
    d = tmp_path / "traces"
    monkeypatch.setattr(tracing, "_trace_dir", lambda: d)
    return d


@pytest.fixture
def run_id():
    return str(uuid.uuid4())


def test_record_appends_one_json_line_per_call(trace_dir, run_id):
    record(make_record(run_id, "planner", provider="gemini", model="g", input_tokens=10, output_tokens=3))
    record(make_record(run_id, "executor", detail={"sql": "SELECT 1", "row_count": 1}))
    lines = (trace_dir / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["step"] == "planner" and first["input_tokens"] == 10
    assert json.loads(lines[1])["detail"] == {"sql": "SELECT 1", "row_count": 1}


def test_make_record_fills_every_field(run_id):
    rec = make_record(run_id, "verifier")
    assert set(rec) == set(tracing.TraceRecord.__annotations__)
    assert rec["ok"] is True and rec["detail"] == {} and rec["provider"] is None
    # ISO-8601 with an explicit UTC offset
    assert datetime.fromisoformat(rec["ts"]).utcoffset().total_seconds() == 0


def test_non_json_values_and_unicode_survive(run_id):
    record(make_record(run_id, "executor", detail={"total": Decimal("12.50"), "city": "São Paulo"}))
    assert read(run_id)[0]["detail"] == {"total": "12.50", "city": "São Paulo"}


def test_oversized_detail_is_truncated_but_accounting_kept(run_id):
    big = {"rows": [["x" * 100] for _ in range(2000)], "sql": "SELECT"}
    record(make_record(run_id, "executor", cost_inr=1.5, detail=big))
    rec = read(run_id)[0]
    assert rec["detail"] == {"_truncated": True, "keys": ["rows", "sql"]}
    assert rec["cost_inr"] == 1.5


@pytest.mark.parametrize("bad", ["../../etc/passwd", "a/b", "", "x" * 65, "run id", None])
def test_unsafe_run_ids_are_rejected(bad):
    with pytest.raises(ValueError):
        record(make_record(bad, "planner"))
    with pytest.raises(ValueError):
        summarize(bad)


def test_write_failure_does_not_raise(monkeypatch, tmp_path, run_id, caplog):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file in the way")
    monkeypatch.setattr(tracing, "_trace_dir", lambda: blocker)
    record(make_record(run_id, "planner"))  # must not raise
    assert "could not write trace" in caplog.text


def test_summarize_totals_and_per_step(run_id):
    record(make_record(run_id, "planner", input_tokens=100, output_tokens=20, cost_inr=0.1, latency_ms=200))
    record(make_record(run_id, "sql_writer", input_tokens=50, output_tokens=10, cost_inr=0.2, latency_ms=100))
    record(make_record(run_id, "executor", ok=False, error="syntax error", latency_ms=5))
    record(make_record(run_id, "sql_writer", attempt=1, input_tokens=60, output_tokens=12, cost_inr=0.2))
    record(make_record(run_id, "executor", attempt=1, latency_ms=7.25))

    s = summarize(run_id)
    assert s["steps"] == 5
    assert (s["input_tokens"], s["output_tokens"]) == (210, 42)
    assert s["cost_inr"] == 0.5  # rounded, no float noise
    assert s["latency_ms"] == 312.2
    assert s["errors"] == 1
    assert s["attempts"] == 2
    assert s["by_step"]["sql_writer"]["count"] == 2
    assert s["by_step"]["sql_writer"]["input_tokens"] == 110
    assert s["by_step"]["executor"]["latency_ms"] == 12.2


def test_summarize_unknown_run_is_zeroes(run_id):
    s = summarize(run_id)
    assert {k: s[k] for k in ("input_tokens", "output_tokens", "cost_inr", "latency_ms", "steps")} == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_inr": 0.0,
        "latency_ms": 0.0,
        "steps": 0,
    }
    assert s["attempts"] == 0 and s["by_step"] == {}


def test_malformed_line_is_skipped(trace_dir, run_id, caplog):
    record(make_record(run_id, "planner", input_tokens=5))
    with (trace_dir / f"{run_id}.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"run_id": "cut short by a cra\n')
    record(make_record(run_id, "answer", input_tokens=7))
    assert summarize(run_id)["input_tokens"] == 12
    assert "malformed" in caplog.text


def test_runs_are_isolated():
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    record(make_record(a, "planner", input_tokens=1))
    record(make_record(b, "planner", input_tokens=2))
    assert summarize(a)["input_tokens"] == 1
    assert summarize(b)["input_tokens"] == 2


def test_concurrent_writes_do_not_interleave(run_id):
    def worker(i):
        for _ in range(50):
            record(make_record(run_id, "tool", detail={"worker": i, "pad": "y" * 500}))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    recs = read(run_id)
    assert len(recs) == 400  # every line parsed, none corrupted
