"""Agent tests (mocked LLM + DB).

The LLM is a script: each step (planner, sql_writer, answer) pops its next
reply from a queue. The database tools are fakes that record calls, so the
tests can check not just the answer but what ran and how often.
"""

from __future__ import annotations

from collections import deque

import pytest

from askdb import agent, prompts, tracing
from askdb import mcp_server as db
from askdb.config import Settings
from askdb.llm import LLMError, LLMResponse, ToolCall

SQL_A = "SELECT customer_state, count(*) AS n FROM customers GROUP BY 1"
SQL_B = "SELECT customer_state, count(*) AS n FROM customers GROUP BY 1 ORDER BY 2 DESC"


def ok_result(rows=None, columns=("state", "n")):
    rows = [["SP", 40], ["RJ", 12]] if rows is None else rows
    return {"columns": list(columns), "rows": rows, "row_count": len(rows), "truncated": False, "error": None}


def err_result(msg):
    return {"columns": [], "rows": [], "row_count": 0, "truncated": False, "error": msg}


class ScriptedLLM:
    """Replies per step, chosen by the system prompt the agent sends."""

    def __init__(self, planner=None, sql_writer=None, answer=None):
        self.queues = {
            prompts.PLANNER_SYSTEM: deque(
                planner or [LLMResponse(text="PLAN: count by state\nSCHEMA NOTES: customers")]
            ),
            prompts.SQL_WRITER_SYSTEM: deque(sql_writer or [f"```sql\n{SQL_A}\n```"]),
            prompts.ANSWER_SYSTEM: deque(answer or ["SP has the most customers (40)."]),
        }
        self.calls = []

    def __call__(self, messages, *, tools=None, system=None, temperature=0.0):
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        queue = self.queues[system]
        reply = queue.popleft() if len(queue) > 1 else queue[0]  # last reply repeats
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            reply = LLMResponse(text=reply)
        return LLMResponse(
            text=reply.text,
            tool_calls=reply.tool_calls,
            input_tokens=10,
            output_tokens=5,
            cost_inr=0.25,
            latency_ms=1.0,
            model="fake",
            provider="fake",
            priced=True,
        )

    def calls_for(self, system):
        return [c for c in self.calls if c["system"] == system]


class FakeDB:
    def __init__(self, results=None, explains=None):
        self.results = deque(results or [ok_result()])
        self.explains = deque(explains or [{"rows": 10.0, "total_cost": 5.0, "error": None}])
        self.run_calls: list[str] = []
        self.explain_calls: list[str] = []
        self.tool_calls: list[tuple] = []

    def run_sql(self, sql):
        self.run_calls.append(sql)
        return self.results.popleft() if len(self.results) > 1 else self.results[0]

    def explain(self, sql):
        self.explain_calls.append(sql)
        return self.explains.popleft() if len(self.explains) > 1 else self.explains[0]

    def describe_table(self, table):
        self.tool_calls.append(("describe_table", table))
        return [{"name": "customer_state", "type": "text", "nullable": False, "pk": False, "fk": None}]

    def sample_rows(self, table, n=5):
        self.tool_calls.append(("sample_rows", table, n))
        return ok_result()


@pytest.fixture
def settings(monkeypatch, tmp_path):
    s = Settings(max_retries=3, approval_row_estimate=1_000_000, approval_cost_threshold=100_000.0)
    monkeypatch.setattr(agent, "get_settings", lambda: s)
    monkeypatch.setattr(tracing, "_trace_dir", lambda: tmp_path / "traces")
    agent._graph = None  # fresh graph + checkpointer per test
    return s


@pytest.fixture
def fake_db(monkeypatch, settings):
    fake = FakeDB()
    monkeypatch.setattr(db, "list_tables", lambda: ["customers", "orders"])
    for name in ("run_sql", "explain", "describe_table", "sample_rows"):
        monkeypatch.setattr(db, name, getattr(fake, name))
    monkeypatch.setattr(db, "make_chart", lambda columns, rows, kind="auto", title="": {"data": [{"type": "bar"}]})
    return fake


def use_llm(monkeypatch, **script):
    fake = ScriptedLLM(**script)
    monkeypatch.setattr(agent.llm, "chat", fake)
    return fake


def step_names(answer):
    return [s["step"] for s in answer.steps]


# --- happy path -------------------------------------------------------------


def test_happy_path(monkeypatch, fake_db):
    fake_llm = use_llm(monkeypatch)
    ans = agent.ask("Which state has the most customers?")

    assert ans.ok is True
    assert ans.sql == SQL_A
    assert ans.insight == "SP has the most customers (40)."
    assert ans.chart == {"data": [{"type": "bar"}]}
    assert step_names(ans) == ["planner", "sql_writer", "estimate", "executor", "verifier", "answer"]
    assert fake_db.run_calls == [SQL_A]
    # 3 LLM calls x (10 in, 5 out, 0.25 INR), summed from the trace file
    assert ans.cost["input_tokens"] == 30 and ans.cost["output_tokens"] == 15
    assert ans.cost["inr"] == pytest.approx(0.75)
    assert ans.cost["priced"] is True
    assert ans.run_id and ans.pending_approval is None
    assert len(fake_llm.calls) == 3


def test_planner_gets_table_list_and_runs_tools(monkeypatch, fake_db):
    fake_llm = use_llm(
        monkeypatch,
        planner=[
            LLMResponse(text="", tool_calls=[ToolCall("describe_table", {"table": "customers"}, "t1")]),
            LLMResponse(text="", tool_calls=[ToolCall("sample_rows", {"table": "customers", "n": 3}, "t2")]),
            "PLAN: group customers by state\nSCHEMA NOTES: customers.customer_state",
        ],
    )
    ans = agent.ask("Customers per state?")
    assert ans.ok
    assert fake_db.tool_calls == [("describe_table", "customers"), ("sample_rows", "customers", 3)]

    planner_calls = fake_llm.calls_for(prompts.PLANNER_SYSTEM)
    assert "customers, orders" in planner_calls[0]["messages"][0]["content"]
    last = planner_calls[-1]["messages"]
    assert last[-1]["role"] == "tool" and last[-1]["tool_call_id"] == "t2"
    # the plan reaches the SQL writer
    writer_prompt = fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)[0]["messages"][0]["content"]
    assert "group customers by state" in writer_prompt and "customers.customer_state" in writer_prompt


def test_tool_rounds_are_capped(monkeypatch, fake_db):
    loop = LLMResponse(text="", tool_calls=[ToolCall("describe_table", {"table": "customers"}, "t")])
    fake_llm = use_llm(monkeypatch, planner=[loop])  # would call tools forever
    agent.ask("q")
    planner_calls = fake_llm.calls_for(prompts.PLANNER_SYSTEM)
    assert len(planner_calls) == agent.PLANNER_TOOL_ROUNDS + 1
    assert "Stop using tools" in planner_calls[-1]["messages"][-1]["content"]


def test_bad_tool_call_is_reported_to_the_model(monkeypatch, fake_db):
    fake_llm = use_llm(
        monkeypatch,
        planner=[LLMResponse(text="", tool_calls=[ToolCall("drop_everything", {}, "x")]), "PLAN: p"],
    )
    agent.ask("q")
    tool_msg = fake_llm.calls_for(prompts.PLANNER_SYSTEM)[1]["messages"][-1]
    assert "unknown tool" in tool_msg["content"]


def test_olist_notes_only_for_olist(monkeypatch, fake_db):
    assert "customer_unique_id" in prompts.planner_user("q", ["orders", "order_items", "customers", "products"])
    assert "customer_unique_id" not in prompts.planner_user("q", ["frpm", "schools"])


# --- self-correction --------------------------------------------------------


def test_retries_after_db_error_with_feedback(monkeypatch, fake_db):
    fake_db.results = deque([err_result('UndefinedColumn: column "stat" does not exist'), ok_result()])
    fake_llm = use_llm(monkeypatch, sql_writer=["```sql\nSELECT stat FROM customers\n```", f"```sql\n{SQL_A}\n```"])

    ans = agent.ask("q")
    assert ans.ok and ans.sql == SQL_A
    assert fake_db.run_calls == ["SELECT stat FROM customers", SQL_A]
    retry_prompt = fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)[1]["messages"][0]["content"]
    assert 'column "stat" does not exist' in retry_prompt
    assert step_names(ans).count("sql_writer") == 2


def test_gives_up_honestly_after_max_retries(monkeypatch, fake_db, settings):
    fake_db.results = deque([err_result("SyntaxError: nope")])
    use_llm(monkeypatch, sql_writer=["```sql\nSELEC 1\n```"])
    ans = agent.ask("q")
    assert ans.ok is False
    assert len(fake_db.run_calls) == settings.max_retries + 1
    assert "couldn't answer" in ans.insight and "SyntaxError: nope" in ans.insight
    assert ans.chart is None


def test_guard_block_is_fed_back(monkeypatch, settings):
    """Real explain/run_sql + real guard, fake database underneath."""
    executed = []

    def fake_fetch(sql, params=None):
        executed.append(sql)
        if sql.startswith("EXPLAIN"):
            return ["QUERY PLAN"], [([{"Plan": {"Node Type": "Seq Scan", "Plan Rows": 3, "Total Cost": 1.0}}],)]
        return ["state", "n"], [("SP", 40)]

    monkeypatch.setattr(db, "_fetch", fake_fetch)
    monkeypatch.setattr(db, "get_settings", lambda: settings)
    monkeypatch.setattr(db, "list_tables", lambda: ["customers"])
    monkeypatch.setattr(db, "make_chart", lambda *a, **k: None)
    fake_llm = use_llm(monkeypatch, sql_writer=["```sql\nDROP TABLE customers\n```", f"```sql\n{SQL_A}\n```"])

    ans = agent.ask("q")
    assert ans.ok
    assert not any("DROP" in sql for sql in executed)  # never reached the database
    retry_prompt = fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)[1]["messages"][0]["content"]
    assert "blocked by SQL guard" in retry_prompt


def test_empty_result_is_questioned_then_accepted_if_repeated(monkeypatch, fake_db):
    fake_db.results = deque([ok_result(rows=[])])
    fake_llm = use_llm(monkeypatch, sql_writer=[f"```sql\n{SQL_A}\n```"])  # same query both times
    ans = agent.ask("q")
    assert ans.ok is True
    assert len(fake_db.run_calls) == 2
    verdicts = [s["verdict"] for s in ans.steps if s["step"] == "verifier"]
    assert verdicts == ["retry", "ok"]
    # the caveat reaches the answer step
    answer_prompt = fake_llm.calls_for(prompts.ANSWER_SYSTEM)[0]["messages"][0]["content"]
    assert "no rows" in answer_prompt


def test_all_null_column_triggers_retry(monkeypatch, fake_db):
    fake_db.results = deque([ok_result(rows=[["SP", None], ["RJ", None]]), ok_result()])
    use_llm(monkeypatch, sql_writer=["```sql\nSELECT 1\n```", f"```sql\n{SQL_B}\n```"])
    ans = agent.ask("q")
    assert ans.ok and ans.sql == SQL_B


def test_suspicion_checks():
    assert agent.suspicion(ok_result()) is None
    assert "no rows" in agent.suspicion(ok_result(rows=[]))
    assert "NULL in every row" in agent.suspicion(ok_result(rows=[["SP", None]]))
    assert agent.suspicion(err_result("x")) is None


@pytest.mark.parametrize(
    ("text", "sql"),
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1"),
        ("Here you go:\n```SQL\nSELECT 2\n```\nDone.", "SELECT 2"),
        ("```\nSELECT 3\n```", "SELECT 3"),
        ("SELECT 4;", "SELECT 4"),
        ("", ""),
    ],
)
def test_extract_sql(text, sql):
    assert agent.extract_sql(text) == sql


# --- human approval ---------------------------------------------------------

BIG = {"rows": 50_000_000.0, "total_cost": 10.0, "error": None}
COSTLY = {"rows": 10.0, "total_cost": 2_000_000.0, "error": None}


@pytest.mark.parametrize("estimate", [BIG, COSTLY])
def test_expensive_query_pauses_for_approval(monkeypatch, fake_db, estimate):
    fake_db.explains = deque([estimate])
    use_llm(monkeypatch)
    ans = agent.ask("q")
    assert ans.ok is False
    assert ans.pending_approval is not None and ans.pending_approval["sql"] == SQL_A
    assert "needs your approval" in ans.insight
    assert fake_db.run_calls == []  # nothing ran yet


def test_resume_approved_runs_the_query(monkeypatch, fake_db):
    fake_db.explains = deque([BIG])
    use_llm(monkeypatch)
    paused = agent.ask("q")
    ans = agent.resume(paused.run_id, approved=True)
    assert ans.ok is True and ans.pending_approval is None
    assert fake_db.run_calls == [SQL_A]
    assert next(s for s in ans.steps if s["step"] == "approval")["approved"] is True


def test_resume_rejected_never_runs(monkeypatch, fake_db):
    fake_db.explains = deque([BIG])
    fake_llm = use_llm(monkeypatch)
    paused = agent.ask("q")
    ans = agent.resume(paused.run_id, approved=False)
    assert ans.ok is False
    assert fake_db.run_calls == []
    assert "wasn't approved" in ans.insight
    assert not fake_llm.calls_for(prompts.ANSWER_SYSTEM)  # no LLM spend on a refusal


def test_pre_approval_skips_the_pause(monkeypatch, fake_db):
    fake_db.explains = deque([BIG])
    use_llm(monkeypatch)
    ans = agent.ask("q", approve=True)
    assert ans.ok and fake_db.run_calls == [SQL_A]


def test_new_sql_after_approval_asks_again(monkeypatch, fake_db):
    fake_db.explains = deque([BIG])
    fake_db.results = deque([err_result("DivisionByZero: division by zero"), ok_result()])
    use_llm(monkeypatch, sql_writer=[f"```sql\n{SQL_A}\n```", f"```sql\n{SQL_B}\n```"])
    paused = agent.ask("q")
    second = agent.resume(paused.run_id, approved=True)
    # the retry wrote different SQL, which is expensive too: ask again
    assert second.pending_approval is not None and second.pending_approval["sql"] == SQL_B
    final = agent.resume(paused.run_id, approved=True)
    assert final.ok and fake_db.run_calls == [SQL_A, SQL_B]


def test_cheap_query_needs_no_approval(monkeypatch, fake_db):
    use_llm(monkeypatch)
    ans = agent.ask("q")
    assert ans.ok and "approval" not in step_names(ans)


# --- failures outside the SQL loop ------------------------------------------


def test_llm_outage_in_planner(monkeypatch, fake_db):
    use_llm(monkeypatch, planner=[LLMError("gemini call failed: 503")])
    ans = agent.ask("q")
    assert ans.ok is False
    assert "503" in ans.insight
    assert fake_db.run_calls == []


def test_schema_unreachable(monkeypatch, fake_db):
    def down():
        raise RuntimeError("DATABASE_URL is not set")

    monkeypatch.setattr(db, "list_tables", down)
    use_llm(monkeypatch)
    ans = agent.ask("q")
    assert ans.ok is False and "DATABASE_URL is not set" in ans.insight


def test_answer_llm_failure_keeps_the_result(monkeypatch, fake_db):
    use_llm(monkeypatch, answer=[LLMError("timeout")])
    ans = agent.ask("q")
    assert ans.ok is True
    assert "returned 2 row(s)" in ans.insight
    assert ans.chart is not None


def test_unpriced_llm_is_reported(monkeypatch, fake_db):
    fake = use_llm(monkeypatch)
    original = fake.__call__

    def unpriced(*a, **k):
        r = original(*a, **k)
        r.priced, r.cost_inr = False, 0.0
        return r

    monkeypatch.setattr(agent.llm, "chat", unpriced)
    assert agent.ask("q").cost["priced"] is False


def test_every_step_is_traced(monkeypatch, fake_db):
    use_llm(monkeypatch)
    ans = agent.ask("q")
    steps = {r["step"] for r in tracing.read(ans.run_id)}
    assert {"planner", "sql_writer", "executor", "verifier", "answer"} <= steps


# --- follow-ups: one EXPLAIN per query, join fan-out ------------------------


def test_resume_does_not_explain_again(monkeypatch, fake_db):
    fake_db.explains = deque([BIG])
    use_llm(monkeypatch)
    paused = agent.ask("q")
    assert fake_db.explain_calls == [SQL_A]
    agent.resume(paused.run_id, approved=True)
    assert fake_db.explain_calls == [SQL_A]  # the recorded estimate was reused
    assert fake_db.run_calls == [SQL_A]


def test_retry_gets_a_fresh_estimate(monkeypatch, fake_db):
    fake_db.results = deque([err_result("SyntaxError: x"), ok_result()])
    use_llm(monkeypatch, sql_writer=[f"```sql\n{SQL_A}\n```", f"```sql\n{SQL_B}\n```"])
    agent.ask("q")
    assert fake_db.explain_calls == [SQL_A, SQL_B]


def test_row_explosion_triggers_retry(monkeypatch, fake_db):
    fake_db.explains = deque(
        [
            {"rows": 10.0, "total_cost": 5.0, "error": None, "join_fanout": 2500.0},
            {"rows": 10.0, "total_cost": 5.0, "error": None, "join_fanout": 1.0},
        ]
    )
    fake_llm = use_llm(monkeypatch, sql_writer=[f"```sql\n{SQL_A}\n```", f"```sql\n{SQL_B}\n```"])
    ans = agent.ask("q")
    assert ans.ok and ans.sql == SQL_B
    retry_prompt = fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)[1]["messages"][0]["content"]
    assert "multiply rows about 2,500x" in retry_prompt


def test_kept_many_to_many_join_is_accepted_with_caveat(monkeypatch, fake_db):
    fake_db.explains = deque([{"rows": 10.0, "total_cost": 5.0, "error": None, "join_fanout": 50.0}])
    fake_llm = use_llm(monkeypatch)  # writer returns SQL_A both times
    ans = agent.ask("q")
    assert ans.ok
    answer_prompt = fake_llm.calls_for(prompts.ANSWER_SYSTEM)[0]["messages"][0]["content"]
    assert "multiply rows" in answer_prompt


def test_fanout_threshold():
    assert agent.suspicion(ok_result(), join_fanout=agent.MAX_JOIN_FANOUT) is None
    assert "multiply rows" in agent.suspicion(ok_result(), join_fanout=agent.MAX_JOIN_FANOUT + 1)


# --- chat UI fields ---------------------------------------------------------


def test_result_interpretation_and_follow_ups(monkeypatch, fake_db):
    use_llm(
        monkeypatch,
        planner=[LLMResponse(text="INTERPRETATION: Customers per state\nPLAN: 1. count\nSCHEMA NOTES: customers")],
        answer=['{"insight": "SP leads with 40.", "follow_ups": ["And by city?", "And by city?", "Over time?"]}'],
    )
    ans = agent.ask("Customers by state?")
    assert ans.ok and ans.insight == "SP leads with 40."
    assert ans.interpretation == "Customers per state"
    assert ans.follow_ups == ["And by city?", "Over time?"]
    assert ans.result == ok_result()
    assert fake_db.run_calls == [SQL_A]  # result reused, no second query


@pytest.mark.parametrize("reply", ["Plain text answer.", '{"follow_ups": ["x"]}', "[1, 2]", '{"insight": ""}'])
def test_answer_parse_fails_soft(reply):
    assert agent.parse_answer(reply) == (reply, [])


def test_answer_parse_strips_code_fence():
    assert agent.parse_answer('```json\n{"insight": "Hi", "follow_ups": ["a?"]}\n```') == ("Hi", ["a?"])


def test_clarify_runs_no_sql(monkeypatch, fake_db):
    fake_llm = use_llm(monkeypatch, planner=[LLMResponse(text="CLARIFY: Best by revenue or by orders?")])
    ans = agent.ask("Best products?")
    assert ans.ok is False
    assert ans.clarification == "Best by revenue or by orders?"
    assert ans.insight == "Best by revenue or by orders?"
    assert ans.sql == "" and ans.result is None and ans.follow_ups == []
    assert fake_db.run_calls == [] and fake_db.explain_calls == []
    assert not fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)


def test_cannot_answer_runs_no_sql(monkeypatch, fake_db):
    use_llm(
        monkeypatch,
        planner=[
            LLMResponse(text="CANNOT ANSWER: There is no weather data.\nTRY:\n- Orders per month?\n- Orders by state?")
        ],
    )
    ans = agent.ask("Does rain affect sales?")
    assert ans.ok is False and ans.clarification is None
    assert ans.rephrasings == ["Orders per month?", "Orders by state?"]
    assert "no weather data" in ans.insight
    assert fake_db.run_calls == [] and fake_db.explain_calls == []


def test_history_is_capped_and_never_carries_rows(monkeypatch, fake_db):
    fake_llm = use_llm(monkeypatch)
    history = [
        {"question": f"q{i}", "sql": "SELECT 1", "insight": f"a{i}", "rows": [["SECRET_ROW"]]} for i in range(10)
    ]
    agent.ask("now only for 2018", history=history)
    planner_prompt = fake_llm.calls_for(prompts.PLANNER_SYSTEM)[0]["messages"][0]["content"]
    writer_prompt = fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)[0]["messages"][0]["content"]
    for text in (planner_prompt, writer_prompt):
        assert "q9" in text and "q6" in text and "q5" not in text
        assert "SECRET_ROW" not in text


def test_history_does_not_bypass_approval(monkeypatch, fake_db):
    fake_db.explains = deque([BIG])
    use_llm(monkeypatch)
    ans = agent.ask("and for all years?", history=[{"question": "q", "sql": SQL_A, "insight": "ok"}])
    assert ans.pending_approval is not None and fake_db.run_calls == []


def test_feedback_is_a_trace_step():
    assert "feedback" in tracing.Step.__args__


def test_text_vs_integer_error_reaches_writer_with_hint(monkeypatch, fake_db):
    err = "UndefinedFunction: operator does not exist: text = integer\nHINT: No operator matches"
    fake_db.results = deque([err_result(err), ok_result()])
    fake_llm = use_llm(monkeypatch, sql_writer=[f"```sql\n{SQL_A}\n```", f"```sql\n{SQL_B}\n```"])
    ans = agent.ask("q")
    assert ans.ok
    retry_prompt = fake_llm.calls_for(prompts.SQL_WRITER_SYSTEM)[1]["messages"][0]["content"]
    assert "operator does not exist: text = integer" in retry_prompt  # raw error, verbatim
    assert "quote the literal" in retry_prompt


@pytest.mark.parametrize(
    ("problem", "hint"),
    [
        ("operator does not exist: character varying = integer", "quote the literal"),
        ("function sum(boolean) does not exist", "FILTER"),
        ('column "x" must appear in the GROUP BY clause', "GROUP BY"),
        ("relation does not exist", None),
        (None, None),
    ],
)
def test_error_hint(problem, hint):
    got = prompts.error_hint(problem)
    assert (got is None) if hint is None else (hint in got)


def test_writer_prompt_mentions_text_codes():
    assert "quoted literal" in prompts.SQL_WRITER_SYSTEM


def test_writer_prompt_has_answer_shape_rules():
    text = prompts.SQL_WRITER_SYSTEM
    assert "exactly the columns the question asks for" in text
    assert "LIMIT only when" in text
