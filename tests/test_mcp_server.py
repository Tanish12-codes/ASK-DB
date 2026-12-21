"""Tests for the MCP database tools.

The database is replaced by a fake ``_fetch`` so these run anywhere. The
important property is checked first: nothing the guard rejects ever reaches
the database.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import decimal
import uuid

import pytest

from askdb import mcp_server as srv
from askdb.config import Settings


class FakeDB:
    """Records every statement and returns canned (columns, rows)."""

    def __init__(self, columns=None, rows=None, tables=("orders", "customers"), error=None):
        self.columns = columns or []
        self.rows = rows or []
        self.tables = list(tables)
        self.error = error
        self.calls: list[tuple[str, tuple | None]] = []

    def __call__(self, sql, params=None):
        self.calls.append((sql, params))
        if "information_schema.tables" in sql:
            return ["table_name"], [(t,) for t in self.tables]
        if self.error:
            raise self.error
        return self.columns, self.rows


@pytest.fixture
def settings(monkeypatch):
    s = Settings(database_url="postgresql://askdb_ro:secret@db:5432/olist", row_limit=3)
    monkeypatch.setattr(srv, "get_settings", lambda: s)
    return s


@pytest.fixture
def db(monkeypatch, settings):
    fake = FakeDB(columns=["id"], rows=[(1,), (2,)])
    monkeypatch.setattr(srv, "_fetch", fake)
    return fake


# --- run_sql ----------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "SELECT 1; DELETE FROM orders",
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
        "SELECT pg_sleep(60)",
        "",
    ],
)
def test_guard_rejections_never_reach_the_database(db, sql):
    res = srv.run_sql(sql)
    assert res["error"].startswith("blocked by SQL guard:")
    assert res["rows"] == [] and res["row_count"] == 0
    assert db.calls == []


def test_runs_the_guards_normalized_sql(db):
    srv.run_sql("select id from orders -- a comment")
    executed, params = db.calls[0]
    assert executed == "SELECT id FROM orders LIMIT 4"  # row_limit + 1, comment stripped
    assert params is None


def test_result_shape(db):
    res = srv.run_sql("SELECT id FROM orders")
    assert res == {"columns": ["id"], "rows": [[1], [2]], "row_count": 2, "truncated": False, "error": None}


def test_truncated_only_when_more_rows_exist(monkeypatch, settings):
    monkeypatch.setattr(srv, "_fetch", FakeDB(columns=["id"], rows=[(i,) for i in range(4)]))
    res = srv.run_sql("SELECT id FROM orders")
    assert res["truncated"] is True
    assert res["row_count"] == 3 and res["rows"] == [[0], [1], [2]]


def test_exactly_row_limit_rows_is_not_truncated(monkeypatch, settings):
    monkeypatch.setattr(srv, "_fetch", FakeDB(columns=["id"], rows=[(i,) for i in range(3)]))
    assert srv.run_sql("SELECT id FROM orders")["truncated"] is False


def test_db_errors_become_results_without_secrets(monkeypatch, settings):
    err = RuntimeError(f'column "nme" does not exist\nLINE 1: ... ({settings.database_url})')
    monkeypatch.setattr(srv, "_fetch", FakeDB(error=err))
    res = srv.run_sql("SELECT nme FROM orders")
    assert res["error"] == 'RuntimeError: column "nme" does not exist'
    assert "secret" not in res["error"]


def test_error_text_scrubs_database_url(settings):
    text = srv._error_text(RuntimeError(f"could not connect to {settings.database_url}"))
    assert "secret" not in text and "<DATABASE_URL>" in text


def test_values_are_made_json_friendly(monkeypatch, settings):
    u = uuid.uuid4()
    row = (
        decimal.Decimal("12.50"),
        dt.date(2018, 1, 2),
        dt.datetime(2018, 1, 2, 3, 4, 5),
        dt.timedelta(minutes=2),
        u,
        b"\x00\x01",
        None,
        True,
    )
    monkeypatch.setattr(srv, "_fetch", FakeDB(columns=list("abcdefgh"), rows=[row]))
    assert srv.run_sql("SELECT * FROM t")["rows"][0] == [
        12.5,
        "2018-01-02",
        "2018-01-02T03:04:05",
        120.0,
        str(u),
        "<2 bytes>",
        None,
        True,
    ]


# --- metadata tools ---------------------------------------------------------


def test_list_tables(db):
    assert srv.list_tables() == ["orders", "customers"]


def test_describe_table_passes_name_as_parameter(monkeypatch, settings):
    fake = FakeDB(
        columns=["name", "type", "nullable", "pk", "fk"],
        rows=[("order_id", "text", False, True, None), ("customer_id", "text", True, False, "customers.customer_id")],
    )
    monkeypatch.setattr(srv, "_fetch", fake)
    cols = srv.describe_table("orders")
    assert cols[1] == {
        "name": "customer_id",
        "type": "text",
        "nullable": True,
        "pk": False,
        "fk": "customers.customer_id",
    }
    assert fake.calls[0][1] == ("public", "orders")  # bound, never formatted into SQL


def test_describe_unknown_table(monkeypatch, settings):
    monkeypatch.setattr(srv, "_fetch", FakeDB(rows=[]))
    with pytest.raises(ValueError, match="unknown table"):
        srv.describe_table("nope")


def test_sample_rows_goes_through_guard_with_clamped_n(db, monkeypatch):
    monkeypatch.setattr(srv, "get_settings", lambda: Settings(database_url="x", row_limit=1000))
    srv.sample_rows("orders", n=500)
    executed = db.calls[-1][0]
    assert executed == 'SELECT * FROM "public"."orders" LIMIT 20'


def test_sample_rows_minimum_one(db):
    srv.sample_rows("orders", n=0)
    assert db.calls[-1][0].endswith("LIMIT 1")


@pytest.mark.parametrize("name", ["nope", 'orders"; DROP TABLE orders; --', "pg_authid"])
def test_sample_rows_rejects_unknown_tables(db, name):
    res = srv.sample_rows(name)
    assert "unknown table" in res["error"]
    assert all("information_schema" in sql for sql, _ in db.calls)  # only the table lookup ran


def test_quote_ident_doubles_quotes():
    assert srv._quote_ident('we"ird') == '"we""ird"'


# --- make_chart -------------------------------------------------------------


def _trace_type(fig):
    return fig["data"][0]["type"]


def test_auto_bar_for_category_and_number():
    fig = srv.make_chart(["state", "orders"], [["SP", 40], ["RJ", 12], ["MG", 11]], title="Orders")
    assert _trace_type(fig) == "bar"
    assert fig["layout"]["title"]["text"] == "Orders"


def test_auto_line_for_dates():
    fig = srv.make_chart(["month", "n"], [["2018-01-01", 5], ["2018-02-01", 7], ["2018-03-01", 6]])
    assert _trace_type(fig) == "scatter" and fig["data"][0]["mode"] == "lines"


def test_auto_scatter_for_two_numbers():
    fig = srv.make_chart(["price", "freight"], [[10, 2], [20, 3], [30, 5]])
    assert _trace_type(fig) == "scatter" and fig["data"][0]["mode"] == "markers"


@pytest.mark.parametrize(
    ("columns", "rows"),
    [
        (["total"], [[42]]),  # single value
        (["a", "b"], [["x", "y"], ["z", "w"]]),  # no numeric column
        (["a", "b"], [["x", 1]]),  # single row
        ([], []),  # empty
    ],
)
def test_auto_table_when_no_chart_fits(columns, rows):
    assert _trace_type(srv.make_chart(columns, rows)) == "table"


def test_explicit_pie():
    fig = srv.make_chart(["type", "share"], [["credit", 70], ["boleto", 30]], kind="pie")
    assert _trace_type(fig) == "pie"


def test_explicit_kind_needs_two_columns():
    assert _trace_type(srv.make_chart(["total"], [[1], [2]], kind="bar")) == "table"


def test_unknown_kind():
    with pytest.raises(ValueError, match="kind must be one of"):
        srv.make_chart(["a", "b"], [["x", 1]], kind="radar")


# --- explain ----------------------------------------------------------------

LIMITED_PLAN = {
    "Node Type": "Limit",
    "Plan Rows": 1001,
    "Total Cost": 40.0,
    "Plans": [
        {
            "Node Type": "Hash Join",
            "Plan Rows": 9_000_000,
            "Total Cost": 250_000.0,
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "orders", "Plan Rows": 100_000, "Total Cost": 2_000.0}
            ],
        }
    ],
}


def test_summarize_plan_looks_under_the_guards_limit():
    assert srv.summarize_plan(LIMITED_PLAN) == (9_000_000.0, 250_000.0)


def test_summarize_plan_without_limit():
    assert srv.summarize_plan({"Node Type": "Seq Scan", "Plan Rows": 7, "Total Cost": 3.5}) == (7.0, 3.5)


def test_explain_runs_only_guard_normalized_sql(monkeypatch, settings):
    seen = []

    def fake_fetch(sql, params=None):
        seen.append(sql)
        return ["QUERY PLAN"], [([{"Plan": LIMITED_PLAN}],)]

    monkeypatch.setattr(srv, "_fetch", fake_fetch)
    res = srv.explain("select * from orders -- note")
    assert res == {"rows": 9_000_000.0, "total_cost": 250_000.0, "error": None, "join_fanout": 90.0}
    assert seen == ["EXPLAIN (FORMAT JSON) SELECT * FROM orders LIMIT 4"]


def test_explain_accepts_json_text(monkeypatch, settings):
    monkeypatch.setattr(srv, "_fetch", lambda sql, params=None: (["QUERY PLAN"], [('[{"Plan": {"Plan Rows": 2}}]',)]))
    assert srv.explain("SELECT 1")["rows"] == 2.0


def test_explain_blocked_never_touches_db(db):
    res = srv.explain("DELETE FROM orders")
    assert res["error"].startswith("blocked by SQL guard") and db.calls == []


def test_explain_db_error(monkeypatch, settings):
    monkeypatch.setattr(srv, "_fetch", FakeDB(error=RuntimeError('relation "nope" does not exist')))
    assert srv.explain("SELECT * FROM nope")["error"].startswith("RuntimeError: relation")


def test_plan_fanout():
    assert srv.plan_fanout(LIMITED_PLAN) == 90.0
    # no join -> no fan-out
    assert srv.plan_fanout({"Node Type": "Seq Scan", "Relation Name": "t", "Plan Rows": 5}) == 1.0
    # one-to-many join that doesn't exceed its biggest input
    ok_join = {
        "Node Type": "Hash Join",
        "Plan Rows": 1000,
        "Plans": [
            {"Node Type": "Seq Scan", "Relation Name": "order_items", "Plan Rows": 1000},
            {"Node Type": "Hash", "Plans": [{"Node Type": "Seq Scan", "Relation Name": "orders", "Plan Rows": 400}]},
        ],
    }
    assert srv.plan_fanout(ok_join) == 1.0


# --- MCP registration -------------------------------------------------------


def test_all_tools_registered_as_read_only():
    tools = {t.name: t for t in asyncio.run(srv.mcp.list_tools())}
    assert set(tools) == {"list_tables", "describe_table", "sample_rows", "run_sql", "make_chart", "explain"}
    # by_alias: the field is read_only_hint in mcp 2.x, readOnlyHint on the wire
    assert all(t.annotations.model_dump(by_alias=True)["readOnlyHint"] for t in tools.values())
    assert tools["run_sql"].model_dump(by_alias=True)["inputSchema"]["required"] == ["sql"]


def test_tools_use_configured_schema(monkeypatch):
    s = Settings(database_url="x", row_limit=1000, db_schema="california_schools")
    monkeypatch.setattr(srv, "get_settings", lambda: s)
    fake = FakeDB(columns=["id"], rows=[(1,)], tables=("frpm",))
    monkeypatch.setattr(srv, "_fetch", fake)
    assert srv.list_tables() == ["frpm"]
    assert fake.calls[0][1] == ("california_schools",)
    srv.sample_rows("frpm", 3)
    assert fake.calls[-1][0] == 'SELECT * FROM "california_schools"."frpm" LIMIT 3'
