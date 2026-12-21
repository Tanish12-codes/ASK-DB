"""Live checks of the MCP tools against a real Postgres.

Skipped unless ASKDB_LIVE_DATABASE_URL points at the read-only role of a
database that has the Olist tables loaded (``orders``, ``customers``), e.g.:

    ASKDB_LIVE_DATABASE_URL=postgresql://askdb_ro:...@localhost:5432/olist pytest tests/test_mcp_live.py

These verify what the unit tests cannot: the catalog queries, the connection
options, and that the database itself refuses writes even without the guard.
"""

from __future__ import annotations

import os

import pytest

from askdb import mcp_server as srv
from askdb.config import Settings

LIVE_URL = os.getenv("ASKDB_LIVE_DATABASE_URL")
pytestmark = pytest.mark.skipif(not LIVE_URL, reason="ASKDB_LIVE_DATABASE_URL not set")


@pytest.fixture(autouse=True)
def live_settings(monkeypatch):
    s = Settings(database_url=LIVE_URL or "", row_limit=5, statement_timeout_ms=2000)
    monkeypatch.setattr(srv, "get_settings", lambda: s)
    return s


def test_metadata_tools():
    assert {"orders", "customers"} <= set(srv.list_tables())
    cols = {c["name"]: c for c in srv.describe_table("orders")}
    assert cols["order_id"]["pk"] is True
    assert cols["customer_id"]["fk"] == "customers.customer_id"


def test_run_sql_truncates_at_row_limit():
    res = srv.run_sql("SELECT * FROM orders")
    assert res["error"] is None
    assert res["row_count"] == 5 and res["truncated"] is True


def test_db_errors_are_returned():
    assert srv.run_sql("SELECT no_such_column FROM orders")["error"].startswith("UndefinedColumn")


def test_statement_timeout_cancels_runaway_query():
    res = srv.run_sql("SELECT count(*) FROM orders a, orders b, orders c")
    assert res["error"].startswith("QueryCanceled")


def test_connection_is_read_only_even_without_the_guard():
    # Deliberately bypasses run_sql: the database must refuse on its own.
    with pytest.raises(Exception, match="read-only transaction"):
        srv._fetch("CREATE TABLE should_not_exist (i int)")
    with srv._connect() as conn, conn.cursor() as cur:
        cur.execute("SHOW statement_timeout")
        assert cur.fetchone()[0] == "2s"


def test_explain_sees_past_the_guards_limit():
    small = srv.explain("SELECT * FROM orders WHERE order_id = 'x'")
    huge = srv.explain("SELECT count(*) FROM orders a, orders b")
    assert small["error"] is None and huge["error"] is None
    # The cross join is estimated at rows(orders)^2 even though the query
    # returns one row under the guard's LIMIT.
    assert huge["rows"] > 1000 * max(small["rows"], 1)
    assert huge["total_cost"] > small["total_cost"]


def test_explain_reports_db_errors():
    assert srv.explain("SELECT * FROM no_such_table")["error"].startswith("UndefinedTable")


def test_search_path_is_the_configured_schema():
    with srv._connect() as conn, conn.cursor() as cur:
        cur.execute("SHOW search_path")
        assert cur.fetchone()[0] == "public"


def test_join_fanout_flags_bad_joins_only():
    good = srv.explain(
        "SELECT c.customer_state, count(*) FROM orders o JOIN customers c USING (customer_id) GROUP BY 1"
    )
    # Wrong join condition: every order joins every customer in one state.
    bad = srv.explain("SELECT count(*) FROM orders o JOIN customers c ON c.customer_state = 'SP'")
    cross = srv.explain("SELECT count(*) FROM orders a, orders b")
    assert good["join_fanout"] <= 1.5
    assert bad["join_fanout"] > 10
    assert cross["join_fanout"] > 100
