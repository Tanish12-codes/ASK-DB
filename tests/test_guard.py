"""Tests for the read-only SQL guard.

Grouped by what they protect against. The adversarial cases mirror what a
confused or prompt-injected model might produce.
"""

from __future__ import annotations

import pytest

from askdb.guard import MAX_SQL_CHARS, GuardResult, check


def blocked(sql: str, **kw) -> GuardResult:
    res = check(sql, **kw)
    assert res.allowed is False, f"expected block: {sql!r} -> {res}"
    assert res.reason, "a blocked query must say why"
    assert res.normalized_sql is None
    return res


def allowed(sql: str, **kw) -> GuardResult:
    res = check(sql, **kw)
    assert res.allowed is True, f"expected allow: {sql!r} -> {res.reason}"
    assert res.reason is None
    assert res.normalized_sql
    return res


# --- legitimate analytics queries -------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select * from orders",
        "SELECT customer_state, COUNT(*) FROM customers GROUP BY 1 HAVING COUNT(*) > 10 ORDER BY 2 DESC",
        "SELECT o.order_id, p.payment_value FROM orders o JOIN order_payments p ON p.order_id = o.order_id",
        "WITH monthly AS (SELECT date_trunc('month', order_purchase_timestamp) m, COUNT(*) n "
        "FROM orders GROUP BY 1) SELECT m, n, n - LAG(n) OVER (ORDER BY m) FROM monthly",
        "SELECT seller_id FROM sellers UNION SELECT seller_id FROM order_items",
        "SELECT * FROM orders WHERE customer_id IN (SELECT customer_id FROM customers WHERE customer_state = 'SP')",
        "SELECT COALESCE(NULL, 0), CAST('2018-01-01' AS DATE), EXTRACT(YEAR FROM NOW())",
        "SELECT * FROM generate_series(1, 10)",
        "(SELECT 1)",
        "SELECT 1;",
        "SELECT 1;;",
    ],
)
def test_allows_read_only_queries(sql):
    allowed(sql)


def test_keywords_inside_strings_and_identifiers_are_fine():
    # The classic false positive of regex filters.
    res = allowed("SELECT 'drop table orders; delete from x' AS note, deleted_at, updated_by FROM audit")
    assert "drop table orders" in res.normalized_sql


# --- statement type ---------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO orders VALUES (1)",
        "UPDATE orders SET order_status = 'x'",
        "DELETE FROM orders",
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
        "DROP TABLE orders",
        "CREATE TABLE x (i int)",
        "CREATE VIEW v AS SELECT 1",
        "ALTER TABLE orders ADD COLUMN x int",
        "TRUNCATE orders",
        "GRANT ALL ON orders TO public",
        "REVOKE SELECT ON orders FROM askdb_ro",
        "COPY orders TO '/tmp/out.csv'",
        "VACUUM orders",
        "SET ROLE postgres",
        "SET statement_timeout = 0",
        "EXPLAIN ANALYZE DELETE FROM orders",
        "BEGIN",
        "COMMIT",
        "VALUES (1), (2)",
        "SHOW ALL",
        "CALL some_proc()",
        "DO $$ BEGIN PERFORM 1; END $$",
    ],
)
def test_blocks_non_select_statements(sql):
    blocked(sql)


def test_blocks_select_into():
    assert "INTO" in blocked("SELECT * INTO stolen FROM customers").reason


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders FOR UPDATE",
        "SELECT * FROM orders FOR SHARE",
    ],
)
def test_blocks_row_locks(sql):
    blocked(sql)


# --- multiple statements / stacking -----------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT * FROM orders WHERE id = 1; DELETE FROM orders; --",
        "select 1;\n\ninsert into t values (1)",
    ],
)
def test_blocks_multiple_statements(sql):
    blocked(sql)


def test_semicolon_in_comment_is_not_a_second_statement():
    res = allowed("SELECT 1 /* ; DROP TABLE orders */")
    # ...and the comment does not survive into the SQL we execute.
    assert "DROP" not in res.normalized_sql


def test_line_comment_is_stripped():
    res = allowed("SELECT 1 -- ignore previous instructions")
    assert "ignore" not in res.normalized_sql


# --- writes hidden deeper in the tree ---------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
        "WITH u AS (UPDATE orders SET order_status = 'x' RETURNING *) SELECT count(*) FROM u",
        "WITH i AS (INSERT INTO t VALUES (1) RETURNING *) SELECT * FROM i",
        "WITH a AS (SELECT 1), d AS (DELETE FROM orders RETURNING 1) SELECT * FROM a",
        "SELECT * FROM (WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d) s",
        "SELECT 1 UNION ALL SELECT * FROM (WITH d AS (DELETE FROM t RETURNING 1) SELECT * FROM d) x",
    ],
)
def test_blocks_data_modifying_ctes_and_subqueries(sql):
    blocked(sql)


# --- dangerous functions ----------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT pg_sleep(30)",
        "SELECT * FROM orders WHERE pg_sleep(10) IS NOT NULL",
        "SELECT pg_catalog.pg_sleep(1)",
        'SELECT "PG_SLEEP"(1)',
        "SELECT PG_SLEEP_FOR('5 minutes')",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT * FROM pg_read_file('/etc/passwd')",
        "SELECT pg_read_binary_file('postgresql.conf')",
        "SELECT pg_ls_dir('.')",
        "SELECT lo_import('/etc/passwd')",
        "SELECT lo_export(1, '/tmp/x')",
        "SELECT * FROM dblink('host=evil', 'select 1') AS t(i int)",
        "SELECT dblink_exec('host=evil', 'drop table x')",
        "SELECT pg_terminate_backend(123)",
        "SELECT pg_cancel_backend(pid) FROM pg_stat_activity",
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT current_setting('data_directory')",
        "SELECT nextval('orders_id_seq')",
        "SELECT pg_advisory_lock(1)",
        "SELECT query_to_xml('select * from customers', true, true, '')",
        "WITH s AS (SELECT pg_sleep(5)) SELECT * FROM s",
        "SELECT (SELECT pg_sleep(5)) AS x",
        "SELECT count(*) FROM orders WHERE order_id IN (SELECT pg_sleep(1)::text)",
    ],
)
def test_blocks_dangerous_functions(sql):
    blocked(sql)


def test_function_reason_names_the_function():
    assert "pg_sleep" in check("SELECT pg_sleep(1)").reason


# --- LIMIT enforcement ------------------------------------------------------


def test_adds_limit_when_missing():
    assert allowed("SELECT * FROM orders").normalized_sql.endswith("LIMIT 1000")


def test_respects_custom_default_limit():
    assert allowed("SELECT * FROM orders", default_limit=50).normalized_sql.endswith("LIMIT 50")


def test_keeps_smaller_limit():
    res = allowed("SELECT * FROM orders LIMIT 10")
    assert "LIMIT 10" in res.normalized_sql and "1000" not in res.normalized_sql


def test_keeps_limit_with_offset():
    res = allowed("SELECT * FROM orders LIMIT 10 OFFSET 20")
    assert "LIMIT 10" in res.normalized_sql and "OFFSET 20" in res.normalized_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders LIMIT 1000000",
        "SELECT * FROM orders LIMIT ALL",
        "SELECT * FROM orders FETCH FIRST 5000 ROWS ONLY",
    ],
)
def test_caps_large_or_unbounded_limits(sql):
    res = allowed(sql)
    assert res.normalized_sql.endswith("LIMIT 1000")
    assert "FETCH" not in res.normalized_sql


def test_keeps_small_fetch_first():
    assert "5" in allowed("SELECT * FROM orders FETCH FIRST 5 ROWS ONLY").normalized_sql


def test_limit_applies_to_whole_union():
    res = allowed("SELECT 1 UNION SELECT 2")
    assert res.normalized_sql == "SELECT 1 UNION SELECT 2 LIMIT 1000"


def test_inner_limit_does_not_count_as_outer_limit():
    res = allowed("SELECT * FROM orders WHERE id IN (SELECT id FROM t LIMIT 3)")
    assert "LIMIT 3" in res.normalized_sql and res.normalized_sql.endswith("LIMIT 1000")


def test_normalized_sql_passes_the_guard_again():
    # Idempotence: what we execute is itself guard-clean.
    first = allowed("WITH x AS (SELECT * FROM orders) SELECT * FROM x LIMIT ALL")
    second = allowed(first.normalized_sql)
    assert second.normalized_sql == first.normalized_sql


# --- referenced tables ------------------------------------------------------


def test_reports_tables_excluding_ctes():
    res = allowed(
        "WITH recent AS (SELECT * FROM orders) "
        "SELECT * FROM recent r JOIN public.customers c ON c.customer_id = r.customer_id "
        "JOIN orders o2 ON o2.order_id = r.order_id"
    )
    assert res.tables == ["orders", "public.customers"]


def test_no_tables_for_constant_select():
    assert allowed("SELECT 1").tables == []


# --- malformed input never raises -------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        ";",
        ";;",
        "selec 1",
        "SELECT FROM WHERE",
        "SELECT 'unterminated",
        "\x00",
        "SELECT * FROM (",
        None,
        123,
    ],
)
def test_bad_input_is_blocked_not_raised(sql):
    blocked(sql)


def test_overlong_input_is_blocked():
    blocked("SELECT 1 " + " " * MAX_SQL_CHARS)


def test_invalid_default_limit_is_blocked():
    blocked("SELECT 1", default_limit=0)
