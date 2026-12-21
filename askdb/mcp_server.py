"""Custom MCP server (official `mcp` SDK) exposing the database tools.

The same functions serve two callers: MCP clients (over stdio, via
``python -m askdb.mcp_server``) and the agent, which imports and calls them
directly. The ``@mcp.tool()`` decorator registers a function and returns it
unchanged, so both paths run identical code.

Safety layers, outermost first:

1. ``run_sql`` sends every LLM-written query through ``guard.check`` and only
   ever executes the guard's ``normalized_sql``.
2. Each connection is opened read-only with a statement timeout, so a query
   that slips past the guard still cannot write or run forever.
3. The database role itself is read-only (set up with the Postgres stack).

The metadata tools (list_tables, describe_table) run fixed SQL written here,
with user input only ever passed as a bound parameter.
"""

from __future__ import annotations

import datetime as dt
import decimal
import uuid
from contextlib import contextmanager
from typing import Any, TypedDict

from askdb import guard
from askdb.config import get_settings

try:  # mcp >= 2 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
from mcp.types import ToolAnnotations


class QueryResult(TypedDict):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool  # True if the guard's LIMIT cut results off
    error: str | None  # DB or guard error message; None on success


mcp = _Server("askdb")

# Tells MCP clients these tools only read; they may skip confirmation prompts.
_READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

MAX_SAMPLE_ROWS = 20
CONNECT_TIMEOUT_S = 10
CHART_KINDS = ("auto", "bar", "line", "pie", "scatter", "table")


# --- database access --------------------------------------------------------


@contextmanager
def _connect():
    """A short-lived, read-only connection with the statement timeout applied.

    One connection per call keeps things simple and leak-free; queries here
    are few and slow compared to connection setup. ``options`` sets the
    timeout and read-only default at session start, so they are in force
    before the first statement runs.
    """
    import psycopg  # imported here so the module loads without a DB driver

    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")
    # search_path makes unqualified table names in LLM-written SQL resolve to
    # the configured schema. db_schema is validated in config (lower-case
    # identifier), so it is safe to place in the options string.
    options = (
        f"-c statement_timeout={settings.statement_timeout_ms} "
        f"-c default_transaction_read_only=on "
        f"-c search_path={settings.db_schema}"
    )
    conn = psycopg.connect(settings.database_url, connect_timeout=CONNECT_TIMEOUT_S, options=options)
    try:
        conn.read_only = True
        yield conn
    finally:
        conn.close()


def _fetch(sql: str, params: tuple | None = None) -> tuple[list[str], list[tuple]]:
    """Run one statement and return (column names, rows)."""
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        if cur.description is None:
            return [], []
        return [d.name for d in cur.description], cur.fetchall()


def _jsonable(value: Any) -> Any:
    """Convert DB values to JSON-friendly ones.

    Decimals become floats because the results feed charts and the LLM, where
    exact decimal precision is not needed; dates become ISO strings.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<{len(bytes(value))} bytes>"
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


def _error_text(exc: Exception) -> str:
    """A one-line error for the LLM to learn from, without connection secrets."""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    url = get_settings().database_url
    if url:
        text = text.replace(url, "<DATABASE_URL>")
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _error_result(message: str) -> QueryResult:
    return QueryResult(columns=[], rows=[], row_count=0, truncated=False, error=message)


# --- tools ------------------------------------------------------------------


@mcp.tool(annotations=_READ_ONLY)
def list_tables() -> list[str]:
    """Names of all tables visible to the read-only role (configured schema, default public)."""
    _, rows = _fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = %s AND table_type IN ('BASE TABLE', 'VIEW') "
        "ORDER BY table_name",
        (get_settings().db_schema,),
    )
    return [r[0] for r in rows]


# Columns with primary-key and foreign-key info, from the system catalogs.
# information_schema alone hides constraints on tables the role doesn't own.
_DESCRIBE_SQL = """
SELECT a.attname AS name,
       format_type(a.atttypid, a.atttypmod) AS type,
       NOT a.attnotnull AS nullable,
       EXISTS (
           SELECT 1 FROM pg_constraint c
           WHERE c.conrelid = a.attrelid AND c.contype = 'p' AND a.attnum = ANY (c.conkey)
       ) AS pk,
       (
           SELECT ft.relname || '.' || fa.attname
           FROM pg_constraint c
           JOIN pg_class ft ON ft.oid = c.confrelid
           JOIN pg_attribute fa ON fa.attrelid = c.confrelid
                AND fa.attnum = c.confkey[array_position(c.conkey, a.attnum)]
           WHERE c.conrelid = a.attrelid AND c.contype = 'f' AND a.attnum = ANY (c.conkey)
           LIMIT 1
       ) AS fk
FROM pg_attribute a
JOIN pg_class t ON t.oid = a.attrelid
JOIN pg_namespace n ON n.oid = t.relnamespace
WHERE n.nspname = %s AND t.relname = %s AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum
"""


@mcp.tool(annotations=_READ_ONLY)
def describe_table(table: str) -> list[dict[str, Any]]:
    """Columns of `table`: [{"name", "type", "nullable", "pk", "fk": "table.col" | None}]."""
    names, rows = _fetch(_DESCRIBE_SQL, (get_settings().db_schema, table))
    if not rows:
        raise ValueError(f"unknown table {table!r}; call list_tables to see what exists")
    return [dict(zip(names, r, strict=True)) for r in rows]


def _quote_ident(name: str) -> str:
    """Postgres identifier quoting: wrap in double quotes, double any inside."""
    return '"' + name.replace('"', '""') + '"'


@mcp.tool(annotations=_READ_ONLY)
def sample_rows(table: str, n: int = 5) -> QueryResult:
    """First `n` rows (n <= 20) of `table`, for grounding the LLM in real values."""
    if table not in list_tables():
        # Checking against the real table list (not just quoting) means the
        # name can never be anything but an existing table in the schema.
        return _error_result(f"unknown table {table!r}; call list_tables to see what exists")
    n = max(1, min(int(n), MAX_SAMPLE_ROWS))
    # Goes through run_sql, so the guard and limits apply here too.
    schema = _quote_ident(get_settings().db_schema)
    return run_sql(f"SELECT * FROM {schema}.{_quote_ident(table)} LIMIT {n}")


@mcp.tool(annotations=_READ_ONLY)
def run_sql(sql: str) -> QueryResult:
    """Run `sql` after guard.check(); never executes SQL the guard rejects.
    Uses the read-only connection with a statement timeout."""
    row_limit = get_settings().row_limit
    # Ask the guard for one row more than we return: if that extra row comes
    # back, the result really was cut off, and `truncated` is exact rather
    # than a guess from "row_count == limit".
    verdict = guard.check(sql, default_limit=row_limit + 1)
    if not verdict.allowed:
        return _error_result(f"blocked by SQL guard: {verdict.reason}")

    try:
        columns, rows = _fetch(verdict.normalized_sql)
    except Exception as exc:  # DB errors are data for the self-correction loop
        return _error_result(_error_text(exc))

    truncated = len(rows) > row_limit
    rows = rows[:row_limit]
    return QueryResult(
        columns=columns,
        rows=[[_jsonable(v) for v in r] for r in rows],
        row_count=len(rows),
        truncated=truncated,
        error=None,
    )


class ExplainResult(TypedDict):
    rows: float  # largest row estimate of any plan node
    total_cost: float  # planner's total cost of the work below the guard's LIMIT
    error: str | None
    join_fanout: float  # largest join estimate / largest table scan estimate (1.0 = no growth)


def _plan_nodes(node: dict) -> list[dict]:
    """Flatten an EXPLAIN (FORMAT JSON) plan tree into a list of nodes."""
    nodes = [node]
    for child in node.get("Plans", []):
        nodes.extend(_plan_nodes(child))
    return nodes


def summarize_plan(plan: dict) -> tuple[float, float]:
    """(rows, total_cost) used for the approval gate, from one plan tree.

    The guard puts a LIMIT on every query, so the top node is usually a Limit
    whose estimates are capped by it: a 50-million-row join under LIMIT 1001
    reports ~1001 rows and a fraction of its cost. To see the real size of
    the query, we take:

    - rows: the largest estimate of any node (catches huge joins and scans
      even when they are aggregated away before the top)
    - total_cost: the cost of the node under the outer Limit, i.e. the full
      work if the limit does not stop it early (sorts and aggregates must
      finish before the first row comes out, so this is often what runs)
    """
    rows = max(float(n.get("Plan Rows", 0)) for n in _plan_nodes(plan))
    costed = plan
    if plan.get("Node Type") == "Limit" and plan.get("Plans"):
        costed = plan["Plans"][0]
    return rows, float(costed.get("Total Cost", 0.0))


_JOIN_NODES = frozenset({"Nested Loop", "Hash Join", "Merge Join"})


def plan_fanout(plan: dict) -> float:
    """How much the joins multiply rows: largest join estimate divided by the
    largest table-scan estimate (1.0 when there are no joins).

    A correct join usually yields at most as many rows as its biggest input
    (orders -> order_items gives one row per item). A join that yields far
    more is typically a missing or wrong join condition, or a many-to-many
    join that counts things several times. Aggregates on top hide this from
    the result, but the plan still shows it.
    """
    nodes = _plan_nodes(plan)
    joins = [float(n.get("Plan Rows", 0)) for n in nodes if n.get("Node Type") in _JOIN_NODES]
    scans = [float(n.get("Plan Rows", 0)) for n in nodes if "Relation Name" in n]
    if not joins or not scans:
        return 1.0
    return max(joins) / max(max(scans), 1.0)


@mcp.tool(annotations=_READ_ONLY)
def explain(sql: str) -> ExplainResult:
    """Planner estimates for `sql` without running it: {"rows", "total_cost", "error", "join_fanout"}.

    The SQL goes through the guard exactly as in run_sql, and EXPLAIN is run
    on the guard's normalized SQL only, so the plan describes the query that
    would actually execute. Plain EXPLAIN (no ANALYZE) never executes it.
    """
    verdict = guard.check(sql, default_limit=get_settings().row_limit + 1)
    if not verdict.allowed:
        return ExplainResult(rows=0.0, total_cost=0.0, error=f"blocked by SQL guard: {verdict.reason}", join_fanout=1.0)
    try:
        _, rows = _fetch(f"EXPLAIN (FORMAT JSON) {verdict.normalized_sql}")
        plan = rows[0][0]
        if isinstance(plan, str):  # some drivers return the JSON as text
            import json

            plan = json.loads(plan)
        est_rows, cost = summarize_plan(plan[0]["Plan"])
        fanout = plan_fanout(plan[0]["Plan"])
    except Exception as exc:
        return ExplainResult(rows=0.0, total_cost=0.0, error=_error_text(exc), join_fanout=1.0)
    return ExplainResult(rows=est_rows, total_cost=cost, error=None, join_fanout=fanout)


# --- charts -----------------------------------------------------------------


def _pick_kind(df) -> str:
    """Choose a chart for a result, using only column types.

    - one row or one column, or no numeric column: a table says it best
    - first column date-like + a numeric column: line (a trend over time)
    - two numeric columns: scatter (a relationship)
    - a category + a numeric column: bar (a comparison)
    """
    import pandas as pd

    if len(df) <= 1 or df.shape[1] < 2:
        return "table"
    x, y = df.columns[0], df.columns[1]
    if not pd.api.types.is_numeric_dtype(df[y]):
        return "table"
    if pd.api.types.is_datetime64_any_dtype(df[x]):
        return "line"
    if pd.api.types.is_numeric_dtype(df[x]):
        return "scatter"
    return "bar"


def _parse_dates(df):
    """Turn ISO date strings (as run_sql returns them) back into datetimes so
    a time axis is detected and plotted in order."""
    import pandas as pd

    first = df.columns[0]
    # pandas 3 stores text as a "str" dtype, older versions as object.
    if pd.api.types.is_string_dtype(df[first]) or df[first].dtype == object:
        parsed = pd.to_datetime(df[first], errors="coerce", format="ISO8601")
        if parsed.notna().all():
            df[first] = parsed
    return df


@mcp.tool(annotations=_READ_ONLY)
def make_chart(columns: list[str], rows: list[list[Any]], kind: str = "auto", title: str = "") -> dict:
    """Build a chart spec (Plotly figure JSON) from a result. kind: auto|bar|line|pie|scatter|table."""
    import json

    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    if kind not in CHART_KINDS:
        raise ValueError(f"kind must be one of {CHART_KINDS}, got {kind!r}")
    df = _parse_dates(pd.DataFrame(rows, columns=columns)) if columns else pd.DataFrame()

    if kind == "auto":
        kind = _pick_kind(df) if not df.empty else "table"
    # An explicit chart kind needs at least an x and a y column.
    if kind != "table" and df.shape[1] < 2:
        kind = "table"

    if kind == "table":
        fig = go.Figure(
            go.Table(
                header={"values": list(df.columns)},
                cells={"values": [df[c].tolist() for c in df.columns]},
            )
        )
        fig.update_layout(title=title or None)
    else:
        x, y = df.columns[0], df.columns[1]
        if kind == "pie":
            fig = px.pie(df, names=x, values=y, title=title or None)
        else:
            plot = {"bar": px.bar, "line": px.line, "scatter": px.scatter}[kind]
            fig = plot(df, x=x, y=y, title=title or None)
    # to_json handles numpy/pandas types; parse back to a plain dict.
    return json.loads(fig.to_json())


if __name__ == "__main__":
    mcp.run()  # stdio transport
