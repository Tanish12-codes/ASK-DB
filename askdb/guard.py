"""Read-only SQL guard built on sqlglot.

Second line of defence; the first is the read-only Postgres role.

Why an AST and not regexes: a regex cannot tell ``DELETE`` the keyword from
``'delete'`` the string literal or a ``deleted_at`` column, and it is trivially
fooled by comments, casing and quoting. Parsing gives us the real structure of
the query, so we can walk every node (including CTEs and subqueries) and judge
what the database would actually execute.

The guard is deliberately an allow-list at the top level (only SELECT, set
operations of SELECTs, and WITH ... SELECT) and a deny-list inside the tree
(write/DDL nodes, row locks, SELECT INTO, dangerous functions).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

DIALECT = "postgres"

# Very long inputs are never legitimate agent output and make parsing slow.
MAX_SQL_CHARS = 20_000


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str | None = None  # human-readable why it was blocked; None if allowed
    normalized_sql: str | None = None  # sqlglot-rendered SQL (with LIMIT enforced) if allowed
    tables: list[str] = field(default_factory=list)  # tables referenced


def _node_types(*names: str) -> tuple[type, ...]:
    """Resolve sqlglot expression classes by name, skipping ones this sqlglot
    version does not define, so an upgrade cannot crash the guard on import."""
    return tuple(getattr(exp, n) for n in names if hasattr(exp, n))


# Any of these anywhere in the tree means the query writes, changes schema,
# changes session state, or is something sqlglot could not fully parse.
# exp.Command is sqlglot's fallback for statements it doesn't model
# (EXPLAIN, SET, VACUUM, ...); an unknown statement is never safe.
_FORBIDDEN_NODES = _node_types(
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Drop",
    "Alter",
    "TruncateTable",
    "Copy",
    "Grant",
    "Revoke",
    "Command",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Use",
    "Pragma",
    "Analyze",
    "LoadData",
    "Into",  # SELECT ... INTO new_table creates a table
    "Lock",  # SELECT ... FOR UPDATE / FOR SHARE takes row locks
)

# Functions that sleep, touch the filesystem or network, signal other
# backends, change configuration or write sequence/large-object state.
_BLOCKED_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_promote",
        "pg_switch_wal",
        "set_config",
        "current_setting",
        "nextval",
        "setval",
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "query_to_xmlschema",
        "table_to_xml",
        "cursor_to_xml",
        "database_to_xml",
        "schema_to_xml",
        "dblink",
    }
)

# Whole families blocked by prefix (dblink_exec, lo_import, pg_advisory_lock...).
_BLOCKED_PREFIXES = (
    "dblink",
    "lo_",
    "pg_advisory",
    "pg_try_advisory",
    "pg_ls_",
    "pg_read_",
    "pg_logical_",
    "pg_replication_",
    "pg_create_",
    "pg_drop_",
    "pg_file_",
)


def _deny(reason: str) -> GuardResult:
    return GuardResult(allowed=False, reason=reason)


def _function_name(node: exp.Func) -> str:
    """Lower-cased SQL name of a function node.

    Unknown functions (most pg_* ones) parse as exp.Anonymous whose ``name`` is
    the identifier, with quotes and any schema prefix already stripped, so
    ``pg_catalog."PG_SLEEP"(1)`` still yields ``pg_sleep``.
    """
    if isinstance(node, exp.Anonymous):
        return node.name.lower()
    return node.sql_name().lower()


def _is_blocked_function(name: str) -> bool:
    return name in _BLOCKED_FUNCTIONS or name.startswith(_BLOCKED_PREFIXES)


def _enforce_limit(query: exp.Query, default_limit: int) -> exp.Query:
    """Make sure the outermost query returns at most ``default_limit`` rows.

    A literal LIMIT/FETCH at or below the cap is kept; anything else (missing,
    too large, LIMIT ALL, a non-literal expression) is replaced by the cap.
    Only the outer query matters: it bounds what reaches the client.
    """
    current = query.args.get("limit")
    count: exp.Expression | None = None
    if isinstance(current, exp.Limit):
        count = current.expression
    elif isinstance(current, exp.Fetch):
        count = current.args.get("count")

    if isinstance(count, exp.Literal) and not count.is_string:
        try:
            if 0 <= int(count.this) <= default_limit:
                return query
        except ValueError:
            pass  # e.g. a decimal literal; fall through and replace it

    # Drop any existing LIMIT/FETCH first so we never emit both.
    query.set("limit", None)
    return query.limit(default_limit, copy=False)


def check(sql: str, *, default_limit: int = 1000) -> GuardResult:
    """Validate that `sql` is a single, read-only SELECT (or WITH ... SELECT).

    Blocks: multiple statements, DDL/DML (INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/
    TRUNCATE/GRANT/COPY...), SELECT INTO, dangerous functions (pg_sleep,
    pg_read_file, dblink...), and unparseable SQL. Adds LIMIT `default_limit`
    if absent. Never raises on bad input; returns allowed=False instead.
    """
    try:
        return _check(sql, default_limit)
    except Exception as exc:  # contract: the guard never raises
        # Fail closed: any surprise inside sqlglot means "not allowed".
        return _deny(f"could not validate query: {type(exc).__name__}")


def _check(sql: str, default_limit: int) -> GuardResult:
    if not isinstance(sql, str) or not sql.strip():
        return _deny("empty query")
    if len(sql) > MAX_SQL_CHARS:
        return _deny(f"query longer than {MAX_SQL_CHARS} characters")
    if default_limit < 1:
        return _deny("default_limit must be at least 1")

    try:
        statements = sqlglot.parse(sql, read=DIALECT)
    except (ParseError, TokenError) as exc:
        # First line only: sqlglot errors include a multi-line caret diagram.
        return _deny(f"could not parse SQL: {str(exc).splitlines()[0]}")

    # Trailing semicolons produce None entries; they are harmless.
    statements = [s for s in statements if s is not None]
    if not statements:
        return _deny("empty query")
    if len(statements) > 1:
        return _deny(f"only one statement is allowed, found {len(statements)}")

    root = statements[0]
    # "(SELECT ...)" parses as a Subquery wrapper; judge what is inside it.
    while isinstance(root, exp.Subquery) and isinstance(root.this, exp.Query):
        root = root.this

    if not isinstance(root, (exp.Select, exp.SetOperation)):
        return _deny(f"only SELECT queries are allowed, got {root.key.upper()}")

    cte_names: set[str] = set()
    tables: list[str] = []
    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return _deny(f"{node.key.upper()} is not allowed in a read-only query")
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if _is_blocked_function(name):
                return _deny(f"function {name}() is not allowed")
        if isinstance(node, exp.CTE) and node.alias:
            cte_names.add(node.alias.lower())
        if isinstance(node, exp.Table) and node.name:
            # Keep the schema prefix when given (e.g. bird db schemas).
            full = f"{node.db}.{node.name}" if node.db else node.name
            tables.append(full)

    # A CTE reference looks like a table; report only real tables. Sorted,
    # because walk() is breadth-first and its order means nothing to callers.
    real_tables = sorted({t for t in tables if t.lower() not in cte_names})

    limited = _enforce_limit(root, default_limit)
    return GuardResult(
        allowed=True,
        # Comments are dropped: they serve no purpose at execution time and
        # could smuggle instructions back to the LLM when the SQL is echoed.
        normalized_sql=limited.sql(dialect=DIALECT, comments=False),
        tables=real_tables,
    )
