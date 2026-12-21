"""Read-only SQL guard built on sqlglot.

Second line of defence; the first is the read-only Postgres role.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str | None = None            # human-readable why it was blocked; None if allowed
    normalized_sql: str | None = None    # sqlglot-rendered SQL (with LIMIT enforced) if allowed
    tables: list[str] = field(default_factory=list)  # tables referenced


def check(sql: str, *, default_limit: int = 1000) -> GuardResult:
    """Validate that `sql` is a single, read-only SELECT (or WITH ... SELECT).

    Blocks: multiple statements, DDL/DML (INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/
    TRUNCATE/GRANT/COPY...), SELECT INTO, dangerous functions (pg_sleep,
    pg_read_file, dblink...), and unparseable SQL. Adds LIMIT `default_limit`
    if absent. Never raises on bad input; returns allowed=False instead.
    """
    raise NotImplementedError
