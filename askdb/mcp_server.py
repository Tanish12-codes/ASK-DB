"""Custom MCP server (official `mcp` SDK, FastMCP) exposing the database tools."""

from __future__ import annotations

from typing import Any, TypedDict


class QueryResult(TypedDict):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool          # True if the guard's LIMIT cut results off
    error: str | None        # DB or guard error message; None on success


# mcp = FastMCP("askdb")  — tools below get @mcp.tool() when implemented.


def list_tables() -> list[str]:
    """Names of all tables visible to the read-only role (public schema)."""
    raise NotImplementedError


def describe_table(table: str) -> list[dict[str, Any]]:
    """Columns of `table`: [{"name", "type", "nullable", "pk", "fk": "table.col" | None}]."""
    raise NotImplementedError


def sample_rows(table: str, n: int = 5) -> QueryResult:
    """First `n` rows (n <= 20) of `table`, for grounding the LLM in real values."""
    raise NotImplementedError


def run_sql(sql: str) -> QueryResult:
    """Run `sql` after guard.check(); never executes SQL the guard rejects.
    Uses the read-only connection with a statement timeout."""
    raise NotImplementedError


def make_chart(columns: list[str], rows: list[list[Any]], kind: str = "auto", title: str = "") -> dict:
    """Build a chart spec (Plotly figure JSON) from a result. kind: auto|bar|line|pie|scatter|table."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError  # mcp.run()
