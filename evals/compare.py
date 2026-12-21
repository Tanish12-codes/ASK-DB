"""Execution-accuracy comparison of two SQL result sets.

Text-to-SQL is scored by what a query RETURNS, not by how it is written: two
different queries that return the same rows are both correct.

Two scores are computed for every question:

  ex_set     BIRD's official metric: set(predicted rows) == set(gold rows).
             Ignores row order and duplicate rows.
  ex_strict  Stricter: rows compared as a multiset (duplicates must match too),
             and in order when the gold query has a top-level ORDER BY.

Values are normalised first, because gold results come from SQLite and
predictions from Postgres, which return the same data with different Python
types:
  - every number (int, float, Decimal, bool) -> float rounded to 6 significant
    digits, so 3, 3.0 and Decimal("3.000") match and 0.1 + 0.2 matches 0.3;
  - dates and times -> ISO strings (SQLite stores them as text);
  - bytes -> hex; everything else -> str. NULL stays None.
Column order matters (as in BIRD); column names do not.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

import sqlglot
from sqlglot import exp

SIG_DIGITS = 6

Row = tuple[Any, ...]


def normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float | Decimal):
        x = float(value)
        if math.isnan(x) or math.isinf(x):
            return str(x)
        if x == 0:
            return 0.0
        # Round to SIG_DIGITS significant digits: a tolerance that still lets
        # rows be hashed and sorted (math.isclose can't be used inside a set).
        return round(x, SIG_DIGITS - 1 - math.floor(math.log10(abs(x))))
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat(sep=" ") if isinstance(value, dt.datetime) else value.isoformat()
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).hex()
    return str(value)


def normalize_rows(rows: Iterable[Sequence[Any]]) -> list[Row]:
    return [tuple(normalize_value(v) for v in row) for row in rows]


def _sort_key(row: Row) -> tuple:
    # None sorts first; numbers and strings never compare to each other directly.
    return tuple((v is not None, isinstance(v, str), v if v is not None else 0) for v in row)


def has_top_level_order_by(sql: str, dialect: str = "sqlite") -> bool:
    """True if the outermost query sorts its result (so row order is meaningful)."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return False
    return isinstance(tree, exp.Query) and tree.args.get("order") is not None


def compare(pred_rows: Iterable[Sequence[Any]], gold_rows: Iterable[Sequence[Any]], *, ordered: bool) -> dict:
    """Score predicted rows against gold rows. Returns {"ex_set", "ex_strict"}."""
    pred = normalize_rows(pred_rows)
    gold = normalize_rows(gold_rows)
    ex_set = set(pred) == set(gold)
    ex_strict = pred == gold if ordered else Counter(pred) == Counter(gold)
    return {"ex_set": ex_set, "ex_strict": ex_strict}
