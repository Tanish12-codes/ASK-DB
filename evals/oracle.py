"""Translate BIRD's gold SQL (SQLite) into Postgres that returns the same rows.

Used only by the oracle agent in evals/run_bird.py, which measures the
harness's own ceiling. sqlglot does the dialect translation; the rewrites
below copy SQLite behaviours that Postgres does not share. Each fixes a
class of failures seen on the BIRD dev subset:

1. Lowercased names. scripts/load_bird.py lowercases every table and column,
   matching SQLite's case-insensitive name lookup.

2. Text affinity. A column declared TEXT in SQLite compares as text, and SQLite
   converts a numeric literal compared to it into text first:
   `DOC = 31` means `DOC = '31'`, and `"Academic Year" BETWEEN 2014 AND 2015`
   is a text comparison. Postgres instead raises "text = integer". Numeric
   literals compared to a text column become string literals. (Converting
   those columns to numbers instead would be wrong: they hold codes such as
   '00' and values such as 'future' that gold queries return as text.)

3. Booleans as numbers. SQLite has no boolean type: `SUM(type = 'OWNER')`
   adds 1s and 0s. Comparisons used inside an aggregate or arithmetic are
   cast to integer.

4. Text in arithmetic. SQLite converts text to a number in arithmetic:
   `STRFTIME('%Y', a) - STRFTIME('%Y', b)`. Formatted dates and text columns
   used as arithmetic operands are cast to double precision.

5. Loose GROUP BY. SQLite allows selecting a column that is neither grouped
   nor aggregated, returning a value from some row of the group. Postgres
   rejects it. Such columns are wrapped in MIN(). This matches SQLite whenever
   the column has one value per group (the usual case, e.g. a name that
   depends on the grouped id). Otherwise SQLite's choice is arbitrary anyway.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

ColumnTypes = dict[str, dict[str, str]]  # table -> column -> Postgres data_type (lowercase names)

_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)
_PREDICATES = (*_COMPARISONS, exp.And, exp.Or, exp.Not, exp.Like, exp.ILike, exp.In, exp.Between, exp.Is)
_ARITHMETIC = (exp.Add, exp.Sub, exp.Mul, exp.Div)
_TEXT_TYPES = {"text", "character varying", "character"}


def _tables_in_scope(select: exp.Expression) -> dict[str, str]:
    """alias (or name) -> table name, for every table the statement reads."""
    return {t.alias_or_name.lower(): t.name.lower() for t in select.find_all(exp.Table)}


def _column_type(col: exp.Column, types: ColumnTypes, scope: dict[str, str]) -> str | None:
    name = col.name.lower()
    if col.table:
        table = scope.get(col.table.lower(), col.table.lower())
        return types.get(table, {}).get(name)
    found = {types.get(t, {}).get(name) for t in scope.values()} - {None}
    return found.pop() if len(found) == 1 else None


def _is_text_column(node: exp.Expression, types: ColumnTypes, scope: dict[str, str]) -> bool:
    return isinstance(node, exp.Column) and _column_type(node, types, scope) in _TEXT_TYPES


def _numeric_literal(node: exp.Expression) -> str | None:
    """The source text of a numeric literal (also negative), else None."""
    if isinstance(node, exp.Literal) and not node.is_string:
        return node.this
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
        return "-" + node.this.this
    return None


def _as_text(node: exp.Expression) -> exp.Expression:
    text = _numeric_literal(node)
    return exp.Literal.string(text) if text is not None else node


def _text_affinity(tree: exp.Expression, types: ColumnTypes, scope: dict[str, str]) -> None:
    for node in list(tree.find_all(*_COMPARISONS)):
        left, right = node.left, node.right
        if _is_text_column(left, types, scope) and _numeric_literal(right) is not None:
            right.replace(_as_text(right))
        elif _is_text_column(right, types, scope) and _numeric_literal(left) is not None:
            left.replace(_as_text(left))
    for node in list(tree.find_all(exp.Between)):
        if _is_text_column(node.this, types, scope):
            for key in ("low", "high"):
                node.set(key, _as_text(node.args[key]))
    for node in list(tree.find_all(exp.In)):
        if _is_text_column(node.this, types, scope) and node.expressions:
            node.set("expressions", [_as_text(e) for e in node.expressions])


def _cast(node: exp.Expression, to: str) -> exp.Expression:
    return exp.Cast(this=node.copy(), to=exp.DataType.build(to))


def _booleans_as_numbers(tree: exp.Expression) -> None:
    for node in list(tree.find_all(*_PREDICATES)):
        parent = node.parent
        while isinstance(parent, exp.Paren):
            parent = parent.parent
        if isinstance(parent, (exp.AggFunc, *_ARITHMETIC)) and not isinstance(parent, exp.Count):
            target = node.parent if isinstance(node.parent, exp.Paren) else node
            target.replace(_cast(node, "int"))


def _text_in_arithmetic(tree: exp.Expression, types: ColumnTypes, scope: dict[str, str]) -> None:
    for node in list(tree.find_all(*_ARITHMETIC)):
        for key in ("this", "expression"):
            operand = node.args.get(key)
            if isinstance(operand, exp.TimeToStr) or _is_text_column(operand, types, scope):
                node.set(key, _cast(operand, "double precision"))


def _loose_group_by(tree: exp.Expression) -> None:
    for select in tree.find_all(exp.Select):
        group = select.args.get("group")
        if not group:
            continue
        grouped = {e.sql() for e in group.expressions}
        grouped_names = {e.name.lower() for e in group.expressions if isinstance(e, exp.Column)}
        projections = []
        for proj in select.expressions:
            inner = proj.this if isinstance(proj, exp.Alias) else proj
            loose = (
                isinstance(inner, exp.Column)
                and inner.sql() not in grouped
                and not (not inner.table and inner.name.lower() in grouped_names)
            )
            if loose:
                wrapped = exp.Min(this=inner.copy())
                alias = proj.alias if isinstance(proj, exp.Alias) else inner.name
                proj = exp.alias_(wrapped, alias)
            projections.append(proj)
        select.set("expressions", projections)


def translate(sqlite_sql: str, types: ColumnTypes | None = None) -> str:
    """Postgres SQL equivalent to `sqlite_sql`. `types` (from the loaded schema) enables rewrite 2 and 4."""
    types = types or {}
    tree = sqlglot.parse_one(sqlite_sql, read="sqlite")
    for ident in tree.find_all(exp.Identifier):  # 1
        ident.set("this", ident.name.lower())
    scope = _tables_in_scope(tree)
    _text_affinity(tree, types, scope)  # 2
    _booleans_as_numbers(tree)  # 3
    _text_in_arithmetic(tree, types, scope)  # 4
    _loose_group_by(tree)  # 5
    return tree.sql(dialect="postgres")
