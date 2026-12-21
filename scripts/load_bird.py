"""Copy the BIRD SQLite databases used by the subset into Postgres.

Usage:
    python scripts/load_bird.py                 # uses BIRD_ADMIN_DATABASE_URL from .env
    python scripts/load_bird.py --databases-dir data/bird/dev/dev_databases --subset evals/bird/subset.json

Why Postgres and not SQLite: the agent and its guard only speak Postgres, and the
point of the eval is to measure the agent that ships. Each BIRD database becomes
one schema (named after its db_id) in the Postgres database "bird"; the harness
points the agent at it with DB_SCHEMA.

The gold answers are still computed on the ORIGINAL SQLite files (gold SQL is
written in SQLite's dialect), and only the agent's SQL runs on Postgres. That is
fair only if both hold the same data, which this script ensures:
  - every table and column keeps its name, LOWERCASED: SQLite matches names
    case-insensitively (BIRD's gold SQL writes `Name` for a column called `name`),
    Postgres folds unquoted names to lowercase, so lowercase names make both work.
    Names with spaces still need double quotes ("customer id");
  - column types are chosen from the data actually stored, not the declared type,
    because SQLite lets a column declared INTEGER hold text:
        only integers (or NULL)        -> bigint
        only numbers (or NULL)         -> double precision
        anything else                  -> text (dates stay text, as in SQLite)
  - primary and foreign keys are copied when the data satisfies them; BIRD has
    some broken keys, and those are skipped with a warning rather than failing.

Idempotent: each schema is dropped and rebuilt in its own transaction.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql


def q(name: str) -> str:
    """Quote an identifier for SQLite."""
    return '"' + name.replace('"', '""') + '"'


def column_type(lite: sqlite3.Connection, table: str, column: str) -> str:
    kinds = {row[0] for row in lite.execute(f"SELECT DISTINCT typeof({q(column)}) FROM {q(table)}")} - {"null"}
    if kinds <= {"integer"}:
        return "bigint"
    if kinds <= {"integer", "real"}:
        return "double precision"
    return "text"


def pg(name: str) -> sql.Identifier:
    """Postgres identifier for a SQLite name (lowercased, see the docstring)."""
    return sql.Identifier(name.lower())


def pgt(schema: str, table: str) -> sql.Identifier:
    return sql.Identifier(schema, table.lower())


def tables_of(lite: sqlite3.Connection) -> list[str]:
    rows = lite.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    return [r[0] for r in rows]


def try_ddl(cur: psycopg.Cursor, stmt: sql.Composable, what: str) -> bool:
    """Run one constraint statement inside a savepoint; skip it if the data breaks it."""
    try:
        with cur.connection.transaction():  # nested -> SAVEPOINT
            cur.execute(stmt)
        return True
    except psycopg.Error as exc:
        print(f"    skipped {what}: {str(exc).splitlines()[0]}")
        return False


def load_database(conn: psycopg.Connection, sqlite_path: Path, schema: str) -> int:
    lite = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    lite.text_factory = lambda b: b.decode("utf-8", errors="replace")  # BIRD has a few bad bytes
    total = 0
    with conn.transaction(), conn.cursor() as cur:
        s = sql.Identifier(schema)
        cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(s))
        cur.execute(sql.SQL("CREATE SCHEMA {}").format(s))
        tables = tables_of(lite)
        pks: dict[str, list[str]] = {}

        for table in tables:
            info = lite.execute(f"PRAGMA table_info({q(table)})").fetchall()  # cid, name, type, notnull, dflt, pk
            cols = [r[1] for r in info]
            pks[table] = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]]
            defs = sql.SQL(", ").join(
                sql.SQL("{} {}").format(pg(c), sql.SQL(column_type(lite, table, c))) for c in cols
            )
            t = pgt(schema, table)
            cur.execute(sql.SQL("CREATE TABLE {} ({})").format(t, defs))
            col_list = sql.SQL(", ").join(map(pg, cols))
            n = 0
            with cur.copy(sql.SQL("COPY {} ({}) FROM STDIN").format(t, col_list)) as copy:
                for row in lite.execute(f"SELECT * FROM {q(table)}"):
                    # Postgres text can't hold NUL bytes; SQLite text can.
                    copy.write_row([v.replace("\x00", "") if isinstance(v, str) else v for v in row])
                    n += 1
            total += n
            print(f"    {table:<40} {n:>9,} rows")

        for table, cols in pks.items():
            if cols:
                stmt = sql.SQL("ALTER TABLE {} ADD PRIMARY KEY ({})").format(
                    pgt(schema, table), sql.SQL(", ").join(map(pg, cols))
                )
                try_ddl(cur, stmt, f"primary key on {table}")

        for table in tables:
            # PRAGMA foreign_key_list: id, seq, table, from, to, ...; one id per (possibly multi-column) FK
            fks: dict[int, list[tuple]] = {}
            for r in lite.execute(f"PRAGMA foreign_key_list({q(table)})"):
                fks.setdefault(r[0], []).append(r)
            for parts in fks.values():
                ref = next((t for t in pks if t.lower() == parts[0][2].lower()), parts[0][2])
                src = [p[3] for p in parts]
                dst = [p[4] or pk for p, pk in zip(parts, pks.get(ref, [None] * len(parts)), strict=False)]
                if ref not in pks or None in dst:
                    print(f"    skipped foreign key {table}->{ref}: target unknown")
                    continue
                stmt = sql.SQL("ALTER TABLE {} ADD FOREIGN KEY ({}) REFERENCES {} ({})").format(
                    pgt(schema, table),
                    sql.SQL(", ").join(map(pg, src)),
                    pgt(schema, ref),
                    sql.SQL(", ").join(map(pg, dst)),
                )
                try_ddl(cur, stmt, f"foreign key {table}({', '.join(src)})->{ref}")
    lite.close()
    with conn.cursor() as cur:  # outside the transaction: ANALYZE gives the planner real stats
        for table in tables:
            cur.execute(sql.SQL("ANALYZE {}").format(pgt(schema, table)))
    return total


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--databases-dir", type=Path, default=Path("data/bird/dev/dev_databases"))
    parser.add_argument("--subset", type=Path, default=Path("evals/bird/subset.json"))
    parser.add_argument("--database-url", default=os.environ.get("BIRD_ADMIN_DATABASE_URL"))
    args = parser.parse_args()
    if not args.database_url:
        parser.error("set BIRD_ADMIN_DATABASE_URL in .env or pass --database-url")

    db_ids = sorted(json.loads(args.subset.read_text("utf-8"))["meta"]["databases"])
    missing = [d for d in db_ids if not (args.databases_dir / d / f"{d}.sqlite").is_file()]
    if missing:
        print(f"Missing SQLite files in {args.databases_dir}: {missing}", file=sys.stderr)
        return 1
    try:
        with psycopg.connect(args.database_url, autocommit=True) as conn:
            for db_id in db_ids:
                print(f"  schema {db_id}")
                load_database(conn, args.databases_dir / db_id / f"{db_id}.sqlite", db_id)
    except psycopg.Error as exc:
        print(f"FAILED (the schema being loaded was rolled back): {exc}", file=sys.stderr)
        return 1
    print(f"Done: {len(db_ids)} schemas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
