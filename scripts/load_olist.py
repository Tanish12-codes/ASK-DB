"""Load the Olist Brazilian E-Commerce CSVs into Postgres.

Usage:
    python scripts/load_olist.py                      # uses ADMIN_DATABASE_URL from .env
    python scripts/load_olist.py --data-dir data/olist --database-url postgresql://...

Get the data from Kaggle ("Brazilian E-Commerce Public Dataset by Olist") and unzip
the 9 CSVs into data/olist/. Connect as the ADMIN role (it owns the olist database);
the read-only role gets SELECT on the new tables through default privileges.

How it works:
  1. In ONE transaction: drop the Olist tables, recreate them with proper types,
     bulk-load each CSV with COPY, then add primary keys, foreign keys and indexes.
     Constraints come after the load because building them once is much faster
     than checking them row by row.
  2. Commit, then ANALYZE so the planner (and EXPLAIN-based approval) has real stats.

Idempotent: running it again rebuilds the same tables. If anything fails, the
transaction rolls back and the previous tables are left untouched.

Data quirks handled (checked against the Kaggle files):
  - Zip-code prefixes are TEXT, not integers, so leading zeros ("01037") survive.
  - review_id is not unique (814 repeats, one review covering several orders), so
    order_reviews uses (review_id, order_id) as its primary key.
  - geolocation has many rows per zip prefix and no natural key; it gets a surrogate
    id and an index on the zip prefix, but no foreign keys (278 customer zips are
    missing from it).
  - Two product categories (pc_gamer, portateis_cozinha_e_preparadores_de_alimentos)
    have no English translation, so products has no foreign key to the
    translation table. Join it with LEFT JOIN.
  - The source columns product_name_lenght / product_description_lenght are
    renamed to *_length so generated SQL uses the correct spelling.
  - The translation CSV starts with a UTF-8 byte-order mark; it is stripped.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

# Each table: (csv file, column definitions in CSV column order, table comment).
# Column names here replace the CSV header, so they can fix spelling.
TABLES: dict[str, tuple[str, list[tuple[str, str]], str]] = {
    "product_category_name_translation": (
        "product_category_name_translation.csv",
        [("product_category_name", "text"), ("product_category_name_english", "text")],
        "Portuguese product category name to English.",
    ),
    "customers": (
        "olist_customers_dataset.csv",
        [
            ("customer_id", "text"),  # one per order; use customer_unique_id to count people
            ("customer_unique_id", "text"),
            ("customer_zip_code_prefix", "text"),
            ("customer_city", "text"),
            ("customer_state", "char(2)"),
        ],
        "Customer per order. customer_unique_id identifies the person across orders.",
    ),
    "sellers": (
        "olist_sellers_dataset.csv",
        [
            ("seller_id", "text"),
            ("seller_zip_code_prefix", "text"),
            ("seller_city", "text"),
            ("seller_state", "char(2)"),
        ],
        "Marketplace sellers.",
    ),
    "products": (
        "olist_products_dataset.csv",
        [
            ("product_id", "text"),
            ("product_category_name", "text"),
            ("product_name_length", "integer"),
            ("product_description_length", "integer"),
            ("product_photos_qty", "integer"),
            ("product_weight_g", "integer"),
            ("product_length_cm", "integer"),
            ("product_height_cm", "integer"),
            ("product_width_cm", "integer"),
        ],
        "Products. Category names are Portuguese; see product_category_name_translation.",
    ),
    "orders": (
        "olist_orders_dataset.csv",
        [
            ("order_id", "text"),
            ("customer_id", "text"),
            ("order_status", "text"),
            ("order_purchase_timestamp", "timestamp"),
            ("order_approved_at", "timestamp"),
            ("order_delivered_carrier_date", "timestamp"),
            ("order_delivered_customer_date", "timestamp"),
            ("order_estimated_delivery_date", "timestamp"),
        ],
        "Orders, 2016-2018. Timestamps are local Brazil time without zone.",
    ),
    "order_items": (
        "olist_order_items_dataset.csv",
        [
            ("order_id", "text"),
            ("order_item_id", "integer"),  # 1..n position within the order
            ("product_id", "text"),
            ("seller_id", "text"),
            ("shipping_limit_date", "timestamp"),
            ("price", "numeric(10,2)"),  # BRL
            ("freight_value", "numeric(10,2)"),  # BRL
        ],
        "One row per item in an order. Prices in Brazilian reais (BRL).",
    ),
    "order_payments": (
        "olist_order_payments_dataset.csv",
        [
            ("order_id", "text"),
            ("payment_sequential", "integer"),
            ("payment_type", "text"),
            ("payment_installments", "integer"),
            ("payment_value", "numeric(10,2)"),  # BRL
        ],
        "Payments; an order can be paid in several parts.",
    ),
    "order_reviews": (
        "olist_order_reviews_dataset.csv",
        [
            ("review_id", "text"),
            ("order_id", "text"),
            ("review_score", "smallint"),  # 1..5
            ("review_comment_title", "text"),
            ("review_comment_message", "text"),
            ("review_creation_date", "timestamp"),
            ("review_answer_timestamp", "timestamp"),
        ],
        "Customer reviews (score 1-5). Comments are in Portuguese.",
    ),
    "geolocation": (
        "olist_geolocation_dataset.csv",
        [
            ("geolocation_zip_code_prefix", "text"),
            ("geolocation_lat", "double precision"),
            ("geolocation_lng", "double precision"),
            ("geolocation_city", "text"),
            ("geolocation_state", "char(2)"),
        ],
        "Lat/lng samples per zip prefix (many rows per prefix).",
    ),
}

# Run after the data is loaded. Order matters: primary keys before foreign keys.
CONSTRAINTS_AND_INDEXES = [
    # Primary keys
    "ALTER TABLE product_category_name_translation ADD PRIMARY KEY (product_category_name)",
    "ALTER TABLE customers ADD PRIMARY KEY (customer_id)",
    "ALTER TABLE sellers ADD PRIMARY KEY (seller_id)",
    "ALTER TABLE products ADD PRIMARY KEY (product_id)",
    "ALTER TABLE orders ADD PRIMARY KEY (order_id)",
    "ALTER TABLE order_items ADD PRIMARY KEY (order_id, order_item_id)",
    "ALTER TABLE order_payments ADD PRIMARY KEY (order_id, payment_sequential)",
    "ALTER TABLE order_reviews ADD PRIMARY KEY (review_id, order_id)",
    "ALTER TABLE geolocation ADD COLUMN geolocation_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY",
    # Foreign keys
    "ALTER TABLE orders ADD FOREIGN KEY (customer_id) REFERENCES customers (customer_id)",
    "ALTER TABLE order_items ADD FOREIGN KEY (order_id) REFERENCES orders (order_id)",
    "ALTER TABLE order_items ADD FOREIGN KEY (product_id) REFERENCES products (product_id)",
    "ALTER TABLE order_items ADD FOREIGN KEY (seller_id) REFERENCES sellers (seller_id)",
    "ALTER TABLE order_payments ADD FOREIGN KEY (order_id) REFERENCES orders (order_id)",
    "ALTER TABLE order_reviews ADD FOREIGN KEY (order_id) REFERENCES orders (order_id)",
    # Indexes for common filters and joins (FK columns are not indexed automatically)
    "CREATE INDEX ON customers (customer_unique_id)",
    "CREATE INDEX ON customers (customer_state)",
    "CREATE INDEX ON sellers (seller_state)",
    "CREATE INDEX ON products (product_category_name)",
    "CREATE INDEX ON orders (customer_id)",
    "CREATE INDEX ON orders (order_status)",
    "CREATE INDEX ON orders (order_purchase_timestamp)",
    "CREATE INDEX ON order_items (product_id)",
    "CREATE INDEX ON order_items (seller_id)",
    "CREATE INDEX ON order_reviews (order_id)",
    "CREATE INDEX ON geolocation (geolocation_zip_code_prefix)",
]


def load(conn: psycopg.Connection, data_dir: Path) -> dict[str, int]:
    """Rebuild all Olist tables inside the connection's current transaction."""
    missing = [csv for csv, _, _ in TABLES.values() if not (data_dir / csv).is_file()]
    if missing:
        raise FileNotFoundError(f"missing in {data_dir}: {', '.join(missing)}")

    counts: dict[str, int] = {}
    with conn.cursor() as cur:
        # CASCADE also removes foreign keys pointing at these tables.
        cur.execute("DROP TABLE IF EXISTS " + ", ".join(TABLES) + " CASCADE")

        for table, (csv_name, columns, comment) in TABLES.items():
            cols_sql = ", ".join(f"{name} {type_}" for name, type_ in columns)
            cur.execute(f"CREATE TABLE {table} ({cols_sql})")
            # COMMENT takes no bind parameters, so quote the text as a literal.
            cur.execute(sql.SQL("COMMENT ON TABLE {} IS {}").format(sql.Identifier(table), sql.Literal(comment)))

            # COPY reads the CSV inside Postgres: far faster than INSERTs.
            # Unquoted empty fields become NULL. HEADER skips the first line.
            col_list = ", ".join(name for name, _ in columns)
            started = time.perf_counter()
            with (
                (data_dir / csv_name).open("rb") as f,
                cur.copy(f"COPY {table} ({col_list}) FROM STDIN WITH (FORMAT csv, HEADER true)") as copy,
            ):
                first = f.read(3)
                if first != b"\xef\xbb\xbf":  # drop a UTF-8 BOM, keep anything else
                    copy.write(first)
                while chunk := f.read(1 << 20):
                    copy.write(chunk)
            counts[table] = cur.rowcount
            print(f"  {table:<36} {cur.rowcount:>9,} rows  {time.perf_counter() - started:5.1f}s")

        print("  adding keys and indexes...")
        for stmt in CONSTRAINTS_AND_INDEXES:
            cur.execute(stmt)
    return counts


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/olist"))
    parser.add_argument(
        "--database-url",
        default=os.environ.get("ADMIN_DATABASE_URL"),
        help="admin connection string (default: ADMIN_DATABASE_URL)",
    )
    args = parser.parse_args()
    if not args.database_url:
        parser.error("set ADMIN_DATABASE_URL in .env or pass --database-url")

    print(f"Loading Olist CSVs from {args.data_dir} ...")
    try:
        # The `with` block commits on success and rolls back on any exception.
        with psycopg.connect(args.database_url) as conn:
            counts = load(conn, args.data_dir)
        with psycopg.connect(args.database_url, autocommit=True) as conn:
            conn.execute("ANALYZE " + ", ".join(TABLES))
    except (FileNotFoundError, psycopg.Error) as exc:
        print(f"FAILED, nothing changed: {exc}", file=sys.stderr)
        return 1
    print(f"Done: {len(counts)} tables, {sum(counts.values()):,} rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
