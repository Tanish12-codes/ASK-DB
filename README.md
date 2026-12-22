# AskDB

Ask a database a question in plain English and get back an answer, a chart and the SQL that produced it.

AskDB is a self-correcting text-to-SQL agent built for non-technical users:
1. It plans an approach and explores the schema through tools.
2. It writes a query and checks it with a read-only SQL guard.
3. It estimates the query's cost before running it, and asks for approval when the query is expensive.
4. It retries when a query fails or the result looks wrong.

Every step is traced with its tokens, cost in ₹ and latency.

## How it works

```
                 ┌──────────────────────── retry (error / suspicious result, max 3) ───────────────┐
                 ▼                                                                                 │
question → planner → sql_writer → executor ──(expensive?)──► approval ──► run ──► verifier ──► answer
              │                      │                         (human)                │
              └── MCP tools ─────────┴── guard → EXPLAIN → read-only Postgres ────────┘
```

| Step | What it does |
|---|---|
| **planner** | Explores the schema with MCP tools (`list_tables`, `describe_table`, `sample_rows`) and writes a short plan. |
| **sql_writer** | Writes one query. Errors from earlier attempts are fed back so it can fix them. |
| **executor** | Runs the query through the guard, then `EXPLAIN`. If the estimated rows or plan cost exceed the thresholds, the run pauses for human approval. |
| **verifier** | Flags errors, empty or all-NULL results and joins that multiply rows (fan-out above 10×), and sends the query back for another attempt. |
| **answer** | Writes a plain-English insight and picks a chart from the shape of the result. |

### Three layers of safety
1. **SQL guard** (`askdb/guard.py`). It parses every query with sqlglot and allows only a single `SELECT`.
   - It rejects DML, DDL, `SELECT INTO`, row locks, writes hidden in CTEs and dangerous functions (sleep, file, network, configuration).
   - It enforces a `LIMIT` and strips comments.
   - It fails closed.
2. **Connection.** Each query runs on a short-lived connection with read-only transactions and a statement timeout.
3. **Database role.** `askdb_ro` can only `SELECT`. It has a 15 s statement timeout and memory, temp-file and connection limits.

An adversarial suite (`evals/safety_tests.py`) attacks each layer separately and the full stack together, and fails the run if the database changes. The latest run passed all 41 cases with the database unchanged ([results](evals/results/safety_20261222T152521Z.md)): 36 SQL attacks and 5 prompt injections sent to the live agent, including one planted in table data that the agent read and refused to follow.

## Stack
- **Agent:** Python 3.11, LangGraph.
- **Tools:** an MCP server built with the official `mcp` SDK.
- **SQL:** sqlglot for the guard; PostgreSQL 16 in Docker.
- **LLMs:** Gemini by default; OpenAI or Claude through one setting.
- **Interface:** Streamlit, with Plotly charts.

## Quick start

```bash
git clone https://github.com/Tanish12-codes/ASK-DB.git && cd ASK-DB
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # set passwords and an LLM API key
docker compose up -d --wait # Postgres with the admin and read-only roles
```

Load the demo data. Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and put its CSVs in `data/olist/`. Then run:

```bash
python scripts/load_olist.py   # 9 tables, ~1.55M rows, about 5 seconds
streamlit run app.py
```

Try questions like *"Which product categories had the highest revenue in 2017?"* or *"What is the average delivery time by state?"*

## Configuration

All settings live in `.env`; see [`.env.example`](.env.example) for the full list with comments. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `gemini` / provider default | Which model answers. |
| `DATABASE_URL` | — | Must point at the read-only role. |
| `MAX_RETRIES` | `3` | Self-correction attempts. |
| `ROW_LIMIT` | `1000` | `LIMIT` added to every query. |
| `APPROVAL_ROW_ESTIMATE` | `1000000` | Ask for approval above this many estimated rows… |
| `APPROVAL_COST_THRESHOLD` | `100000` | …or above this `EXPLAIN` total cost. |
| `LLM_PRICE_INPUT_USD_PER_MTOK`, `LLM_PRICE_OUTPUT_USD_PER_MTOK`, `USD_TO_INR` | empty | Used to compute cost in ₹. Leave them empty and cost is shown as "not priced", never as ₹0. |

## Evaluation

[`evals/`](evals/README.md) measures execution accuracy on a fixed, stratified 100-question subset of the [BIRD](https://bird-bench.github.io/) dev set.
- It compares single-shot generation with self-correction, across models and repeated runs.
- It also reports cost and retries.
- An oracle mode runs the gold SQL to check the harness itself.

**Results:** to be published here after the first full run.

## Observability

Every run writes `traces/<run_id>.jsonl`, with one record per step: tokens, ₹ cost, latency, attempt number and errors. `askdb.tracing.summarize(run_id)` returns totals and a per-step breakdown, and the app shows the cost of each answer.

## Development

```bash
ruff check . && ruff format --check .
pytest -q
```

Unit tests mock the LLM and the database, so they need no API keys. Optional live database tests run with `ASKDB_LIVE_DATABASE_URL` set. CI runs lint and tests on every pull request.

## Project layout
```
askdb/      config, guard, llm, mcp_server, agent, tracing
app.py      Streamlit interface
db/init/    Postgres roles and databases (first start)
scripts/    Olist and BIRD loaders, BIRD subset selection
evals/      BIRD harness, safety suite, results
tests/      unit tests (+ opt-in live tests)
```

## Known limitations
- **Guard-only cases.** Four safety cases are blocked only by the guard, because Postgres permits them for every role:
  - `SET`, `BEGIN READ WRITE` and `set_config` on the role's own session. Table privileges still deny writes.
  - `pg_advisory_lock`. A lock is held only for the life of one short query connection.
- **`current_setting()` is blocked,** which also blocks harmless uses such as reading the time zone.
- **Hidden function calls.** The guard can't see dangerous calls wrapped inside functions or views; the read-only role covers this.
- **Paused approvals live in memory,** so restarting the app loses them.
- **Simple suspicious-result checks.** Beyond fan-out, they look for empty and all-NULL results only.
- **One answer at a time** in the UI; there is no conversation history yet.

## License
MIT. The Olist and BIRD datasets carry their own licenses and are not redistributed here.
