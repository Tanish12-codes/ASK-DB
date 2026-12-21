# AskDB

Ask your database a question in plain English. AskDB plans, explores the schema, writes SQL, runs it through a read-only guard, fixes its own mistakes (up to 3 retries), and answers with an insight, a chart and the SQL it used. Expensive queries wait for your approval.

**Status:** in development.

## Architecture
```
question → planner → sql_writer → executor → verifier → answer
                         ↑            │ (guard + read-only DB, HITL if expensive)
                         └── retry ───┘ (error / suspicious result, max 3)
```
Tools are served over MCP: `list_tables`, `describe_table`, `sample_rows`, `run_sql`, `make_chart`.

## License
MIT
