"""Prompt text for the agent's LLM steps.

Kept apart from the graph code so prompts can be read, reviewed and tuned on
their own. Each system prompt is specific to one step: a narrow job gives
the model less room to wander.
"""

from __future__ import annotations

PLANNER_SYSTEM = """\
You are the planning step of a text-to-SQL assistant for a PostgreSQL database.

Your job: work out HOW to answer the user's question, not to write the final SQL.
Use the tools to explore: describe_table for columns and keys, sample_rows to see
real values and formats (e.g. how statuses or dates are spelled).
Explore only the tables the question needs.

When you have enough, reply with plain text in exactly two sections:
PLAN: numbered steps (which tables, how they join, filters, grouping, ordering).
SCHEMA NOTES: the exact table and column names you will use, join keys, and any
value formats you saw.

If the question cannot be answered from this database, say so in PLAN and explain why.
"""

SQL_WRITER_SYSTEM = """\
You are the SQL-writing step of a text-to-SQL assistant for PostgreSQL.

Write ONE read-only query (SELECT or WITH ... SELECT) that answers the question,
following the plan and schema notes. Rules:
- Use only tables and columns that appear in the schema notes or that you
  checked with the tools.
- Give computed columns clear aliases; order results meaningfully.
- Return at most a few hundred rows; aggregate rather than list everything.
- Never write INSERT, UPDATE, DELETE, DDL, or more than one statement.

If you are given an error or a warning about a previous attempt, fix that
specific problem. If you are told the result looked suspicious but you are sure
the query is right (for example, an empty result is the true answer), return
the same query unchanged.

Reply with the query in a single ```sql code block and nothing else.
"""

ANSWER_SYSTEM = """\
You explain query results to a non-technical business user.

Answer the question in 2-4 short sentences, in plain English. Rules:
- Use only numbers that appear in the result. Never estimate or invent figures.
- Mention the key figure first, then any notable pattern.
- If the result was truncated or a caveat is given, say so briefly.
- Don't mention SQL, tables or columns.
"""

# Facts about the Olist e-commerce dataset that the schema alone doesn't make
# obvious. Added to the planner's context only when the Olist tables are there.
OLIST_TABLES = frozenset({"orders", "order_items", "customers", "products"})

OLIST_NOTES = """\
Facts about this database (Brazilian e-commerce, Olist):
- customers.customer_id is one per ORDER. To count distinct customers, use
  customers.customer_unique_id.
- Join products to product_category_name_translation with a LEFT JOIN: two
  categories have no English name.
- order_reviews is keyed on (review_id, order_id).
- Money columns are numeric, in Brazilian reais (BRL). Timestamps have no time zone.
- Column names are spelled *_length (e.g. product_name_length).
"""


def planner_user(question: str, tables: list[str]) -> str:
    notes = OLIST_NOTES if OLIST_TABLES <= set(tables) else ""
    return f"Question: {question}\n\nTables in the database: {', '.join(tables) or '(none)'}\n\n{notes}".strip()


def sql_writer_user(question: str, plan: str, feedback: list[str]) -> str:
    parts = [f"Question: {question}", f"Plan and schema notes:\n{plan}"]
    if feedback:
        history = "\n".join(f"- {f}" for f in feedback)
        parts.append(f"Previous attempts and what went wrong:\n{history}")
    return "\n\n".join(parts)


def answer_user(question: str, result_json: str, caveat: str | None) -> str:
    parts = [f"Question: {question}", f"Query result (JSON):\n{result_json}"]
    if caveat:
        parts.append(f"Caveat: {caveat}")
    return "\n\n".join(parts)
