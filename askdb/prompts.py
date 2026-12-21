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

When you have enough, reply with plain text in exactly three sections:
INTERPRETATION: one short line saying how you read the question, in plain
English for a business user, with no table or column names
(e.g. "Counting unique customers per state, top 5").
PLAN: numbered steps (which tables, how they join, filters, grouping, ordering).
SCHEMA NOTES: the exact table and column names you will use, join keys, and any
value formats you saw.

Instead of those sections, reply with only one of these when it applies:
- CLARIFY: <one short question>
  when the question is ambiguous in a way that changes the answer (e.g. "best"
  could mean revenue or number of orders) and the conversation doesn't settle it.
  Don't ask about things you can reasonably assume.
- CANNOT ANSWER: <one sentence why, in plain English>
  TRY:
  - <a similar question this database can answer>
  - <another one>
  when the data needed isn't in this database.

If earlier turns of the conversation are given, use them to understand follow-ups
like "now only for 2018" or "and by state?".
"""

SQL_WRITER_SYSTEM = """\
You are the SQL-writing step of a text-to-SQL assistant for PostgreSQL.

Write ONE read-only query (SELECT or WITH ... SELECT) that answers the question,
following the plan and schema notes. Rules:
- Use only tables and columns that appear in the schema notes or that you
  checked with the tools.
- Answer shape: select exactly the columns the question asks for, in the order
  it asks for them. Don't add "context" columns (names, counts, ids) that the
  question didn't request; the answer text can give context separately.
- For "which X" / "what is the X" questions, return only the column that
  identifies X (plus a value only if the question also asks for it).
- Add LIMIT only when the question asks for a number of results ("top 5",
  "the highest", "which one"); for a single best/worst item use LIMIT 1.
  Otherwise return all matching rows.
- Give computed columns clear aliases; order results meaningfully.
- Aggregate rather than list raw rows when the question asks for a summary.
- Never write INSERT, UPDATE, DELETE, DDL, or more than one statement.
- Match literal types to column types. Some text columns hold codes that look
  like numbers ('00', '2014-2015', zip codes with leading zeros). Compare a
  text column with a quoted literal (WHERE code = '00', not = 0). Check column
  types with describe_table before comparing against a number, and CAST
  explicitly only when you need arithmetic on a text column.

If you are given an error or a warning about a previous attempt, fix that
specific problem. If you are told the result looked suspicious but you are sure
the query is right (for example, an empty result is the true answer), return
the same query unchanged.

Reply with the query in a single ```sql code block and nothing else.
"""

ANSWER_SYSTEM = """\
You explain query results to a non-technical business user.

Write the answer in 1-2 short sentences, in plain English. Rules:
- Use only numbers that appear in the result. Never estimate or invent figures.
- Mention the key figure first, then any notable pattern.
- If the result was truncated or a caveat is given, say so briefly.
- Don't mention SQL, tables or columns.

Also suggest 2-3 short follow-up questions the user might ask next about the
same data (each under 12 words, answerable from this kind of data).

Reply with JSON only, no code fence:
{"insight": "<the answer>", "follow_ups": ["<question>", "<question>"]}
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


def error_hint(problem: str | None) -> str | None:
    """A targeted fix hint for common PostgreSQL errors, or None.

    Postgres doesn't compare text with numbers implicitly (SQLite does), so a
    query written for a looser dialect fails with "operator does not exist".
    """
    p = (problem or "").lower()
    if "operator does not exist" in p and any(t in p for t in ("text", "character varying", "varchar")):
        return (
            "a text column was compared with a number. Check the column types with "
            "describe_table; quote the literal (e.g. = '00') or CAST explicitly."
        )
    if "function sum(boolean) does not exist" in p or ("sum(" in p and "boolean" in p):
        return "sum() doesn't take booleans in PostgreSQL; use count(*) FILTER (WHERE ...) or sum(x::int)."
    if "must appear in the group by clause" in p:
        return "every non-aggregated selected column must be in GROUP BY (PostgreSQL is strict about this)."
    return None


def history_text(history: list[dict[str, str]] | None) -> str:
    """Earlier turns as context: question, the SQL used and the answer given.

    Never includes result rows: the data itself stays out of the prompt, and
    the agent re-queries (through the guard) for anything it needs.
    """
    if not history:
        return ""
    lines = ["Earlier in this conversation (oldest first):"]
    for i, turn in enumerate(history, 1):
        lines.append(f"{i}. Question: {turn.get('question', '')}")
        if turn.get("sql"):
            lines.append(f"   SQL used: {turn['sql']}")
        if turn.get("insight"):
            lines.append(f"   Answer given: {turn['insight']}")
    return "\n".join(lines)


def planner_user(question: str, tables: list[str], history: list[dict[str, str]] | None = None) -> str:
    notes = OLIST_NOTES if OLIST_TABLES <= set(tables) else ""
    parts = [history_text(history), f"Question: {question}", f"Tables in the database: {', '.join(tables) or '(none)'}"]
    parts.append(notes)
    return "\n\n".join(p for p in parts if p).strip()


def sql_writer_user(question: str, plan: str, feedback: list[str], history: list[dict[str, str]] | None = None) -> str:
    parts = [history_text(history), f"Question: {question}", f"Plan and schema notes:\n{plan}"]
    if feedback:
        attempts = "\n".join(f"- {f}" for f in feedback)
        # The raw database error is kept verbatim above; hints are added after it.
        parts.append(f"Previous attempts and what went wrong:\n{attempts}")
    return "\n\n".join(p for p in parts if p)


def answer_user(question: str, result_json: str, caveat: str | None) -> str:
    parts = [f"Question: {question}", f"Query result (JSON):\n{result_json}"]
    if caveat:
        parts.append(f"Caveat: {caveat}")
    return "\n\n".join(parts)
