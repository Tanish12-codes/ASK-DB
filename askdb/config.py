"""Runtime configuration loaded from environment variables (.env).

All tunables live in one immutable ``Settings`` object so every module reads the
same values, and tests can build their own ``Settings`` without touching the
environment.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

PROVIDERS = ("gemini", "openai", "claude")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"  # "gemini" | "openai" | "claude"
    llm_model: str | None = None  # None -> provider default
    database_url: str = ""  # must point at the READ-ONLY role
    max_retries: int = 3  # self-correction attempts
    approval_row_estimate: int = 1_000_000  # EXPLAIN estimate above this -> HITL approval
    trace_dir: str = "traces"
    row_limit: int = 1000  # LIMIT the guard enforces on every query
    statement_timeout_ms: int = 15_000  # per-query timeout set on the session
    # EXPLAIN total cost above this -> HITL approval. Postgres cost units are
    # relative (seq_page_cost = 1 per 8 kB page read sequentially), so 100k is
    # roughly a sequential read of ~800 MB: far beyond any normal Olist query.
    approval_cost_threshold: float = 100_000.0
    # Schema the tools explore and queries run in (search_path). "public" for
    # Olist; the BIRD harness sets one schema per BIRD database.
    db_schema: str = "public"


def _int_env(name: str, default: int, *, minimum: int = 0) -> int:
    """Read an integer env var.

    Fails loudly on garbage instead of silently falling back: a typo in
    MAX_RETRIES should not quietly change how the agent behaves.
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip().replace("_", ""))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    """Float counterpart of ``_int_env``, with the same fail-loudly rules."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip().replace("_", ""))
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


# Lower-case identifiers only: the name goes into the connection's
# search_path option unquoted, where Postgres folds case anyway.
_SCHEMA = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def _schema_env() -> str:
    raw = (os.getenv("DB_SCHEMA") or "public").strip()
    if not _SCHEMA.match(raw):
        raise ValueError(f"DB_SCHEMA must be a lower-case identifier (a-z, 0-9, _), got {raw!r}")
    return raw


def load_settings() -> Settings:
    """Build Settings from the current environment, without caching.

    Tests call this directly after setting env vars with ``monkeypatch``.
    """
    provider = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {provider!r}")

    return Settings(
        llm_provider=provider,
        # An empty LLM_MODEL= line in .env means "use the provider default".
        llm_model=(os.getenv("LLM_MODEL") or "").strip() or None,
        database_url=(os.getenv("DATABASE_URL") or "").strip(),
        max_retries=_int_env("MAX_RETRIES", 3),
        approval_row_estimate=_int_env("APPROVAL_ROW_ESTIMATE", 1_000_000),
        trace_dir=(os.getenv("TRACE_DIR") or "traces").strip(),
        row_limit=_int_env("ROW_LIMIT", 1000, minimum=1),
        statement_timeout_ms=_int_env("STATEMENT_TIMEOUT_MS", 15_000, minimum=1),
        approval_cost_threshold=_float_env("APPROVAL_COST_THRESHOLD", 100_000.0),
        db_schema=_schema_env(),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Read Settings from the environment (python-dotenv). Cached after first call.

    ``load_dotenv(override=False)`` never replaces variables already set in the
    real environment, so deployment secrets win over a stray local .env file.
    Call ``get_settings.cache_clear()`` to force a reload.
    """
    load_dotenv(override=False)
    return load_settings()
