"""Runtime configuration loaded from environment variables (.env)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"          # "gemini" | "openai" | "claude"
    llm_model: str | None = None          # None -> provider default
    database_url: str = ""                # must point at the READ-ONLY role
    max_retries: int = 3                  # self-correction attempts
    approval_row_estimate: int = 1_000_000  # EXPLAIN estimate above this -> HITL approval
    trace_dir: str = "traces"


def get_settings() -> Settings:
    """Read Settings from the environment (python-dotenv). Cached after first call."""
    raise NotImplementedError
