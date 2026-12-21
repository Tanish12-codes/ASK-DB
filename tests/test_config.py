"""Tests for settings loaded from the environment."""

from __future__ import annotations

import pytest

from askdb.config import Settings, load_settings

VARS = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "DATABASE_URL",
    "MAX_RETRIES",
    "APPROVAL_ROW_ESTIMATE",
    "APPROVAL_COST_THRESHOLD",
    "TRACE_DIR",
    "ROW_LIMIT",
    "STATEMENT_TIMEOUT_MS",
    "DB_SCHEMA",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    assert load_settings() == Settings()


def test_reads_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", " OpenAI ")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("MAX_RETRIES", "2")
    monkeypatch.setenv("APPROVAL_ROW_ESTIMATE", "1_000")
    monkeypatch.setenv("APPROVAL_COST_THRESHOLD", "2500.5")
    monkeypatch.setenv("ROW_LIMIT", "50")
    s = load_settings()
    assert s.llm_provider == "openai" and s.llm_model is None
    assert (s.max_retries, s.approval_row_estimate, s.row_limit) == (2, 1000, 50)
    assert s.approval_cost_threshold == 2500.5


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("LLM_PROVIDER", "llama"),
        ("MAX_RETRIES", "three"),
        ("MAX_RETRIES", "-1"),
        ("ROW_LIMIT", "0"),
        ("APPROVAL_COST_THRESHOLD", "lots"),
        ("APPROVAL_COST_THRESHOLD", "-5"),
        ("DB_SCHEMA", "Public"),
        ("DB_SCHEMA", "a b"),
        ("DB_SCHEMA", "x;drop"),
        ("DB_SCHEMA", "1abc"),
    ],
)
def test_bad_values_fail_loudly(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError, match=var):
        load_settings()


def test_db_schema(monkeypatch):
    assert load_settings().db_schema == "public"
    monkeypatch.setenv("DB_SCHEMA", "california_schools")
    assert load_settings().db_schema == "california_schools"
