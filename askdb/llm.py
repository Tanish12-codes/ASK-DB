"""Model-agnostic LLM layer (Gemini default; OpenAI / Claude via LLM_PROVIDER)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    model: str = ""


def chat(
    messages: list[dict[str, str]],
    *,
    tools: list[dict[str, Any]] | None = None,
    system: str | None = None,
    temperature: float = 0.0,
) -> LLMResponse:
    """Send `messages` ([{"role": "user"|"assistant"|"tool", "content": ...}]) to the
    configured provider, with optional JSON-schema `tools`. Returns normalized output
    including token usage and ₹ cost."""
    raise NotImplementedError
