"""Model-agnostic LLM layer (Gemini default; OpenAI / Claude via LLM_PROVIDER).

Everything provider-specific lives in this file. The rest of the code base
speaks one neutral format:

* **messages**: ``{"role": "user" | "assistant" | "tool", "content": str}``.
  An assistant turn that called tools also carries
  ``"tool_calls": [ToolCall | {"id", "name", "args"}]``; a tool result carries
  ``"tool_call_id"`` and ``"name"`` so each provider can link it to its call.
* **tools**: ``{"name", "description", "parameters": <JSON schema>}``.

Each provider has a pair of pure functions: one converts the neutral request
into the SDK's request, the other converts the SDK's response back into an
``LLMResponse``. Keeping them pure (no network) means they are unit-tested
directly, and only the thin ``_call_*`` functions touch the SDKs.

Cost: token prices change often and differ by model, so they are not hard-coded.
They come from environment variables (see ``Pricing``). If none are set, cost is
reported as 0.0 and ``LLMResponse.priced`` is False, so a missing price can
never be mistaken for a free call.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from functools import cache
from typing import Any

# Used when LLM_MODEL is empty. Override with LLM_MODEL; check these against the
# provider's current model list before relying on them.
DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "claude": "claude-haiku-5-5",
}

# API keys are read here, not stored in Settings, so they never appear in a
# Settings repr, a log line or a trace record.
API_KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}

# Anthropic requires an explicit output cap. Generous for SQL plus an explanation.
CLAUDE_MAX_TOKENS = 4096


class LLMError(RuntimeError):
    """Raised when the provider call fails or is misconfigured.

    The message names the provider and the underlying error type but never
    includes the API key.
    """


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str = ""  # provider's call id; needed to send the tool result back
    # Gemini thinking models sign each function_call part; the signature must
    # be sent back unchanged when the turn is replayed. Other providers: None.
    signature: bytes | None = None


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    model: str = ""
    provider: str = ""
    priced: bool = False  # False -> no prices configured, cost_inr is not meaningful
    retries: int = 0  # transient failures retried before this reply succeeded
    # The provider's own reply parts, for providers that need them replayed
    # exactly (Gemini thought signatures on text and call parts). Callers put
    # this on the assistant message as "provider_parts"; only the matching
    # provider's converter reads it. {"provider": str, "parts": [dict, ...]}
    provider_parts: dict[str, Any] | None = None


# --- pricing ----------------------------------------------------------------


@dataclass(frozen=True)
class Pricing:
    """Prices in USD per million tokens, plus the USD→INR rate.

    Env vars: LLM_PRICE_INPUT_USD_PER_MTOK, LLM_PRICE_OUTPUT_USD_PER_MTOK,
    USD_TO_INR. They describe the model currently configured; set them from
    the provider's pricing page.
    """

    input_usd_per_mtok: float | None = None
    output_usd_per_mtok: float | None = None
    usd_to_inr: float | None = None

    @property
    def complete(self) -> bool:
        return None not in (self.input_usd_per_mtok, self.output_usd_per_mtok, self.usd_to_inr)

    def cost_inr(self, input_tokens: int, output_tokens: int) -> float:
        if not self.complete:
            return 0.0
        usd = (input_tokens * self.input_usd_per_mtok + output_tokens * self.output_usd_per_mtok) / 1_000_000
        return round(usd * self.usd_to_inr, 6)


def _float_env(name: str) -> float | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMError(f"{name} must be a number, got {raw!r}") from exc
    if value < 0:
        raise LLMError(f"{name} must be >= 0, got {value}")
    return value


def load_pricing() -> Pricing:
    return Pricing(
        input_usd_per_mtok=_float_env("LLM_PRICE_INPUT_USD_PER_MTOK"),
        output_usd_per_mtok=_float_env("LLM_PRICE_OUTPUT_USD_PER_MTOK"),
        usd_to_inr=_float_env("USD_TO_INR"),
    )


# --- shared helpers ---------------------------------------------------------


def _settings():
    """Imported lazily so this module (and its pure converters) can be imported
    and tested without a configured environment."""
    from askdb.config import get_settings

    return get_settings()


def _tool_calls_of(msg: dict[str, Any]) -> list[ToolCall]:
    """Normalise an assistant message's tool calls to ToolCall objects."""
    calls = []
    for c in msg.get("tool_calls") or []:
        if isinstance(c, ToolCall):
            calls.append(c)
        else:
            calls.append(ToolCall(name=c["name"], args=dict(c.get("args") or {}), id=c.get("id", "")))
    return calls


def _as_text(content: Any) -> str:
    """Tool results may be dicts/lists (e.g. a QueryResult); providers want text."""
    if isinstance(content, str):
        return content
    return json.dumps(content, default=str)


# --- OpenAI -----------------------------------------------------------------


def to_openai_request(messages, tools, system, temperature, model) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            out.append(
                {
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                        for c in _tool_calls_of(m)
                    ],
                }
            )
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id", ""), "content": _as_text(m["content"])})
        else:
            out.append({"role": role, "content": _as_text(m["content"])})

    req: dict[str, Any] = {"model": model, "messages": out, "temperature": temperature}
    if tools:
        req["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                },
            }
            for t in tools
        ]
    return req


def from_openai_response(resp) -> LLMResponse:
    msg = resp.choices[0].message
    calls = []
    for c in msg.tool_calls or []:
        try:
            args = json.loads(c.function.arguments or "{}")
        except json.JSONDecodeError:
            # Malformed arguments are passed on so the agent can report them
            # instead of crashing mid-run.
            args = {"_raw_arguments": c.function.arguments}
        calls.append(ToolCall(name=c.function.name, args=args, id=c.id))
    usage = resp.usage
    return LLMResponse(
        text=msg.content or "",
        tool_calls=calls,
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        model=resp.model,
    )


def _call_openai(request: dict[str, Any]):
    return _client("openai").chat.completions.create(**request)


# --- Claude (Anthropic) -----------------------------------------------------


def to_claude_request(messages, tools, system, temperature, model) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": _as_text(m["content"])})
            for c in _tool_calls_of(m):
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.args})
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""), "content": _as_text(m["content"])}
            # Anthropic wants all results for one assistant turn in a single
            # user message, so consecutive tool results are merged.
            if out and out[-1]["role"] == "user" and out[-1].get("_tool_results"):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block], "_tool_results": True})
        else:
            out.append({"role": "user", "content": _as_text(m["content"])})
    for m in out:
        m.pop("_tool_results", None)

    req: dict[str, Any] = {
        "model": model,
        "messages": out,
        "max_tokens": CLAUDE_MAX_TOKENS,
        "temperature": temperature,
    }
    if system:
        req["system"] = system
    if tools:
        req["tools"] = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get("parameters") or {"type": "object", "properties": {}},
            }
            for t in tools
        ]
    return req


def from_claude_response(resp) -> LLMResponse:
    texts, calls = [], []
    for block in resp.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(name=block.name, args=dict(block.input or {}), id=block.id))
    return LLMResponse(
        text="".join(texts),
        tool_calls=calls,
        input_tokens=resp.usage.input_tokens or 0,
        output_tokens=resp.usage.output_tokens or 0,
        model=resp.model,
    )


def _call_claude(request: dict[str, Any]):
    return _client("claude").messages.create(**request)


# --- Gemini -----------------------------------------------------------------


def to_gemini_request(messages, tools, system, temperature, model) -> dict[str, Any]:
    """Build kwargs for ``client.models.generate_content``.

    Gemini uses roles "user" and "model"; tool calls and results are parts of
    those turns rather than separate roles. Results are matched to calls by
    function name (and id when present).
    """
    from google.genai import types

    contents: list[types.Content] = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            raw = m.get("provider_parts")
            if isinstance(raw, dict) and raw.get("provider") == "gemini" and raw.get("parts"):
                # Replay the model's own parts: same order, signatures intact.
                parts = [types.Part.model_validate(p) for p in raw["parts"]]
            else:
                parts = []
                if m.get("content"):
                    parts.append(types.Part(text=_as_text(m["content"])))
                for c in _tool_calls_of(m):
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(name=c.name, args=c.args, id=c.id or None),
                            thought_signature=getattr(c, "signature", None),
                        )
                    )
            contents.append(types.Content(role="model", parts=parts))
        elif role == "tool":
            part = types.Part(
                function_response=types.FunctionResponse(
                    name=m.get("name", ""),
                    id=m.get("tool_call_id") or None,
                    response={"result": m["content"]},
                )
            )
            # Like Anthropic: one user turn holds all results of a model turn.
            last = contents[-1] if contents else None
            if last is not None and last.role == "user" and last.parts and last.parts[0].function_response:
                last.parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
        else:
            contents.append(types.Content(role="user", parts=[types.Part(text=_as_text(m["content"]))]))

    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system or None,
        # The agent runs tools itself (through the guard); the SDK must not.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    if tools:
        config.tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=t["name"],
                        description=t.get("description", ""),
                        parameters_json_schema=t.get("parameters") or {"type": "object", "properties": {}},
                    )
                    for t in tools
                ]
            )
        ]
    return {"model": model, "contents": contents, "config": config}


def from_gemini_response(resp, model: str) -> LLMResponse:
    texts, calls = [], []
    candidates = resp.candidates or []
    parts = (candidates[0].content.parts or []) if candidates and candidates[0].content else []
    for part in parts:
        if part.function_call:
            fc = part.function_call
            calls.append(
                ToolCall(
                    name=fc.name,
                    args=dict(fc.args or {}),
                    id=fc.id or "",
                    signature=getattr(part, "thought_signature", None),
                )
            )
        elif part.text and not getattr(part, "thought", False):
            texts.append(part.text)
    usage = resp.usage_metadata
    # "Thinking" tokens are billed as output, so they count towards cost.
    output = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
    return LLMResponse(
        text="".join(texts),
        tool_calls=calls,
        provider_parts=_gemini_parts(parts),
        input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
        output_tokens=output,
        model=getattr(resp, "model_version", None) or model,
    )


def _gemini_parts(parts) -> dict[str, Any] | None:
    """The reply's parts as plain dicts, for exact replay; None if not SDK parts."""
    if not parts or not all(hasattr(p, "model_dump") for p in parts):
        return None
    return {"provider": "gemini", "parts": [p.model_dump(exclude_none=True) for p in parts]}


def _call_gemini(request: dict[str, Any]):
    return _client("gemini").models.generate_content(**request)


# --- dispatch ---------------------------------------------------------------

_PROVIDERS = {
    "openai": (to_openai_request, _call_openai, lambda r, m: from_openai_response(r)),
    "claude": (to_claude_request, _call_claude, lambda r, m: from_claude_response(r)),
    "gemini": (to_gemini_request, _call_gemini, from_gemini_response),
}


@cache
def _client(provider: str):
    """One SDK client per provider, reused across calls (keeps connections warm)."""
    key = (os.getenv(API_KEY_ENV[provider]) or "").strip()
    if not key:
        raise LLMError(f"{API_KEY_ENV[provider]} is not set (needed for LLM_PROVIDER={provider})")
    if provider == "openai":
        import openai

        # chat() owns the retry policy, so the SDK must not retry too.
        return openai.OpenAI(api_key=key, max_retries=0)
    if provider == "claude":
        import anthropic

        return anthropic.Anthropic(api_key=key, max_retries=0)
    from google import genai

    return genai.Client(api_key=key)


# --- retries ----------------------------------------------------------------

MAX_ATTEMPTS = 4  # 1 call + up to 3 retries
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 8.0
# Rate limits, server errors and "overloaded" (Anthropic 529): worth retrying.
# 4xx client errors (bad request, auth) are not; they fail the same way again.
TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504, 529})
_sleep = time.sleep  # tests replace this


def _status_of(exc: Exception) -> int | None:
    """HTTP status from any of the three SDKs' errors, if it has one."""
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def is_transient(exc: Exception) -> bool:
    if isinstance(exc, LLMError):
        return False
    status = _status_of(exc)
    if status is not None:
        return status in TRANSIENT_STATUS
    # No status: network trouble (connection reset, timeout) is transient.
    name = type(exc).__name__
    return any(word in name for word in ("Connection", "Timeout", "Timedout", "ConnectError"))


def backoff_s(retry: int) -> float:
    """Exponential backoff with jitter: about 1, 2, 4 s (capped), scaled by 0.5-1."""
    return min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**retry) * random.uniform(0.5, 1.0)


def chat(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    system: str | None = None,
    temperature: float = 0.0,
) -> LLMResponse:
    """Send `messages` ([{"role": "user"|"assistant"|"tool", "content": ...}]) to the
    configured provider, with optional JSON-schema `tools`. Returns normalized output
    including token usage and ₹ cost.

    Raises LLMError if the provider is misconfigured or the call fails.
    """
    settings = _settings()
    provider = settings.llm_provider
    if provider not in _PROVIDERS:
        raise LLMError(f"unknown LLM provider {provider!r}")
    model = settings.llm_model or DEFAULT_MODELS[provider]
    to_request, call, from_response = _PROVIDERS[provider]

    request = to_request(messages, tools, system, temperature, model)
    start = time.perf_counter()
    retries = 0
    while True:
        try:
            raw = call(request)
            break
        except LLMError:
            raise
        except Exception as exc:
            if is_transient(exc) and retries < MAX_ATTEMPTS - 1:
                _sleep(backoff_s(retries))
                retries += 1
                continue
            # Wrap SDK errors in one type the agent can catch; keep the original
            # as __cause__ for debugging.
            tried = f" (after {retries + 1} attempts)" if retries else ""
            raise LLMError(f"{provider} call failed{tried}: {type(exc).__name__}: {exc}") from exc
    # Includes backoff waits: this is the time the user actually waited.
    latency_ms = (time.perf_counter() - start) * 1000

    resp = from_response(raw, model)
    pricing = load_pricing()
    resp.provider = provider
    resp.latency_ms = round(latency_ms, 1)
    resp.cost_inr = pricing.cost_inr(resp.input_tokens, resp.output_tokens)
    resp.priced = pricing.complete
    resp.retries = retries
    return resp
