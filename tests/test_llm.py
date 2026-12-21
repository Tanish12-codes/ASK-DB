"""Tests for the provider-agnostic LLM layer.

No network: request builders and response parsers are pure functions, and
``chat()`` is exercised with the SDK call replaced by a fake.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest

from askdb import llm
from askdb.llm import LLMError, Pricing, ToolCall

TOOLS = [
    {
        "name": "run_sql",
        "description": "Run a read-only query",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
    }
]

# One full tool round trip in the neutral format.
CONVERSATION = [
    {"role": "user", "content": "How many orders?"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "run_sql", "args": {"sql": "SELECT 1"}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "run_sql", "content": {"rows": [[1]]}},
    {"role": "user", "content": "Thanks"},
]


@dataclass(frozen=True)
class FakeSettings:
    llm_provider: str = "openai"
    llm_model: str | None = None


@pytest.fixture(autouse=True)
def _no_prices(monkeypatch):
    for var in ("LLM_PRICE_INPUT_USD_PER_MTOK", "LLM_PRICE_OUTPUT_USD_PER_MTOK", "USD_TO_INR"):
        monkeypatch.delenv(var, raising=False)


# --- pricing ----------------------------------------------------------------


def test_cost_uses_configured_prices():
    p = Pricing(input_usd_per_mtok=2.0, output_usd_per_mtok=10.0, usd_to_inr=80.0)
    # (1M * 2 + 0.5M * 10) / 1M = 7 USD -> 560 INR
    assert p.cost_inr(1_000_000, 500_000) == pytest.approx(560.0)


def test_missing_price_means_unpriced_not_free():
    p = Pricing(input_usd_per_mtok=2.0, output_usd_per_mtok=None, usd_to_inr=80.0)
    assert not p.complete
    assert p.cost_inr(1000, 1000) == 0.0


def test_pricing_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT_USD_PER_MTOK", "1")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_USD_PER_MTOK", "4")
    monkeypatch.setenv("USD_TO_INR", "50")
    assert llm.load_pricing() == Pricing(1.0, 4.0, 50.0)


@pytest.mark.parametrize("value", ["abc", "-1"])
def test_bad_price_env_raises(monkeypatch, value):
    monkeypatch.setenv("USD_TO_INR", value)
    with pytest.raises(LLMError, match="USD_TO_INR"):
        llm.load_pricing()


# --- OpenAI -----------------------------------------------------------------


def test_openai_request_shape():
    req = llm.to_openai_request(CONVERSATION, TOOLS, "be precise", 0.0, "m")
    msgs = req["messages"]
    assert msgs[0] == {"role": "system", "content": "be precise"}
    assert msgs[2]["tool_calls"][0] == {
        "id": "c1",
        "type": "function",
        "function": {"name": "run_sql", "arguments": '{"sql": "SELECT 1"}'},
    }
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": '{"rows": [[1]]}'}
    assert req["tools"][0]["function"]["parameters"]["required"] == ["sql"]


def test_openai_request_without_tools_or_system():
    req = llm.to_openai_request([{"role": "user", "content": "hi"}], None, None, 0.2, "m")
    assert "tools" not in req
    assert req["messages"] == [{"role": "user", "content": "hi"}]
    assert req["temperature"] == 0.2


def _openai_resp(content=None, tool_calls=None):
    return NS(
        model="gpt-x",
        choices=[NS(message=NS(content=content, tool_calls=tool_calls))],
        usage=NS(prompt_tokens=11, completion_tokens=7),
    )


def test_openai_response_text_and_usage():
    r = llm.from_openai_response(_openai_resp(content="42"))
    assert (r.text, r.input_tokens, r.output_tokens, r.model) == ("42", 11, 7, "gpt-x")
    assert r.tool_calls == []


def test_openai_response_tool_calls():
    call = NS(id="c9", function=NS(name="run_sql", arguments='{"sql": "SELECT 2"}'))
    r = llm.from_openai_response(_openai_resp(tool_calls=[call]))
    assert r.text == ""
    assert r.tool_calls == [ToolCall(name="run_sql", args={"sql": "SELECT 2"}, id="c9")]


def test_openai_malformed_arguments_do_not_crash():
    call = NS(id="c9", function=NS(name="run_sql", arguments="{not json"))
    r = llm.from_openai_response(_openai_resp(tool_calls=[call]))
    assert r.tool_calls[0].args == {"_raw_arguments": "{not json"}


# --- Claude -----------------------------------------------------------------


def test_claude_request_shape():
    req = llm.to_claude_request(CONVERSATION, TOOLS, "be precise", 0.0, "m")
    assert req["system"] == "be precise"
    assert req["max_tokens"] == llm.CLAUDE_MAX_TOKENS
    msgs = req["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "user"]
    assert msgs[1]["content"] == [{"type": "tool_use", "id": "c1", "name": "run_sql", "input": {"sql": "SELECT 1"}}]
    assert msgs[2]["content"][0]["type"] == "tool_result"
    assert msgs[2]["content"][0]["tool_use_id"] == "c1"
    assert req["tools"][0]["input_schema"] == TOOLS[0]["parameters"]
    # internal bookkeeping key must not leak into the request
    assert all("_tool_results" not in m for m in msgs)


def test_claude_merges_parallel_tool_results():
    convo = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                ToolCall("list_tables", {}, "a"),
                ToolCall("describe_table", {"table": "orders"}, "b"),
            ],
        },
        {"role": "tool", "tool_call_id": "a", "name": "list_tables", "content": ["orders"]},
        {"role": "tool", "tool_call_id": "b", "name": "describe_table", "content": []},
    ]
    msgs = llm.to_claude_request(convo, None, None, 0.0, "m")["messages"]
    assert len(msgs) == 3
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["a", "b"]


def test_claude_response_mixed_blocks():
    resp = NS(
        model="claude-x",
        content=[
            NS(type="text", text="Let me check. "),
            NS(type="tool_use", id="t1", name="run_sql", input={"sql": "SELECT 3"}),
        ],
        usage=NS(input_tokens=20, output_tokens=5),
    )
    r = llm.from_claude_response(resp)
    assert r.text == "Let me check. "
    assert r.tool_calls == [ToolCall("run_sql", {"sql": "SELECT 3"}, "t1")]
    assert (r.input_tokens, r.output_tokens) == (20, 5)


# --- Gemini -----------------------------------------------------------------


def test_gemini_request_shape():
    req = llm.to_gemini_request(CONVERSATION, TOOLS, "be precise", 0.0, "gm")
    contents = req["contents"]
    assert [c.role for c in contents] == ["user", "model", "user", "user"]
    fc = contents[1].parts[0].function_call
    assert (fc.name, fc.args, fc.id) == ("run_sql", {"sql": "SELECT 1"}, "c1")
    fr = contents[2].parts[0].function_response
    assert fr.name == "run_sql" and fr.response == {"result": {"rows": [[1]]}}
    cfg = req["config"]
    assert cfg.system_instruction == "be precise"
    assert cfg.automatic_function_calling.disable is True
    assert cfg.tools[0].function_declarations[0].name == "run_sql"


def test_gemini_response_skips_thoughts_and_counts_them_as_output():
    resp = NS(
        model_version="gemini-x",
        candidates=[
            NS(
                content=NS(
                    parts=[
                        NS(text="thinking...", thought=True, function_call=None),
                        NS(text="Answer", thought=None, function_call=None),
                        NS(text=None, thought=None, function_call=NS(name="run_sql", args={"sql": "S"}, id=None)),
                    ]
                )
            )
        ],
        usage_metadata=NS(prompt_token_count=30, candidates_token_count=8, thoughts_token_count=12),
    )
    r = llm.from_gemini_response(resp, "fallback")
    assert r.text == "Answer"
    assert r.tool_calls == [ToolCall("run_sql", {"sql": "S"}, "")]
    assert (r.input_tokens, r.output_tokens, r.model) == (30, 20, "gemini-x")


def test_gemini_response_with_no_candidates():
    resp = NS(model_version=None, candidates=None, usage_metadata=None)
    r = llm.from_gemini_response(resp, "gm")
    assert (r.text, r.tool_calls, r.input_tokens, r.model) == ("", [], 0, "gm")


# --- chat() dispatch --------------------------------------------------------


def test_chat_dispatches_and_fills_cost(monkeypatch):
    monkeypatch.setattr(llm, "_settings", lambda: FakeSettings("openai", None))
    seen = {}

    def fake_call(request):
        seen.update(request)
        return _openai_resp(content="ok")

    monkeypatch.setattr(
        llm, "_PROVIDERS", {**llm._PROVIDERS, "openai": (llm.to_openai_request, fake_call, llm._PROVIDERS["openai"][2])}
    )
    monkeypatch.setenv("LLM_PRICE_INPUT_USD_PER_MTOK", "1000000")  # 1 USD per token, for easy maths
    monkeypatch.setenv("LLM_PRICE_OUTPUT_USD_PER_MTOK", "0")
    monkeypatch.setenv("USD_TO_INR", "2")

    r = llm.chat([{"role": "user", "content": "q"}], system="s")
    assert seen["model"] == llm.DEFAULT_MODELS["openai"]
    assert r.text == "ok" and r.provider == "openai"
    assert r.priced is True
    assert r.cost_inr == pytest.approx(22.0)  # 11 input tokens * 1 USD * 2
    assert r.latency_ms >= 0


def test_chat_uses_configured_model(monkeypatch):
    monkeypatch.setattr(llm, "_settings", lambda: FakeSettings("claude", "my-model"))
    seen = {}

    def fake_call(request):
        seen.update(request)
        return NS(model="my-model", content=[], usage=NS(input_tokens=1, output_tokens=1))

    monkeypatch.setattr(
        llm, "_PROVIDERS", {**llm._PROVIDERS, "claude": (llm.to_claude_request, fake_call, llm._PROVIDERS["claude"][2])}
    )
    r = llm.chat([{"role": "user", "content": "q"}])
    assert seen["model"] == "my-model"
    assert r.priced is False and r.cost_inr == 0.0


def test_chat_wraps_sdk_errors(monkeypatch):
    monkeypatch.setattr(llm, "_settings", lambda: FakeSettings("openai", None))

    def boom(request):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(
        llm, "_PROVIDERS", {**llm._PROVIDERS, "openai": (llm.to_openai_request, boom, llm._PROVIDERS["openai"][2])}
    )
    monkeypatch.setattr(llm, "_sleep", lambda s: None)
    with pytest.raises(LLMError, match=r"openai call failed \(after 4 attempts\): TimeoutError") as info:
        llm.chat([{"role": "user", "content": "q"}])
    assert isinstance(info.value.__cause__, TimeoutError)


def test_unknown_provider(monkeypatch):
    monkeypatch.setattr(llm, "_settings", lambda: FakeSettings("mystery", None))
    with pytest.raises(LLMError, match="unknown LLM provider"):
        llm.chat([{"role": "user", "content": "q"}])


@pytest.mark.parametrize("provider", ["gemini", "openai", "claude"])
def test_missing_api_key_is_a_clear_error(monkeypatch, provider):
    llm._client.cache_clear()
    monkeypatch.delenv(llm.API_KEY_ENV[provider], raising=False)
    with pytest.raises(LLMError, match=llm.API_KEY_ENV[provider]):
        llm._client(provider)


# --- Gemini thought signatures ------------------------------------------------


def _gemini_reply_with_signatures():
    from google.genai import types

    parts = [
        types.Part(text="Let me look.", thought_signature=b"sig-text"),
        types.Part(
            function_call=types.FunctionCall(name="describe_table", args={"table": "a"}), thought_signature=b"sig-1"
        ),
        types.Part(
            function_call=types.FunctionCall(name="describe_table", args={"table": "b"}), thought_signature=b"sig-2"
        ),
    ]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=5, candidates_token_count=3),
    )


def test_gemini_signatures_are_parsed_per_call():
    r = llm.from_gemini_response(_gemini_reply_with_signatures(), "gm")
    assert [c.signature for c in r.tool_calls] == [b"sig-1", b"sig-2"]
    assert r.provider_parts["provider"] == "gemini" and len(r.provider_parts["parts"]) == 3


def _replayed_model_parts(assistant_msg):
    req = llm.to_gemini_request(
        [
            {"role": "user", "content": "q"},
            assistant_msg,
            {"role": "tool", "name": "describe_table", "content": "x"},
            {"role": "tool", "name": "describe_table", "content": "y"},
        ],
        tools=[{"name": "describe_table", "parameters": {"type": "object", "properties": {}}}],
        system="s",
        temperature=0.0,
        model="gm",
    )
    model_turns = [c for c in req["contents"] if c.role == "model"]
    assert len(model_turns) == 1
    return model_turns[0].parts


def test_gemini_replay_keeps_signatures_in_place():
    r = llm.from_gemini_response(_gemini_reply_with_signatures(), "gm")
    msg = {"role": "assistant", "content": r.text, "tool_calls": r.tool_calls, "provider_parts": r.provider_parts}
    parts = _replayed_model_parts(msg)
    assert [p.thought_signature for p in parts] == [b"sig-text", b"sig-1", b"sig-2"]
    assert [p.function_call.args["table"] for p in parts[1:]] == ["a", "b"]
    assert parts[0].text == "Let me look."


def test_gemini_replay_without_provider_parts_uses_call_signatures():
    r = llm.from_gemini_response(_gemini_reply_with_signatures(), "gm")
    parts = _replayed_model_parts({"role": "assistant", "content": "", "tool_calls": r.tool_calls})
    assert [p.thought_signature for p in parts] == [b"sig-1", b"sig-2"]


def test_other_providers_ignore_provider_parts():
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [ToolCall("describe_table", {"table": "a"}, "c1", b"sig")],
        "provider_parts": {"provider": "gemini", "parts": [{"text": "x"}]},
    }
    msgs = [
        {"role": "user", "content": "q"},
        msg,
        {"role": "tool", "tool_call_id": "c1", "name": "describe_table", "content": "x"},
    ]
    for build in (llm.to_openai_request, llm.to_claude_request):
        assert "b'sig'" not in repr(build(msgs, [], "s", 0.0, "m"))


# --- transient-error retries --------------------------------------------------


def _gemini_error(code):
    from google.genai import errors

    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "x", "status": "UNAVAILABLE"}})


def _sdk_error(status):
    exc = type("APIStatusError", (Exception,), {})("x")
    exc.status_code = status
    return exc


class Flaky:
    """A fake provider call that fails with the given errors, then succeeds."""

    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    def __call__(self, request):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return _openai_resp(content="ok")


@pytest.fixture
def flaky(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm, "_settings", lambda: FakeSettings("openai", None))
    monkeypatch.setattr(llm, "_sleep", sleeps.append)

    def install(failures):
        fake = Flaky(failures)
        monkeypatch.setattr(
            llm, "_PROVIDERS", {**llm._PROVIDERS, "openai": (llm.to_openai_request, fake, llm._PROVIDERS["openai"][2])}
        )
        return fake

    return install, sleeps


def test_retries_twice_then_succeeds(flaky):
    install, sleeps = flaky
    fake = install([_gemini_error(503), _gemini_error(502)])
    r = llm.chat([{"role": "user", "content": "q"}])
    assert r.text == "ok" and r.retries == 2 and fake.calls == 3
    assert len(sleeps) == 2 and 0.5 <= sleeps[0] <= 1.0 and 1.0 <= sleeps[1] <= 2.0  # exponential, jittered


def test_gives_up_after_four_attempts(flaky):
    install, sleeps = flaky
    fake = install([_gemini_error(503)] * 10)
    with pytest.raises(LLMError, match=r"after 4 attempts.*ServerError"):
        llm.chat([{"role": "user", "content": "q"}])
    assert fake.calls == 4 and len(sleeps) == 3


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_client_errors_are_not_retried(flaky, code):
    install, sleeps = flaky
    fake = install([_gemini_error(code)])
    with pytest.raises(LLMError):
        llm.chat([{"role": "user", "content": "q"}])
    assert fake.calls == 1 and sleeps == []


@pytest.mark.parametrize(
    ("exc", "transient"),
    [
        (_sdk_error(429), True),  # openai / anthropic style
        (_sdk_error(529), True),  # anthropic overloaded
        (_sdk_error(400), False),
        (ConnectionResetError("reset"), True),
        (TimeoutError("slow"), True),
        (ValueError("bad"), False),
        (LLMError("config"), False),
    ],
)
def test_is_transient(exc, transient):
    if isinstance(exc, NS):
        exc = type("SDKError", (Exception,), {})()
        exc.status_code = (transient and 429) or 400
    assert llm.is_transient(exc) is transient


def test_backoff_is_capped():
    assert all(llm.backoff_s(n) <= llm.BACKOFF_CAP_S for n in range(10))


# --- rate limits ----------------------------------------------------------------


def _gemini_429(retry_delay=None, quota="GenerateRequestsPerMinutePerProjectPerModel-FreeTier"):
    from google.genai import errors

    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota}]}]
    if retry_delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    body = {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED", "details": details}}
    return errors.ClientError(429, body)


def _header_429(headers):
    exc = _sdk_error(429)
    exc.response = NS(headers=headers)
    return exc


@pytest.mark.parametrize(
    ("exc", "hint"),
    [
        (_gemini_429("37s"), 37.0),
        (_gemini_429("1.5s"), 1.5),
        (_gemini_429(None), None),
        (_header_429({"retry-after": "12"}), 12.0),
        (_header_429({"retry-after-ms": "2500"}), 2.5),
        (_header_429({}), None),
        (ValueError("x"), None),
    ],
)
def test_retry_hint(exc, hint):
    assert llm.retry_hint_s(exc) == hint


def test_429_honours_gemini_retry_delay(flaky):
    install, sleeps = flaky
    fake = install([_gemini_429("37s")])
    assert llm.chat([{"role": "user", "content": "q"}]).retries == 1 and fake.calls == 2
    assert 37.2 <= sleeps[0] <= 38.0


def test_retry_hint_is_capped(flaky):
    install, sleeps = flaky
    install([_gemini_429("3600s")])
    llm.chat([{"role": "user", "content": "q"}])
    assert sleeps == [llm.MAX_RETRY_WAIT_S]


def test_429_without_hint_uses_long_schedule(flaky):
    install, sleeps = flaky
    install([_gemini_429(None)] * 3)
    llm.chat([{"role": "user", "content": "q"}])
    for got, base in zip(sleeps, (10, 20, 40), strict=True):
        assert base * 0.9 <= got <= base * 1.1


def test_daily_quota_is_not_retried(flaky):
    install, sleeps = flaky
    fake = install([_gemini_429("30s", quota="GenerateRequestsPerDayPerProjectPerModel-FreeTier")])
    with pytest.raises(LLMError, match="429"):
        llm.chat([{"role": "user", "content": "q"}])
    assert fake.calls == 1 and sleeps == []


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def test_pacer_spaces_calls(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(llm, "_clock", clock)
    monkeypatch.setattr(llm, "_sleep", clock.sleep)
    pacer = llm.RatePacer(3)
    starts = []
    for _ in range(7):
        pacer.acquire()
        starts.append(clock.now)
        clock.now += 1.0  # each call takes a second
    # 3 per minute: calls 4 and 7 wait for the window to slide.
    assert starts[:3] == [1000.0, 1001.0, 1002.0]
    assert starts[3] == 1060.0 and starts[6] == 1120.0
    for i in range(len(starts)):
        assert sum(1 for t in starts if starts[i] <= t < starts[i] + 60) <= 3


def test_pacing_is_off_by_default(monkeypatch):
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    assert llm._get_pacer() is None
    monkeypatch.setenv("LLM_MAX_RPM", "15")
    assert llm._get_pacer().rpm == 15 and llm._get_pacer() is llm._get_pacer()
    monkeypatch.setenv("LLM_MAX_RPM", "lots")
    with pytest.raises(LLMError, match="LLM_MAX_RPM"):
        llm._get_pacer()


def test_chat_uses_pacer(flaky, monkeypatch):
    install, _ = flaky
    install([])
    seen = []
    monkeypatch.setattr(llm, "_get_pacer", lambda: NS(acquire=lambda: seen.append(1)))
    llm.chat([{"role": "user", "content": "q"}])
    assert seen == [1]
