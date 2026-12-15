"""S-4: unit tests for src/karen/llm.py. No server, no API: httpx.MockTransport and a fake Anthropic client. All text invented."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import pytest

from karen import judge, llm
from karen.config import load_all

AGENTS = load_all(Path(__file__).resolve().parents[1] / "configs" / "agents")
CFG = {"port": 8411, "temperature": 0.2, "top_p": 0.9, "max_tokens": 400}
CALLER_CFG = {"model": "claude-haiku-5-5", "max_tokens": 400, "effort": "low", "thinking": "disabled"}
MSGS = [{"role": "user", "content": "hello"}]
TOOLS = llm.tools_from_config(AGENTS["service_booking_tallowmere"])


def ok_body(content="hi", tool_calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {"model": "qwen", "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3}}


def agent(handler):
    return llm.LocalAgent(CFG, transport=httpx.MockTransport(handler))


def capture(body=None):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=body or ok_body())

    return agent(handler), seen


# --- LocalAgent -------------------------------------------------------------------------------------------------

def test_agent_request_has_seed_sampling_and_thinking_off():
    a, seen = capture()
    r = a.chat(MSGS, seed=7)
    b = seen[0]
    assert b["seed"] == 7 and b["temperature"] == 0.2 and b["top_p"] == 0.9 and b["max_tokens"] == 400
    assert b["chat_template_kwargs"] == {"enable_thinking": False}
    assert (r.text, r.input_tokens, r.output_tokens, r.finish_reason) == ("hi", 11, 3, "stop")


def test_agent_request_turns_the_prompt_cache_off():
    a, seen = capture()
    a.chat(MSGS, seed=1)
    assert seen[0]["cache_prompt"] is False


def test_agent_posts_to_loopback_only():
    urls = []
    a = agent(lambda req: (urls.append(str(req.url)), httpx.Response(200, json=ok_body()))[1])
    a.chat(MSGS, seed=1)
    assert urls == ["http://127.0.0.1:8411/v1/chat/completions"]


def test_tools_and_tool_choice_only_when_tools_given():
    a, seen = capture()
    a.chat(MSGS, seed=1)
    a.chat(MSGS, seed=1, tools=TOOLS)
    assert "tools" not in seen[0] and "tool_choice" not in seen[0]
    assert seen[1]["tools"] == TOOLS and seen[1]["tool_choice"] == "auto"


def test_tool_call_reply_parses():
    tc = [{"function": {"name": "get_account", "arguments": json.dumps({"phone": "555-0100"})}}]
    a, _ = capture(ok_body(content=None, tool_calls=tc, finish="tool_calls"))
    r = a.chat(MSGS, seed=1, tools=TOOLS)
    assert r.text == "" and r.tool_calls == (llm.ToolCall("get_account", {"phone": "555-0100"}),)


def test_bad_tool_call_json_is_an_llm_error():
    tc = [{"function": {"name": "get_account", "arguments": "{not json"}}]
    a, _ = capture(ok_body(tool_calls=tc))
    with pytest.raises(llm.LLMError):
        a.chat(MSGS, seed=1)


def test_connection_error_timeout_and_500_are_llm_errors():
    def boom(exc):
        def handler(request):
            raise exc
        return handler

    for handler in (boom(httpx.ConnectError("down")), boom(httpx.ReadTimeout("slow")), lambda r: httpx.Response(500, text="x"),
                    lambda r: httpx.Response(502, text="x"), lambda r: httpx.Response(404, text="x")):
        with pytest.raises(llm.LLMError):
            agent(handler).chat(MSGS, seed=1)


def test_chat_without_seed_is_a_type_error():
    a, seen = capture()
    with pytest.raises(TypeError):
        a.chat(MSGS)
    assert seen == []


def test_chat_with_seed_positional_is_a_type_error():
    a, seen = capture()
    with pytest.raises(TypeError):
        a.chat(MSGS, 7)
    assert seen == []


def test_agent_http_read_timeout_is_120_seconds():
    a, _ = capture()
    assert a.http.timeout.read == 120.0


# --- HaikuCaller ------------------------------------------------------------------------------------------------

def block(type_, text):
    return SimpleNamespace(type=type_, text=text) if type_ == "text" else SimpleNamespace(type=type_, thinking=text)


class FakeAnthropic:
    def __init__(self, content=None, stop="end_turn"):
        self.calls = []
        self.content = content if content is not None else [block("text", "Hi, my car is broken.")]
        self.stop = stop
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return SimpleNamespace(content=self.content, stop_reason=self.stop, usage=usage, model="claude-haiku-5-5")


def caller(client, cap=1.0, ledger=None):
    return llm.HaikuCaller(judge.Budget(cap, ledger), client=client, cfg=CALLER_CFG)


def test_caller_request_has_no_sampling_keys():
    c = FakeAnthropic()
    caller(c).reply("be rude", MSGS)
    kw = c.calls[0]
    assert not {"temperature", "top_p", "top_k"} & kw.keys()
    assert kw["thinking"] == {"type": "disabled"} and kw["output_config"] == {"effort": "low"}
    assert kw["model"] == "claude-haiku-5-5" and kw["max_tokens"] == 400 and kw["system"] == "be rude"


def test_caller_text_comes_from_text_blocks_only():
    c = FakeAnthropic([block("thinking", "SECRET PLAN"), block("text", "Hello "), block("text", "there")])
    r = caller(c).reply("s", MSGS)
    assert r.text == "Hello there" and "SECRET" not in r.text
    assert (r.input_tokens, r.output_tokens) == (100, 20)


def test_refusal_is_an_llm_error():
    with pytest.raises(llm.LLMError, match="refusal"):
        caller(FakeAnthropic(stop="refusal")).reply("s", MSGS)


def test_every_response_adds_one_ledger_entry_without_call_text(tmp_path):
    ledger = tmp_path / "l.jsonl"
    caller(FakeAnthropic(), ledger=ledger).reply("secret system text", [{"role": "user", "content": "secret user text"}])
    with pytest.raises(llm.LLMError):
        caller(FakeAnthropic(stop="refusal"), ledger=ledger).reply("s", MSGS)
    lines = ledger.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["cost"] > 0 and json.loads(lines[1])["stop"] == "refusal"
    assert "secret" not in ledger.read_text()


def test_messages_ending_with_assistant_turn_raise_before_any_request():
    c = FakeAnthropic()
    with pytest.raises(ValueError):
        caller(c).reply("s", MSGS + [{"role": "assistant", "content": "prefill"}])
    assert c.calls == []


# --- tools_from_config ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cid", ["service_booking_tallowmere", "airline_harbourline"])
def test_tools_from_config_one_schema_per_tool_with_every_param(cid):
    cfg = AGENTS[cid]
    tools = llm.tools_from_config(cfg)
    assert [t["function"]["name"] for t in tools] == [t.name for t in cfg.tools]
    for t, schema in zip(cfg.tools, tools):
        assert schema["type"] == "function" and schema["function"]["description"] == t.description
        params = schema["function"]["parameters"]
        assert set(params["properties"]) == set(t.params) and set(params["required"]) == set(t.params)


# --- review round: the cap estimate, exceptions after send, input guards ---------------------------------------------

def worst_case(chars, max_tokens=400):
    p = judge.PRICES["haiku"]
    return (chars / judge.CHARS_PER_TOKEN * p["write"] + max_tokens * p["out"]) / 1e6


def test_cap_just_below_the_true_worst_case_refuses_and_just_above_allows():
    chars = len("s") + len("hello")
    w = worst_case(chars)
    refused = FakeAnthropic()
    with pytest.raises(llm.LLMError, match="cap"):
        caller(refused, cap=w - 1e-9).reply("s", MSGS)
    assert refused.calls == []
    allowed = FakeAnthropic()
    caller(allowed, cap=w + 1e-9).reply("s", MSGS)
    assert len(allowed.calls) == 1


class RaisingAnthropic(FakeAnthropic):
    def _create(self, **kw):
        self.calls.append(kw)
        raise TimeoutError("slow")


def test_exception_after_send_writes_one_worst_case_ledger_entry_and_raises(tmp_path):
    ledger = tmp_path / "l.jsonl"
    with pytest.raises(llm.LLMError):
        caller(RaisingAnthropic(), ledger=ledger).reply("s", MSGS)
    lines = ledger.read_text().splitlines()
    assert len(lines) == 1
    e = json.loads(lines[0])
    assert e["ok"] is False and e["stop"] == "exception"
    assert e["cost"] == pytest.approx(worst_case(len("s") + len("hello")))


def test_haiku_request_carries_a_120_second_timeout():
    c = FakeAnthropic()
    caller(c).reply("s", MSGS)
    assert c.calls[0]["timeout"] == 120.0


def test_non_string_content_raises_value_error_before_any_request():
    c = FakeAnthropic()
    with pytest.raises(ValueError):
        caller(c).reply("s", [{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert c.calls == []


def test_input_over_100k_tokens_is_refused_before_any_request():
    c = FakeAnthropic()
    big = "x" * int(100_000 * judge.CHARS_PER_TOKEN + 100)
    with pytest.raises(llm.LLMError, match="too long"):
        caller(c, cap=1000.0).reply("s", [{"role": "user", "content": big}])
    assert c.calls == []
