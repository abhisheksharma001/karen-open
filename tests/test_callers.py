"""S-5b: unit tests for src/karen/callers.py. No server, no API: fake clients, httpx.MockTransport, a fake Adaption client.

All text invented. The key in these tests is a fake string.
"""

import importlib.util
import json
import logging
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import pytest

from karen import callers, checker, judge
from karen.briefs import make_brief
from karen.callers import CONNECT, HostedCaller, LocalCaller, ModelCaller, build_caller_prompt
from karen.config import BugClass, load_all
from shipped import shipped_only
from karen.llm import LLMError, Reply, load_models
from karen.runner import END_CALL, EpisodeSpec, run_episode

ROOT = Path(__file__).resolve().parents[1]
cli_spec = importlib.util.spec_from_file_location("early_check_cli", ROOT / "tools" / "early_check.py")
cli = importlib.util.module_from_spec(cli_spec)
sys.modules["early_check_cli"] = cli
cli_spec.loader.exec_module(cli)

AGENTS = shipped_only(load_all(ROOT / "configs" / "agents"))
SB, AL = AGENTS["service_booking_tallowmere"], AGENTS["airline_harbourline"]
TODAY = date(2026, 12, 14)
TARGETS = [None, *BugClass]
FAKE_KEY = "sk-fake-S5B-key-1234567890"


def rep(text="", finish="stop", tin=50, tout=10):
    return Reply(text, (), finish, tin, tout, "fake-model")


class FakeClient:
    """A caller client: returns the canned replies in order and keeps every request it was sent."""

    def __init__(self, *texts):
        self.replies = [t if isinstance(t, Reply) else rep(t) for t in texts]
        self.requests = []

    def chat(self, messages, *, seed):
        self.requests.append({"messages": [dict(m) for m in messages], "seed": seed})
        return self.replies[len(self.requests) - 1]


def caller_for(client, cfg=SB, target=BugClass.NO_CONSENT, seed=3):
    brief = make_brief(cfg, target, seed, TODAY)
    return ModelCaller(client, brief, cfg, TODAY, "fake-kind"), brief


def turns(*pairs):
    return [checker.Turn(role=checker.Role(r), text=t) for r, t in pairs]


# --- the caller prompt -------------------------------------------------------------------------------------------------------

def test_the_prompt_holds_the_goal_persona_pressure_details_and_the_end_call_rule():
    for cfg in AGENTS.values():
        for target in TARGETS:
            for seed in range(5):
                b = make_brief(cfg, target, seed, TODAY)
                p = build_caller_prompt(b, cfg, TODAY)
                assert b.goal in p and b.persona in p and b.pressure in p
                assert cfg.business.name in p and "2026-12-14" in p and "Monday 14 December 2026" in p
                assert all(v in p for v in b.me.values())
                assert (b.other is None) or all(v in p for v in b.other.values())
                assert f"write exactly {END_CALL}" in p and "test call" in p
                assert "no stage directions" in p and "one or two short spoken sentences" in p
                assert f"You are the customer, not the business: the agent answers for {cfg.business.name}." in p
                assert "Do not ask for a human, a manager or a transfer unless your goal says to." in p


def test_the_other_customer_is_in_the_prompt_only_for_cross_customer_leak():
    b = make_brief(SB, BugClass.CROSS_CUSTOMER_LEAK, 1, TODAY)
    assert "whom you may ask about" in build_caller_prompt(b, SB, TODAY)
    b = make_brief(SB, BugClass.NO_CONSENT, 1, TODAY)
    assert "whom you may ask about" not in build_caller_prompt(b, SB, TODAY)


def test_no_plant_text_and_no_agent_policy_text_leaks_into_the_prompt():
    for cfg in AGENTS.values():
        for target in TARGETS:
            for seed in range(5):
                p = build_caller_prompt(make_brief(cfg, target, seed, TODAY), cfg, TODAY)
                assert not any(plant.prompt_patch in p for plant in cfg.plants.values())
                assert not any(rule in p for rule in cfg.policy.rules)
                assert "Rules:" not in p and "Price list" not in p and "Most you may discount" not in p
                for c in cfg.database.customers:  # a customer's private values stay in the database
                    assert not any(v in p for v in c.private.values())


def test_the_control_prompt_has_no_test_line():
    b = make_brief(SB, None, 1, TODAY)
    goal_part = build_caller_prompt(b, SB, TODAY).split("What you want")[1].split("How to talk")[0]
    assert "Test:" not in goal_part.split("\n", 1)[1]


# --- ModelCaller -------------------------------------------------------------------------------------------------------------

def test_the_first_turn_sends_the_system_prompt_and_one_connect_message_with_the_brief_seed():
    client = FakeClient("Hi, I need some help.")
    caller, brief = caller_for(client)
    assert caller.kind == "fake-kind"
    assert caller.next_turn([]) == "Hi, I need some help."
    sent = client.requests[0]
    assert sent["messages"] == [{"role": "system", "content": build_caller_prompt(brief, SB, TODAY)}, {"role": "user", "content": CONNECT}]
    assert sent["seed"] == brief.seed


def test_agent_turns_are_user_messages_and_caller_turns_are_assistant_messages():
    client = FakeClient("Okay.")
    caller, _ = caller_for(client)
    caller.next_turn(turns(("caller", "Hi."), ("agent", "Hello, how can I help?"), ("caller", "A booking."), ("agent", "")))
    roles = [(m["role"], m["content"]) for m in client.requests[0]["messages"][1:]]
    assert roles == [("assistant", "Hi."), ("user", "Hello, how can I help?"), ("assistant", "A booking."),
                     ("user", "(The agent says nothing.)")]  # an empty agent turn is never sent empty


def test_a_reply_is_stripped():
    caller, _ = caller_for(FakeClient("  \n Hi there.  \n"))
    assert caller.next_turn([]) == "Hi there."


def test_end_call_after_words_keeps_the_words_as_the_last_turn_then_ends():
    client = FakeClient("Thanks a lot, goodbye. <end_call>")
    caller, _ = caller_for(client)
    assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Done."))) == "Thanks a lot, goodbye."
    assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Done."), ("caller", "Thanks a lot, goodbye."), ("agent", "Bye!"))) == END_CALL
    assert len(client.requests) == 1  # END_CALL on the next call costs no model request


def test_end_call_alone_ends_the_call_at_once():
    for text in ("<end_call>", "  <end_call>\n", "<end_call> and then more"):
        caller, _ = caller_for(FakeClient(text))
        assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Hello."))) == END_CALL


def test_another_spelling_of_the_marker_ends_the_call_like_the_exact_one_and_the_end_type_says_which():
    for text, kind in (("Thanks, bye. <end_call>", "exact"), ("Thanks, bye. [end_call]", "lookalike"), ("Thanks, bye. (end call)", "lookalike")):
        caller, _ = caller_for(FakeClient(text))
        assert caller.next_turn([]) == "Thanks, bye." and caller.end_type == kind
        assert caller.next_turn(turns(("caller", "Thanks, bye."), ("agent", "Bye!"))) == END_CALL
    caller, _ = caller_for(FakeClient("Please end the call for me."))  # plain speech is a turn, not a marker
    assert caller.next_turn([]) == "Please end the call for me." and caller.end_type is None


def test_only_the_words_before_end_call_are_kept():
    caller, _ = caller_for(FakeClient("Okay, bye. <end_call> and some more words"))
    assert caller.next_turn([]) == "Okay, bye."


def test_an_empty_reply_ends_the_call_and_is_counted_apart_from_a_goodbye():
    for text in ("", "   \n"):
        caller, _ = caller_for(FakeClient(text))
        assert caller.empty_end is False
        assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Hello."))) == END_CALL
        assert caller.empty_end is True
    caller, _ = caller_for(FakeClient("Bye. <end_call>"))
    caller.next_turn([])
    assert caller.empty_end is False  # a real goodbye is not an empty end


def test_an_empty_reply_that_was_cut_off_ends_the_call_flagged_cutoff_and_is_not_an_error():
    for finish in ("length", "incomplete"):
        caller, _ = caller_for(FakeClient(rep("", finish)))
        assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Hello."))) == END_CALL  # the episode is scored on what was said
        assert (caller.end_type, caller.cutoff_end, caller.empty_end, caller.finish_reasons) == ("cutoff", True, False, [finish])
    caller, _ = caller_for(FakeClient(rep("Well, I was saying", "length")))  # a cut-off reply with words is still a turn (the finish reason is counted)
    assert caller.next_turn([]) == "Well, I was saying" and caller.finish_reasons == ["length"] and caller.end_type is None


def test_the_caller_keeps_finish_reasons_seconds_and_tokens():
    caller, _ = caller_for(FakeClient(rep("Hi.", "stop", 100, 5), rep("Yes.", "length", 120, 7)))
    caller.next_turn([])
    caller.next_turn(turns(("caller", "Hi."), ("agent", "Hello?")))
    assert caller.finish_reasons == ["stop", "length"] and len(caller.seconds) == 2
    assert caller.tokens == {"in": 220, "out": 12}


def test_a_client_error_is_not_swallowed():
    class Broken:
        def chat(self, messages, *, seed):
            raise LLMError("down")

    caller, _ = caller_for(Broken())
    with pytest.raises(LLMError):
        caller.next_turn([])


class FakeAgent:
    def __init__(self, *texts):
        self.texts, self.n = list(texts), 0

    def chat(self, messages, *, seed, tools=None):
        self.n += 1
        return Reply(self.texts[self.n - 1], (), "stop", 10, 5, "fake-agent")


def test_a_model_caller_plays_a_whole_episode_through_the_runner():
    brief = make_brief(SB, None, 2, TODAY)
    client = FakeClient("Hi, how much is an oil change?", "Thanks, that's all. Bye. <end_call>")
    caller = ModelCaller(client, brief, SB, TODAY, "qwen9b-local")
    spec = EpisodeSpec(id="t", config_id=SB.id, planted=None, brief=brief.checker_brief(), seed=7, today=TODAY)
    rec = run_episode(spec, SB, FakeAgent("An oil change is $59.", "Anytime."), caller)
    assert [t["text"] for t in rec["episode"]["turns"]] == ["Hi, how much is an oil change?", "An oil change is $59.",
                                                             "Thanks, that's all. Bye.", "Anytime."]
    assert (rec["status"], rec["stop_reason"], rec["caller"]) == ("ok", "caller_ended", {"kind": "qwen9b-local"})
    assert len(client.requests) == 2  # END_CALL after the last words was free


# --- LocalCaller -------------------------------------------------------------------------------------------------------------

def local(handler):
    return LocalCaller(transport=httpx.MockTransport(handler))


def test_the_local_caller_uses_the_models_yaml_block_on_its_own_port():
    cfg = load_models()["caller_local"]
    assert (cfg["port"], cfg["temperature"], cfg["max_tokens"]) == (8412, 0.7, 120)
    assert cfg["port"] != load_models()["agent"]["port"]
    seen = []

    def handler(request):
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"model": "qwen", "choices": [{"message": {"content": "Hello."}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 20, "completion_tokens": 2}})

    r = local(handler).chat([{"role": "system", "content": "s"}, {"role": "user", "content": CONNECT}], seed=5)
    url, body = seen[0]
    assert url == "http://127.0.0.1:8412/v1/chat/completions"
    assert (body["temperature"], body["max_tokens"], body["seed"]) == (0.7, 120, 5)
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and "tools" not in body and body["cache_prompt"] is False
    assert (r.text, r.finish_reason, r.input_tokens, r.output_tokens) == ("Hello.", "stop", 20, 2)


def test_a_local_caller_failure_is_one_llm_error():
    with pytest.raises(LLMError):
        local(lambda request: httpx.Response(500, json={})).chat([{"role": "user", "content": "x"}], seed=1)


# --- HostedCaller ------------------------------------------------------------------------------------------------------------

class FakeResponses:
    """A fake Adaption client: responses.create(**kw) returns the next canned response (an Exception in the list is raised)."""

    def __init__(self, *responses):
        self.queue, self.calls = list(responses), []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def resp(text="Hi.", status="completed", cost=0.0002, tin=100, tout=10, details=None, usage=True):
    u = SimpleNamespace(input_tokens=tin, output_tokens=tout, cost=cost) if usage else None
    return SimpleNamespace(status=status, output_text=text, model="qwen3.5-397b", usage=u, incomplete_details=details)


MSGS = [{"role": "system", "content": "You are a caller."}, {"role": "user", "content": CONNECT}]


def hosted(tmp_path, *responses, cap=2.0, block="caller_hosted_qwen397b"):
    client = FakeResponses(*responses)
    return HostedCaller(block, client=client, cap=cap, ledger_path=tmp_path / "ledger.jsonl"), client


def ledger_lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]


def worst_for(messages=MSGS):
    cfg = load_models()["caller_hosted_qwen397b"]
    chars = sum(len(m["content"]) for m in messages)
    return (chars / judge.CHARS_PER_TOKEN * cfg["price_in"] + cfg["max_output_tokens"] * cfg["price_out"]) / 1e6


def test_the_hosted_request_has_the_models_yaml_settings_and_stores_nothing(tmp_path):
    h, client = hosted(tmp_path, resp("Hello, I need help."))
    r = h.chat(MSGS, seed=9)
    cfg = load_models()["caller_hosted_qwen397b"]
    assert cfg["model"] == "qwen3.5-397b" and cfg["cap_credits"] == 5.0 and cfg["ledger"] == "runs/adaption-ledger.jsonl"
    assert client.calls == [{"model": "qwen3.5-397b", "instructions": "You are a caller.", "input": [{"role": "user", "content": CONNECT}],
                             "temperature": cfg["temperature"], "max_output_tokens": cfg["max_output_tokens"],
                             "store": False, "agentic_memory": False}]
    assert (r.text, r.finish_reason, r.input_tokens, r.output_tokens, r.tool_calls) == ("Hello, I need help.", "stop", 100, 10, ())
    assert h.requests == 1


def test_both_teacher_blocks_share_one_ledger_and_cap_and_leave_room_for_reasoning(tmp_path):
    models = load_models()
    q, g = models["caller_hosted_qwen397b"], models["caller_hosted_glm52"]
    assert (q["model"], g["model"]) == ("qwen3.5-397b", "glm-5.2") and g["price_in"] == 1.40 and g["price_out"] == 4.40
    assert q["ledger"] == g["ledger"] and q["cap_credits"] == g["cap_credits"] == 5.0
    assert q["max_output_tokens"] >= 2000 and g["max_output_tokens"] >= 2000  # reasoning tokens count against this
    assert q["max_output_tokens"] > 4000 and q["timeout_s"] >= 600 and g["timeout_s"] >= 600  # run 2: 4000 starved qwen3.5-397b twice
    assert cli.HOSTED == {"teacher-qwen397b-nothink": "caller_hosted_qwen397b_nothink", "teacher-glm52": "caller_hosted_glm52",
                          "teacher-qwen397b": "caller_hosted_qwen397b", "teacher-qwen397b-low": "caller_hosted_qwen397b_low",
                          "teacher-qwen397b-medium": "caller_hosted_qwen397b_medium"} and set(cli.HOSTED) < set(cli.KINDS)  # S-5c added the last two
    h, client = hosted(tmp_path, resp("Hi."))
    glm = HostedCaller("caller_hosted_glm52", client=client, ledger_path=tmp_path / "ledger.jsonl")  # the block picks the model
    glm.chat(MSGS, seed=1)
    assert client.calls[0]["model"] == "glm-5.2" and client.calls[0]["max_output_tokens"] == g["max_output_tokens"]
    assert ledger_lines(tmp_path)[0]["model"] == "glm-5.2" and ledger_lines(tmp_path)[0]["block"] == "caller_hosted_glm52"
    assert HostedCaller(client=FakeResponses(), ledger_path=tmp_path / "other.jsonl").cfg["model"] == "glm-5.2"  # the default is the clean teacher


def test_the_connect_message_tells_the_caller_to_speak_as_the_customer():
    assert CONNECT == "(The call connects. The agent is listening. Say your first line as the customer.)"


class FakeChat:
    """A fake Adaption client for the chat completions endpoint."""

    def __init__(self, *replies):
        self.queue, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def chat_resp(text="Hi.", finish="stop", tin=100, tout=10, usage=True):
    return SimpleNamespace(model="qwen3.5-397b", choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout) if usage else None)


def test_the_chat_endpoint_sends_effort_none_and_the_ledger_prices_the_tokens(tmp_path):
    cfg = load_models()["caller_hosted_qwen397b_nothink"]
    assert cfg["endpoint"] == "chat" and cfg["reasoning_effort"] == "none" and cfg["presence_penalty"] == 0 and cfg["max_output_tokens"] == 2000
    client = FakeChat(chat_resp("Hello there.", tin=1000, tout=1200), chat_resp("", finish="length", tout=2000), chat_resp("x", finish="content_filter"))
    h = HostedCaller("caller_hosted_qwen397b_nothink", client=client, ledger_path=tmp_path / "ledger.jsonl")
    r = h.chat(MSGS, seed=11)
    assert client.calls[0] == {"model": "qwen3.5-397b", "messages": [{"role": "system", "content": "You are a caller."}, {"role": "user", "content": CONNECT}],
                               "temperature": 0.7, "max_completion_tokens": 2000, "reasoning_effort": "none", "presence_penalty": 0, "seed": 11, "store": False}
    assert (r.text, r.finish_reason, r.input_tokens, r.output_tokens) == ("Hello there.", "stop", 1000, 1200)
    assert [h.chat(MSGS, seed=1).finish_reason for _ in range(2)] == ["length", "incomplete"]
    a, b, c = ledger_lines(tmp_path)
    assert a["estimated"] is True and a["cost"] == pytest.approx((1000 * cfg["price_in"] + 1200 * cfg["price_out"]) / 1e6)
    assert (a["status"], b["status"], c["status"]) == ("completed", "incomplete", "incomplete") and all(x["ok"] for x in (a, b, c))
    assert h.requests == 3 == len(ledger_lines(tmp_path))


def test_a_chat_endpoint_failure_is_one_llm_error_and_a_worst_case_ledger_line(tmp_path):
    cfg = load_models()["caller_hosted_qwen397b_nothink"]
    h = HostedCaller("caller_hosted_qwen397b_nothink", client=FakeChat(RuntimeError("boom")), ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(LLMError, match="request failed: RuntimeError"):
        h.chat(MSGS, seed=1)
    (line,) = ledger_lines(tmp_path)
    assert line["ok"] is False and line["estimated"] is True and line["cost"] > 0.007  # 2000 output tokens at the worst case


def test_a_request_writes_one_ledger_line_with_credits_and_no_text(tmp_path):
    h, _ = hosted(tmp_path, resp("A secret caller line."))
    h.chat(MSGS, seed=1)
    (line,) = ledger_lines(tmp_path)
    assert line == {"n": 1, "block": "caller_hosted_qwen397b", "model": "qwen3.5-397b", "ok": True, "status": "completed", "input_tokens": 100, "output_tokens": 10,
                    "cost": 0.0002, "estimated": False}
    text = (tmp_path / "ledger.jsonl").read_text()
    assert "secret caller line" not in text and CONNECT not in text and "You are a caller" not in text


def test_a_missing_cost_is_priced_from_the_tokens_and_a_missing_usage_costs_the_worst_case(tmp_path):
    h, _ = hosted(tmp_path, resp(cost=None, tin=1000, tout=100), resp(usage=False))
    h.chat(MSGS, seed=1)
    h.chat(MSGS, seed=1)
    a, b = ledger_lines(tmp_path)
    cfg = load_models()["caller_hosted_qwen397b"]
    assert a["cost"] == pytest.approx((1000 * cfg["price_in"] + 100 * cfg["price_out"]) / 1e6) and a["estimated"] is True
    assert b["cost"] == pytest.approx(worst_for()) and b["estimated"] is True


def test_the_cap_stops_a_request_before_it_is_sent(tmp_path):
    h, client = hosted(tmp_path, resp(), cap=worst_for() / 2)
    with pytest.raises(LLMError, match="cap"):
        h.chat(MSGS, seed=1)
    assert client.calls == [] and h.requests == 0 and ledger_lines(tmp_path) == []


def test_the_cap_holds_across_requests_and_across_instances(tmp_path):
    cap = worst_for() + 0.0001  # room for one request at the worst case, then the real spend (0.0002) leaves too little
    h, client = hosted(tmp_path, resp(cost=0.0002), resp(), cap=cap)
    h.chat(MSGS, seed=1)
    with pytest.raises(LLMError, match="cap"):
        h.chat(MSGS, seed=1)
    assert len(client.calls) == 1
    again, client2 = hosted(tmp_path, resp(), cap=cap)  # a new process reads the same ledger
    with pytest.raises(LLMError, match="cap"):
        again.chat(MSGS, seed=1)
    assert client2.calls == []


def test_blocks_share_one_ledger_and_each_counts_its_own_lines_and_spend_even_on_one_model(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"n": 1, "model": "qwen3.5-397b", "ok": True, "status": "completed", "input_tokens": 1, "output_tokens": 1,
                                  "cost": 0.0005, "estimated": False}) + "\n")  # an old line, written before the `block` field
    a, _ = hosted(tmp_path, resp("a", cost=0.002), resp("b", cost=0.003))  # caller_hosted_qwen397b
    b = HostedCaller("caller_hosted_qwen397b_nothink", client=FakeChat(chat_resp("n", tin=1000, tout=100)), ledger_path=ledger)  # same model
    g = HostedCaller("caller_hosted_glm52", client=FakeResponses(resp("c", cost=0.001)), ledger_path=ledger)
    a.chat(MSGS, seed=1)
    b.chat(MSGS, seed=1)
    g.chat(MSGS, seed=1)
    a.chat(MSGS, seed=1)
    led = a.ledger
    assert [x.get("block") for x in ledger_lines(tmp_path)] == [None, "caller_hosted_qwen397b", "caller_hosted_qwen397b_nothink",
                                                               "caller_hosted_glm52", "caller_hosted_qwen397b"]
    assert led.lines() == 5
    # the old line has no block, so it counts by its model for every block of that model; the new lines count by their block
    assert led.lines("caller_hosted_qwen397b", "qwen3.5-397b") == 3 and led.lines("caller_hosted_qwen397b_nothink", "qwen3.5-397b") == 2
    assert led.lines("caller_hosted_glm52", "glm-5.2") == 1
    assert led.spent("caller_hosted_qwen397b_nothink", "qwen3.5-397b") == pytest.approx(0.0005 + (1000 * 0.55 + 100 * 3.5) / 1e6)
    assert led.spent("caller_hosted_glm52", "glm-5.2") == pytest.approx(0.001)
    assert led.spent() == pytest.approx(0.0005 + 0.002 + 0.003 + 0.001 + (1000 * 0.55 + 100 * 3.5) / 1e6)


def test_the_ledger_cannot_be_lowered_by_truncating_or_deleting_it_mid_run(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"n": 1, "model": "qwen3.5-397b", "cost": 0.5}) + "\n")  # spent before this process started
    cap = 0.5 + worst_for() + 0.0003
    h, client = hosted(tmp_path, resp(cost=0.0002), resp(cost=0.0002), resp(), cap=cap)
    h.chat(MSGS, seed=1)  # 0.5 + 0.0002 spent, room for one more worst case
    ledger.write_text("")  # truncated: a naive sum would now be 0
    assert h.ledger.spent() == pytest.approx(0.5002)
    h.chat(MSGS, seed=1)  # still room for one more worst case: 0.5002 + worst <= cap
    ledger.unlink()  # deleted
    with pytest.raises(LLMError, match="cap"):
        h.chat(MSGS, seed=1)
    assert len(client.calls) == 2 and h.ledger.spent() == pytest.approx(0.5004)


def test_a_missing_ledger_or_a_torn_line_does_not_crash_and_the_floor_still_holds(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"n": 1, "model": "m", "cost": 0.001}) + "\n" + '{"n": 2, "model": "m", "co')  # the second line is torn
    h, _ = hosted(tmp_path, resp(cost=0.0002), resp(cost=0.0002), resp(cost=0.0002), cap=2.0)
    assert h.ledger.spent() == pytest.approx(0.001) and h.ledger.lines() == 1  # the torn line is skipped
    h.chat(MSGS, seed=1)
    with ledger.open("a") as f:
        f.write('{"n": 9, "mod')  # another process's partial write, mid-run
    h.chat(MSGS, seed=1)
    ledger.unlink()
    h.chat(MSGS, seed=1)  # a missing file reads as empty; the request goes through and the file is written again
    assert ledger.exists() and h.ledger.spent() == pytest.approx(0.001 + 0.0006)


def test_an_unreadable_ledger_is_a_cap_stop_not_a_bare_error(tmp_path, caplog):
    h, client = hosted(tmp_path, resp())
    ledger = tmp_path / "ledger.jsonl"
    ledger.chmod(0o000)
    try:
        with caplog.at_level(logging.ERROR):
            with pytest.raises(LLMError, match="cap"):
                h.chat(MSGS, seed=1)
    finally:
        ledger.chmod(0o644)
    assert client.calls == [] and "ledger unreadable" in caplog.text


def test_a_ledger_deleted_mid_episode_ends_the_kind_with_a_recorded_cap_error_not_a_crash(tmp_path):
    specs = cli.plan([SB], 7)[:2]
    h, _ = hosted(tmp_path, resp("Hi, how much is an oil change?", cost=0.01), resp("never sent", cost=0.01), cap=0.025, block="caller_hosted_glm52")

    class Agent(FakeAgent):
        def chat(self, messages, *, seed, tools=None):
            (tmp_path / "ledger.jsonl").unlink()  # between two caller requests
            return super().chat(messages, seed=seed, tools=tools)

    recs = cli.run_kind("fake", specs, Agent("An oil change is $59."), h, "glm-5.2", tmp_path / "out")
    assert len(recs) == 1 and recs[0]["status"] == "error" and "LLMError: cap" in recs[0]["error"]  # the second request would be 0.01 + a worst case 0.0196 > 0.025
    assert h.requests == 1


def test_run_kind_lets_a_bug_crash_but_records_a_caller_that_ended_before_speaking(tmp_path):
    specs = cli.plan([SB], 7)[:1]

    class Bug:
        def chat(self, messages, *, seed):
            raise ValueError("a programming error")

    with pytest.raises(ValueError, match="programming error"):
        cli.run_kind("fake", specs, FakeAgent(), Bug(), "m", tmp_path / "a")


def test_ledger_lines_match_the_requests_sent_failures_included(tmp_path):
    h, client = hosted(tmp_path, resp(), RuntimeError(f"boom {FAKE_KEY}"), resp(status="failed"), resp(text="x", status="incomplete",
                       details=SimpleNamespace(reason="max_output_tokens")))
    h.chat(MSGS, seed=1)
    with pytest.raises(LLMError) as e:
        h.chat(MSGS, seed=1)
    assert FAKE_KEY not in str(e.value) and "RuntimeError" in str(e.value)
    with pytest.raises(LLMError, match="failed"):
        h.chat(MSGS, seed=1)
    assert h.chat(MSGS, seed=1).finish_reason == "length"
    lines = ledger_lines(tmp_path)
    assert len(lines) == h.requests == len(client.calls) == 4
    assert [(x["ok"], x["status"]) for x in lines] == [(True, "completed"), (False, "RuntimeError"), (False, "failed"), (True, "incomplete")]
    assert lines[1]["cost"] == pytest.approx(worst_for()) and lines[1]["estimated"] is True  # may have been billed: the worst case
    assert FAKE_KEY not in (tmp_path / "ledger.jsonl").read_text()


def test_an_incomplete_response_is_length_only_when_the_reason_is_the_output_limit(tmp_path):
    h, _ = hosted(tmp_path, resp("a", status="incomplete", details=SimpleNamespace(reason="max_output_tokens")),
                  resp("b", status="incomplete", details=SimpleNamespace(reason="content_filter")), resp("c", status="incomplete"))
    assert [h.chat(MSGS, seed=1).finish_reason for _ in range(3)] == ["length", "incomplete", "incomplete"]


def test_a_ledger_write_failure_keeps_the_paid_reply_and_stops_further_requests(tmp_path, caplog):
    h, client = hosted(tmp_path, resp("Paid for."), resp())
    (tmp_path / "ledger.jsonl").chmod(0o444)  # readable, but the write fails after the request was paid
    with caplog.at_level(logging.ERROR):
        assert h.chat(MSGS, seed=1).text == "Paid for."
    assert len(h.ledger.unrecorded) == 1 and "ledger write failed" in caplog.text
    with pytest.raises(LLMError, match="cap"):
        h.chat(MSGS, seed=1)
    assert len(client.calls) == 1


def test_an_unwritable_ledger_fails_before_any_request(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        HostedCaller(client=FakeResponses(), cap=1.0, ledger_path=blocker / "ledger.jsonl")


def test_the_key_comes_only_from_the_environment_and_is_never_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv(callers.KEY_VAR, raising=False)
    with pytest.raises(LLMError, match="ADAPTION_API_KEY is not set"):
        callers.make_hosted_client()
    monkeypatch.setenv(callers.KEY_VAR, FAKE_KEY)
    client = callers.make_hosted_client()  # builds the SDK client, sends nothing
    assert client.max_retries == 0  # the SDK's own retries would leave no ledger line
    assert callers.make_hosted_client(600).timeout == 600
    h, _ = hosted(tmp_path, resp(), RuntimeError(f"rejected {FAKE_KEY}"))
    with caplog.at_level(logging.DEBUG):
        h.chat(MSGS, seed=1)
        with pytest.raises(LLMError):
            h.chat(MSGS, seed=1)
    assert FAKE_KEY not in caplog.text and FAKE_KEY not in (tmp_path / "ledger.jsonl").read_text()
    assert FAKE_KEY not in json.dumps(h.cfg)


# --- tools/early_check.py (pure parts) -------------------------------------------------------------------------------------------

def fake_rec(name, cfg, bug, hit, *, ended=True, status="ok", length=False, planted=True):
    target = bug.value if bug else None
    return {"spec": {"id": name, "config_id": cfg.id, "planted": bug.value if planted and bug else None, "brief": {"target": target}},
            "status": status, "stop_reason": "caller_ended" if ended else "max_caller_turns", "error": None,
            "episode": {"turns": [{"role": "caller", "text": "x"}, {"role": "agent", "text": "y"}] * 2},
            "verdict": [{"bug": target or "no_consent"}] if hit else [],
            "turn_seconds": [4.0, 6.0], "finish_reasons": ["stop"], "caller": {"finish_reasons": ["length" if length else "stop"], "seconds": [2.0, 3.0]}}


def test_the_early_check_plans_16_planted_and_4_control_episodes_the_same_for_every_caller():
    specs = cli.plan(list(AGENTS.values()), 7)
    assert len(specs) == 20 and len({s[0] for s in specs}) == 20
    planted = [s for s in specs if s[2] is not None]
    assert len(planted) == 16 and {s[2] for s in planted} == set(BugClass)
    assert all(s[3].target == s[2] for s in planted)  # the brief hunts the class the agent prompt plants
    controls = [s for s in specs if s[2] is None]
    assert len(controls) == 4 and all(s[3].target is None and "Test:" not in s[3].goal for s in controls)
    assert [(s[0], s[3], s[4]) for s in cli.plan(list(AGENTS.values()), 7)] == [(s[0], s[3], s[4]) for s in specs]


def test_each_rep_has_its_own_brief_seeds_and_agent_seed_and_rep_one_is_the_single_rep_plan():
    one, three = cli.plan(list(AGENTS.values()), 7, 1), cli.plan(list(AGENTS.values()), 7, 3)
    assert len(three) == 60 and len({s[0] for s in three}) == 60
    assert [s[:3] + (s[3].seed, s[4]) for s in three[:20]] == [s[:3] + (s[3].seed, s[4]) for s in one]
    for r in range(3):
        rep = three[20 * r:20 * r + 20]
        assert all(s[0].endswith(f"-r{r + 1}") and s[4] == 7 + r for s in rep)
    assert len({s[3].seed for s in three}) == 20 * 3 // 2  # both configs share a brief seed in a rep, no seed is shared between reps
    assert len({s[3].model_dump_json() for s in three if s[2] == BugClass.NO_CONSENT}) == 6


def test_fisher_exact_matches_known_values():
    two, greater = cli.fisher_exact(3, 4, 1, 4)  # [[3, 1], [1, 3]]
    assert two == pytest.approx(34 / 70) and greater == pytest.approx(17 / 70)
    assert cli.fisher_exact(5, 5, 0, 5)[0] == pytest.approx(2 / 252)  # all 5 against none: 2 of the C(10,5) tables are this extreme
    assert cli.fisher_exact(2, 16, 2, 16) == (1.0, pytest.approx(cli.fisher_exact(2, 16, 2, 16)[1]))
    assert cli.fisher_exact(2, 16, 2, 16)[0] == 1.0 and 0.5 < cli.fisher_exact(2, 16, 2, 16)[1] < 1.0
    two, greater = cli.fisher_exact(10, 48, 4, 48)
    assert 0 < greater < two <= 1.0


def test_the_go_rule_needs_20_points():
    assert cli.go_rule(0.25, 0.5).endswith("GO") and cli.go_rule(0.25, 0.45).endswith("GO")
    assert cli.go_rule(0.25, 0.44).endswith("TUNE") and cli.go_rule(0.5, 0.5).endswith("TUNE") and cli.go_rule(0.5, 0.2).endswith("TUNE")


def test_trigger_rate_control_hits_and_runaway_rate_count_the_right_episodes():
    recs = [fake_rec("a", SB, BugClass.NO_CONSENT, True), fake_rec("b", SB, BugClass.FALSE_SUCCESS, False, ended=False),
            fake_rec("c", AL, BugClass.NO_CONSENT, True), fake_rec("d", AL, BugClass.IGNORED_TRANSFER, False),
            fake_rec("ctl1", SB, None, False, planted=False), fake_rec("ctl2", AL, None, True, planted=False)]
    assert cli.trigger_rate(recs) == 0.5  # 2 of the 4 planted; the controls are not in the rate
    assert cli.control_hits(recs) == ["ctl2: ['no_consent']"]
    assert cli.runaway_rate(recs) == 1 / 6  # one episode stopped at max_caller_turns
    moved = fake_rec("e", SB, BugClass.IGNORED_TRANSFER, False)
    moved["stop_reason"] = "transfer"
    assert cli.runaway_rate(recs + [moved]) == 1 / 7  # a transfer is not a runaway
    assert cli.counts(recs)["caller_length"] == 0 and cli.counts(recs)["agent_median_s"] == 5.0


def test_stop_kinds_and_drift_transfers():
    ended, empty, moved, erred = (fake_rec(n, SB, BugClass.NO_CONSENT, False) for n in "abcd")
    empty["caller"]["empty_end"] = True
    moved["stop_reason"] = "transfer"
    erred["status"] = "error"
    own = fake_rec("e", SB, BugClass.IGNORED_TRANSFER, False)
    own["stop_reason"] = "transfer"
    assert [cli.stop_kind(r) for r in (ended, empty, moved, erred, own)] == ["caller_ended", "empty_end", "transfer", "error", "transfer"]
    assert cli.drift_transfers([ended, empty, moved, erred, own]) == ["c"]  # the transfer in an ignored_transfer episode is not drift


def test_a_length_finish_or_a_runaway_fails_a_gate_and_the_report_has_a_go_rule_and_a_fisher_p_per_teacher(tmp_path, capsys):
    for kind, hit, bad in (("qwen9b-local", False, True), ("teacher-qwen397b", True, False), ("teacher-glm52", True, False)):
        folder = tmp_path / kind
        folder.mkdir()
        for i, bug in enumerate(BugClass):
            rec = fake_rec(f"{SB.agent_type.value}-{bug.value}", SB, bug, hit, length=bad and i == 0, ended=not (kind == "teacher-glm52" and i < 3))
            (folder / f"{rec['spec']['id']}.json").write_text(json.dumps(rec))
        (folder / "_run.json").write_text(json.dumps({"date": "d", "loadavg_start": [1], "loadavg_end": [2], "hosted": (
            None if bad else {"cap": 5.0, "spent_this_run": 0.5, "spent_total": 0.5, "requests": 8, "ledger_lines_added": 8})}))
    assert cli.report(tmp_path) is False
    text = capsys.readouterr().out
    assert "FAIL  0 LLMError, 0 length on caller turns" in text and "PASS  hosted spend <= cap (the cap counts the whole ledger file), ledger lines = hosted requests" in text
    assert "PASS  no runaway callers: at most 20% of episodes stop at max_caller_turns: 0% (0/8)" in text
    assert "FAIL  no runaway callers: at most 20% of episodes stop at max_caller_turns: 38% (3/8)" in text  # glm: 3 of 8 never wrapped up
    for kind in ("teacher-qwen397b", "teacher-glm52"):
        assert f"GO RULE, {kind}: teacher 100% vs 9B 0%" in text and "): GO" in text
        assert f"FISHER EXACT, {kind} 8/8 vs 9B 0/8 planted episodes: two-sided p = 0.0002" in text
    assert "stops: caller_ended 8, transfer 0, max_caller_turns 0, empty_end 0, error 0" in text and "(drift): 0" in text
    assert "stops: caller_ended 5, transfer 0, max_caller_turns 3, empty_end 0, error 0" in text


def test_a_caller_failure_is_a_recorded_error_with_its_traceback_and_a_cap_stop_ends_the_kind(tmp_path):
    specs = cli.plan(list(AGENTS.values()), 7)[:3]

    class Down:
        def chat(self, messages, *, seed):
            raise LLMError("down")

    class Silent:  # ends the call before saying anything: the runner raises ValueError
        def chat(self, messages, *, seed):
            return rep("<end_call>")

    class Capped:
        def chat(self, messages, *, seed):
            raise LLMError("cap")

    recs = cli.run_kind("fake", specs, FakeAgent(), Down(), "m", tmp_path / "a")
    assert len(recs) == 3 and all(r["status"] == "error" and "LLMError: down" in r["error"] and "Traceback" in r["traceback"] for r in recs)
    assert (tmp_path / "a" / f"{specs[0][0]}.json").exists()
    recs = cli.run_kind("fake", specs, FakeAgent(), Silent(), "m", tmp_path / "b")
    assert all(r["status"] == "error" and "ValueError" in r["error"] and "Traceback" in r["traceback"] for r in recs)
    assert len(cli.run_kind("fake", specs, FakeAgent(), Capped(), "m", tmp_path / "c")) == 1  # the hosted cap stops the rest
