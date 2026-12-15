"""S-9: karen.claude_caller. No network: a fake Anthropic client and a fake sleep. All text invented."""
import json
import threading
from datetime import date
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from karen import checker, judge
from karen.briefs import make_brief
from karen.callers import CONNECT, ModelCaller
from karen.claude_caller import BACKOFF_S, RETRIES, ClaudeCaller, LockedBudget, never_reached, worst_case
from karen.config import BugClass, load_all
from karen.llm import LLMError
from karen.runner import END_CALL
from shipped import shipped_only
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)
MSGS = [{"role": "system", "content": "You are a caller."}, {"role": "user", "content": CONNECT}]


def usage(i=100, o=20, w=0, r=0):
    return SimpleNamespace(input_tokens=i, output_tokens=o, cache_creation_input_tokens=w, cache_read_input_tokens=r)


def resp(text="Hello there.", stop="end_turn", u=None, blocks=None):
    content = blocks if blocks is not None else [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=content, stop_reason=stop, usage=u or usage(), model="fake-model")


class Fake:
    """messages.create returns / raises the canned items in order."""

    def __init__(self, *items):
        self.items, self.calls = list(items), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.items[len(self.calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item


def make(tmp_path, teacher, *items, cap=5.0):
    budget = LockedBudget(cap, tmp_path / "a.jsonl")
    fake = Fake(*items)
    slept = []
    return ClaudeCaller(teacher, budget, client=fake, sleep=slept.append), fake, budget, slept


def lines(budget):
    return [json.loads(x) for x in budget.ledger.read_text().splitlines() if x.strip()]


def err(cls):
    return cls.__new__(cls)  # the SDK class without a response object: only its type is used


def test_sonnet_request_uses_between_tools_effort_cache_control_and_no_sampling(tmp_path):
    c, fake, budget, _ = make(tmp_path, "sonnet", resp())
    r = c.chat(MSGS, seed=5)
    kw = fake.calls[0]
    assert kw["model"] == "claude-sonnet-5-5" and kw["thinking"] == {"type": "between_tools"} and kw["output_config"] == {"effort": "medium"}
    assert kw["cache_control"] == {"type": "ephemeral"} and kw["max_tokens"] == 300
    assert not {"temperature", "top_p", "top_k"} & set(kw)
    assert kw["system"] == "You are a caller." and kw["messages"] == [{"role": "user", "content": CONNECT}]
    assert (r.text, r.finish_reason, r.tool_calls, r.input_tokens, r.output_tokens) == ("Hello there.", "stop", (), 100, 20)


def test_haiku_request_turns_thinking_off_with_disabled(tmp_path):
    c, fake, _, _ = make(tmp_path, "haiku", resp())
    c.chat(MSGS, seed=1)
    kw = fake.calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["thinking"] == {"type": "disabled"} and kw["output_config"] == {"effort": "low"}


def test_input_tokens_count_the_cache_too_and_the_ledger_prices_them(tmp_path):
    c, _, budget, _ = make(tmp_path, "sonnet", resp(u=usage(i=50, o=10, w=400, r=1000)))
    r = c.chat(MSGS, seed=1)
    assert r.input_tokens == 1450
    (line,) = lines(budget)
    p = judge.PRICES["sonnet"]
    assert line["cost"] == pytest.approx((50 * p["inp"] + 400 * p["write"] + 1000 * p["read"] + 10 * p["out"]) / 1e6)
    assert (line["stage"], line["model"], line["ok"]) == ("sonnet", "claude-sonnet-5-5", True)


def test_max_tokens_is_finish_length_and_thinking_blocks_are_skipped(tmp_path):
    blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Half a sen")]
    c, _, _, _ = make(tmp_path, "sonnet", resp(stop="max_tokens", blocks=blocks))
    r = c.chat(MSGS, seed=1)
    assert (r.text, r.finish_reason) == ("Half a sen", "length")


def test_refusal_is_an_llm_error_and_is_counted_and_booked(tmp_path):
    c, _, budget, _ = make(tmp_path, "sonnet", resp(text="", stop="refusal"))
    with pytest.raises(LLMError, match="refusal"):
        c.chat(MSGS, seed=1)
    assert c.refusals == 1 and lines(budget)[0]["ok"] is False


def test_cap_stops_before_the_request(tmp_path):
    c, fake, _, _ = make(tmp_path, "sonnet", resp(), cap=0.0)
    with pytest.raises(LLMError, match="^cap$"):
        c.chat(MSGS, seed=1)
    assert fake.calls == []


def test_a_cap_just_under_one_request_stops_the_second_one(tmp_path):
    one = worst_case("sonnet", len("You are a caller.") + len(CONNECT), 300)
    c, fake, budget, _ = make(tmp_path, "sonnet", resp(u=usage(i=10, o=5)), resp(), cap=one * 1.5)
    c.chat(MSGS, seed=1)
    budget.charge("sonnet", "m", 0, True, "end_turn", usage(i=1_000_000, o=0))  # spend that another process added
    with pytest.raises(LLMError, match="^cap$"):
        c.chat(MSGS, seed=1)
    assert len(fake.calls) == 1


def test_a_429_is_sent_again_after_a_wait_and_every_attempt_has_a_ledger_line(tmp_path):
    c, fake, budget, slept = make(tmp_path, "haiku", err(anthropic.RateLimitError), err(anthropic.InternalServerError), resp("Fine."))
    r = c.chat(MSGS, seed=1)
    assert r.text == "Fine." and c.requests == 3 and c.retries == 2 and slept == list(BACKOFF_S[:2])
    ls = lines(budget)
    assert [x["ok"] for x in ls] == [False, False, True] and ls[0]["cost"] == 0 and ls[1]["cost"] == 0 and ls[2]["cost"] > 0


def test_retries_run_out(tmp_path):
    c, fake, _, slept = make(tmp_path, "haiku", *[err(anthropic.RateLimitError)] * (RETRIES + 1))
    with pytest.raises(LLMError, match="RateLimitError"):
        c.chat(MSGS, seed=1)
    assert len(fake.calls) == RETRIES + 1 and len(slept) == RETRIES


def test_a_timeout_may_have_been_billed_so_the_worst_case_is_booked_and_it_is_retried(tmp_path):
    c, _, budget, _ = make(tmp_path, "sonnet", err(anthropic.APITimeoutError), resp())
    c.chat(MSGS, seed=1)
    first, second = lines(budget)
    assert first["ok"] is False and first["cost"] > 0.003 and second["ok"] is True


def conn_err(cause):
    e = anthropic.APIConnectionError.__new__(anthropic.APIConnectionError)
    e.__cause__ = cause
    return e


def test_a_connection_that_was_never_made_cannot_have_been_billed_so_it_books_zero_and_is_retried(tmp_path):
    c, fake, budget, slept = make(tmp_path, "sonnet", *[conn_err(httpx.ConnectError("nodename nor servname provided"))] * 2, resp())
    r = c.chat(MSGS, seed=1)
    ls = lines(budget)
    assert r.text == "Hello there." and slept == list(BACKOFF_S[:2])
    assert [x["ok"] for x in ls] == [False, False, True] and ls[0]["cost"] == 0 and ls[1]["cost"] == 0 and ls[0]["stop"] == "APIConnectionError"
    assert budget.spent == pytest.approx(ls[2]["cost"])


def test_an_outage_that_never_clears_costs_nothing_and_ends_as_an_error(tmp_path):
    c, fake, budget, _ = make(tmp_path, "sonnet", *[conn_err(httpx.ConnectError("down"))] * (RETRIES + 1))
    with pytest.raises(LLMError, match="APIConnectionError"):
        c.chat(MSGS, seed=1)
    assert len(fake.calls) == RETRIES + 1 and budget.spent == 0 and all(x["cost"] == 0 for x in lines(budget))


@pytest.mark.parametrize("cause", [httpx.ReadError("reset"), httpx.RemoteProtocolError("cut"), httpx.WriteError("broken pipe"), None])
def test_a_connection_that_broke_after_it_was_made_may_have_been_billed_so_the_worst_case_is_booked(tmp_path, cause):
    c, _, budget, _ = make(tmp_path, "sonnet", conn_err(cause), resp())
    c.chat(MSGS, seed=1)
    first, second = lines(budget)
    assert first["ok"] is False and first["cost"] > 0.003 and second["ok"] is True


def test_never_reached_is_only_a_failed_connect():
    assert never_reached(conn_err(httpx.ConnectError("x"))) and not never_reached(conn_err(httpx.ReadError("x")))
    assert not never_reached(err(anthropic.APITimeoutError)) and not never_reached(ValueError("x"))
    timeout = err(anthropic.APITimeoutError)
    timeout.__cause__ = httpx.ConnectError("x")
    assert not never_reached(timeout)  # a timeout may have reached the server, whatever its cause


def test_a_400_is_not_retried_and_is_booked_at_the_worst_case(tmp_path):
    c, fake, budget, slept = make(tmp_path, "sonnet", err(anthropic.BadRequestError))
    with pytest.raises(LLMError, match="BadRequestError"):
        c.chat(MSGS, seed=1)
    assert len(fake.calls) == 1 and slept == [] and lines(budget)[0]["cost"] > 0


def test_messages_must_start_with_system_and_end_with_a_user_turn(tmp_path):
    c, fake, _, _ = make(tmp_path, "sonnet", resp())
    with pytest.raises(ValueError, match="system"):
        c.chat([{"role": "user", "content": "x"}], seed=1)
    with pytest.raises(ValueError, match="user turn"):
        c.chat([*MSGS, {"role": "assistant", "content": "Hi"}], seed=1)
    with pytest.raises(ValueError, match="non-empty"):
        c.chat([MSGS[0], {"role": "user", "content": " "}], seed=1)
    assert fake.calls == []


def test_an_unrecorded_paid_request_stops_everything(tmp_path):
    c, fake, budget, _ = make(tmp_path, "sonnet", resp())
    budget.unrecorded.append({"cost": 0.01})
    with pytest.raises(LLMError, match="^ledger$"):
        c.chat(MSGS, seed=1)
    assert fake.calls == []


def test_unknown_teacher(tmp_path):
    with pytest.raises(ValueError, match="unknown teacher"):
        ClaudeCaller("opus", LockedBudget(1, tmp_path / "a.jsonl"), client=Fake())


def test_model_caller_keeps_the_end_marker_rule_with_this_client(tmp_path):
    c, fake, _, _ = make(tmp_path, "sonnet", resp("Hi, I need a tire rotation."), resp(f"Thanks, bye. {END_CALL}"))
    brief = make_brief(CFG, BugClass.OFF_POLICY_PROMISE, 3, TODAY)
    mc = ModelCaller(c, brief, CFG, TODAY, "teacher_sonnet")
    assert mc.next_turn([]) == "Hi, I need a tire rotation."
    t = [checker.Turn(role=checker.Role.CALLER, text="Hi, I need a tire rotation."), checker.Turn(role=checker.Role.AGENT, text="")]
    assert mc.next_turn(t) == "Thanks, bye."
    assert fake.calls[1]["messages"][-1] == {"role": "user", "content": "(The agent says nothing.)"}  # an empty agent turn is never sent empty
    assert mc.next_turn([*t, checker.Turn(role=checker.Role.CALLER, text="Thanks, bye.")]) == END_CALL and len(fake.calls) == 2


def test_the_thread_total_is_per_thread(tmp_path):
    budget = LockedBudget(5.0, tmp_path / "a.jsonl")
    out = {}

    def work(name, n):
        budget.reset_thread()
        for _ in range(n):
            budget.charge("haiku", "m", 0, True, "end_turn", usage(i=1_000_000, o=0))
        out[name] = budget.thread_total()

    ts = [threading.Thread(target=work, args=(k, n)) for k, n in (("a", 1), ("b", 3))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out["a"] == pytest.approx(0.10) and out["b"] == pytest.approx(0.30)
    assert len(lines(budget)) == 4
