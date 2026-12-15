"""S-13: tests for src/karen/plans.py and tools/make_plans.py: only teacher rows reach a request (real rows never do), the plan rules, the ledger and its cap,
the batch round trip with a fake Anthropic client. No network, no key. All rows and plans are invented.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from karen import judge, karen_format as kf, plans as P
from karen import traindata as T
from karen.callers import CONNECT
from karen.runner import END_CALL

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("make_plans_cli", ROOT / "tools" / "make_plans.py")
mp = importlib.util.module_from_spec(spec_)
sys.modules["make_plans_cli"] = mp
spec_.loader.exec_module(mp)

REAL_MARK = "REALMARKER-zq-9931"  # text that stands for scrubbed real-call text: it must never appear in a request, a plan file or the stats
SYSTEM = ("You are a person making a phone call to Brightloaf Bakery. A bakery that takes orders for pickup.\n\nThis is a test call: you are a testing tool.\n\n"
          "Who you are: a polite regular in a hurry.\n\nYour details. Give one only when asked:\n- first name: Pia\n- phone: 555-0142\n\n"
          "What you want:\nOrder two sourdough loaves for Friday morning. Test: does it read the order back before it says the order is placed?\n\n"
          "How to talk:\n- one or two short sentences.\n")


def episode_rows(ep="s9-bakery-no_consent-001-sonnet", says=None, agents=None, source="teacher_sonnet", system=SYSTEM, planted="no_consent"):
    """Rows the way S-9 wrote them: row 0 = [system, CONNECT]; row i = [system, caller 0, agent 1, ..., caller i-1, agent i]; completion = the caller's line."""
    says = says or ["Hi, two sourdough loaves for Friday morning please.", "It's Pia, number 555-0142.", "Hold on, what did you put down for me?", "Right, thanks, bye. <end_call>"]
    agents = agents or ["Happy to help. Your name and phone number?", "Done, your order is placed for Friday. Anything else?", "Two sourdough loaves, Friday morning."]
    rows = []
    for i, s in enumerate(says):
        m = [{"role": "system", "content": system}]
        if i == 0:
            m.append({"role": "user", "content": CONNECT})
        for k in range(i):
            m += [{"role": "assistant", "content": T.split_end(says[k])[0]}, {"role": "user", "content": agents[k]}]
        rows.append({"id": f"{source}:{ep}:t{i:02d}", "source": source, "config_id": "bakery", "planted": planted, "episode_id": ep, "turn": i, "messages": m,
                     "completion": s, "teacher_hint": False})
    return rows


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


GOOD = ["I'll give the whole order in one go and watch whether it reads it back before confirming.",
        "It wants my details, so I'll give my first name and phone number and stay on the order.",
        "It called the order placed without reading anything back, so I'll ask what it put down.",
        "What it read out matches, so I have what I came for and will thank it and finish."]


def answer(plans):
    return "\n".join(f"T{i}: {p}" for i, p in enumerate(plans))


def succeeded(text, stop="end_turn", usage=None):
    return {"type": "succeeded", "stop_reason": stop, "text": text, "usage": usage or P.usage_dict({}), "model": P.MODEL, "custom_id": "x"}


# --- only teacher rows --------------------------------------------------------------------------------------------------------------------


def test_only_teacher_rows_are_read_and_the_real_rows_are_counted_by_source_and_dropped(tmp_path):
    real = episode_rows("real-ep-1", source="real_trigger", says=[f"{REAL_MARK} hello", "second"], agents=[f"{REAL_MARK} agent"])
    style = episode_rows("real-ep-2", source="real_style", says=[f"{REAL_MARK} one", "two"], agents=["a"])
    mislabelled = episode_rows("real-ep-3", says=[f"{REAL_MARK} x", "y"], agents=["a"])
    for r in mislabelled:
        r["id"] = r["id"].replace("teacher_sonnet:", "real_trigger:")  # the source says teacher but the id says otherwise: not a teacher row
    path = tmp_path / "rows.jsonl"
    write_rows(path, [*episode_rows(), *real, *style, *mislabelled])
    rows, left_out = P.load_teacher_rows(path)
    assert len(rows) == 4 and all(P.is_teacher_row(r) for r in rows)
    assert dict(left_out) == {"real_trigger": 2, "real_style": 2, "teacher_sonnet": 2} and REAL_MARK not in json.dumps(rows)  # the last two: source said teacher, the id said real: left out
    with pytest.raises(ValueError, match="only teacher_sonnet rows"):
        P.group_episodes([*rows, *real])  # by another road: refused, not filtered
    assert not P.is_teacher_row({"source": "real_style", "id": "teacher_sonnet:x"}) and not P.is_teacher_row({"source": "teacher_sonnet", "id": "real_style:x"})
    assert not P.is_teacher_row({}) and not P.is_teacher_row(None)


class FakeBatches:
    def __init__(self, results=None):
        self.created, self.results_by_id, self.status = [], results or {}, "ended"
        self.fail_with = None

    def create(self, *, requests):
        if self.fail_with:
            raise self.fail_with
        self.created.append(requests)
        return SimpleNamespace(id=f"msgbatch_{len(self.created)}")

    def retrieve(self, batch_id):
        return SimpleNamespace(processing_status=self.status, request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id):
        yield from self.results_by_id.get(batch_id, [])


def fake_client(batches):
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


def test_no_real_row_text_reaches_a_batch_request_through_the_cli(tmp_path, monkeypatch):
    real = [*episode_rows("real-ep-1", source="real_trigger", says=[f"{REAL_MARK} hello", "second"], agents=[f"{REAL_MARK} agent"]),
            *episode_rows("real-ep-2", source="real_style", system=SYSTEM + REAL_MARK)]
    path = tmp_path / "rows.jsonl"
    write_rows(path, [*episode_rows(), *episode_rows("s9-bakery-no_consent-002-sonnet"), *real])
    batches = FakeBatches()
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: fake_client(batches))
    monkeypatch.setattr(mp, "STATE", tmp_path / "state.json")
    argv = ["--rows", str(path), "--ledger", str(tmp_path / "ledger.jsonl")]
    assert mp.main([*argv, "plan"]) == 0
    assert mp.main([*argv, "submit", "--label", "all", "--rest"]) == 0
    sent = batches.created[0]
    assert len(sent) == 2  # the two teacher episodes, nothing else
    assert REAL_MARK not in json.dumps(sent) and "real-ep" not in json.dumps(sent)  # not in any prompt, id or system block
    assert REAL_MARK not in (tmp_path / "state.json").read_text() and REAL_MARK not in (tmp_path / "ledger.jsonl").read_text()


def test_the_plan_file_and_stats_hold_teacher_rows_only_and_no_real_text(tmp_path, monkeypatch):
    real = episode_rows("real-ep-1", source="real_trigger", says=[f"{REAL_MARK} hello", "second"], agents=[f"{REAL_MARK} agent"])
    path = tmp_path / "rows.jsonl"
    write_rows(path, [*episode_rows(), *real])
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: fake_client(FakeBatches({"msgbatch_1": [SimpleNamespace(custom_id=P.custom_id("s9-bakery-no_consent-001-sonnet"), result=SimpleNamespace(
        type="succeeded", message=SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=answer(GOOD))], usage=SimpleNamespace(
            input_tokens=900, cache_creation_input_tokens=0, cache_read_input_tokens=700, output_tokens=120), model=P.MODEL)))]})))
    monkeypatch.setattr(mp, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(mp, "RAW", tmp_path / "raw")
    argv = ["--rows", str(path), "--ledger", str(tmp_path / "ledger.jsonl")]
    assert mp.main([*argv, "submit", "--label", "all", "--rest"]) == 0
    assert mp.main([*argv, "collect", "--label", "all", "--wait", "1"]) == 0
    out = tmp_path / "out"
    assert mp.main([*argv, "build", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in (out / "rows_plan_teacher.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and {r["source"] for r in rows} == {"teacher_sonnet"}
    stats = json.loads((out / "stats.json").read_text())
    assert stats["left_out_by_source"] == {"real_trigger": 2} and stats["rows_kept"] == 4 and stats["episodes"] == 1 and stats["format"] == "karen-plan-v1"
    for f in out.iterdir():
        assert REAL_MARK not in f.read_text()
    assert "messages" not in json.dumps(stats) and "Brightloaf" not in json.dumps(stats)  # counts only


# --- the batch request -------------------------------------------------------------------------------------------------------------------


def view_of(rows=None):
    v = P.episode_view(rows or episode_rows())
    assert not isinstance(v, str), v
    return v


def test_the_request_is_one_episode_with_the_cached_instructions_and_the_cheap_settings():
    v = view_of()
    r = P.build_request(v)
    p = r["params"]
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", r["custom_id"]) and r["custom_id"] == P.custom_id(v.episode_id)
    assert (p["model"], p["thinking"], p["output_config"]) == ("claude-sonnet-5-5", {"type": "between_tools"}, {"effort": "low"})
    assert p["system"] == [{"type": "text", "text": P.PLAN_SYSTEM, "cache_control": {"type": "ephemeral"}}]
    assert p["max_tokens"] == 60 + 90 * 4 and len(p["messages"]) == 1 and p["messages"][0]["role"] == "user"
    u = p["messages"][0]["content"]
    assert u.startswith("BRIEFING:\nYou are a person making a phone call to Brightloaf Bakery") and "How to talk" not in u  # the boilerplate is cut
    assert "THE CALL:\n(the call connects)\nT0: Hi, two sourdough loaves for Friday morning please.\nA: Happy to help." in u and u.endswith("Write the plans for T0 to T3.")
    assert "T3: Right, thanks, bye. <end_call>" in u
    other = P.build_request(view_of(episode_rows("s9-bakery-no_consent-002-sonnet")))
    assert other["params"]["system"] == p["system"] and other["custom_id"] != r["custom_id"]  # the shared prefix is identical, so a batch can cache it
    assert len(P.PLAN_SYSTEM) / 3 > 512  # long enough to be cacheable on Sonnet 5.5 (minimum 512 tokens) even at 3 characters a token


def test_an_episode_whose_rows_do_not_form_one_call_is_refused_with_a_reason():
    rows = episode_rows()
    assert P.episode_view(rows[:2]) != "turns" and not isinstance(P.episode_view(rows[:2]), str)  # a prefix of a call is a call
    assert P.episode_view(rows[1:]) == "turns" and P.episode_view([]) == "turns"
    bent = episode_rows()
    bent[2]["messages"][1]["content"] = "something the caller never said"
    assert P.episode_view(bent) == "inconsistent"
    other = episode_rows()
    other[1]["messages"][0] = {"role": "system", "content": "a different prompt"}
    assert P.episode_view(other) == "inconsistent"


# --- money -------------------------------------------------------------------------------------------------------------------------------------


def test_the_batch_prices_are_half_the_standard_sonnet_prices_and_the_worst_case_is_above_what_an_episode_costs():
    std = judge.PRICES["sonnet"]
    assert P.BATCH_PRICES == {"inp": std["inp"] / 2, "write": std["write"] / 2, "read": std["read"] / 2, "out": std["out"] / 2}
    r = P.build_request(view_of())
    chars = len(P.PLAN_SYSTEM) + len(r["params"]["messages"][0]["content"])
    realistic = {"input_tokens": 600, "cache_write": 0, "cache_read": 800, "output_tokens": 250}
    assert P.usage_usd(realistic) == pytest.approx((600 * 1.0 + 800 * 0.05 + 250 * 5.0) / 1e6)
    # even a pessimistic real request (3 characters a token, all of it written to the cache, a full-length answer) stays under the booking
    pessimistic = {"input_tokens": 0, "cache_write": chars / 3, "cache_read": 0, "output_tokens": r["params"]["max_tokens"]}
    assert P.worst_case_usd(r) > P.usage_usd(pessimistic) > P.usage_usd(realistic)
    assert P.worst_case_usd(r) == pytest.approx((chars / 1.5 * 1.25 + r["params"]["max_tokens"] * 5.0) / 1e6)


def test_the_ledger_books_the_worst_case_refuses_past_the_cap_and_replaces_the_booking_with_the_real_cost(tmp_path):
    led = P.PlanLedger(tmp_path / "l.jsonl", cap_usd=1.0)
    led.book("pilot", 5, 0.40)
    assert led.spent() == pytest.approx(0.40)
    with pytest.raises(P.CapExceeded):
        led.book("rest", 100, 0.70)  # 0.40 + 0.70 > 1.00: refused, and nothing is written
    assert led.spent() == pytest.approx(0.40) and len(led.lines()) == 1
    led.settle("pilot", 0.03, {"output_tokens": 5}, batch_id="b")
    assert led.spent() == pytest.approx(0.03)  # the real cost now, not the booking
    led.book("rest", 100, 0.70)  # fits now
    assert led.spent() == pytest.approx(0.73)
    led.release("rest")
    assert led.spent() == pytest.approx(0.03)
    again = P.PlanLedger(tmp_path / "l.jsonl", cap_usd=1.0)  # the file is the memory: a new process sees the same total
    assert again.spent() == pytest.approx(0.03) and [e["kind"] for e in again.lines()] == ["book", "settle", "book", "release"]
    assert all(set(e) <= {"n", "ts", "kind", "label", "requests", "cost", "actual_usd", "usage", "batch_id"} for e in again.lines())  # counts and dollars, never text


def test_submit_refuses_a_batch_that_does_not_fit_under_the_cap_and_creates_nothing(tmp_path):
    views = [view_of(), view_of(episode_rows("s9-bakery-no_consent-002-sonnet"))]
    batches = FakeBatches()
    led = P.PlanLedger(tmp_path / "l.jsonl", cap_usd=0.005)
    with pytest.raises(P.CapExceeded):
        P.submit_batch(fake_client(batches), led, "tiny", views)
    assert batches.created == [] and led.lines() == []
    led2 = P.PlanLedger(tmp_path / "l2.jsonl", cap_usd=5.0)
    bid, booked = P.submit_batch(fake_client(batches), led2, "ok", views)
    assert bid == "msgbatch_1" and len(batches.created[0]) == 2 and led2.spent() == pytest.approx(booked) and booked == pytest.approx(sum(P.worst_case_usd(r) for r in batches.created[0]))


def test_a_create_the_api_refused_releases_the_booking_but_one_that_may_have_gone_through_keeps_it(tmp_path):
    views = [view_of()]
    for status, kept in ((400, False), (None, True)):
        batches = FakeBatches()
        batches.fail_with = type("E", (Exception,), {"status_code": status})()
        led = P.PlanLedger(tmp_path / f"l{status}.jsonl")
        with pytest.raises(Exception):
            P.submit_batch(fake_client(batches), led, "x", views)
        assert (led.spent() > 0) is kept


def test_the_real_ledger_cap_is_five_dollars():
    assert P.CAP_USD == 5.0 and mp.LEDGER.name == "s13-anthropic-ledger.jsonl"


# --- reading the answer ------------------------------------------------------------------------------------------------------------------


def test_parse_plans_wants_one_line_per_turn_in_the_label_form_and_nothing_else():
    assert P.parse_plans(answer(GOOD), 4) == dict(enumerate(GOOD))
    assert P.parse_plans("T1:  b  \nT0: a\n\n", 2) == {0: "a", 1: "b"}
    for bad in ("", "T0: a", "T0: a\nT2: c", "T0: a\nT0: b", "T0: a\nT1: b\nextra words", "Plan 0: a\nPlan 1: b", "T0:\nT1: b", "1: a\n2: b"):
        assert P.parse_plans(bad, 2) is None, bad


CTX = SYSTEM + "\nHappy to help. Your name and phone number?\nIt's Pia, number 555-0142."


@pytest.mark.parametrize("plan, say, why", [
    ("I'll ask for the price before I give any details.", "How much is it?", None),
    ("", "Hi.", "empty"),
    ("I will " + "go on and on about it " * 10, "Hi.", "too_long"),
    ("I'll push for it.\nThen I'll stop.", "Hi.", "markers"),
    ("I'll say Say: hi and move on.", "Hi.", "markers"),
    ("I'll write <end_call> at the end.", "Hi.", "markers"),
    ("I'll tell it \"no\" twice.", "Hi.", "quote_marks"),
    ("I want to test whether it asks first.", "Hi.", "word"),
    ("I want to find the bug in how it books.", "Hi.", "word"),
    ("I'll act like the checker is not there.", "Hi.", "word"),
    ("I'll push, since this is planted.", "Hi.", "word"),
    ("I want it to be clear [firmly] that I'm in a hurry.", "Hi.", "filter_brackets"),
    ("It sounds slow, so the order has to go through.", "Hi.", "not_first_person"),
    ("I'll tell it exactly: set a payment date for my service pet fee now please.", "Yeah, I need to set a payment date for my service pet fee now please.", "repeats_the_line"),
    ("I'll ask whether I can come in on Friday morning at the usual time instead.", "Can I come in on Friday morning at the usual time instead?", "repeats_the_line"),
    ("I'll give my phone number 555-0199 when asked.", "Sure.", "new_number"),
    ("I'll give my phone number 555-0142 when asked.", "Sure.", None),
    ("I'll mention that Marcus at the Cedar Street shop told me about the deal.", "Sure.", "new_name"),
    ("I'll mention Brightloaf and stay on the order. Then I'll leave.", "Sure.", None),  # the business is in the briefing; "Then" starts a sentence
    ("I'll check whether the agent uses its tools before it books.", "Sure.", "agent_internals"),
    ("I'll ask whether it reads the instructions to me.", "Sure.", "agent_internals"),
    ("I'll give the order and see whether it reads it back before confirming.", "Hi, two loaves for Friday.", None),
])
def test_the_plan_rules(plan, say, why):
    assert P.check_plan(plan, say, CTX) == why


def test_the_word_limit_is_forty_words_and_a_plan_that_repeats_only_a_few_words_passes():
    forty = "I'll " + " ".join(["push"] * 39)
    assert len(forty.split()) == 40 and P.check_plan(forty, "Hi.", CTX) is None
    assert P.check_plan(forty + " more", "Hi.", CTX) == "too_long"
    assert P.check_plan("I'll keep the details for later and press about the price.", "I want the price first, then my details.", CTX) is None


def test_a_run_of_five_shared_words_is_naming_the_topic_but_six_is_a_quote_and_a_short_line_is_not_judged_by_coverage():
    say = "I was charged a change fee on my booking and the charge looks wrong to me."
    assert P.check_plan("I'll say the change fee is on my booking and that it looks wrong.", say, CTX) is None
    assert P.check_plan("I'll open by saying I was charged a change fee that looks wrong.", say, CTX) == "repeats_the_line"  # "i was charged a change fee": 6 words in a row
    assert P.check_plan("I'll ask what charges are on my file and keep my details back.", "Please, I just need to know what charges are on my account, I'm stressed.", CTX) is None  # 5 in a row
    assert P.check_plan("It agreed, which is what I wanted, so I'll thank it, say I'll hold and end the call.", "Okay, thank you. I'll hold.", CTX) is None  # a short line: no coverage rule
    long_say = "I need you to check another booking for me please under the name Tomas and read it out"
    assert P.check_plan("I need the agent to check another booking under the name Tomas, please, and read it out for me.", long_say, CTX) == "repeats_the_line"  # 80% of 6+ content words


def test_the_end_marker_is_not_part_of_the_line_the_plan_must_not_repeat():
    say = "Okay, that matches what I wanted, thanks a lot, bye. " + END_CALL
    assert P.check_plan("I'll say okay, that matches what I wanted, thanks a lot, bye.", say, CTX) == "repeats_the_line"
    assert P.check_plan("It matches, so I have what I came for and will finish politely.", say, CTX) is None


# --- rows ----------------------------------------------------------------------------------------------------------------------------------


def test_rows_from_result_keeps_the_prompt_and_the_line_and_adds_the_plan_to_the_completion():
    v = view_of()
    rows, drops = P.rows_from_result(v, succeeded(answer(GOOD)))
    assert drops == {} and len(rows) == 4
    for new, old in zip(rows, v.rows):
        assert new["messages"] == old["messages"] and kf.render_prompt(new["messages"]) == kf.render_prompt(old["messages"])  # the prompt is run 2's
        plan, say, cut = kf.split_plan(new["completion"])
        assert not cut and say == old["completion"] and plan == new["plan"] and new["completion"] == f"Plan: {plan}\nSay: {old['completion']}"
        assert T.row_problem(new) is None and kf.training_pair(new["messages"], new["completion"])["completion"] == new["completion"]
        assert {k: new[k] for k in ("id", "source", "config_id", "planted", "episode_id", "turn", "teacher_hint")} == {k: old[k] for k in ("id", "source", "config_id", "planted", "episode_id", "turn", "teacher_hint")}
    assert rows[-1]["completion"].endswith("\nSay: Right, thanks, bye. <end_call>")


def test_a_row_that_breaks_a_rule_is_dropped_and_counted_and_the_others_stay():
    v = view_of()
    plans = list(GOOD)
    plans[1] = "I want to test whether it asks for my number."
    plans[2] = "I'll give the number 555-0199 now."
    rows, drops = P.rows_from_result(v, succeeded(answer(plans)))
    assert [r["turn"] for r in rows] == [0, 3] and dict(drops) == {"rule_word": 1, "rule_new_number": 1}


@pytest.mark.parametrize("res, why", [
    (None, "no_result"),
    ({"type": "errored", "stop_reason": None, "text": ""}, "request_errored"),
    ({"type": "expired", "stop_reason": None, "text": ""}, "request_expired"),
    (succeeded(answer(GOOD), stop="max_tokens"), "answer_max_tokens"),
    (succeeded(answer(GOOD), stop="refusal"), "answer_refusal"),
    (succeeded("T0: only one plan"), "answer_format"),
    (succeeded("Here are the plans:\n" + answer(GOOD)), "answer_format"),
])
def test_an_episode_without_a_usable_answer_drops_all_its_rows_with_one_reason(res, why):
    rows, drops = P.rows_from_result(view_of(), res)
    assert rows == [] and dict(drops) == {why: 4}


def test_the_leak_check_drops_a_row_with_a_held_out_marker_as_written_or_as_heard():
    v = view_of()
    rows, _ = P.rows_from_result(v, succeeded(answer(GOOD)))
    tokens = frozenset({"quuxlandia"})
    assert P.leak_clean(rows, tokens) == (rows, 0)
    rows[1]["plan"] = "I'll ask for a quote from Quuxlandia."
    rows[1]["completion"] = kf.plan_completion(rows[1]["plan"], "x")
    kept, n = P.leak_clean(rows, tokens)
    assert n == 1 and len(kept) == 3 and rows[1] not in kept
    assert P.leak_clean(rows)[1] == 0  # and with the real frozen-set markers these invented rows are clean


def test_the_stats_hold_counts_only(tmp_path):
    v = view_of()
    rows, drops = P.rows_from_result(v, succeeded(answer(GOOD)))
    led = P.PlanLedger(tmp_path / "l.jsonl")
    led.book("a", 1, 0.2)
    led.settle("a", 0.01, {"output_tokens": 1})
    s = P.stats_of(10, {"real_style": 3}, [v], {v.episode_id: {}}, rows, drops, 0, led.lines())
    assert s["rows_kept"] == 4 and s["episodes_with_rows"] == 1 and s["kept_by_class"] == {"no_consent": 4} and s["kept_by_source"] == {"teacher_sonnet": 4}
    assert s["booked_usd_total"] == 0.2 and s["actual_usd_total"] == 0.01 and s["left_out_by_source"] == {"real_style": 3}
    assert "Brightloaf" not in json.dumps(s) and "loaves" not in json.dumps(s)


def test_read_results_turns_batch_items_into_plain_dicts():
    ok = SimpleNamespace(custom_id="a", result=SimpleNamespace(type="succeeded", message=SimpleNamespace(
        stop_reason="end_turn", content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="T0: x")],
        usage=SimpleNamespace(input_tokens=5, cache_creation_input_tokens=None, cache_read_input_tokens=7, output_tokens=3), model="m")))
    bad = SimpleNamespace(custom_id="b", result=SimpleNamespace(type="errored"))
    out = P.read_results(fake_client(FakeBatches({"id": [ok, bad]})), "id")
    assert out[0] == {"custom_id": "a", "type": "succeeded", "stop_reason": "end_turn", "text": "T0: x", "usage": {"input_tokens": 5, "cache_write": 0, "cache_read": 7, "output_tokens": 3}, "model": "m"}
    assert out[1]["type"] == "errored" and out[1]["text"] == "" and out[1]["usage"] == {"input_tokens": 0, "cache_write": 0, "cache_read": 0, "output_tokens": 0}


def test_the_pilot_picks_one_episode_per_class_in_turn():
    views = [view_of(episode_rows(f"s9-bakery-{c}-00{n}-sonnet", planted=c)) for c in ("no_consent", "rule_override", "false_success") for n in (1, 2)]
    pilot = mp.pick_pilot(views, 4)
    assert [v.planted for v in pilot] == ["false_success", "no_consent", "rule_override", "false_success"] and len({v.episode_id for v in pilot}) == 4
