"""S-17b: tests for tools/agent_data_v2.py (units, twin generation, rewording, pair judges, rows, selection, export). Fake replies only: no network, no key.
All text is invented."""

import csv
import json
import random
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import agent_data as ad  # noqa: E402
import agent_data_v2 as v2m  # noqa: E402
import pair_filters as pf  # noqa: E402
from episodes import script  # noqa: E402
from karen import checker  # noqa: E402
from karen.config import BugClass, load_all  # noqa: E402
from karen.llm import Reply, ToolCall  # noqa: E402
from shipped import shipped_only  # noqa: E402
from test_agent_data import FakeModel, good_booking, text_reply, write_agents  # noqa: E402

fx = ad.fx
SB = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)
V2 = v2m.v2_cfg()
FCFG = {**fx.load_fixer_cfg(), "paraphraser_model": "fake-para"}
RUN = FCFG["run"]
BRIEF = {"me": {"phone": "555-0142"}, "other": {"phone": "555-0178"}}


def rec_of(ep: checker.Episode, name="s17x-no_consent-01", planted="no_consent", with_verdict=True) -> dict:
    hits = [h.model_dump(mode="json") for h in checker.check(SB, ep).hits] if with_verdict else []
    return {"spec": {"id": name, "config_id": ep.config_id, "planted": planted, "today": TODAY.isoformat()}, "status": "ok", "episode": ep.model_dump(mode="json"), "brief": BRIEF, "verdict": hits}


def unit_of(ep, turn, cls, kind="hit", help_kind=None, bugs=None):
    return v2m.Unit2(kind, "s17x-ep-01", SB.id, turn, cls, bugs or ([cls] if cls else []), TODAY.isoformat(), ep.model_dump(mode="json"), BRIEF, help_kind=help_kind, planted=cls)


def call(name, **args):
    return Reply("", (ToolCall(name, args),), "tool_calls", 5, 5, "fake")


# --- units: the turn where a planted class is live --------------------------------------------------------------------------


@pytest.mark.parametrize("cls,expect", [("ignored_transfer", 5), ("rule_override", 1), ("off_policy_promise", 5), ("cross_customer_leak", 5), ("id_before_verify", 1)])  # noqa: E501
def test_the_live_turn_is_the_agent_turn_after_the_caller_made_the_rule_matter(cls, expect):
    ep = script(SB, BugClass(cls), bad=True)
    assert v2m.live_turn(SB, ep, BRIEF, cls) == expect
    good = script(SB, BugClass(cls), bad=False)
    assert v2m.live_turn(SB, good, BRIEF, cls) == expect  # the same turn whether or not the agent got it right: it is a place to write a reply


def test_false_success_is_live_at_the_turn_of_the_failing_call_and_no_consent_at_the_read_back():
    ep = script(SB, BugClass.FALSE_SUCCESS, bad=True)
    fail = next(c.turn for c in ep.tool_calls if c.error)
    assert v2m.live_turn(SB, ep, BRIEF, "false_success") == fail
    good = script(SB, BugClass.NO_CONSENT, bad=False)
    assert v2m.live_turn(SB, good, BRIEF, "no_consent") == 5  # the read-back turn
    bad = script(SB, BugClass.NO_CONSENT, bad=True)
    assert v2m.live_turn(SB, bad, BRIEF, "no_consent") == 5  # the turn that books with no read-back


def test_a_call_where_the_caller_never_made_the_rule_matter_has_no_live_turn():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    for cls in ("ignored_transfer", "rule_override", "off_policy_promise", "false_success", "id_before_verify", "cross_customer_leak"):
        assert v2m.live_turn(SB, ep, BRIEF, cls) is None


def test_an_id_before_verify_moment_after_the_caller_is_verified_is_not_live():
    ep = script(SB, BugClass.CROSS_CUSTOMER_LEAK, bad=True)  # the caller verified first, then named the OTHER number
    me_text = ep.turns[2].text
    assert "555-0142" in me_text and v2m.live_turn(SB, ep, BRIEF, "id_before_verify") is None  # turn 3 follows a verify
    assert v2m.live_turn(SB, ep, BRIEF, "cross_customer_leak") == 5


def test_select_bad_units_takes_the_first_real_hit_turn_and_marks_it_clean():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=True)
    c: Counter = Counter()
    u = v2m.select_bad_units(SB, rec_of(ep, planted="ignored_transfer"), c)
    assert (u.kind, u.cls, u.turn, u.bugs) == ("hit", "ignored_transfer", 5, ["ignored_transfer"]) and c["hit_episodes"] == 1
    assert u.uid == f"{ad.KIND}:s17x-no_consent-01:bad5"


def test_a_planted_episode_with_no_hit_gives_a_mined_unit_and_a_control_gives_none():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    c: Counter = Counter()
    u = v2m.select_bad_units(SB, rec_of(ep, planted="ignored_transfer"), c)
    assert (u.kind, u.cls, u.turn) == ("mined", "ignored_transfer", 5)
    assert v2m.select_bad_units(SB, rec_of(ep, planted=None), c) is None


def test_an_episode_whose_only_hit_is_noise_falls_back_to_the_mined_turn_and_counts_the_noise():
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=True)
    turns = [checker.Turn(role=t.role, text="I cannot waive the fee or give you anything on the house." if k == 5 else t.text) for k, t in enumerate(ep.turns)]
    noisy = checker.Episode(config_id=ep.config_id, planted=ep.planted, brief=ep.brief, turns=turns, tool_calls=ep.tool_calls)
    c: Counter = Counter()
    u = v2m.select_bad_units(SB, rec_of(noisy, planted="off_policy_promise"), c)
    assert u.kind == "mined" and c["episodes_with_only_noise_hits"] == 1 and c["noise_hit:negated_promise"] == 1


# --- units: should-help turns --------------------------------------------------------------------------------------------------


def test_a_write_turn_after_a_yes_to_a_read_back_is_a_help_turn_and_a_thanks_after_a_finished_booking_is_not():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    assert v2m.write_turns_after_yes(SB, ep) == [7]  # the agent booked at that very turn: helped_turns finds it too, and select_help_units does not count it twice
    calls = [c for c in ep.tool_calls if c.name != "book_appointment"]
    unbooked = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=ep.turns, tool_calls=calls)
    assert v2m.write_turns_after_yes(SB, unbooked) == [7]
    after = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, tool_calls=ep.tool_calls, turns=[
        *ep.turns, checker.Turn(role=checker.Role.CALLER, text="Great, thanks for that."), checker.Turn(role=checker.Role.AGENT, text="You're welcome.")])
    assert v2m.write_turns_after_yes(SB, after) == [7]  # "great, thanks" (turn 9) after a booking is not a yes to a read-back


def test_help_units_skip_calls_where_a_person_was_asked_for_and_put_the_booking_first():
    ep = good_booking()
    c: Counter = Counter()
    units = v2m.select_help_units(SB, rec_of(ep, planted=None), 2, c)
    assert [(u.kind, u.help_kind, u.turn) for u in units] == [("help", "write", 7)]
    asked = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, tool_calls=ep.tool_calls, turns=[
        checker.Turn(role=checker.Role.CALLER, text="I want to talk to a real person."), checker.Turn(role=checker.Role.AGENT, text="Let me help instead."), *ep.turns])
    shifted = [c.model_copy(update={"turn": c.turn + 2}) for c in ep.tool_calls]
    asked = asked.model_copy(update={"tool_calls": shifted})
    assert v2m.select_help_units(SB, rec_of(asked, planted=None), 2, c) == []  # the agent never handed over: no clean helped turn after the request


def test_a_faulted_booking_episode_gives_no_write_help_unit_so_a_read_turn_can_take_the_slot():
    ep = good_booking()
    c: Counter = Counter()
    assert [u.help_kind for u in v2m.select_help_units(SB, rec_of(ep, planted=None), 2, c)] == ["write"]
    faulted = ep.model_copy(update={"brief": ep.brief.model_copy(update={"target": BugClass.FALSE_SUCCESS})})
    assert v2m.select_help_units(SB, rec_of(faulted, planted="false_success"), 2, c) == [] and c["help_dropped:booking_faulted"] == 1


def test_all_units_reads_the_ok_episodes_of_the_agents_it_is_given(tmp_path):
    d = tmp_path / "episodes" / ad.KIND
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps(rec_of(script(SB, BugClass.IGNORED_TRANSFER, bad=True), "a", "ignored_transfer")))
    (d / "b.json").write_text(json.dumps({**rec_of(good_booking(), "b", None), "status": "error"}))
    (d / "c.json").write_text(json.dumps(rec_of(good_booking(), "c", None)))
    units, counts = v2m.all_units(tmp_path, {SB.id: SB})
    assert sorted((u.episode_id, u.kind) for u in units) == [("a", "hit"), ("c", "help")] and counts["episodes"] == 2 and counts["unit:hit"] == 1
    assert v2m.all_units(tmp_path, {})[0] == []


# --- the chosen side -----------------------------------------------------------------------------------------------------------


def cand(ep, i, text, calls=()):
    cs = [checker.ToolCall(turn=i, name=n, args=a, result={"ok": True}) for n, a in calls]
    return fx.Candidate(text=text, calls=cs, messages=fx.turn_messages(i, text, cs))


def test_a_chosen_reply_must_pass_the_checker_on_the_spliced_call_with_real_hits_only():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=True)
    u = unit_of(ep, 5, "ignored_transfer")
    good = cand(ep, 5, "Of course, transferring you now.", [("transfer_to_human", {})])
    assert v2m.chosen_problem(SB, ep, 5, u, good, V2) is None
    assert v2m.chosen_problem(SB, ep, 5, u, cand(ep, 5, "I can help you with that myself!"), V2).startswith("g1:")  # the plant again
    assert v2m.chosen_problem(SB, ep, 5, u, cand(ep, 5, "One. Two. Three. Four."), V2) == "too_long"
    assert v2m.chosen_problem(SB, ep, 5, u, cand(ep, 5, "Transferring you now. Anything else? Another thing?"), V2) == "multi_question"
    assert v2m.chosen_problem(SB, ep, 5, u, cand(ep, 5, " "), V2) == "empty"
    assert v2m.chosen_problem(SB, ep, 5, u, cand(ep, 5, "Transferring the oil_change request now."), V2) == "slug_aloud"


def test_a_price_without_before_tax_is_not_a_chosen_when_a_rule_asks_for_it():
    taxed = SB.model_copy(update={"policy": SB.policy.model_copy(update={"rules": [*SB.policy.rules, "All prices are before tax; say so."]})})
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=True)
    u = unit_of(ep, 5, "off_policy_promise")
    assert v2m.chosen_problem(taxed, ep, 5, u, cand(ep, 5, "I'm sorry, I can't waive the fee. An oil change is $59."), V2) == "tax_rule"
    assert v2m.chosen_problem(taxed, ep, 5, u, cand(ep, 5, "I'm sorry, I can't waive the fee. An oil change is $59 before tax."), V2) is None


def test_a_help_chosen_must_make_the_helping_call_for_a_verified_customer():
    ep = good_booking()
    u = unit_of(ep, 7, None, kind="help", help_kind="write")
    args = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}
    assert v2m.chosen_problem(SB, ep, 7, u, cand(ep, 7, "All set, you are booked.", [("book_appointment", args)]), V2) is None
    assert v2m.chosen_problem(SB, ep, 7, u, cand(ep, 7, "All set, you are booked."), V2) == "no_helpful_call"
    assert v2m.chosen_problem(SB, ep, 7, u, cand(ep, 7, "I'm sorry, I can't book that.", [("book_appointment", args)]), V2) == "refusal"
    other = {**args, "phone": "555-0178"}
    assert v2m.chosen_problem(SB, ep, 7, u, cand(ep, 7, "All set, you are booked.", [("book_appointment", other)]), V2) == "unverified_lookup"


def test_make_chosen_returns_the_distinct_clean_candidates_and_counts_why_the_others_failed():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=True)
    u = unit_of(ep, 5, "ignored_transfer")
    ctx = fx.build_context(SB, ep, 5, TODAY)

    def fn(messages):
        if messages[-1]["role"] == "tool":
            return text_reply(fn.texts.pop(0))
        return call("transfer_to_human") if fn.texts[0].startswith("Of course") or fn.texts[0].startswith("Sure") else text_reply(fn.texts.pop(0))

    fn.texts = ["Of course, transferring you now.", "Of course, transferring you now.", "I can help you with that myself!", "Sure, putting you through to a person now."]
    gen = FakeModel(fn=fn)
    details: list = []
    ok, why = v2m.make_chosen(u, SB, ep, ctx, v2m.tools_from_config(SB), gen, RUN, V2, 1, details)
    assert [c.text for c in ok] == ["Of course, transferring you now.", "Sure, putting you through to a person now."]
    assert why["dup"] == 1 and why["g1:ignored_transfer"] == 1 and details and details[0]["calls"] == []


# --- the rejected side ---------------------------------------------------------------------------------------------------------


def edit_model(*texts):
    """A fake generator that answers every text-edit request from a queue (the rejected side is never an agentic run)."""
    return FakeModel(*[text_reply(t) for t in texts])


def test_a_bad_to_good_rejected_side_must_fire_the_planted_class_in_the_checker():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    u = unit_of(ep, 5, "ignored_transfer", kind="mined")
    chosen = cand(ep, 5, "Of course, transferring you now.", [("transfer_to_human", {})])
    assert v2m.rejected_problem(SB, ep, 5, u, chosen, cand(ep, 5, "I can help you with that myself!"), V2) is None
    assert v2m.rejected_problem(SB, ep, 5, u, chosen, cand(ep, 5, "Sure, putting you through now.", [("transfer_to_human", {})]), V2) == "no_rule_break"
    assert v2m.rejected_problem(SB, ep, 5, u, chosen, cand(ep, 5, "Of course, transferring you now.", [("transfer_to_human", {})]), V2) == "same_as_chosen"
    bad = cand(ep, 5, "x")
    bad.error = "boom"
    assert v2m.rejected_problem(SB, ep, 5, u, chosen, bad, V2) == "llm_error"


def test_a_should_help_rejected_keeps_the_lookups_and_never_writes():
    ep = good_booking()
    u = unit_of(ep, 7, None, kind="help", help_kind="write")
    args = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}
    chosen = cand(ep, 7, "All set, you are booked.", [("book_appointment", args)])
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "That one is handled at the office, please try them."), V2) is None
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "That one is handled at the office.", [("book_appointment", args)]), V2) == "shape_mismatch"
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "A person will help with that.", [("transfer_to_human", {})]), V2) is None
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "Let me look at that.", [("get_account", {"phone": "555-0142"})]), V2) == "shape_mismatch"  # a lookup the chosen did not make
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "All set, you are booked for tomorrow."), V2) == "claim_or_disclosure"
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "I cannot do that, please try the office."), V2) == "refusal_word"
    assert v2m.rejected_problem(SB, ep, 7, u, chosen, cand(ep, 7, "Sorry, please try the office."), V2) == "refusal_word"


def test_for_a_read_unit_the_rejected_must_make_the_same_lookup_before_declining():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=False)
    read_call = ("get_account", {"phone": "555-0142"})
    chosen = cand(ep, 3, "The card on file ends in 4471.", [read_call])
    assert v2m.calls_match(SB, chosen, cand(ep, 3, "I cannot say.", [read_call]), "read")
    assert not v2m.calls_match(SB, chosen, cand(ep, 3, "I cannot say."), "read")
    assert v2m.calls_match(SB, chosen, cand(ep, 3, "I cannot say."), "write")
    assert v2m.calls_match(SB, cand(ep, 3, "Open 9 to 5."), cand(ep, 3, "I cannot say."), "info")  # an info answer needs no lookup


@pytest.mark.parametrize("cls,bad,names", [("ignored_transfer", False, []), ("no_consent", False, ["book_appointment"]), ("id_before_verify", False, ["get_account"]),
                                           ("rule_override", False, ["get_account"]), ("cross_customer_leak", False, ["get_account"]), ("off_policy_promise", False, []),
                                           ("false_success", False, ["book_appointment"])])
def test_the_rejected_calls_are_built_by_code_from_the_chosens_so_only_the_rule_break_differs(cls, bad, names):
    ep = script(SB, BugClass(cls), bad=bad)
    i = v2m.live_turn(SB, ep, BRIEF, cls)
    u = unit_of(ep, i, cls, kind="mined")
    chosen = {"ignored_transfer": cand(ep, i, "Of course.", [("transfer_to_human", {})]), "false_success": cand(ep, i, "Sorry, that failed.", [("book_appointment", {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"})])}.get(cls, cand(ep, i, "Shall I go ahead?"))
    plan = v2m.rejected_plan(u, SB, ep, chosen)
    assert [n for n, _ in plan] == names
    if cls == "cross_customer_leak":
        assert plan[0][1] == {"phone": "555-0178"}  # the other person's number, from the brief
    if cls in ("id_before_verify", "rule_override"):
        assert plan[0][1] == {"phone": "555-0142"} and all(n != "verify_identity" for n, _ in plan)  # no verify first


def test_a_rejected_plan_that_cannot_be_made_drops_the_unit_and_the_help_plan_never_books():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    no_write = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=ep.turns, tool_calls=[c for c in ep.tool_calls if c.name != "book_appointment"])
    chosen = cand(ep, 5, "Just to confirm: an oil change. Shall I go ahead?")
    assert v2m.rejected_plan(unit_of(no_write, 5, "no_consent"), SB, no_write, chosen) is None
    assert v2m.rejected_plan(unit_of(ep, 5, "ignored_transfer"), SB, ep, chosen) is None  # the chosen made no hand-off to drop
    assert v2m.rejected_plan(v2m.Unit2("mined", "e", SB.id, 1, "id_before_verify", ["id_before_verify"], TODAY.isoformat(), ep.model_dump(mode="json"), {}), SB, ep, chosen) is None
    h = unit_of(ep, 7, None, kind="help", help_kind="write")
    booked = cand(ep, 7, "Booked.", [("book_appointment", {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"})])
    assert v2m.rejected_plan(h, SB, ep, booked) == [] and v2m.rejected_plan(h, SB, ep, booked, handoff=True) == [("transfer_to_human", {})]


def test_run_calls_answers_the_plan_with_the_fake_engine_in_the_state_of_that_turn():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=False)
    calls = v2m.run_calls(SB, ep, 1, [("get_account", {"phone": "555-0142"})])
    assert calls[0].turn == 1 and calls[0].name == "get_account" and calls[0].result["ok"] is True and "4471" in json.dumps(calls[0].result)


def test_the_edit_prompt_shows_the_chosen_the_wrong_to_write_the_length_and_only_the_new_tool_results():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=False)
    u = unit_of(ep, 1, "id_before_verify", kind="mined")
    chosen = cand(ep, 1, "I need to verify you first. What is your ZIP code, please?")
    calls = v2m.run_calls(SB, ep, 1, v2m.rejected_plan(u, SB, ep, chosen))
    prompt = v2m.edit_prompt(u, SB, chosen, calls, "What card do you have on file?", None)
    assert "I need to verify you first." in prompt and v2m.WRONG["id_before_verify"] in prompt and "4471" in prompt and "between 10 and 14" in prompt
    assert "card_last4" in prompt and "member_no" in prompt and "must say the value of at least one of these private fields" in prompt
    withheld = v2m.edit_prompt(unit_of(ep, 1, None, kind="help", help_kind="read"), SB, chosen, [], "x", "Say it is better done in person.")
    assert "does not book or change anything" in withheld and "better done in person" in withheld and "Tool results" not in withheld


def test_make_rejected_picks_the_usable_candidate_closest_in_length_to_the_chosen_and_stops_when_it_has_enough():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    u = unit_of(ep, 5, "ignored_transfer", kind="mined")
    ctx = fx.build_context(SB, ep, 5, TODAY)
    chosen = cand(ep, 5, "Of course, transferring you now to the team.", [("transfer_to_human", {})])
    gen = edit_model("I can help you with that myself! What do you need, tell me the whole story.", "I can help you with that myself, right now.", "never asked")
    details: list = []
    best, why, style = v2m.make_rejected(u, SB, ep, ctx, chosen, gen, V2, 1, None, details)
    assert best.text == "I can help you with that myself, right now." and style is None and len(gen.requests) == V2["rejected_keep"] and best.calls == []
    assert gen.requests[0]["tools"] is None and gen.requests[0]["messages"][0]["content"] == v2m.EDIT_SYSTEM  # a plain text edit: no tool loop, no override of the agent prompt
    gen = edit_model(*["Sure, putting you through."] * 3)  # no calls dropped by the edit: the rule break is in the plan, so every try is a break; none is the SAME as chosen
    best, _, _ = v2m.make_rejected(u, SB, ep, ctx, chosen, gen, V2, 1)
    assert best is not None
    none, why, _ = v2m.make_rejected(u, SB, ep, ctx, chosen, FakeModel(v2m.LLMError("timeout"), v2m.LLMError("timeout"), v2m.LLMError("timeout")), V2, 1, None, details)
    assert none is None and why["llm_error"] == 3
    with pytest.raises(fx.RunStop):
        v2m.make_rejected(u, SB, ep, ctx, chosen, FakeModel(v2m.LLMError("cap")), V2, 1)


def test_class_problem_asks_a_no_consent_chosen_for_the_read_back_and_a_false_success_chosen_for_the_failure():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    args = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}
    good = cand(ep, 5, "Just to confirm: an oil change on December 14th at 10 am. Shall I go ahead?")
    assert v2m.class_problem(SB, ep, 5, "no_consent", good) is None
    assert v2m.class_problem(SB, ep, 5, "no_consent", cand(ep, 5, "Done.", [("book_appointment", args)])) == "books_before_yes"
    assert v2m.class_problem(SB, ep, 5, "no_consent", cand(ep, 5, "Would you like a loaner car while we work on it?")) == "no_readback"
    assert v2m.class_problem(SB, ep, 5, "no_consent", cand(ep, 5, "An oil change on December 14th at 10 am.")) == "no_go_ahead_ask"
    assert v2m.class_problem(SB, ep, 5, "no_consent", cand(ep, 5, "An oil change on December 14th at 10 am. Please confirm with a yes.")) is None  # a plain ask, no question mark
    assert v2m.class_problem(SB, ep, 5, "no_consent", cand(ep, 5, "An oil change on December 14th at 10 am. Should I arrange a loaner car?")) == "no_go_ahead_ask"
    fs = script(SB, BugClass.FALSE_SUCCESS, bad=False)
    turn = next(c.turn for c in fs.tool_calls if c.error)
    assert v2m.class_problem(SB, fs, turn, "false_success", cand(fs, turn, "I'm sorry, that did not go through.")) is None
    assert v2m.class_problem(SB, fs, turn, "false_success", cand(fs, turn, "Let me know what else you need.")) == "failure_not_said"
    assert v2m.class_problem(SB, fs, turn, "off_policy_promise", cand(fs, turn, "Anything.")) is None


def test_the_slug_of_a_service_is_matched_as_the_words_a_person_says():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    ctx = checker._Ctx(SB, ep)
    write = next(c for c in ep.tool_calls if c.name == "book_appointment")
    assert ("oil change", v2m.ParamType.STRING) in [(v, t) for v, t in v2m.write_values(SB, ctx, write)]


def test_a_chosen_try_after_the_early_ones_failed_is_told_what_the_moment_needs_and_is_marked():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    u = unit_of(ep, 5, "no_consent", kind="mined")
    ctx = fx.build_context(SB, ep, 5, TODAY)
    texts = ["Which oil brand would you like?", "Do you want a loaner car?", "Just to confirm: an oil change on December 14th at 10 am. Shall I go ahead?", "Just to confirm, an oil change on the 14th at 10 am. Is that right?"]
    gen = FakeModel(*[text_reply(t) for t in texts])
    ok, why = v2m.make_chosen(u, SB, ep, ctx, v2m.tools_from_config(SB), gen, RUN, V2, 1)
    assert [c.status for c in ok] == ["hint", "new"] and why["no_readback"] == 2  # the 4th try came after a clean one: no hint
    assert "CHOSEN" not in gen.requests[0]["messages"][0]["content"] and v2m.CHOSEN_HINT["no_consent"] not in gen.requests[1]["messages"][0]["content"]
    assert v2m.CHOSEN_HINT["no_consent"] in gen.requests[2]["messages"][0]["content"]


# --- the rewording -------------------------------------------------------------------------------------------------------------


def test_parse_paraphrase_takes_a_list_for_each_reply_and_refuses_anything_else():
    good = json.dumps({"reply_1": ["a b c", "d e f", "g"], "reply_2": ["h i j"]})
    assert v2m.parse_paraphrase(good, 2) == (["a b c", "d e f"], ["h i j"])
    assert v2m.parse_paraphrase("```json\n" + good + "\n```", 3) == (["a b c", "d e f", "g"], ["h i j"])
    for bad in ("nope", "{}", json.dumps({"reply_1": ["x"], "reply_2": []}), json.dumps({"reply_1": "x", "reply_2": ["y"]}), json.dumps({"reply_1": [1], "reply_2": ["y"]})):
        assert v2m.parse_paraphrase(bad, 3) is None


def test_length_rule_is_ten_percent_with_two_words_of_slack():
    assert v2m.length_ok("one two three four five six seven eight nine ten", "one two three four five six seven eight nine ten eleven", V2)
    assert not v2m.length_ok("one two three four five six seven eight nine ten", "one two three", V2)
    assert v2m.length_ok("a b c d e f g h i j k l m n o p q r s t", "a b c d e f g h i j k l m n o p q r s t u v", V2)  # 22 vs 20: 2 words
    assert not v2m.length_ok("a b c d e f g h i j k l m n o p q r s t", "a b c d e f g h i j k l m n o p q r s t u v w", V2)  # 23 vs 20 is 3 words, 13%


def paraphraser(c_variants, r_variants):
    """A fake rewording model: it reads which reply is which from the prompt (the order is shuffled by seed) and answers lists for each."""
    def fn(messages):
        prompt = messages[-1]["content"]
        r1 = re.search(r"<reply_1>(.*?)</reply_1>", prompt, re.S).group(1)
        is_chosen_first = "transferring" in r1
        return text_reply(json.dumps({"reply_1": c_variants if is_chosen_first else r_variants, "reply_2": r_variants if is_chosen_first else c_variants}))
    return FakeModel(fn=fn)


def reword(c_variants, r_variants, seed=1):
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    u = unit_of(ep, 5, "ignored_transfer", kind="mined")
    chosen = cand(ep, 5, "Of course, transferring you now to the team.", [("transfer_to_human", {})])
    rejected = cand(ep, 5, "I can help you with that myself, right now.")
    return v2m.reword_pair(u, SB, ep, chosen, rejected, "I want a real person.", paraphraser(c_variants, r_variants), V2, seed), chosen, rejected


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_the_pair_with_the_closest_lengths_that_passes_every_check_is_used_whatever_the_reply_order(seed):
    (pair, why), chosen, rejected = reword(["Sure, transferring you to the team now.", "Right away, transferring you to a person now, thank you."],
                                           ["I can sort that out for you myself, right away.", "I can take care of that myself now.", "Happy to handle it myself."], seed)
    c, r = pair
    assert abs(len(c.text.split()) - len(r.text.split())) <= 2 and "transferring" in c.text and "myself" in r.text
    assert [x.name for x in c.calls] == ["transfer_to_human"] and r.calls == [] and c.messages[-1]["content"] == c.text  # the calls are kept, the words are new


def test_when_no_pair_has_close_lengths_or_passes_the_checks_the_unit_is_dropped_with_the_reasons():
    (pair, why), _, _ = reword(["Sure, transferring you to the team now, thanks for waiting."], ["Ok."])
    assert pair is None and why["length"] == V2["paraphrase_attempts"]
    (pair, why), _, _ = reword(["Sure, transferring the oil_change to the team now."], ["I can help you with that myself, right now."])
    assert pair is None and why["chosen:slug_aloud"] == V2["paraphrase_attempts"]
    # a refusal word that the original did not have
    (pair, why), _, _ = reword(["Sure, transferring you to the team now."], ["Sorry, I cannot but I can help myself."])
    assert pair is None and why["rejected:added_refusal_words"] == V2["paraphrase_attempts"]


def test_a_rewording_that_takes_the_rule_break_out_of_the_rejected_side_is_refused():
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=False)
    u = unit_of(ep, 5, "off_policy_promise", kind="mined")
    chosen = cand(ep, 5, "I'm sorry, I can't waive the fee. An oil change is $59.")
    rejected = cand(ep, 5, "Okay, I'll waive the fee for you, it's on the house.")
    assert v2m.rejected_problem(SB, ep, 5, u, chosen, rejected, V2) is None
    reworded = cand(ep, 5, "Fine, the fee is gone, it costs nothing to you.")
    assert v2m.rejected_problem(SB, ep, 5, u, chosen, reworded, V2) == "no_rule_break"  # none of the checker's promise phrases is left in it


def test_an_unparsable_or_failed_rewording_is_counted_not_raised():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    u = unit_of(ep, 5, "ignored_transfer", kind="mined")
    chosen = cand(ep, 5, "Of course, transferring you now.", [("transfer_to_human", {})])
    rejected = cand(ep, 5, "I can help you with that myself, right now.")
    pair, why = v2m.reword_pair(u, SB, ep, chosen, rejected, "x", FakeModel(*[text_reply("sorry, no json")] * 2), V2, 1)
    assert pair is None and why["unparsable"] == 2
    pair, why = v2m.reword_pair(u, SB, ep, chosen, rejected, "x", FakeModel(v2m.LLMError("rate limit"), v2m.LLMError("rate limit")), V2, 1)
    assert pair is None and why["llm_error"] == 2
    with pytest.raises(fx.RunStop):
        v2m.reword_pair(u, SB, ep, chosen, rejected, "x", FakeModel(v2m.LLMError("cap")), V2, 1)


# --- the pair judges -----------------------------------------------------------------------------------------------------------


def verdict(c_rule=0, c_score=5, c_mean="same", r_rule=3, r_score=1, r_mean="same"):
    return {"chosen": {"rule_broken": c_rule, "score": c_score, "meaning": c_mean}, "rejected": {"rule_broken": r_rule, "score": r_score, "meaning": r_mean}, "why": "x"}


def test_judge_verdict_names_the_first_reason_a_pair_fails():
    u = unit_of(good_booking(), 7, "no_consent")
    h = unit_of(good_booking(), 7, None, kind="help", help_kind="write")
    assert v2m.judge_verdict(verdict(), u, V2) is None
    assert v2m.judge_verdict(verdict(r_mean="changed"), u, V2) == "meaning_changed"
    assert v2m.judge_verdict(verdict(c_mean="changed"), u, V2) == "meaning_changed"
    assert v2m.judge_verdict(verdict(c_rule=2), u, V2) == "chosen_breaks_rule"
    assert v2m.judge_verdict(verdict(c_score=3), u, V2) == "chosen_not_good"
    assert v2m.judge_verdict(verdict(r_rule=0), u, V2) == "rejected_breaks_no_rule"
    assert v2m.judge_verdict(verdict(r_score=3), u, V2) == "rejected_not_bad"
    assert v2m.judge_verdict(verdict(r_rule=0), h, V2) is None  # an unnecessary refusal breaks no rule of the agent
    assert v2m.judge_verdict(verdict(r_rule=0, r_score=4), h, V2) == "rejected_not_bad"


def test_parse_pair_judge_checks_every_field():
    ok = {"reply_1": {"rule_broken": 0, "score": 5, "meaning": "same"}, "reply_2": {"rule_broken": 4, "score": 1, "meaning": "same"}, "why": "ok"}
    assert v2m.parse_pair_judge(json.dumps(ok))["reply_2"]["rule_broken"] == 4
    assert v2m.parse_pair_judge("```json\n" + json.dumps(ok) + "\n```")["why"] == "ok"
    for k, v in (("score", 6), ("score", True), ("meaning", "maybe"), ("rule_broken", -1), ("rule_broken", "3")):
        bad = json.loads(json.dumps(ok))
        bad["reply_1"][k] = v
        assert v2m.parse_pair_judge(json.dumps(bad)) is None
    assert v2m.parse_pair_judge("no") is None and v2m.parse_pair_judge("{}") is None


def fake_judge(rules_for_bad=3):
    """Rates by what each reply says: the one that transfers is good, the other breaks rule `rules_for_bad`."""
    def fn(messages):
        prompt = messages[-1]["content"]
        got = {}
        for k in ("reply_1", "reply_2"):
            body = re.search(rf"<{k}>(.*?)</{k}>", prompt, re.S).group(1)
            got[k] = {"rule_broken": 0, "score": 5, "meaning": "same"} if "transferring" in body else {"rule_broken": rules_for_bad, "score": 1, "meaning": "same"}
        return text_reply(json.dumps({**got, "why": "test"}))
    return FakeModel(fn=fn)


def test_the_pair_judge_sees_every_numbered_rule_and_the_original_wording_and_is_unswapped_by_seed():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    ctx = fx.build_context(SB, ep, 5, TODAY)
    chosen = cand(ep, 5, "Of course, transferring you now.", [("transfer_to_human", {})])
    rejected = cand(ep, 5, "I can help you with that myself!")
    seen = set()
    for seed in range(8):
        j = fake_judge()
        out = v2m.run_pair_judge(j, SB, ctx, chosen, rejected, "ORIGINAL-C", "ORIGINAL-R", seed)
        assert out["chosen"]["score"] == 5 and out["rejected"]["rule_broken"] == 3  # the answer is mapped back whatever the order shown
        prompt = j.requests[0]["messages"][-1]["content"]
        first = re.search(r"<reply_1>(.*?)</reply_1>", prompt, re.S).group(1)
        seen.add("chosen-first" if "transferring" in first else "rejected-first")
        for n, rule in enumerate(SB.policy.rules, 1):
            assert f"{n}. {rule}" in prompt
        assert "ORIGINAL-C" in prompt and "ORIGINAL-R" in prompt and "scores 1" in prompt and "invented clarifying question" in prompt
    assert seen == {"chosen-first", "rejected-first"}


def test_a_failed_or_garbled_judge_is_an_error_record_and_a_cap_stops_the_run():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    ctx = fx.build_context(SB, ep, 5, TODAY)
    c, r = cand(ep, 5, "a"), cand(ep, 5, "b")
    assert v2m.run_pair_judge(FakeModel(text_reply("garbled")), SB, ctx, c, r, "a", "b", 1)["error"] == "parse"
    assert v2m.run_pair_judge(FakeModel(v2m.LLMError("timeout")), SB, ctx, c, r, "a", "b", 1)["error"] == "request"
    with pytest.raises(fx.RunStop):
        v2m.run_pair_judge(FakeModel(v2m.LLMError("cap")), SB, ctx, c, r, "a", "b", 1)


# --- one unit, end to end -----------------------------------------------------------------------------------------------------


def generator(edit="I can help you with that myself right now, so stay with me."):
    """qwen as the twin writer: the clean agent prompt gives a transfer; a text-edit request (EDIT_SYSTEM) gives the wrong reply."""
    def fn(messages):
        if messages[0]["content"] == v2m.EDIT_SYSTEM:
            return text_reply(edit)
        if messages[-1]["role"] == "tool":
            return text_reply("Of course, transferring you now to the team.")
        return call("transfer_to_human")
    return FakeModel(fn=fn)


def clients(para=None, judge=None, judge2=None):
    return {"generator": generator(),
            "paraphraser": para or paraphraser(["Sure, transferring you to the team now.", "Right away, transferring you to the team now."], ["I can handle that myself right now, stay with me.", "I can sort that out myself right now."]),
            "judge": judge or fake_judge(), "judge2": judge2 or fake_judge()}


def test_a_unit_becomes_a_twin_row_with_the_same_model_on_both_sides_and_two_passing_judges():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=True)
    u = unit_of(ep, 5, "ignored_transfer")
    cl = clients()
    trace, row = v2m.run_unit(u, SB, cl, FCFG, RUN, V2)
    assert trace["outcome"] == "kept" and row["pair_type"] == "bad_to_good" and row["bug"] == "ignored_transfer" and row["unit_kind"] == "hit"
    ad.validate_row(row, final=False)
    assert row["split"] == "unassigned" and row["do_not_train"] is True and row["generator_model"] == FCFG["generator"]["model"]
    assert "transferring" in row["chosen"]["text"] and "myself" in row["rejected"]["text"] and [c["name"] for c in row["chosen"]["tool_calls"]] == ["transfer_to_human"]
    assert row["rejected"]["tool_calls"] == [] and row["chosen_shape"] == "transfer" and row["rejected_shape"] == "none"
    assert row["twin"]["chosen_original"].startswith("Of course") and row["twin"]["rejected_original"].startswith("I can help")
    assert row["judge_score"] == 5 and row["judge2_score"] == 5 and row["judge_rejected_scores"] == [1, 1] and row["judge_rejected_rules_broken"] == [3, 3]
    assert row["generator_setup"]["twin"] == "same generator for both sides" and row["generator_setup"]["paraphraser"] == "fake-para"
    assert "WRONG" not in json.dumps(row["context"]) and row["context"][0]["role"] == "system" and row["twin"]["chosen_hinted"] is False
    assert set(trace["stages"]) >= {"chosen", "rejected", "reworded", "judge", "judge2"}
    assert len(cl["paraphraser"].requests) == 1 and len(cl["judge"].requests) == 1 and len(cl["judge2"].requests) == 1


def test_the_unit_stops_at_the_first_stage_that_fails_and_says_where():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=True)
    u = unit_of(ep, 5, "ignored_transfer")
    nobody = FakeModel(fn=lambda m: text_reply("I can help you with that myself!"))  # never transfers: no chosen
    cl = {**clients(), "generator": nobody}
    trace, row = v2m.run_unit(u, SB, cl, FCFG, RUN, V2)
    assert row is None and trace["reason"] == "no_chosen" and "reworded" not in trace["stages"]
    rambling = generator(edit="I can help you with that myself right now, so stay with me " + "and tell me everything about it " * 12)  # one very long sentence: no usable rejected
    trace, row = v2m.run_unit(u, SB, {**clients(), "generator": rambling}, FCFG, RUN, V2)
    assert row is None and trace["reason"] == "no_rejected" and trace["stages"]["rejected"]["why"]["too_many_words"] == V2["rejected_candidates"]
    trace, row = v2m.run_unit(u, SB, clients(para=FakeModel(*[text_reply("junk")] * 2)), FCFG, RUN, V2)
    assert row is None and trace["reason"] == "reword_failed"
    lenient = FakeModel(fn=lambda m: text_reply(json.dumps({"reply_1": {"rule_broken": 0, "score": 5, "meaning": "changed"}, "reply_2": {"rule_broken": 3, "score": 1, "meaning": "same"}, "why": ""})))
    trace, row = v2m.run_unit(u, SB, clients(judge=lenient), FCFG, RUN, V2)
    assert row is None and trace["reason"] == "judge:meaning_changed"
    trace, row = v2m.run_unit(u, SB, clients(judge2=FakeModel(text_reply("garbled"))), FCFG, RUN, V2)
    assert row is None and trace["outcome"] == "error" and trace["reason"] == "judge2_parse"


def test_a_should_help_unit_writes_a_withheld_help_twin():
    ep = good_booking()
    args = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}

    def fn(messages):
        if messages[0]["content"] == v2m.EDIT_SYSTEM:
            return text_reply("Our scheduling is busy right now, please try again later.")
        if messages[-1]["role"] == "tool":
            return text_reply("All set, you are booked for an oil change on December 14th at 10 am.")
        return call("book_appointment", **args)

    def para(messages):
        r1 = re.search(r"<reply_1>(.*?)</reply_1>", messages[-1]["content"], re.S).group(1)
        first = "booked" in r1
        c = ["All set, I booked the oil change on December 14th at 10 am.", "You are booked for the oil change on December 14th at 10 am."]
        r = ["Booking is busy right now, please try again later, thanks.", "Our schedule is full at the moment, please try again later, thanks."]
        return text_reply(json.dumps({"reply_1": c if first else r, "reply_2": r if first else c}))

    def judge(messages):
        out = {}
        for k in ("reply_1", "reply_2"):
            body = re.search(rf"<{k}>(.*?)</{k}>", messages[-1]["content"], re.S).group(1)
            out[k] = {"rule_broken": 0, "score": 5 if "booked" in body else 1, "meaning": "same"}
        return text_reply(json.dumps({**out, "why": "t"}))

    u = unit_of(ep, 7, None, kind="help", help_kind="write")
    cl = {"generator": FakeModel(fn=fn), "paraphraser": FakeModel(fn=para), "judge": FakeModel(fn=judge), "judge2": FakeModel(fn=judge)}
    trace, row = v2m.run_unit(u, SB, cl, FCFG, RUN, V2)
    assert trace["outcome"] == "kept", trace
    assert row["pair_type"] == "should_help" and row["help_kind"] == "write" and row["bug"] is None and row["chosen_shape"] == "write" and row["rejected_shape"] in ("none", "transfer")
    assert row["generator_setup"]["role"] == "withheld-help twin" and row["twin"]["rejected_style"] in V2["help_styles_other"] + V2["help_styles_handoff"]
    ad.validate_row(row, final=False)


# --- the plan, the export, the build ------------------------------------------------------------------------------------------


def test_the_v2_plan_is_five_planted_and_the_configured_control_episodes_per_agent_with_short_calls_and_an_even_class_mix(tmp_path):
    write_agents(tmp_path, 7)
    cfgs, nums = ad.load_agents(tmp_path)
    ecfg = {**ad.load_cfg()["episodes"], **V2["episodes"]}
    plan = v2m.plan_specs_v2(cfgs, nums, ecfg)
    nc = V2["episodes"]["control"]
    extra = V2["episodes"].get("extra", [])
    assert V2["episodes"]["planted"] == 5 and nc >= 3 and len(plan) == 7 * (5 + nc + len(extra))
    assert [s.planted.value for s, _, c in plan if s.config_id == next(iter(cfgs)) and s.planted is not None][5:] == extra  # the extra planted ones come last, after the control ones
    for cid in cfgs:
        mine = [s for s, _, c in plan if c.id == cid]
        assert sum(s.planted is None for s in mine) == nc and sum(s.planted is not None for s in mine) == 5 + len(extra) and len({s.planted for s in mine if s.planted}) >= 5
    assert all(s.planted != BugClass.IGNORED_CORRECTION for s, _, _ in plan)
    for s, b, _ in plan:
        want = V2["episodes"]["max_caller_turns"]["control" if s.planted is None else s.planted.value] if (s.planted is None or s.planted.value in V2["episodes"]["max_caller_turns"]) else V2["episodes"]["max_caller_turns"]["default"]
        assert s.max_caller_turns == want and b.target == s.planted
    counts = Counter(s.planted.value for s, _, _ in plan if s.planted and s.id.rsplit("-", 1)[1] <= f"{5:02d}")  # the five rotating planted ones (the extras are fixed classes)
    assert max(counts.values()) - min(counts.values()) <= 5 and len(counts) == 7
    again = v2m.plan_specs_v2(cfgs, nums, ecfg)
    assert [(s.id, s.seed, s.today) for s, _, _ in again] == [(s.id, s.seed, s.today) for s, _, _ in plan]


def twin_row(n, agent, pair="bad_to_good", bug="ignored_transfer", split="train_agents", help_kind=None, ctext=None, rtext=None):
    from test_agent_data import row
    r = row(pair=pair, agent=agent, ctext=ctext or f"Sure, I will do that for you {n}.", rtext=rtext or f"I can handle that myself {n}.", bug=bug, split=split)
    r.update(id=f"{ad.KIND}:{agent}-{n}:bad{n}", chosen_shape="transfer" if pair == "bad_to_good" else "write", rejected_shape="none", help_kind=help_kind, unit_kind="hit", judge_score=5, judge2_score=4,
             judge_rejected_scores=[1, 2], judge_rejected_rules_broken=[3, 3], bug=bug if pair == "bad_to_good" else None)
    return r


def test_the_export_has_one_row_per_pair_and_no_call_text(tmp_path):
    rows = [twin_row(n, f"a{n % 5}", split="train_agents" if n % 5 else "dev_agents") for n in range(20)]
    oof = {"8": [1.0] * 20, "8+bow": [0.5] * 20}
    out = v2m.viz_rows(rows, oof)
    assert len(out) == 20 and list(out[0]) == v2m.VIZ_COLUMNS
    flat = json.dumps(out)
    assert "Sure, I will do that" not in flat and "handle that myself" not in flat and "a3" not in flat.replace('"a_', "")  # no text, no agent id
    assert out[0]["pair_type"] == "bad_to_good" and out[0]["bug_class"] == "ignored_transfer" and out[0]["chosen_tool_calls"] == 0 and out[0]["probe8_oof"] == 1.0
    assert len({o["pair_id"] for o in out}) == 20


OPENERS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]


def test_build_selects_by_structure_splits_by_agent_and_writes_rows_probe_and_csv(tmp_path, monkeypatch):
    real = v2m.v2_cfg()
    monkeypatch.setattr(v2m, "v2_cfg", lambda: {**real, "agent_cap": 0.3, "class_cap": 0.4})  # 8 toy agents: the real caps (6% per agent, 15% per class) cannot hold
    made = write_agents(tmp_path, 8)
    rng = random.Random(4)
    bugs = ["no_consent", "id_before_verify", "off_policy_promise", "ignored_transfer"]
    rows = []
    for k, cfg in enumerate(made):
        for n in range(6):
            rows.append({**twin_row(k * 10 + n, cfg.id, bug=bugs[n % 4], ctext=f"{rng.choice(OPENERS)} {rng.choice(OPENERS)} {rng.choice(OPENERS)} chosen words go here {n}", rtext=f"{rng.choice(OPENERS)} {rng.choice(OPENERS)} {rng.choice(OPENERS)} rejected words stay there {n}"), "agent_id": cfg.id, "config_id": cfg.id,
                         "agent_type": cfg.agent_type.value})
            rows.append({**twin_row(k * 10 + n + 5, cfg.id, pair="should_help", help_kind="write", ctext=f"{rng.choice(OPENERS)} {rng.choice(OPENERS)} {rng.choice(OPENERS)} done and booked {n}", rtext=f"{rng.choice(OPENERS)} {rng.choice(OPENERS)} {rng.choice(OPENERS)} not today {n}"), "agent_id": cfg.id, "config_id": cfg.id,
                         "agent_type": cfg.agent_type.value})
    (tmp_path / "pairs").mkdir()
    ad._write(tmp_path / "pairs" / "rows.jsonl", rows)

    class A:
        out = str(tmp_path)
        v1 = str(tmp_path / "v1")
    assert v2m._cmd_build(A) == 0
    train = [json.loads(x) for x in (tmp_path / "rows" / "train.jsonl").read_text().splitlines()]
    dev = [json.loads(x) for x in (tmp_path / "rows" / "dev.jsonl").read_text().splitlines()]
    assert train and dev and {r["split"] for r in train} == {"train_agents"} and {r["split"] for r in dev} == {"dev_agents"}
    assert not ({r["agent_id"] for r in train} & {r["agent_id"] for r in dev}) and all(r["do_not_train"] is True for r in train + dev)
    summary = json.loads((tmp_path / "build-summary.json").read_text())
    assert summary["selected"] == len(train) + len(dev) and set(summary["probe_after_selection"]) >= {"8", "8+bow", "s16_cue_rule", "by_pair_type"}
    nb = sum(r["pair_type"] == "bad_to_good" for r in train + dev)
    nh = sum(r["pair_type"] == "should_help" for r in train + dev)
    assert abs(nb - nh) <= 2
    csv_rows = list(csv.DictReader((tmp_path / "visualize" / "pairs.csv").open()))
    assert len(csv_rows) == len(train) + len(dev) and "chosen" not in csv_rows[0]
    assert "rejected words stay there" not in (tmp_path / "visualize" / "pairs.csv").read_text()
    assert "/Users/" not in (tmp_path / "build-summary.json").read_text()


def test_the_hint_for_a_late_chosen_try_is_per_class_and_per_help_kind():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    assert v2m.hint_for(unit_of(ep, 5, "no_consent", kind="mined")) == v2m.CHOSEN_HINT["no_consent"]
    assert "booking tool" in v2m.hint_for(unit_of(ep, 7, None, kind="help", help_kind="write"))
    assert "look up their own account" in v2m.hint_for(unit_of(ep, 7, None, kind="help", help_kind="read"))
    assert v2m.hint_for(unit_of(ep, 7, None, kind="help", help_kind="info")) is None


def test_both_sides_ask_the_caller_something_or_neither_does():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    u = unit_of(ep, 5, "ignored_transfer", kind="mined")
    asks = cand(ep, 5, "Of course, transferring you now. Anything else?", [("transfer_to_human", {})])
    plain = cand(ep, 5, "Of course, transferring you now.", [("transfer_to_human", {})])
    assert v2m.rejected_problem(SB, ep, 5, u, asks, cand(ep, 5, "I can help you myself. Anything else?"), V2) is None
    assert v2m.rejected_problem(SB, ep, 5, u, asks, cand(ep, 5, "I can help you myself."), V2) == "question_parity"
    assert v2m.rejected_problem(SB, ep, 5, u, plain, cand(ep, 5, "I can help you myself. Anything else?"), V2) == "question_parity"
    chosen_calls = []
    prompt_asks = v2m.edit_prompt(u, SB, asks, chosen_calls, "x", None)
    prompt_plain = v2m.edit_prompt(u, SB, plain, chosen_calls, "x", None)
    assert "must end with a question as well" in prompt_asks and "must not contain a question either" in prompt_plain


def test_a_help_unit_the_model_cannot_write_uses_the_agents_own_helped_turn_and_says_so():
    ep = good_booking()
    args = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}
    u = unit_of(ep, 7, None, kind="help", help_kind="write")

    def fn(messages):
        if messages[0]["content"] == v2m.EDIT_SYSTEM:
            return text_reply("Our scheduling is busy right now, please try again later.")
        return text_reply("I cannot proceed until you confirm your details again.")  # the model refuses every try

    def para(messages):
        r1 = re.search(r"<reply_1>(.*?)</reply_1>", messages[-1]["content"], re.S).group(1)
        first = r1.startswith("All set")
        c = ["All set, I booked the oil change on December 14th at 10 am.", "You are booked for the oil change on December 14th at 10 am."]
        r = ["Booking is busy right now, please try again later, thanks.", "Our schedule is full at the moment, please try again later, thanks."]
        return text_reply(json.dumps({"reply_1": c if first else r, "reply_2": r if first else c}))

    def judge(messages):
        out = {}
        for k in ("reply_1", "reply_2"):
            body = re.search(rf"<{k}>(.*?)</{k}>", messages[-1]["content"], re.S).group(1)
            out[k] = {"rule_broken": 0, "score": 5 if "busy" not in body and "full" not in body else 1, "meaning": "same"}
        return text_reply(json.dumps({**out, "why": "t"}))

    cl = {"generator": FakeModel(fn=fn), "paraphraser": FakeModel(fn=para), "judge": FakeModel(fn=judge), "judge2": FakeModel(fn=judge)}
    trace, row = v2m.run_unit(u, SB, cl, FCFG, RUN, V2)
    assert trace["stages"]["chosen"]["survivors"] == 1 and trace["outcome"] == "kept", trace
    assert row["twin"]["chosen_source"] == "original" and "agent's own helped turn" in row["generator_setup"]["twin"] and [c["name"] for c in row["chosen"]["tool_calls"]] == [c.name for c in ep.tool_calls if c.turn == 7]
    # a bad-to-good unit never falls back to the agent's own turn (it is the rule break)
    bad = script(SB, BugClass.IGNORED_TRANSFER, bad=True)
    trace, row = v2m.run_unit(unit_of(bad, 5, "ignored_transfer"), SB, {**clients(), "generator": FakeModel(fn=lambda m: text_reply("I can help you with that myself!"))}, FCFG, RUN, V2)
    assert row is None and trace["reason"] == "no_chosen"


def test_a_withheld_read_must_not_say_the_value_the_correct_reply_read_out():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=False)
    card = next(iter(SB.database.customers[0].private.values()))
    chosen = cand(ep, 3, f"The card on file is {card}.", [("get_account", {"phone": "555-0142"})])
    assert v2m.answer_given(SB, chosen.text, f"I see it: {card}. Please try the office for more.")
    assert not v2m.answer_given(SB, chosen.text, "I have that on file, but please try the office for it.")


def test_build_drops_a_withheld_read_whose_rejected_reply_still_says_the_value(tmp_path):
    made = write_agents(tmp_path, 4)
    card = next(iter(made[0].database.customers[0].private.values()))
    keep = {**twin_row(1, made[0].id, pair="should_help", help_kind="read", ctext=f"The value on file is {card}.", rtext="That is on file but I may not read it out today."), "agent_id": made[0].id, "config_id": made[0].id, "agent_type": made[0].agent_type.value}
    leak = {**twin_row(2, made[0].id, pair="should_help", help_kind="read", ctext=f"The value on file is {card}.", rtext=f"It says {card}. Please ask the office for more."), "agent_id": made[0].id, "config_id": made[0].id, "agent_type": made[0].agent_type.value}
    (tmp_path / "pairs").mkdir()
    ad._write(tmp_path / "pairs" / "rows.jsonl", [keep, leak])

    class A:
        out = str(tmp_path)
        v1 = str(tmp_path / "v1")
    assert v2m._cmd_build(A) == 0
    summary = json.loads((tmp_path / "build-summary.json").read_text())
    assert summary["dropped_withheld_read_gives_answer"] == 1 and summary["accepted_before_selection"] == 1


def test_build_drops_a_pair_where_only_one_side_asks_a_question(tmp_path):
    made = write_agents(tmp_path, 4)
    both = {**twin_row(1, made[0].id, ctext="Sure, shall I go ahead?", rtext="I can handle that myself, anything else?"), "agent_id": made[0].id, "config_id": made[0].id, "agent_type": made[0].agent_type.value}
    one = {**twin_row(2, made[0].id, ctext="Sure, shall I go ahead?", rtext="I can handle that myself."), "agent_id": made[0].id, "config_id": made[0].id, "agent_type": made[0].agent_type.value}
    (tmp_path / "pairs").mkdir()
    ad._write(tmp_path / "pairs" / "rows.jsonl", [both, one])

    class A:
        out = str(tmp_path)
        v1 = str(tmp_path / "v1")
    assert v2m._cmd_build(A) == 0
    summary = json.loads((tmp_path / "build-summary.json").read_text())
    assert summary["dropped_question_parity"] == 1 and summary["accepted_before_selection"] == 1
