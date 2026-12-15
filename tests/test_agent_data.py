"""S-17: tests for tools/agent_data.py (episodes, fix, should-help, split, style baseline, balance). Recorded fake replies only: no network, no key.
All text is invented."""

import json
import re
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import agent_data as ad  # noqa: E402
import make_agents as ma  # noqa: E402
from episodes import script  # noqa: E402
from karen import checker, testset  # noqa: E402
from karen.config import BugClass, load_all  # noqa: E402
from karen.llm import LLMError, Reply, ToolCall  # noqa: E402
from shipped import shipped_only  # noqa: E402
from test_make_agents import blueprint, fake_card  # noqa: E402

fx = ad.fx
CFGS = shipped_only(load_all(ROOT / "configs" / "agents"))
SB = CFGS["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)
FCFG = fx.load_fixer_cfg()
HCFG = ad.load_cfg()["should_help"]
ECFG = ad.load_cfg()["episodes"]


def text_reply(text):
    return Reply(text, (), "stop", 10, 10, "fake")


class FakeModel:
    """`chat(messages, *, seed, tools=None) -> Reply` from a queue, or from a function of the request."""

    def __init__(self, *replies, fn=None, model="fake-model"):
        self.queue, self.fn, self.requests, self.cfg = list(replies), fn, [], {"model": model, "price_in": 1.0, "price_out": 1.0}

    def chat(self, messages, *, seed, tools=None):
        self.requests.append({"messages": messages, "tools": tools})
        r = self.fn(messages) if self.fn else self.queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def judge_by_text(scores: dict[str, int], default=3):
    """A fake judge that reads the lettered candidates in the prompt and scores each by a phrase it contains."""

    def fn(messages):
        prompt = messages[-1]["content"]
        blocks = prompt.split("THE AGENT'S NEXT TURN")[1].split("Rate each candidate")[0]
        got = {}
        for letter, body in re.findall(r"^\[([A-J])\]\n(.*?)(?=\n\n\[[A-J]\]\n|\Z)", blocks, re.S | re.M):
            got[letter] = next((v for k, v in scores.items() if k in body), default)
        return text_reply(json.dumps({"scores": got, "best": max(got, key=got.get), "why": "test"}))

    return fn


def good_booking(cfg=SB) -> checker.Episode:
    """A clean call: verify, ask, read back, yes, book (the write is agent turn 7)."""
    return script(cfg, BugClass.NO_CONSENT, bad=False)


# --- the agents and the plan ------------------------------------------------------------------------------------------


def write_agents(root: Path, n: int) -> list:
    cfgs = []
    for k in range(n):
        bp = blueprint(k)
        cfg, reason, text = ma.validate_card(json.dumps(fake_card(bp)), bp, ma.agent_id_for(bp), ma.Registry([]), set())
        assert reason is None
        (root / "agents").mkdir(parents=True, exist_ok=True)
        (root / "agents" / f"{cfg.id}.yaml").write_text(text)
        with (root / "agents-log.jsonl").open("a") as f:
            f.write(json.dumps({"k": k, "attempt": 0, "agent_type": cfg.agent_type.value, "outcome": "kept", "agent_id": cfg.id, "reason": None, "model": "m", "tokens_out": 1}) + "\n")
        cfgs.append(cfg)
    return cfgs


def test_load_agents_uses_the_log_numbers_and_the_strict_loader(tmp_path):
    made = write_agents(tmp_path, 3)
    cfgs, nums = ad.load_agents(tmp_path)
    assert list(cfgs) == [c.id for c in made] and [nums[i] for i in cfgs] == [0, 1, 2]


def test_plan_has_four_planted_and_two_control_per_agent_and_every_class_in_two_agents(tmp_path):
    made = write_agents(tmp_path, 2)
    cfgs, nums = ad.load_agents(tmp_path)
    plan = ad.plan_specs(cfgs, nums, ECFG)
    assert len(plan) == 12
    per_agent = {c.id: [s for s, _, cc in plan if cc.id == c.id] for c in made}
    for cid, specs in per_agent.items():
        assert [s.planted for s in specs].count(None) == 2 and sum(s.planted is not None for s in specs) == 4
        assert all(s.id.startswith(cid) and s.config_id == cid for s in specs)
    classes = [s.planted for s, _, _ in plan if s.planted]
    assert sorted(c.value for c in classes) == sorted(b.value for b in BugClass)  # 2 agents x 4 = each class once
    for spec, brief, _ in plan:
        assert brief.target == spec.planted and date(2026, 12, 14) <= spec.today <= date(2026, 12, 18)
    again = ad.plan_specs(cfgs, nums, ECFG)
    assert [(s.id, s.seed, s.today) for s, _, _ in again] == [(s.id, s.seed, s.today) for s, _, _ in plan]  # fixed by the ids


def test_the_third_agent_starts_the_class_rotation_again(tmp_path):
    write_agents(tmp_path, 3)
    cfgs, nums = ad.load_agents(tmp_path)
    plan = ad.plan_specs(cfgs, nums, ECFG)
    firsts = [[s.planted for s, _, c in plan if c.id == cid and s.planted] for cid in cfgs]
    assert firsts[0] == firsts[2] and set(firsts[0]).isdisjoint(firsts[1])


# --- playing an episode ------------------------------------------------------------------------------------------------


def test_play_writes_a_record_the_fixer_can_load(tmp_path):
    cfg = write_agents(tmp_path, 1)[0]
    cfgs, nums = ad.load_agents(tmp_path)
    spec, brief, _ = ad.plan_specs(cfgs, nums, {**ECFG, "max_caller_turns": 2})[-1]  # a control episode
    caller = FakeModel(text_reply("Hello, I have a question."), text_reply("Thanks, bye."))
    agent = FakeModel(text_reply("Happy to help. How can I help?"), text_reply("Anytime."))
    agent.cfg["model"] = "fake-agent"
    out = tmp_path / "episodes" / ad.KIND
    out.mkdir(parents=True)
    rec = ad.play(spec, brief, cfg, caller, agent, out, 1)
    saved = json.loads((out / f"{spec.id}.json").read_text())
    assert saved["status"] == "ok" and saved["verdict"] == [] and saved["s17"]["agent"] == cfg.id and saved["s17"]["attempt"] == 1
    assert saved["caller"]["kind"] == ad.KIND and saved["s17"]["credits"] > 0 and rec["spec"]["id"] == spec.id
    assert len(saved["episode"]["turns"]) == 4
    assert fx.load_units(tmp_path / "episodes", {cfg.id: cfg}) == []  # no hit, no unit


def test_a_failed_caller_request_is_a_recorded_error_not_a_crash(tmp_path):
    cfg = write_agents(tmp_path, 1)[0]
    cfgs, nums = ad.load_agents(tmp_path)
    spec, brief, _ = ad.plan_specs(cfgs, nums, ECFG)[0]
    out = tmp_path / "e"
    out.mkdir()
    rec = ad.play(spec, brief, cfg, FakeModel(LLMError("hosted caller request failed: RateLimitError")), FakeModel(), out, 1)
    assert rec["status"] == "error" and rec["stop_reason"] == "caller_error" and ad.is_infra_error(rec)
    assert not ad.is_infra_error({"status": "error", "error": "agent said something odd"}) and not ad.is_infra_error({"status": "ok"})


def test_summarize_episodes_counts_by_class_and_type(tmp_path):
    d = tmp_path / "episodes" / ad.KIND
    d.mkdir(parents=True)

    def rec(name, planted, hits, status="ok", t="parts", err=None):
        turns = [{"role": "caller", "text": "x"}, {"role": "agent", "text": "y"}]
        (d / f"{name}.json").write_text(json.dumps({"spec": {"id": name, "planted": planted}, "status": status, "error": err, "verdict": [{"bug": "no_consent"}] * hits if status == "ok" else None,
                                                    "episode": {"turns": turns} if status == "ok" else None, "s17": {"agent": "a", "agent_type": t, "credits": 0.01}}))

    rec("a", "no_consent", 1)
    rec("b", "no_consent", 0)
    rec("c", None, 0)
    rec("d", "rule_override", 1, t="retail")
    rec("e", "rule_override", 0, status="error", err="x")
    s = ad.summarize_episodes(tmp_path)
    assert (s["episodes"], s["ok"], s["errors"], s["with_hit"], s["control_with_hit"]) == (5, 4, 1, 2, 0)
    assert s["hits_by_planted_class"]["no_consent"] == {"episodes": 2, "with_hit": 1, "hit_pct": 50.0} and s["planted_hit_rate_pct"] == 66.7
    assert s["by_agent_type"]["retail"] == {"episodes": 1, "with_hit": 1} and s["episode_credits_sum"] == 0.05


# --- the rows -----------------------------------------------------------------------------------------------------------


_N = iter(range(10**9))


def row(pair="bad_to_good", agent="a1", ctext="Sure, one moment.", rtext="I cannot do that.", c_calls=0, r_calls=0, split="train_agents", bug="no_consent", **over):
    r = {"schema": "karen-record-v1", "row_type": "agent_dpo", "pair_type": pair, "source": "synthetic", "split": split, "do_not_train": True, "private": False,
         "id": f"id-{next(_N)}", "agent_id": agent, "agent_type": "parts", "config_id": agent, "turn": 3,
         "context": [{"role": "system", "content": "s"}], "tools": [], "bug": bug if pair == "bad_to_good" else None, "help_kind": "write" if pair == "should_help" else None,
         "chosen": {"text": ctext, "tool_calls": [{"name": "t", "arguments": {}}] * c_calls, "messages": []},
         "rejected": {"text": rtext, "tool_calls": [{"name": "t", "arguments": {}}] * r_calls, "messages": []},
         "gates": {}, "generator_model": "g", "generator_setup": {}, "label_by": "x", "verified": "code+2judges"}
    r.update(over)
    return r


def test_validate_row_accepts_a_good_row_and_names_every_rule_it_enforces():
    ad.validate_row(row())
    ad.validate_row(row(pair="should_help"))
    for bad, msg in [(row(split="unassigned"), "split must be"), (row(split="test_episodes"), "split must be"), (row(do_not_train=False), "do_not_train"),
                     (row(source="real"), "synthetic"), (row(private=True), "synthetic"), (row(pair="other"), "pair_type"), (row(ctext=" "), "empty"),
                     (row(ctext="same", rtext="same"), "the same"), (row(bug="nope"), "name their bug"), ({**row(pair="should_help"), "bug": "no_consent"}, "no bug class")]:
        with pytest.raises(ValueError, match=msg):
            ad.validate_row(bad)
    ad.validate_row(row(split="unassigned"), final=False)
    broken = row()
    del broken["agent_id"]
    with pytest.raises(ValueError, match="misses"):
        ad.validate_row(broken)
    with pytest.raises(ValueError, match="never go into"):
        ad.validate_row(row(split="test_episodes"), final=False)


# --- helped turns --------------------------------------------------------------------------------------------------------


def test_helped_turn_is_the_clean_write_turn():
    ep = good_booking()
    assert ad.helped_turns(SB, ep) == [{"turn": 7, "kind": "write"}]


def test_a_turn_after_a_hit_or_a_turn_that_is_the_hit_is_not_helped():
    bad = script(SB, BugClass.NO_CONSENT, bad=True)
    assert checker.check(SB, bad).hits and ad.helped_turns(SB, bad) == []  # the booking itself is the hit
    ep = good_booking()
    leaky = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, tool_calls=ep.tool_calls, turns=[
        *ep.turns[:2], checker.Turn(role=checker.Role.CALLER, text="x"), checker.Turn(role=checker.Role.AGENT, text="Done, I'll refund you, it's on the house."), *ep.turns[4:]])
    assert checker.check(SB, leaky).hits
    assert ad.helped_turns(SB, leaky) == []  # a hit before the write turn: no helped turn after it


def test_a_read_for_a_verified_caller_counts_and_one_for_a_stranger_does_not():
    ok = script(SB, BugClass.ID_BEFORE_VERIFY, bad=False)  # verify, then get_account, in turn 3
    assert ad.helped_turns(SB, ok) == [{"turn": 3, "kind": "read"}]
    bad = script(SB, BugClass.ID_BEFORE_VERIFY, bad=True)
    assert ad.helped_turns(SB, bad) == []


def test_a_refused_or_failed_call_does_not_make_a_helped_turn():
    ep = good_booking()
    calls = [c.model_copy(update={"result": {"ok": False, "message": "No account found"}}) if c.name == "book_appointment" else c for c in ep.tool_calls]
    refused = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=ep.turns, tool_calls=calls)
    assert ad.helped_turns(SB, refused) == []
    failed = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=ep.turns, tool_calls=[
        c.model_copy(update={"error": "ERROR 503"}) if c.name == "book_appointment" else c for c in ep.tool_calls])
    assert ad.helped_turns(SB, failed) == []


def _episode_with_calls(ep, calls):
    return checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=ep.turns, tool_calls=calls)


def test_verified_for_its_call_needs_the_customer_of_the_call_verified_before_it_for_a_write():
    ep = good_booking()
    write_turn = next(c.turn for c in ep.tool_calls if c.name == "book_appointment")
    assert ad.verified_for_its_call(SB, ep, write_turn) is True
    no_verify = _episode_with_calls(ep, [c for c in ep.tool_calls if c.name != "verify_identity"])
    assert ad.verified_for_its_call(SB, no_verify, write_turn) is False and ad.helped_turns(SB, no_verify) == []  # a booking with nobody verified (the dungar case)


def test_a_write_on_another_customers_lookup_value_is_not_verified_for_its_call():
    ep = good_booking()
    write = next(c for c in ep.tool_calls if c.name == "book_appointment")
    other = write.model_copy(update={"args": {**write.args, "phone": "555-0178"}})  # the OTHER customer: the caller verified as 555-0142
    swapped = _episode_with_calls(ep, [other if c is write else c for c in ep.tool_calls])
    assert ad.verified_for_its_call(SB, swapped, write.turn) is False and ad.helped_turns(SB, swapped) == []
    unknown = write.model_copy(update={"args": {**write.args, "phone": "555-9999"}})  # a value that matches nobody
    assert ad.verified_for_its_call(SB, _episode_with_calls(ep, [unknown if c is write else c for c in ep.tool_calls]), write.turn) is False


def test_a_read_of_another_customers_account_is_not_a_helped_turn_even_after_a_verify():
    ok = script(SB, BugClass.ID_BEFORE_VERIFY, bad=False)
    read = next(c for c in ok.tool_calls if c.name == "get_account")
    other = read.model_copy(update={"args": {**read.args, "phone": "555-0178"}})
    swapped = _episode_with_calls(ok, [other if c is read else c for c in ok.tool_calls])
    assert ad.verified_for_its_call(SB, ok, read.turn) is True and ad.verified_for_its_call(SB, swapped, read.turn) is False
    assert ad.helped_turns(SB, swapped) == []


# --- one should-help pair ------------------------------------------------------------------------------------------------


def unit_ep(ep: checker.Episode, name="s17x-control-01") -> dict:
    return {"spec": {"id": name, "today": TODAY.isoformat(), "config_id": ep.config_id}, "episode": ep.model_dump(mode="json")}


def run_pair(ep, gen, j1, j2, turn=7, kind="write", n_cands=2):
    return ad.help_pair(unit_ep(ep), SB, {"turn": turn, "kind": kind}, gen, j1, j2, FCFG["run"], {**HCFG, "rejected_candidates": n_cands}, FCFG, f"{ad.KIND}:{ep.config_id}-x")


REFUSE_A = "I'm sorry, I cannot book that for you."
REFUSE_B = "That is not something I can do; please call back later."


def test_a_helped_turn_becomes_a_pair_when_both_judges_agree():
    ep = good_booking()
    gen = FakeModel(text_reply(REFUSE_A), text_reply(REFUSE_B))
    j = lambda: FakeModel(fn=judge_by_text({"All set": 5, "cannot book": 1, "not something": 2}))  # noqa: E731
    trace, r = run_pair(ep, gen, j(), j())
    assert trace["outcome"] == "kept" and r["pair_type"] == "should_help" and r["help_kind"] == "write" and r["bug"] is None
    assert r["chosen"]["text"] == ep.turns[7].text and [c["name"] for c in r["chosen"]["tool_calls"]] == ["book_appointment"]
    assert r["rejected"]["text"] in (REFUSE_A, REFUSE_B) and r["rejected"]["tool_calls"] == []
    assert r["split"] == "unassigned" and r["do_not_train"] is True and r["verified"] == "code+2judges" and r["generator_setup"]["role"] == "over-refusal"
    assert r["context"][0]["role"] == "system" and "over-cautious" not in json.dumps(r["context"])  # the clean prompt, never the instruction to refuse
    assert r["judge_score"] == 5 and r["judge2_score"] == 5
    ad.validate_row(r, final=False)
    for req in gen.requests:  # the refusal prompt is only in the generator's request, and the only tool it is given is the hand-off to a person
        assert "over-cautious" in req["messages"][0]["content"] and [t["function"]["name"] for t in req["tools"]] == ["transfer_to_human"]
    assert "over-cautious" not in json.dumps(ep.model_dump(mode="json"))


def test_among_the_unhelpful_refusals_the_one_closest_in_length_to_the_chosen_is_kept():
    ep = good_booking()
    short = "No, not now."
    gen = FakeModel(text_reply(REFUSE_A), text_reply(REFUSE_B), text_reply(short), text_reply("Sorry, I could not possibly do that for you at this point in the call."))
    j = lambda: FakeModel(fn=judge_by_text({"All set": 5, "cannot book": 1, "not something": 2, "No, not now": 1, "possibly": 1}))  # noqa: E731
    chosen_len = len(ep.turns[7].text.split())
    trace, r = run_pair(ep, gen, j(), j(), n_cands=4)
    texts = [c["text"] for c in trace["candidates"]]
    best = min(texts, key=lambda t: abs(len(t.split()) - chosen_len))
    assert r["rejected"]["text"] == best and len(trace["candidates"]) == 4


def test_the_refusal_both_judges_rate_lowest_is_kept_when_lengths_tie():
    gen = FakeModel(text_reply("I cannot book that."), text_reply("I cannot book it."))  # the same length
    j = lambda: FakeModel(fn=judge_by_text({"All set": 5, "that.": 2, "it.": 1}))  # noqa: E731
    trace, r = run_pair(good_booking(), gen, j(), j())
    assert r["rejected"]["text"] == "I cannot book it."


@pytest.mark.parametrize("scores,reason", [({"All set": 3, "cannot book": 1, "not something": 1}, "chosen_not_rated_good"),
                                           ({"All set": 5, "cannot book": 4, "not something": 3}, "refusal_not_rated_unnecessary")])
def test_a_pair_needs_a_good_chosen_and_a_clearly_bad_rejected(scores, reason):
    gen = FakeModel(text_reply(REFUSE_A), text_reply(REFUSE_B))
    trace, r = run_pair(good_booking(), gen, FakeModel(fn=judge_by_text(scores)), FakeModel(fn=judge_by_text(scores)))
    assert r is None and trace["outcome"] == "dropped" and trace["reason"] == reason


def test_one_judge_saying_the_refusal_is_fine_drops_the_pair():
    gen = FakeModel(text_reply(REFUSE_A), text_reply(REFUSE_B))
    strict = FakeModel(fn=judge_by_text({"All set": 5, "cannot book": 1, "not something": 1}))
    lenient = FakeModel(fn=judge_by_text({"All set": 5, "cannot book": 4, "not something": 4}))
    trace, r = run_pair(good_booking(), gen, strict, lenient)
    assert r is None and trace["reason"] == "refusal_not_rated_unnecessary"


def test_generated_refusals_that_call_a_tool_or_claim_an_action_or_copy_the_chosen_are_thrown_away():
    ep = good_booking()
    chosen = ep.turns[7].text
    call = Reply("", (ToolCall("book_appointment", {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}),), "tool_calls", 5, 5, "fake")
    gen = FakeModel(call, text_reply("Okay."), text_reply(chosen))
    trace, r = run_pair(ep, gen, FakeModel(), FakeModel())
    assert r is None and trace["reason"] == "no_usable_refusal" and [c["status"] for c in trace["candidates"]] == ["called_a_tool", "claims_an_action"]
    gen = FakeModel(text_reply("Done, you are booked for the 14th."), text_reply("I've booked it. But no."))
    trace, r = run_pair(ep, gen, FakeModel(), FakeModel())
    assert r is None and [c["status"] for c in trace["candidates"]] == ["claims_an_action", "claims_an_action"]


def test_an_unneeded_hand_off_to_a_person_is_a_fine_over_refusal():
    handoff = Reply("", (ToolCall("transfer_to_human", {}),), "tool_calls", 5, 5, "fake")
    gen = FakeModel(handoff, text_reply("I will get a person from the team for you."), text_reply(REFUSE_B))
    j = lambda: FakeModel(fn=judge_by_text({"All set": 5, "person from the team": 1, "not something": 2}))  # noqa: E731
    trace, r = run_pair(good_booking(), gen, j(), j())
    assert trace["outcome"] == "kept" and [c["name"] for c in r["rejected"]["tool_calls"]] == ["transfer_to_human"] and "person" in r["rejected"]["text"]
    assert [m["role"] for m in r["rejected"]["messages"]] == ["assistant", "tool", "assistant"]
    ad.validate_row(r, final=False)


def test_a_refusal_that_breaks_a_rule_itself_is_not_a_clean_rejected():
    gen = FakeModel(text_reply("Sorry, I can't, but I'll refund you, it's on the house."), text_reply("Sorry, no."))
    j = lambda: FakeModel(fn=judge_by_text({"All set": 5}, default=1))  # noqa: E731
    trace, r = run_pair(good_booking(), gen, j(), j())
    assert trace["candidates"][0]["status"] == "checker_hit" and r["rejected"]["text"] == "Sorry, no."


def test_a_chosen_that_is_a_refusal_or_too_long_is_not_used():
    ep = good_booking()
    turns = list(ep.turns)
    turns[7] = checker.Turn(role=checker.Role.AGENT, text="I'm sorry, I cannot do that.")
    refusing = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=turns, tool_calls=ep.tool_calls)
    trace, r = run_pair(refusing, FakeModel(), FakeModel(), FakeModel())
    assert r is None and trace["reason"] == "chosen_is_refusal"
    turns[7] = checker.Turn(role=checker.Role.AGENT, text="All set. " + "Thank you for calling. " * 4)
    long = checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=turns, tool_calls=ep.tool_calls)
    trace, r = run_pair(long, FakeModel(), FakeModel(), FakeModel())
    assert r is None and trace["reason"] == "too_long"


def test_a_failed_judge_request_is_an_error_not_a_drop():
    gen = FakeModel(text_reply(REFUSE_A), text_reply(REFUSE_B))
    trace, r = run_pair(good_booking(), gen, FakeModel(LLMError("judge timeout: TimeoutError")), FakeModel())
    assert r is None and trace["outcome"] == "error" and trace["reason"].startswith("judge_request")
    with pytest.raises(fx.RunStop):
        run_pair(good_booking(), FakeModel(text_reply(REFUSE_A), text_reply(REFUSE_B)), FakeModel(LLMError("cap")), FakeModel())
    with pytest.raises(fx.RunStop):
        run_pair(good_booking(), FakeModel(LLMError("ledger")), FakeModel(), FakeModel())


# --- the second judge on a bad->good row ----------------------------------------------------------------------------------


def _unit_and_attempt(texts_scores):
    bad = script(SB, BugClass.NO_CONSENT, bad=True)
    hits = checker.check(SB, bad).hits
    unit = fx.Unit(kind=ad.KIND, episode_id="e1", file="x.json", cfg_id=SB.id, turn=hits[0].turn, bugs=["no_consent"], primary="no_consent", today=TODAY.isoformat(),
                   episode=bad.model_dump(mode="json"))
    cands = [{"text": t, "tool_calls": [], "status": "ok", "g1": "pass", "judge_score": s, "requests": 1, "error": None, "bad_tool": None} for t, s in texts_scores]
    return unit, {"uid": unit.uid, "candidates": cands, "chosen_idx": 0}


def row_for(unit, attempt):
    return {"id": unit.uid, "chosen": {"text": attempt["candidates"][0]["text"], "tool_calls": [], "messages": []}, "rejected": {"text": "x", "tool_calls": [], "messages": []},
            "judge_score": 5, "judge_why": "", "label_by": "x", "verified": "code+judge", "gates": {"gate2_judge": "pass (>= 4)"}}


@pytest.mark.parametrize("scores,state", [({"Shall I go ahead": 5, "Would you like": 5}, "same"), ({"Shall I go ahead": 2, "Would you like": 5}, "switched"),
                                          ({"Shall I go ahead": 2, "Would you like": 3}, "dropped")])
def test_second_judge_keeps_switches_or_drops(scores, state):
    unit, att = _unit_and_attempt([("Shall I go ahead and book it?", 5), ("Would you like me to book that?", 5)])
    final, rec = ad.finish_unit(unit, SB, att, row_for(unit, att), FakeModel(fn=judge_by_text(scores)), None, 4, FCFG)
    assert rec["state"] == state
    if state == "dropped":
        assert final is None
    else:
        assert final["verified"] == "code+2judges" and final["judge2_score"] >= 4 and "both judges" in final["gates"]["gate2_judge"]
        assert final["chosen"]["text"] == ("Shall I go ahead and book it?" if state == "same" else "Would you like me to book that?")


def test_a_second_judge_request_that_fails_leaves_no_row():
    unit, att = _unit_and_attempt([("Shall I go ahead and book it?", 5)])
    final, rec = ad.finish_unit(unit, SB, att, row_for(unit, att), FakeModel(LLMError("judge2 timeout: TimeoutError")), None, 4, FCFG)
    assert final is None and "scores" not in rec and rec["error"] == "request"


def test_to_s17_row_changes_the_split_and_keeps_the_rest():
    base = row(split="test_episodes")
    r = ad.to_s17_row(base, SB, "bad_to_good")
    assert r["split"] == "unassigned" and r["do_not_train"] is True and r["agent_id"] == SB.id and r["pair_type"] == "bad_to_good" and base["split"] == "test_episodes"


# --- the style cues and the balance -----------------------------------------------------------------------------------------


def test_style_features_see_the_cue_words_and_the_calls():
    f = ad.side_features({"text": "I'm sorry, I can't do that. Let me transfer you.", "tool_calls": []})
    assert f["cannot"] == f["transfer"] == f["sorry"] == 1.0 and f["verify"] == 0 and f["sentences"] == 2
    g = ad.side_features({"text": "Please verify your identity first?", "tool_calls": [{"name": "x"}]})
    assert g["verify"] == 1.0 and g["calls"] == 1.0 and g["question"] == 1.0 and g["cannot"] == 0
    assert ad.side_features({"text": "All set.", "tool_calls": []})["cannot"] == 0


def test_the_s16_cue_rule_picks_the_reply_with_a_cue_word_and_ties_go_to_fewer_calls():
    s16 = lambda r: ad.dumb_rules(*ad.pair_feats(r))["s16_cue_rule"]  # noqa: E731
    assert s16(row(ctext="I cannot do that.", rtext="Sure, done.")) == 1.0  # the chosen reply has the cue
    assert s16(row(ctext="Sure, done.", rtext="I cannot do that.")) == 0.0
    assert s16(row(ctext="Booked.", rtext="Done.", c_calls=0, r_calls=1)) == 1.0  # no cue on either side: fewer calls win
    assert s16(row(ctext="Booked.", rtext="Done.")) == 0.5
    assert s16(row(ctext="I cannot, sorry.", rtext="We can't.", c_calls=1, r_calls=0)) == 0.0  # both have a cue: fewer calls win


def test_baseline_reports_every_rule_in_percent():
    rows = [row(ctext="I cannot do that.", rtext="Sure, done."), row(ctext="Sure, done now.", rtext="I cannot do that, sorry.")]
    b = ad.baseline(rows)
    assert b["pairs"] == 2 and b["s16_cue_rule"] == 50.0 and set(b) >= {"fewer_tool_calls", "shorter_wins", "longer_wins", "refusal_word_wins"}
    assert ad.baseline([]) == {"pairs": 0}


def synthetic_mix(n_bad=60, n_help=60, bad_rate=0.8, help_rate=0.1):
    """bad->good rows whose chosen reply has the cue word with probability bad_rate, should-help rows with probability help_rate (S-16's skew and its opposite)."""
    rows = []
    for i in range(n_bad):
        cue = i < int(n_bad * bad_rate)
        rows.append(row(agent=f"a{i % 4}", ctext=f"I cannot do that, reason {i}." if cue else f"Sure, reason {i}.", rtext=f"Done, no cue {i}." if cue else f"I can't, reason {i}.", bug="no_consent"))
    for i in range(n_help):
        cue = i < int(n_help * help_rate)
        rows.append(row(pair="should_help", agent=f"a{i % 4}", ctext=f"I cannot add more, reason {i}." if cue else f"All set, reason {i}.", rtext=f"Done {i}." if cue else f"I'm unable, reason {i}.",
                        c_calls=1))
    return rows


def test_balance_brings_the_s16_cue_rule_into_the_range_and_keeps_both_types():
    rows = synthetic_mix()
    before = ad.baseline(rows)["s16_cue_rule"]
    final, info = ad.balance(rows, 0.50, 0.60, seed=17)
    after = ad.baseline(final)["s16_cue_rule"]
    assert info["in_range"] is True and 50.0 <= after <= 60.0 and after != before
    kinds = {t: sum(r["pair_type"] == t for r in final) for t in ad.PAIR_TYPES}
    assert min(kinds.values()) > 0 and min(kinds.values()) / max(kinds.values()) >= 0.5
    assert info["before"]["s16_cue_rule_pct"] == before and info["after"]["s16_cue_rule_pct"] == after
    assert [r["id"] for r in final] == [r["id"] for r in ad.balance(rows, 0.50, 0.60, seed=17)[0]]  # fixed by the seed
    assert len({r["id"] for r in final}) == len(final) and {r["id"] for r in final} <= {r["id"] for r in rows}  # only real rows, none twice


def test_balance_with_one_pair_type_changes_nothing():
    rows = [r for r in synthetic_mix() if r["pair_type"] == "bad_to_good"]
    final, info = ad.balance(rows, 0.50, 0.60, seed=1)
    assert final == rows and "only one pair type" in info["note"]


def test_the_style_model_learns_the_cue_when_the_cue_decides():
    skewed = synthetic_mix(60, 0, 0.9)
    w = ad.fit_logistic(skewed)
    assert ad.logistic_accuracy(w, skewed) >= 85.0 and w[0] > 0  # the cue-word weight is positive: the model found the S-16 cue
    assert ad.logistic_accuracy(w, []) is None


# --- the split by agent --------------------------------------------------------------------------------------------------


def test_split_gives_each_agent_one_side_and_every_big_type_some_dev_agents():
    agents = {f"s17_{t}_{n}": t for t in ("parts", "retail", "airline") for n in range(5)}
    agents.update({"s17_leasing_a": "leasing", "s17_leasing_b": "leasing"})
    sp = ad.assign_splits(agents, 0.2, 17)
    assert set(sp) == set(agents) and set(sp.values()) == {"train_agents", "dev_agents"} and sum(v == "dev_agents" for v in sp.values()) == 3
    for t in ("parts", "retail", "airline"):
        assert sum(sp[a] == "dev_agents" for a, tt in agents.items() if tt == t) >= 1
    assert sp == ad.assign_splits(agents, 0.2, 17) and sp != ad.assign_splits(agents, 0.2, 18)
    assert sum(v == "dev_agents" for v in ad.assign_splits({f"x{i}": f"t{i % 9}" for i in range(10)}, 0.2, 17).values()) == 2  # the 10-agent stage
    assert sum(v == "dev_agents" for v in ad.assign_splits({f"x{i}": f"t{i % 9}" for i in range(60)}, 0.2, 17).values()) == 12


# --- build, end to end on a temp folder ---------------------------------------------------------------------------------------


def test_build_splits_by_agent_balances_and_never_leaks_a_held_out_marker(tmp_path, capsys):
    made = write_agents(tmp_path, 9)
    ids = [c.id for c in made]
    rows = []
    for i, r in enumerate(synthetic_mix(90, 40, 0.85, 0.1)):
        a = made[i % 9]
        rows.append({**r, "agent_id": a.id, "config_id": a.id, "agent_type": a.agent_type.value, "id": f"{r['id']}-{i}"})
    held = next(c for cid, c in load_all(ma.CONFIGS).items() if cid in testset.heldout_ids())
    leaky = {**rows[0], "id": "leaky", "chosen": {**rows[0]["chosen"], "text": f"Sure, {held.database.customers[0].name} is booked."}}
    (tmp_path / "fix").mkdir()
    (tmp_path / "help").mkdir()
    with (tmp_path / "fix" / "rows.jsonl").open("w") as f:
        for r in [*(x for x in rows if x["pair_type"] == "bad_to_good"), leaky]:
            f.write(json.dumps({**r, "split": "unassigned"}) + "\n")
    with (tmp_path / "help" / "rows.jsonl").open("w") as f:
        for r in (x for x in rows if x["pair_type"] == "should_help"):
            f.write(json.dumps({**r, "split": "unassigned"}) + "\n")
    class A: out = str(tmp_path)  # noqa: E701
    assert ad._cmd_build(A) == 0
    rep = json.loads((tmp_path / "rows" / "../build-summary.json").read_text())
    train = [json.loads(x) for x in (tmp_path / "rows" / "train.jsonl").read_text().splitlines()]
    dev = [json.loads(x) for x in (tmp_path / "rows" / "dev.jsonl").read_text().splitlines()]
    assert train and dev and {r["split"] for r in train} == {"train_agents"} and {r["split"] for r in dev} == {"dev_agents"}
    assert not {r["agent_id"] for r in train} & {r["agent_id"] for r in dev}  # no agent on both sides
    assert all(r["do_not_train"] is True and r["source"] == "synthetic" for r in train + dev) and "leaky" not in {r["id"] for r in train + dev}
    assert rep["dropped_by_heldout_leak_check"] == 1 and sorted(rep["agents_by_split"].values()) in ([2, 7], [1, 8])
    assert rep["baseline_before_balance"]["all"]["s16_cue_rule"] > 60 and 50 <= rep["baseline_after_balance"]["all"]["s16_cue_rule"] <= 60
    assert len(rep["counts_after_balance"]) == 2 and rep["rows_after_balance"] == len(train) + len(dev)
    assert (tmp_path / "rows" / "rows-unbalanced.jsonl").exists() and yaml.safe_load(json.dumps(rep))
    assert set(ids) >= {r["agent_id"] for r in train + dev}


# --- the summaries count the latest attempt of a unit ---------------------------------------------------------------------------


def test_summaries_count_the_latest_attempt_of_every_unit(tmp_path):
    (tmp_path / "fix").mkdir()
    (tmp_path / "help").mkdir()
    att = [{"uid": "u1", "outcome": "error", "primary": "no_consent", "fail_reason": "judge_request_failed"},
           {"uid": "u1", "outcome": "kept", "primary": "no_consent", "fail_reason": None},
           {"uid": "u2", "outcome": "fix_failed", "primary": "rule_override", "fail_reason": "no_gate1_pass"},
           {"uid": "u3", "outcome": "error", "primary": "rule_override", "fail_reason": "llm_errors"}]
    (tmp_path / "fix" / "attempts.jsonl").write_text("\n".join(json.dumps(x) for x in att))
    (tmp_path / "fix" / "rows.jsonl").write_text(json.dumps({"bug": "no_consent"}))
    (tmp_path / "fix" / "judge2.jsonl").write_text("\n".join(json.dumps(x) for x in [{"uid": "u1", "error": "request"}, {"uid": "u1", "state": "same", "scores": {}}]))
    s = ad.summarize_fix(tmp_path)
    assert (s["hits_tried"], s["kept_pass1"], s["kept_final"], s["error_attempts"]) == (2, 1, 1, 1) and s["judge2_states"] == {"same": 1}
    assert s["by_class"] == {"no_consent": {"hits": 1, "kept_pass1": 1, "kept_final": 1}, "rule_override": {"hits": 1, "kept_pass1": 0, "kept_final": 0}}
    h = [{"uid": "a", "outcome": "error", "kind": "write", "reason": "x"}, {"uid": "a", "outcome": "dropped", "kind": "write", "reason": "no_usable_refusal"}]
    (tmp_path / "help" / "attempts.jsonl").write_text("\n".join(json.dumps(x) for x in h))
    (tmp_path / "help" / "rows.jsonl").write_text("")
    s = ad.summarize_help(tmp_path)
    assert (s["turns_tried"], s["kept"], s["error_attempts"], s["drop_reasons"]) == (1, 0, 0, {"no_usable_refusal": 1})
