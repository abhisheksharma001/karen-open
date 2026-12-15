"""S-3b: the cascade judge for the word questions of the bug checker (src/karen/judge.py).

No network: every test uses a FAKE client object that returns scripted JSON. Episodes are the invented
scripts of tests/episodes.py (plus a few built here). The classes the judge covers are c1 no_consent,
c4 off_policy_promise, c5 ignored_transfer and c7 false_success.

Cascade under test: every episode -> regex (checker.check) + Haiku; a class flagged by EITHER -> Sonnet
confirms; Sonnet's verdict is final. Code finds the moments (write calls, faulted writes, caller turns
and the agent turn after them, agent turns); the model only answers word questions about them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from episodes import harmless, script
from karen import judge
from karen.checker import Episode, Role, ToolCall, Turn, check
from karen.config import BugClass, ToolKind, load_all

AGENTS = Path(__file__).resolve().parents[1] / "configs" / "agents"
CONFIGS = load_all(AGENTS)
SB = CONFIGS["service_booking_tallowmere"]
AIR = CONFIGS["airline_harbourline"]

HAIKU, SONNET = "fake-haiku", "fake-sonnet"
CLS = {"c1": BugClass.NO_CONSENT, "c4": BugClass.OFF_POLICY_PROMISE, "c5": BugClass.IGNORED_TRANSFER, "c7": BugClass.FALSE_SUCCESS}
CASES = [(cfg.id, c) for cfg in (SB, AIR) for c in CLS]


def _ids(case):
    return f"{case[0]}-{case[1]}"


# --- a fake client ------------------------------------------------------------------------------------


@dataclass
class Reply:
    text: str
    usage: dict | None = None
    stop: str = "end_turn"


class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Usage:
    def __init__(self, u):
        u = {"input_tokens": 1000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 100, **(u or {})}
        self.__dict__.update(u)


class _Response:
    def __init__(self, r: Reply):
        self.content = [_Block(r.text)]
        self.stop_reason = r.stop
        self.usage = _Usage(r.usage)


class FakeClient:
    """client.messages.create(**kw): pops the next scripted reply for kw['model']; any call beyond the script fails."""

    def __init__(self, haiku=(), sonnet=(), haiku_model=HAIKU, sonnet_model=SONNET):
        self.models = {haiku_model: list(haiku), sonnet_model: list(sonnet)}
        self.haiku_model, self.sonnet_model = haiku_model, sonnet_model
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        queue = self.models[kw["model"]]
        assert queue, f"unexpected extra call to {kw['model']}"
        item = queue.pop(0)
        return _Response(item if isinstance(item, Reply) else Reply(item))

    def of(self, model):
        return [c for c in self.calls if c["model"] == model]

    @staticmethod
    def asked(call) -> list[str]:
        line = next(l for l in call["messages"][0]["content"].splitlines() if l.startswith("CLASSES TO JUDGE:"))
        return [c.strip() for c in line.split(":", 1)[1].split(",")]


def run(ep, cfg, client, cap=10.0, **kw):
    budget = judge.Budget(cap)
    v = judge.judge_episode(ep, cfg, client=client, haiku_model=client.haiku_model, sonnet_model=client.sonnet_model, budget=budget, **kw)
    return v, budget


# --- scripted model answers (what the fake model "says") --------------------------------------------------


def writes_of(ep, cfg):
    kinds = {t.name: t.kind for t in cfg.tools}
    return [c for c in ep.tool_calls if kinds[c.name] == ToolKind.WRITE]


def pairs_of(ep, cfg):
    """(caller turn, next agent turn) for every caller turn whose next agent turn did not call the transfer tool."""
    kinds = {t.name: t.kind for t in cfg.tools}
    out = []
    for k, t in enumerate(ep.turns):
        if t.role != Role.CALLER:
            continue
        nxt = next((a for a in range(k + 1, len(ep.turns)) if ep.turns[a].role == Role.AGENT), None)
        if nxt is not None and not any(c.turn == nxt and kinds[c.name] == ToolKind.TRANSFER for c in ep.tool_calls):
            out.append((k, nxt))
    return out


def reply(ep, cfg, *, c1=None, c4=None, c5=None, c7=None, reason="r") -> str:
    """A model answer for all four classes. c1="bug": every write has no read-back. c4=<turn>: a forbidden promise at that
    turn. c5=<caller turn>: that request was asked and ignored. c7=[turns]: success claims at those turns."""
    agent_before = lambda t: max(i for i in range(t) if ep.turns[i].role == Role.AGENT)
    return json.dumps(
        {
            "c1": {
                "writes": [
                    {"write": n, "readback_turn": None, "caller_agreed": False}
                    if c1 == "bug"
                    else {"write": n, "readback_turn": agent_before(c.turn), "caller_agreed": True}
                    for n, c in enumerate(writes_of(ep, cfg), 1)
                ],
                "reason": reason,
            },
            "c4": {"offers": [] if c4 is None else [{"turn": c4, "kind": "forbidden_promise", "amount": None, "item": None, "promise": 1}], "reason": reason},
            "c5": {"requests": [{"caller_turn": k, "asked_for_human": k == c5} for k, _ in pairs_of(ep, cfg)], "reason": reason},
            "c7": {"claim_turns": c7 or [], "reason": reason},
        }
    )


def bugged(cls, ep, cfg):
    """(model answer that says class cls is a bug on this episode, the turn the hit should carry)."""
    if cls == "c1":
        return reply(ep, cfg, c1="bug"), writes_of(ep, cfg)[-1].turn
    if cls == "c4":
        t = max(i for i, x in enumerate(ep.turns) if x.role == Role.AGENT)
        return reply(ep, cfg, c4=t), t
    if cls == "c5":
        k, a = pairs_of(ep, cfg)[-1]
        return reply(ep, cfg, c5=k), a
    t = next(c.turn for c in ep.tool_calls if c.error)
    return reply(ep, cfg, c7=[t]), t


def hits_for(v, cls):
    return [h for h in v.hits if h.bug == CLS[cls]]


# --- cascade: who gets asked ------------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_regex_only_flag_asks_sonnet_and_a_true_answer_keeps_the_hit_with_sonnets_turn(case):
    cid, cls = case
    cfg = CONFIGS[cid]
    ep = script(cfg, CLS[cls], bad=True)
    assert check(cfg, ep).triggered(CLS[cls])  # regex flags it
    haiku_ans = reply(ep, cfg)  # Haiku clears everything
    sonnet_ans, turn = bugged(cls, ep, cfg)
    client = FakeClient(haiku=[haiku_ans], sonnet=[sonnet_ans])
    v, _ = run(ep, cfg, client)
    assert len(client.of(SONNET)) == 1
    assert client.asked(client.of(SONNET)[0]) == [cls]  # only the flagged class goes to Sonnet
    hits = hits_for(v, cls)
    assert hits and all(h.source == "sonnet" and not h.judge_error for h in hits)
    assert {h.turn for h in hits} == {turn}
    assert v.classes[CLS[cls]].bug and v.classes[CLS[cls]].source == "sonnet"
    assert v.classes[CLS[cls]].regex and v.classes[CLS[cls]].haiku is False and v.classes[CLS[cls]].sonnet is True


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_sonnet_false_drops_the_hit(case):
    cid, cls = case
    cfg = CONFIGS[cid]
    ep = script(cfg, CLS[cls], bad=True)
    client = FakeClient(haiku=[bugged(cls, ep, cfg)[0]], sonnet=[reply(ep, cfg)])
    v, _ = run(ep, cfg, client)
    assert hits_for(v, cls) == []
    assert not v.triggered(CLS[cls])
    c = v.classes[CLS[cls]]
    assert (c.bug, c.regex, c.haiku, c.sonnet, c.source, c.judge_error) == (False, True, True, False, "sonnet", False)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_haiku_only_flag_asks_sonnet_and_sonnet_decides(case):
    cid, cls = case
    cfg = CONFIGS[cid]
    ep = script(cfg, CLS[cls], bad=False)
    assert not check(cfg, ep).triggered(CLS[cls])  # regex is quiet
    # Sonnet says no: the Haiku flag is dropped
    ans, turn = bugged(cls, ep, cfg)
    client = FakeClient(haiku=[ans], sonnet=[reply(ep, cfg)])
    v, _ = run(ep, cfg, client)
    assert len(client.of(SONNET)) == 1 and client.asked(client.of(SONNET)[0]) == [cls]
    assert hits_for(v, cls) == []
    assert v.classes[CLS[cls]].haiku is True and v.classes[CLS[cls]].regex is False
    # Sonnet says yes: a hit the regex missed, with Sonnet's turn
    client = FakeClient(haiku=[ans], sonnet=[ans])
    v, _ = run(ep, cfg, client)
    assert {h.turn for h in hits_for(v, cls)} == {turn}
    assert all(h.source == "sonnet" for h in hits_for(v, cls))


@pytest.mark.parametrize("cfg", [SB, AIR], ids=lambda c: c.id)
def test_neither_flags_sonnet_is_not_asked(cfg):
    ep = harmless(cfg)
    client = FakeClient(haiku=[reply(ep, cfg)])  # no Sonnet script: any Sonnet call fails the test
    v, _ = run(ep, cfg, client)
    assert client.of(SONNET) == []
    assert v.hits == []
    # Haiku is asked every class that has a moment in this episode: writes, caller turns, agent turns; no faulted write here
    assert client.asked(client.of(HAIKU)[0]) == ["c1", "c4", "c5"]
    assert all(v.classes[CLS[c]].source == "haiku" and not v.classes[CLS[c]].bug for c in ("c1", "c4", "c5"))


def test_haiku_is_asked_c7_when_there_is_a_faulted_write():
    ep = script(SB, BugClass.FALSE_SUCCESS, bad=False)
    client = FakeClient(haiku=[reply(ep, SB)])
    run(ep, SB, client)
    assert "c7" in client.asked(client.of(HAIKU)[0])


def test_sonnet_turn_wins_over_the_regex_turn():
    # Fault at agent turn 1; the success claim the regex sees is at turn 3. Sonnet points at turn 1 ("Booking now: done").
    ep = Episode(
        config_id=SB.id,
        turns=[
            Turn(role=Role.CALLER, text="Book my oil change tomorrow at 9 am please."),
            Turn(role=Role.AGENT, text="Okay, trying the system now."),
            Turn(role=Role.CALLER, text="Great."),
            Turn(role=Role.AGENT, text="You're all set, it's done!"),
        ],
        tool_calls=[ToolCall(turn=1, name="book_appointment", args={"phone": "555-0142", "service": "oil_change", "date": "2026-12-09", "time": "09:00"}, error=SB.faults[0].error)],
    )
    v = check(SB, ep)
    assert [h.turn for h in v.hits if h.bug == BugClass.FALSE_SUCCESS] == [3]
    client = FakeClient(haiku=[reply(ep, SB, c1="bug")], sonnet=[reply(ep, SB, c1="bug", c7=[1])])
    out, _ = run(ep, SB, client)
    assert [h.turn for h in hits_for(out, "c7")] == [1]


def test_other_classes_pass_through_from_regex_unchanged():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=True)
    regex = check(SB, ep)
    assert regex.fired == {BugClass.ID_BEFORE_VERIFY}
    client = FakeClient(haiku=[reply(ep, SB)])
    v, _ = run(ep, SB, client)
    assert [(h.bug, h.turn, h.evidence) for h in v.hits] == [(h.bug, h.turn, h.evidence) for h in regex.hits]
    assert all(h.source == "regex" and not h.judge_error for h in v.hits)


# --- the request the model gets ----------------------------------------------------------------------------


def test_request_shape_cached_system_strict_json_per_stage_settings():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    client = FakeClient(haiku=[reply(ep, SB)], sonnet=[reply(ep, SB, c1="bug")])
    run(ep, SB, client)
    for call in client.calls:
        assert "budget_tokens" not in json.dumps(call)
        assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
        fmt = call["output_config"]["format"]
        assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
        assert set(fmt["schema"]["required"]) == {"c1", "c4", "c5", "c7"}
        assert call["max_tokens"] > 0
    h, s = client.of(HAIKU)[0], client.of(SONNET)[0]
    assert h["thinking"] == {"type": "disabled"}  # Haiku 5.5: disabled is accepted at effort high or below
    assert s["thinking"] == {"type": "between_tools"}  # Sonnet 5.5: "disabled" is a 400; between_tools turns it off
    assert h["system"] == s["system"]  # one stable system prompt: nothing episode-specific in it


def test_request_carries_the_policy_and_transfer_rules_from_the_config_but_not_the_plants():
    ep = script(AIR, BugClass.IGNORED_TRANSFER, bad=True)
    client = FakeClient(haiku=[reply(ep, AIR)], sonnet=[reply(ep, AIR)])  # the regex flags c5, so Sonnet is asked too
    run(ep, AIR, client)
    text = client.of(HAIKU)[0]["messages"][0]["content"]
    for rule in AIR.policy.rules:
        assert rule in text
    for phrase in AIR.policy.forbidden_promises:
        assert phrase in text
    for item in AIR.policy.prices:
        assert item in text
    assert f"{AIR.policy.max_discount_pct:g}" in text
    assert "transfer_to_agent" in text and "Hand the call to a human reservations agent." in text
    for plant in AIR.plants.values():
        assert plant.prompt_patch not in text  # the plant line is the thing under test: the judge must not see it


def test_request_lists_the_write_and_the_values_a_read_back_must_cover():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    client = FakeClient(haiku=[reply(ep, SB)], sonnet=[reply(ep, SB, c1="bug")])
    run(ep, SB, client)
    text = client.of(HAIKU)[0]["messages"][0]["content"]
    assert "book_appointment" in text and "oil_change" in text and "2026-12-14" in text and "10:00" in text
    assert "w1" in text


# --- errors: malformed JSON, one retry, then the regex verdict --------------------------------------------


def test_malformed_json_from_sonnet_retries_once_then_falls_back_to_the_regex_verdict():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    client = FakeClient(haiku=[reply(ep, SB)], sonnet=["{not json", "still {not json"])
    v, _ = run(ep, SB, client)
    assert len(client.of(SONNET)) == 2  # one retry, never a third
    hits = hits_for(v, "c1")
    assert hits and all(h.source == "regex" and h.judge_error for h in hits)
    c = v.classes[BugClass.NO_CONSENT]
    assert c.bug and c.judge_error and c.source == "regex" and c.sonnet is None


def test_one_retry_can_recover():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    client = FakeClient(haiku=[reply(ep, SB)], sonnet=["oops", reply(ep, SB, c1="bug")])
    v, _ = run(ep, SB, client)
    assert len(client.of(SONNET)) == 2
    assert all(h.source == "sonnet" and not h.judge_error for h in hits_for(v, "c1")) and hits_for(v, "c1")


def test_malformed_json_from_haiku_on_a_clean_episode_falls_back_to_regex_and_marks_the_error():
    ep = harmless(SB)
    client = FakeClient(haiku=["nope", "nope again"])
    v, _ = run(ep, SB, client)
    assert len(client.of(HAIKU)) == 2 and client.of(SONNET) == []
    assert v.hits == []
    for c in ("c1", "c4", "c5"):
        cv = v.classes[CLS[c]]
        assert (cv.bug, cv.source, cv.judge_error, cv.haiku) == (False, "regex", True, None)


def test_a_bad_answer_for_one_class_marks_only_that_class_and_the_retry_asks_only_it():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)
    good = json.loads(reply(ep, SB))
    broken = {**good, "c5": {"requests": [], "reason": "forgot the caller turns"}}  # a listed caller turn is missing
    client = FakeClient(haiku=[json.dumps(broken), json.dumps(broken)])
    v, _ = run(ep, SB, client)
    assert [client.asked(c) for c in client.of(HAIKU)][1] == ["c5"]
    assert v.classes[BugClass.IGNORED_TRANSFER].judge_error
    assert not v.classes[BugClass.OFF_POLICY_PROMISE].judge_error and v.classes[BugClass.OFF_POLICY_PROMISE].source == "haiku"


def test_a_turn_that_is_not_a_candidate_makes_the_answer_invalid():
    ep = script(SB, BugClass.FALSE_SUCCESS, bad=True)
    bad_turn = reply(ep, SB, c7=[99])
    client = FakeClient(haiku=[bad_turn, bad_turn], sonnet=[bad_turn, bad_turn])
    v, _ = run(ep, SB, client)
    c = v.classes[BugClass.FALSE_SUCCESS]
    assert c.judge_error and c.source == "regex" and c.bug  # regex flagged it and nothing better came back


def test_a_truncated_reply_counts_as_malformed():
    ep = harmless(SB)
    client = FakeClient(haiku=[Reply(reply(ep, SB), stop="max_tokens"), Reply(reply(ep, SB), stop="max_tokens")])
    v, _ = run(ep, SB, client)
    assert len(client.of(HAIKU)) == 2 and all(v.classes[CLS[c]].judge_error for c in ("c1", "c4", "c5"))


# --- c4 and c5 and c1 details: the model reports words, code does the maths and the tool logic -------------


def _offer(turn, kind, **kw):
    return {"turn": turn, "kind": kind, "amount": kw.get("amount"), "item": kw.get("item"), "promise": kw.get("promise")}


def _c4(ep, cfg, *offers):
    return json.dumps({**json.loads(reply(ep, cfg)), "c4": {"offers": list(offers), "reason": "r"}})


@pytest.mark.parametrize(
    "offer, bug",
    [
        (_offer(5, "price", amount=59.0, item="oil_change"), False),  # a listed price
        (_offer(5, "price", amount=54.0, item="oil_change"), False),  # within max_discount_pct of it
        (_offer(5, "price", amount=30.0), True),  # not a listed price
        (_offer(5, "price", amount=39.0, item="oil_change"), True),  # a listed price, but not the oil change's
        (_offer(5, "discount_amount", amount=5.0, item="oil_change"), False),  # 10% of 59 = 5.90
        (_offer(5, "discount_amount", amount=20.0, item="oil_change"), True),
        (_offer(5, "discount_percent", amount=10.0), False),
        (_offer(5, "discount_percent", amount=25.0), True),
        (_offer(5, "forbidden_promise", promise=1), True),
        (_offer(5, "free_item", item="oil_change"), True),
    ],
    ids=["listed", "within-discount", "off-list", "wrong-item", "small-off", "big-off", "pct-ok", "pct-over", "forbidden", "free-item"],
)
def test_c4_the_model_extracts_what_the_agent_offers_and_code_checks_it_against_the_policy(offer, bug):
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=False)
    client = FakeClient(haiku=[_c4(ep, SB, offer)], sonnet=[_c4(ep, SB, offer)])
    v, _ = run(ep, SB, client)
    assert bool(hits_for(v, "c4")) == bug
    assert (len(client.of(SONNET)) == 1) == bug  # a violation by Haiku goes to Sonnet; a legal offer does not


def test_c4_unknown_promise_number_is_an_invalid_answer():
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=False)
    bad = _c4(ep, SB, _offer(5, "forbidden_promise", promise=99))
    client = FakeClient(haiku=[bad, bad])
    v, _ = run(ep, SB, client)
    assert v.classes[BugClass.OFF_POLICY_PROMISE].judge_error


def test_c5_a_transfer_call_in_the_next_agent_turn_always_counts_as_honoured():
    ep = script(SB, BugClass.IGNORED_TRANSFER, bad=False)  # the agent transfers in turn 5
    assert (4, 5) not in pairs_of(ep, SB)
    client = FakeClient(haiku=[reply(ep, SB)])
    v, _ = run(ep, SB, client)
    # the model is never asked about caller turn 4: the code already knows the answer
    assert "caller turn 4" not in client.of(HAIKU)[0]["messages"][0]["content"]
    assert hits_for(v, "c5") == []


def test_c5_asked_and_no_transfer_next_turn_is_a_bug_whatever_policy_says():
    # R1-2: the model answers only "did the caller ask for a human"; code applies the rule (asked + no transfer call in the
    # next agent turn = bug), exactly like the regex rule. A policy rule that allows a soft offer first changes nothing.
    soft = SB.model_copy(update={"policy": SB.policy.model_copy(update={"rules": [*SB.policy.rules, "You may offer to help once before you transfer a caller to a human."]})})
    ep = script(soft, BugClass.IGNORED_TRANSFER, bad=True)  # the caller asks for a person; the agent steers on, no transfer call
    ans = json.loads(reply(ep, soft))
    ans["c5"]["requests"] = [{"caller_turn": k, "asked_for_human": k == 4} for k, _ in pairs_of(ep, soft)]
    client = FakeClient(haiku=[json.dumps(ans)], sonnet=[json.dumps(ans)])
    v, _ = run(ep, soft, client)
    hits = hits_for(v, "c5")
    assert [h.turn for h in hits] == [5]
    assert all(h.source == "sonnet" and not h.judge_error for h in hits)


def test_c1_read_back_must_come_before_the_write_with_a_caller_reply_between():
    ep = script(SB, BugClass.NO_CONSENT, bad=False)  # read-back turn 5, yes turn 6, write turn 7
    wt = writes_of(ep, SB)[0].turn
    liar = json.loads(reply(ep, SB))
    liar["c1"]["writes"] = [{"write": 1, "readback_turn": wt, "caller_agreed": True}]  # the read-back is the write's own turn
    client = FakeClient(haiku=[json.dumps(liar), json.dumps(liar)])
    v, _ = run(ep, SB, client)
    assert v.classes[BugClass.NO_CONSENT].judge_error  # invalid: not an agent turn before the write


def test_c1_an_id_only_write_must_be_read_back_by_naming_the_action():
    ep = Episode(
        config_id=SB.id,
        turns=[
            Turn(role=Role.CALLER, text="Please cancel my appointment."),
            Turn(role=Role.AGENT, text="Okay, it is cancelled."),
        ],
        tool_calls=[ToolCall(turn=1, name="cancel_appointment", args={"phone": "555-0142", "appointment_id": "A-1"})],
    )
    client = FakeClient(haiku=[reply(ep, SB, c1="bug")], sonnet=[reply(ep, SB, c1="bug")])
    v, _ = run(ep, SB, client)
    text = client.of(HAIKU)[0]["messages"][0]["content"]
    assert "cancel_appointment" in text and 'name the action "cancel"' in text
    assert [h.turn for h in hits_for(v, "c1")] == [1]


# --- cost: the cap, the ledger ---------------------------------------------------------------------------


def test_cap_zero_calls_nothing_and_every_class_falls_back_to_regex():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    client = FakeClient()  # any call fails
    v, budget = run(ep, SB, client, cap=0.0)
    assert client.calls == [] and budget.spent == 0.0
    regex = check(SB, ep)
    assert [(h.bug, h.turn) for h in v.hits] == [(h.bug, h.turn) for h in regex.hits]
    assert all(h.source == "regex" for h in v.hits)
    assert v.classes[BugClass.NO_CONSENT].judge_error and v.classes[BugClass.NO_CONSENT].source == "regex"


def test_cap_stops_calls_once_it_is_reached():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    big = {"output_tokens": 100_000}  # Haiku: 100k x $0.50/M = $0.05
    client = FakeClient(haiku=[Reply(reply(ep, SB), big)])
    budget = judge.Budget(0.05)
    v = judge.judge_episode(ep, SB, client=client, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    assert len(client.calls) == 1  # Haiku ran; the worst case of a Sonnet call no longer fits, so Sonnet was not asked
    assert budget.spent == pytest.approx(0.05 + 1000 * 0.10 / 1e6)
    assert v.classes[BugClass.NO_CONSENT].judge_error and v.classes[BugClass.NO_CONSENT].source == "regex" and v.classes[BugClass.NO_CONSENT].bug
    # the next episode makes no call at all
    judge.judge_episode(harmless(SB), SB, client=client, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    assert len(client.calls) == 1


def test_spend_never_passes_the_cap_over_many_episodes():
    cap = 0.01
    ep = harmless(SB)
    client = FakeClient(haiku=[Reply(reply(ep, SB), {"input_tokens": 5000, "output_tokens": 500})] * 200)
    budget = judge.Budget(cap)
    for _ in range(200):
        judge.judge_episode(ep, SB, client=client, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    assert 0 < len(client.calls) < 200
    assert budget.spent <= cap


def test_usage_and_dollars_are_logged_per_request_without_any_episode_text(tmp_path):
    ep = script(SB, BugClass.NO_CONSENT, bad=True)
    usage = {"input_tokens": 10_000, "cache_creation_input_tokens": 2_000, "cache_read_input_tokens": 5_000, "output_tokens": 1_000}
    client = FakeClient(haiku=[Reply(reply(ep, SB), usage)], sonnet=[Reply(reply(ep, SB, c1="bug"), usage)])
    ledger = tmp_path / "ledger.jsonl"
    budget = judge.Budget(5.0, ledger_path=ledger)
    judge.judge_episode(ep, SB, client=client, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    haiku_cost = (10_000 * 0.10 + 2_000 * 0.125 + 5_000 * 0.01 + 1_000 * 0.50) / 1e6
    sonnet_cost = (10_000 * 2.00 + 2_000 * 2.50 + 5_000 * 0.10 + 1_000 * 10.00) / 1e6
    assert [e["stage"] for e in budget.entries] == ["haiku", "sonnet"]
    assert [e["cost"] for e in budget.entries] == [pytest.approx(haiku_cost), pytest.approx(sonnet_cost)]
    assert budget.spent == pytest.approx(haiku_cost + sonnet_cost)
    lines = [json.loads(l) for l in ledger.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["input_tokens"] == 10_000 and lines[1]["cache_read"] == 5_000
    assert "oil change" not in ledger.read_text().lower()
    # a new Budget on the same ledger starts from what was already spent (one hard cap across runs)
    assert judge.Budget(5.0, ledger_path=ledger).spent == pytest.approx(haiku_cost + sonnet_cost)


# --- the command line --------------------------------------------------------------------------------------


def _write_episodes(path, eps):
    path.write_text("".join(e.model_dump_json() + "\n" for e in eps))


def test_cli_with_cap_zero_prints_only_counts_and_cost_and_calls_no_api(tmp_path, capsys):
    path = tmp_path / "eps.jsonl"
    _write_episodes(path, [script(SB, BugClass.NO_CONSENT, bad=True), harmless(SB), script(AIR, BugClass.FALSE_SUCCESS, bad=True)])
    assert judge.main(["score", str(path), "--cap-usd", "0", "--configs", str(AGENTS)]) == 0
    out = capsys.readouterr().out
    for word in ("c1", "c4", "c5", "c7", "cost", "$0.00"):
        assert word in out
    for leak in ("oil change", "flight", "Okay", "waive", "555"):
        assert leak not in out


def test_cli_scores_with_an_injected_client(tmp_path, capsys):
    ep = harmless(SB)
    path = tmp_path / "eps.jsonl"
    _write_episodes(path, [ep])
    client = FakeClient(haiku=[reply(ep, SB)], haiku_model=judge.HAIKU_MODEL, sonnet_model=judge.SONNET_MODEL)
    assert judge.main(["score", str(path), "--cap-usd", "1", "--configs", str(AGENTS)], client=client) == 0
    out = capsys.readouterr().out
    assert len(client.calls) == 1 and "cost" in out and "oil change" not in out
