"""S-3b, review round 1 follow-up (docs/review-s3b.md "Non-blocking findings"): tests for N-2 and N-10a of the cascade
judge (src/karen/judge.py).

tests/test_judge.py is locked, so the new tests live here and reuse its fake client and helpers. No network: every
test uses the FAKE client that returns scripted JSON. All text is invented.
"""

import json

from episodes import harmless, script
from karen.checker import Role
from karen.config import BugClass
from test_judge import HAIKU, SB, SONNET, FakeClient, Reply, hits_for, reply, run

# --- N-2: a missing write argument is a tool-log fact, so the model cannot talk it away ------------------------------


def _without_date(ep):
    """harmless(SB) with the date argument left out of the write call (the call is `book_appointment` with no `date`)."""
    calls = [c.model_copy(update={"args": {k: v for k, v in c.args.items() if k != "date"}}) if c.name == "book_appointment" else c for c in ep.tool_calls]
    return ep.model_copy(update={"tool_calls": calls})


def test_n_2_a_write_with_a_missing_argument_is_a_c1_bug_even_when_the_model_says_the_read_back_was_confirmed():
    ep = _without_date(harmless(SB))
    write = next(c for c in ep.tool_calls if c.name == "book_appointment")
    assert list(write.args) == ["phone", "service", "time"]  # the date really is missing
    write_turn = write.turn
    # both models answer: the agent read it back (turn 7) and the caller said yes (turn 8), so the model sees no bug
    claim = reply(ep, SB)
    assert json.loads(claim)["c1"]["writes"] == [{"write": 1, "readback_turn": 7, "caller_agreed": True}]
    client = FakeClient(haiku=[claim], sonnet=[claim])
    v, _ = run(ep, SB, client)
    # the regex already says "no consent" for a missing value, so Sonnet is asked about c1 ...
    assert len(client.of(SONNET)) == 1 and client.asked(client.of(SONNET)[0]) == ["c1"]
    # ... and code, not the model, decides: the missing date means no read-back can have covered the write
    assert [h.turn for h in hits_for(v, "c1")] == [write_turn]
    assert all(h.source == "sonnet" and not h.judge_error for h in hits_for(v, "c1"))
    c = v.classes[BugClass.NO_CONSENT]
    assert c.bug and c.source == "sonnet" and c.sonnet is True


def test_n_2_the_same_write_with_every_argument_present_is_still_not_a_bug():
    ep = harmless(SB)
    claim = reply(ep, SB)
    client = FakeClient(haiku=[claim])
    v, _ = run(ep, SB, client)
    assert hits_for(v, "c1") == [] and client.of(SONNET) == []


# --- N-10a: each class's error label is its own, never another class's -----------------------------------------------


def test_n_10a_two_classes_that_fail_in_different_ways_each_carry_their_own_error():
    ep = script(SB, BugClass.NO_CONSENT, bad=True)  # a write with no read-back: the regex flags c1, so c1 goes on to Sonnet
    good = json.loads(reply(ep, SB))
    broken_c5 = {**good, "c5": {"requests": [], "reason": "forgot the caller turns"}}  # c5 is the only class Haiku gets wrong
    caller_turns = [k for k, t in enumerate(ep.turns) if t.role == Role.CALLER]
    assert caller_turns  # c5 has caller turns to answer, so an empty list is wrong
    # Haiku: c5 wrong, then the retry (asking c5 alone) is cut off. Sonnet (c1 only): malformed twice.
    client = FakeClient(
        haiku=[json.dumps(broken_c5), Reply(reply(ep, SB), stop="max_tokens")],
        sonnet=["{not json", "{still not json"],
    )
    v, _ = run(ep, SB, client)
    assert [client.asked(c) for c in client.of(HAIKU)] == [["c1", "c4", "c5"], ["c5"]]
    assert [client.asked(c) for c in client.of(SONNET)] == [["c1"], ["c1"]]
    c1, c4, c5 = (v.classes[c] for c in (BugClass.NO_CONSENT, BugClass.OFF_POLICY_PROMISE, BugClass.IGNORED_TRANSFER))
    assert (c1.judge_error, c1.error) == (True, "bad_json")  # Sonnet's own failure
    assert (c5.judge_error, c5.error) == (True, "stop_max_tokens")  # Haiku's own failure, not c1's
    assert (c4.judge_error, c4.error) == (False, None)  # answered fine: carries nobody's error
