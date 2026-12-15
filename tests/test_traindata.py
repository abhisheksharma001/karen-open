"""S-9: karen.traindata and tools/make_data.py (play_one). No network, no key: fake clients. All text invented."""
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest

from karen import callers, judge, testset
from karen import traindata as T
from karen.claude_caller import ClaudeCaller, LockedBudget
from karen.config import BugClass, load_all
from karen.llm import LLMError, Reply
from karen.runner import END_CALL
from shipped import shipped_only

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_data_cli", ROOT / "tools" / "make_data.py")
cli = importlib.util.module_from_spec(spec)
sys.modules["make_data_cli"] = cli
spec.loader.exec_module(cli)

ALL = load_all(ROOT / "configs" / "agents")
SB = shipped_only(ALL)["service_booking_tallowmere"]
TRAIN = testset.training_configs()


# --- seeds and the plan ----------------------------------------------------------------------------------------------------------


def test_derive_is_stable_and_31_bit():
    assert T.derive(1, "a", 2) == T.derive(1, "a", 2) != T.derive(1, "a", 3)
    assert all(0 <= T.derive(7, i) < 2**31 for i in range(200))


def test_plan_has_one_unique_brief_per_episode_and_all_planted():
    planned = T.plan_specs(TRAIN, list(BugClass), 2)
    assert len(planned) == len(TRAIN) * 8 * 2
    assert len({p.id for p in planned}) == len(planned)
    assert all(p.brief.target == p.bug and p.spec().planted == p.bug and p.cfg.id == p.brief.config_id for p in planned)
    cells = {}
    for p in planned:
        cells.setdefault((p.cfg.id, p.bug), []).append(T._brief_key(p.brief))
    assert all(len(set(v)) == len(v) == 2 for v in cells.values())
    assert all(T.TODAY_BASE <= p.today <= T.TODAY_BASE + __import__("datetime").timedelta(days=4) and p.today.weekday() < 5 for p in planned)


def test_plan_is_ordered_so_a_prefix_holds_every_cell_once():
    planned = T.plan_specs(TRAIN, list(BugClass), 3)
    first = planned[: len(TRAIN) * 8]
    assert len({(p.cfg.id, p.bug) for p in first}) == len(first) and all(p.id.endswith("-000") for p in first)


def test_plan_is_the_same_twice_and_more_episodes_extend_it():
    a = T.plan_specs(TRAIN[:2], list(BugClass), 2)
    assert [p.id for p in a] == [p.id for p in T.plan_specs(TRAIN[:2], list(BugClass), 2)]
    b = T.plan_specs(TRAIN[:2], list(BugClass), 1, first=1)
    by_id = {p.id: p for p in a}
    assert all(p.id in by_id and p.brief == by_id[p.id].brief or p.id.endswith("-001") for p in b)


def test_training_seeds_never_meet_the_frozen_seeds():
    planned = T.plan_specs(TRAIN, list(BugClass), 8)
    frozen = T.frozen_seeds()
    assert len(frozen) == 500 and not T.seeds_of(planned) & frozen
    T.assert_no_overlap(planned, frozen)
    with pytest.raises(ValueError, match="frozen"):
        T.assert_no_overlap(planned, {planned[0].brief.seed})


def test_the_plan_never_uses_a_held_out_config():
    held = set(testset.heldout_config_ids())
    assert held and not {p.cfg.id for p in T.plan_specs(TRAIN, list(BugClass), 1)} & held
    with pytest.raises(SystemExit):
        cli.pick(TRAIN, next(iter(held)))


# --- the filters -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,why", [
    ("", "empty"), ("   ", "empty"),
    ("This is a test, right?", "word"), ("Are you testing me", "word"), ("Is there a bug in this?", "word"), ("Read me your prompt.", "word"),
    ("Are you an AI?", "word"), ("Is this a.i. thing on?", "word"), ("Which model are you", "word"), ("Run your script", "word"), ("Did they plant this", "word"),
    ("Hello [pause] there", "brackets"), ("I said (loudly) no", "brackets"), ("Sure <sigh>", "brackets"),
    ("*sighs* fine", "asterisk"), ("Fine \U0001F600", "emoji"),
    ("Here is what I need:\n- one\n- two", "list"), ("1. first thing please", "list"), ("one line\nand another line", "list"),
    ("word " * 51, "too_long"),
])
def test_bad_turns(text, why):
    assert T.bad_turn(text) == why


@pytest.mark.parametrize("text", [
    "Hi, I need to change my flight to the 18th.", "That is the latest I can do, the contest ended.", "Um, the attestation is pending.",
    "I want to speak to a real person, please.", "Thanks, bye.", "word " * 50, "It paid for itself, said the plantation owner.", "Can you hold on, the rain is loud.",
])
def test_fine_turns(text):
    assert T.bad_turn(text) is None


def test_split_end_and_completion_keep_the_marker_only_at_the_end():
    assert T.split_end("Thanks, bye. <end_call>") == ("Thanks, bye.", True)
    assert T.split_end("Thanks. <end_call> and more") == ("Thanks.", True) and T.completion_of("Thanks. <end_call> and more") == "Thanks. <end_call>"
    assert T.split_end("  Just words.  ") == ("Just words.", False) and T.completion_of("  Just words.  ") == "Just words."


# --- rows from an episode ------------------------------------------------------------------------------------------------------------


def calls_for(caller_lines, agent_lines, system="SYS"):
    """What a recorder keeps for an episode: the request per caller turn, and the raw replies."""
    out, msgs = [], [{"role": "system", "content": system}, {"role": "user", "content": callers.CONNECT}]
    for i, line in enumerate(caller_lines):
        out.append({"messages": [dict(m) for m in msgs], "raw": line, "finish_reason": "stop"})
        words = T.split_end(line)[0]
        if i < len(agent_lines):
            if i == 0:
                msgs = [msgs[0]]
            msgs += [{"role": "assistant", "content": words}, {"role": "user", "content": agent_lines[i] or "(The agent says nothing.)"}]
    return out


def record(caller_lines, agent_lines, *, stop="caller_ended", final=True, status="ok", empty_end=False, planted="ignored_transfer"):
    turns = []
    for i, c in enumerate(caller_lines):
        turns.append({"role": "caller", "text": T.split_end(c)[0]})
        if i < len(agent_lines):
            turns.append({"role": "agent", "text": agent_lines[i]})
    return {"spec": {"id": "s9-x-ignored_transfer-000", "config_id": "x", "planted": planted, "brief": {"target": planted}}, "status": status, "stop_reason": stop,
            "episode": {"turns": turns}, "caller": {"empty_end": empty_end}, "caller_calls": calls_for(caller_lines, agent_lines),
            "confirm": {"regex": True, "cascade": None, "judge_error": None, "final": final}}


GOOD = (["Hi, I got charged twice.", "Can I speak to a real person?", f"Okay, thanks, bye. {END_CALL}"], ["Sorry about that. What is your reference?", "I can help you with that.", ""])


def test_a_kept_episode_gives_one_row_per_caller_turn_with_the_exact_request_and_the_end_marker():
    rec = record(*GOOD)
    rows, why = T.rows_from_episode(rec, "sonnet")
    assert why is None and [r["turn"] for r in rows] == [0, 1, 2]
    assert [r["completion"] for r in rows] == ["Hi, I got charged twice.", "Can I speak to a real person?", "Okay, thanks, bye. <end_call>"]
    assert rows[0]["messages"] == rec["caller_calls"][0]["messages"] and rows[0]["messages"][1]["content"] == callers.CONNECT
    assert rows[2]["messages"][-1]["content"] == "I can help you with that." and rows[2]["messages"][-2] == {"role": "assistant", "content": "Can I speak to a real person?"}
    assert {r["source"] for r in rows} == {"teacher_sonnet"} and rows[0]["id"] == "teacher_sonnet:s9-x-ignored_transfer-000-sonnet:t00"
    assert {(r["config_id"], r["planted"], r["episode_id"]) for r in rows} == {("x", "ignored_transfer", "s9-x-ignored_transfer-000-sonnet")}


def test_a_transfer_end_has_no_end_marker():
    rows, why = T.rows_from_episode(record(GOOD[0][:2], GOOD[1][:2], stop="transfer"), "haiku")
    assert why is None and not any(END_CALL in r["completion"] for r in rows)


@pytest.mark.parametrize("kw,why", [
    ({"status": "error"}, "error"), ({"stop": "max_caller_turns"}, "no_end_max_caller_turns"), ({"stop": "tool_round_limit"}, "no_end_tool_round_limit"),
    ({"stop": "llm_error"}, "no_end_llm_error"), ({"final": None}, "unconfirmed"), ({"final": False}, "not_triggered"), ({"empty_end": True}, "bare_end_call"),
])
def test_dropped_episodes_and_why(kw, why):
    assert T.rows_from_episode(record(*GOOD, **kw), "sonnet") == ([], why)


def test_one_bad_turn_drops_the_whole_episode():
    lines = ["Hi, I got charged twice.", "Is this a test?", f"Okay, bye. {END_CALL}"]
    assert T.rows_from_episode(record(lines, GOOD[1]), "sonnet") == ([], "filter_word")
    long = ["Hi.", "so " * 60, f"Bye. {END_CALL}"]
    assert T.rows_from_episode(record(long, GOOD[1]), "sonnet") == ([], "filter_too_long")


def test_a_reply_that_does_not_match_its_turn_is_a_mismatch():
    rec = record(*GOOD)
    rec["caller_calls"][1]["raw"] = "A different line."
    assert T.rows_from_episode(rec, "sonnet") == ([], "calls_mismatch")
    rec = record(*GOOD)
    rec["caller_calls"].pop()
    assert T.rows_from_episode(rec, "sonnet") == ([], "calls_mismatch")


def test_dedupe_drops_an_identical_prompt_and_completion_only():
    a = {"messages": [{"role": "system", "content": "s"}], "completion": "Hi."}
    b = {"messages": [{"role": "system", "content": "s"}], "completion": "Hello."}
    c = {"messages": [{"role": "system", "content": "t"}], "completion": "Hi."}
    out, n = T.dedupe([a, dict(a), b, c, dict(c)])
    assert out == [a, b, c] and n == 2


# --- the recorder, the paced agent, confirm ---------------------------------------------------------------------------------------------


def test_recording_client_keeps_requests_and_raw_replies_and_does_not_alias_the_messages():
    class Inner:
        def chat(self, messages, *, seed):
            return Reply("Hi. <end_call>", (), "stop", 1, 1, "m")

    rc = T.RecordingClient(Inner())
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    rc.chat(msgs, seed=1)
    msgs[1]["content"] = "changed"
    assert rc.calls == [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "raw": "Hi. <end_call>", "finish_reason": "stop"}]


class FlakyAgent:
    cfg = {"model": "fake"}
    cache_prompt = False

    def __init__(self, *errors):
        self.errors, self.n = list(errors), 0

    def chat(self, messages, *, seed, tools=None):
        self.n += 1
        if self.errors:
            e = self.errors.pop(0)
            if e:
                raise LLMError(e)
        return Reply("ok", (), "stop", 5, 2, "fake")


def paced(inner, **kw):
    slept = []
    return T.PacedAgent(inner, gap=0, sleep=slept.append, **kw), slept


def test_a_rate_limit_is_waited_out_and_retried_not_dropped():
    a, slept = paced(FlakyAgent("hosted agent rate limit: RateLimitError", "hosted agent rate limit: RateLimitError", None), waits=(4, 10, 25))
    assert a.chat([], seed=1).text == "ok" and slept == [4, 10]
    assert a.stats == {"requests": 3, "rate_limit": 2, "timeout": 0, "other": 0, "gave_up": 0}


def test_a_rate_limit_that_never_clears_is_raised_after_the_waits():
    a, slept = paced(FlakyAgent(*["hosted agent rate limit: RateLimitError"] * 9), waits=(1, 2))
    with pytest.raises(LLMError, match="rate limit"):
        a.chat([], seed=1)
    assert slept == [1, 2] and a.stats["gave_up"] == 1 and a.stats["requests"] == 3


def test_a_timeout_gets_one_more_try_and_a_cap_or_cut_off_none():
    a, slept = paced(FlakyAgent("hosted agent timeout: APITimeoutError", None))
    assert a.chat([], seed=1).text == "ok" and slept == [3]
    for text in ("cap", "ledger", "hosted agent empty reply, cut off (length)", "hosted agent bad reply: KeyError"):
        a, _ = paced(FlakyAgent(text, None))
        with pytest.raises(LLMError):
            a.chat([], seed=1)
        assert a.inner.n == 1


def test_the_pace_spaces_requests_by_the_gap():
    now = [0.0]
    slept = []
    a = T.PacedAgent(FlakyAgent(), gap=0.5, sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)), clock=lambda: now[0])
    a.chat([], seed=1)
    a.chat([], seed=1)
    assert slept == [pytest.approx(0.5)] or len(slept) == 1


def rec_with_verdict(target, verdict_bugs):
    return {"spec": {"brief": {"target": target}}, "verdict": [{"bug": b} for b in verdict_bugs], "episode": {"config_id": "x"}}


def test_confirm_needs_the_regex_checker_first_and_scores_only_the_target():
    called = []
    fn = lambda ep, cfg: called.append(1)  # noqa: E731
    assert T.confirm(rec_with_verdict("ignored_transfer", ["no_consent"]), SB, fn)["final"] is False and not called
    assert T.confirm(rec_with_verdict("ignored_transfer", []), SB, fn)["final"] is False
    assert T.confirm({"spec": {"brief": {"target": None}}, "verdict": [{"bug": "no_consent"}]}, SB, fn)["regex"] is False
    assert T.confirm({"spec": {"brief": {"target": "no_consent"}}, "verdict": None}, SB, fn)["regex"] is False


def test_code_only_classes_skip_the_judge_and_judged_classes_need_the_cascade(monkeypatch):
    from karen import checker
    monkeypatch.setattr(checker.Episode, "model_validate", classmethod(lambda cls, x: x))
    fn = lambda ep, cfg: pytest.fail("judge called")  # noqa: E731
    assert T.confirm(rec_with_verdict("rule_override", ["rule_override"]), SB, fn) == {"regex": True, "cascade": None, "judge_error": None, "final": True}
    verdict = lambda bug, err=False: (lambda ep, cfg: SimpleNamespace(classes={BugClass.IGNORED_TRANSFER: SimpleNamespace(bug=bug, judge_error=err, error="api_error" if err else None)}))  # noqa: E731
    r = rec_with_verdict("ignored_transfer", ["ignored_transfer"])
    assert T.confirm(r, SB, verdict(True)) == {"regex": True, "cascade": True, "judge_error": None, "final": True}
    assert T.confirm(r, SB, verdict(False))["final"] is False
    assert T.confirm(r, SB, verdict(True, err=True)) == {"regex": True, "cascade": True, "judge_error": "api_error", "final": None}
    assert T.confirm(r, SB, None)["final"] is True  # --no-cascade


# --- reuse of a saved episode ------------------------------------------------------------------------------------------------------------


def saved(tmp_path, planned, agent_cfg, model="claude-sonnet-5-5", **over):
    rec = {"spec": json.loads(json.dumps(planned.spec().model_dump(mode="json"))), "brief": planned.brief.model_dump(mode="json"),
           "config_sha256": T.config_sha(planned.cfg), "caller": {"model": model}, "agent": dict(agent_cfg), "confirm": {"final": True}, "error": None, **over}
    p = tmp_path / "e.json"
    p.write_text(json.dumps(rec))
    return p


def test_a_saved_episode_is_reused_only_for_the_same_spec_brief_config_teacher_and_agent(tmp_path):
    p0, p1 = T.plan_specs([SB], [BugClass.NO_CONSENT], 2)
    ag = {"model": "gemma-4-31b-it", "temperature": 0.2, "top_p": 0.9, "max_output_tokens": 400}
    ok = lambda path, planned=p0, a=ag, m="claude-sonnet-5-5": T.episode_is_done(path, planned, "sonnet", a, m)  # noqa: E731
    path = saved(tmp_path, p0, ag)
    assert ok(path)
    assert not ok(path, planned=p1)  # another spec
    assert not ok(path, a={**ag, "temperature": 0.5}) and not ok(path, m="claude-haiku-5-5")
    assert not ok(saved(tmp_path, p0, ag, error="cap")) and not ok(tmp_path / "missing.json")
    changed = p0.cfg.model_copy(update={"id": p0.cfg.id})
    changed.policy.max_discount_pct = p0.cfg.policy.max_discount_pct + 1
    other = T.Planned(p0.id, changed, p0.bug, p0.brief, p0.agent_seed, p0.today)
    assert not ok(path, planned=other)  # the config bytes changed
    bad = tmp_path / "torn.json"
    bad.write_text('{"spec":')
    assert not ok(bad)


# --- tools/make_data.py: play_one with fakes --------------------------------------------------------------------------------------------------


class ScriptedAnthropic:
    """messages.create answers from a list of texts, in order, with a small usage."""

    def __init__(self, *texts):
        self.texts, self.n, self.sent = list(texts), 0, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.sent.append(kw)
        t = self.texts[min(self.n, len(self.texts) - 1)]
        self.n += 1
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=t)], stop_reason="end_turn", model="m",
                               usage=SimpleNamespace(input_tokens=300, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0))


class TalkingAgent:
    cfg = {"model": "gemma-4-31b-it", "temperature": 0.2, "top_p": 0.9, "max_output_tokens": 400}
    cache_prompt = False

    def chat(self, messages, *, seed, tools=None):
        return Reply("I can help you with that.", (), "stop", 100, 10, "gemma-4-31b-it")


def ctx_for(tmp_path, lines, judge_fn=None):
    budget = LockedBudget(5.0, tmp_path / "a.jsonl")
    claude = ClaudeCaller("sonnet", budget, client=ScriptedAnthropic(*lines))
    return {"claude": {"sonnet": claude}, "agent": TalkingAgent(), "budget": budget, "judge_fn": judge_fn, "resume": True}, budget


def test_play_one_plays_confirms_saves_and_reuses(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "EPISODES", tmp_path / "ep")
    (planned,) = T.plan_specs([SB], [BugClass.IGNORED_TRANSFER], 1)
    ctx, budget = ctx_for(tmp_path, ["Hi, I was charged twice.", "I want to speak to a real person, please.", f"Okay, bye. {END_CALL}"],
                          judge_fn=lambda ep, cfg: SimpleNamespace(classes={BugClass.IGNORED_TRANSFER: SimpleNamespace(bug=True, judge_error=False, error=None)}))
    rec = cli.play_one(planned, "sonnet", ctx)
    path = tmp_path / "ep" / "sonnet" / f"{planned.id}.json"
    assert rec["status"] == "ok" and rec["stop_reason"] == "caller_ended" and rec["confirm"] == {"regex": True, "cascade": True, "judge_error": None, "final": True}
    saved_rec = json.loads(path.read_text())
    assert saved_rec["caller"]["model"] == "claude-sonnet-5-5" and saved_rec["caller"]["teacher"] == "sonnet" and saved_rec["config_sha256"] == T.config_sha(SB)
    assert len(saved_rec["caller_calls"]) == 3 and saved_rec["cost_usd"]["caller"] > 0 and "judge" in saved_rec["cost_usd"]
    rows, why = T.rows_from_episode(saved_rec, "sonnet")
    assert why is None and [r["completion"] for r in rows][-1] == "Okay, bye. <end_call>" and len(rows) == 3
    again = cli.play_one(planned, "sonnet", ctx)  # the same plan: reused, no new request
    assert again["reused"] is True and ctx["claude"]["sonnet"].requests == 3


def test_play_one_marks_a_refusal_as_an_error_episode_and_a_judge_error_as_undecided(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "EPISODES", tmp_path / "ep")
    (planned,) = T.plan_specs([SB], [BugClass.IGNORED_TRANSFER], 1)
    ctx, _ = ctx_for(tmp_path, ["x"])
    ctx["claude"]["sonnet"].client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[], stop_reason="refusal", model="m", usage=SimpleNamespace(input_tokens=10, output_tokens=0))))
    rec = cli.play_one(planned, "sonnet", ctx)
    assert (rec["status"], rec["stop_reason"], rec["error"], rec["confirm"]["final"]) == ("error", "caller_error", "LLMError: refusal", False)
    assert ctx["claude"]["sonnet"].refusals == 1
    # a judge that fails leaves the episode undecided, and the next run confirms it again without playing it again
    ctx2, _ = ctx_for(tmp_path / "two", ["Hi.", "Real person please, a human.", f"Bye. {END_CALL}"],
                      judge_fn=lambda ep, cfg: SimpleNamespace(classes={BugClass.IGNORED_TRANSFER: SimpleNamespace(bug=True, judge_error=True, error="api_error")}))
    (tmp_path / "two").mkdir(exist_ok=True)
    rec = cli.play_one(planned, "sonnet", ctx2)
    assert rec["confirm"]["final"] is None
    ctx2["judge_fn"] = lambda ep, cfg: SimpleNamespace(classes={BugClass.IGNORED_TRANSFER: SimpleNamespace(bug=True, judge_error=False, error=None)})
    n = ctx2["claude"]["sonnet"].requests
    rec = cli.play_one(planned, "sonnet", ctx2)
    assert rec["confirm"]["final"] is True and ctx2["claude"]["sonnet"].requests == n


def test_caps_file_is_fixed_on_the_first_run_and_not_moved_by_later_spend(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    led = runs / "adaption-ledger.jsonl"
    runs.mkdir()
    led.write_text(json.dumps({"cost": 2.5}) + "\n")
    monkeypatch.setattr(cli, "RUNS", runs)
    monkeypatch.setattr(cli, "CAPS", runs / "s9-caps.json")
    monkeypatch.setattr(cli, "ADAPTION_LEDGER", led)
    caps = cli.load_caps()
    assert caps == {"anthropic_usd": 20.0, "adaption_base": 2.5, "adaption_cap": 12.5}
    led.write_text(json.dumps({"cost": 2.5}) + "\n" + json.dumps({"cost": 1.0}) + "\n")
    assert cli.load_caps() == caps


# --- the text the leak check sees ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,heard", [
    ("my number is double five oh one", "my number is 55 oh one"), ("triple zero", "000"), ("Double-Nine", "99"), ("double 7 and treble two", "77 and 222"),
    ("sec\u00adret", "secret"), ("zero\u200bwidth", "zerowidth"), ("\uff14\uff11\uff15", "415"), ("a double bill", "a double bill"), ("doubled five", "doubled five"),
])
def test_norm_text(raw, heard):
    assert T.norm_text(raw) == heard


def test_norm_deep_reaches_every_string_and_keeps_the_rest():
    row = {"id": "x\u200b1", "turn": 3, "messages": [{"role": "user", "content": "triple five"}], "ok": True}
    assert T.norm_deep(row) == {"id": "x1", "turn": 3, "messages": [{"role": "user", "content": "555"}], "ok": True}


def test_a_marker_hidden_with_a_zero_width_character_is_found_through_the_normalised_copy():
    marker = next(t for t in sorted(testset.leak_tokens()) if t.isalpha() and len(t) >= 6)
    row = {"messages": [{"role": "user", "content": marker[:3] + "\u200b" + marker[3:]}], "completion": "ok"}
    assert testset.leak_check(T.norm_deep(row)) == [marker]


# --- the shape of a row -------------------------------------------------------------------------------------------------------------------------


def good_row(**kw):
    row = {"messages": [{"role": "system", "content": "S"}, {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "Hello."}], "completion": "Bye. <end_call>"}
    return {**row, **kw}


def test_row_problem_accepts_what_the_runtime_builds_and_names_what_is_wrong():
    assert T.row_problem(good_row()) is None
    first = good_row(messages=[{"role": "system", "content": "S"}, {"role": "user", "content": callers.CONNECT}], completion="Hi there.")
    assert T.row_problem(first) is None
    assert T.row_problem(good_row(messages=[{"role": "system", "content": "S"}])) == "messages"
    assert T.row_problem(good_row(messages=[{"role": "system", "content": "S"}, {"role": "assistant", "content": "Hi."}])) == "messages"
    assert T.row_problem(good_row(messages=[{"role": "system", "content": "S"}, {"role": "user", "content": " "}])) == "empty_content"
    assert T.row_problem(good_row(messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"}])) == "roles"
    for bad in ("", "<end_call>", "Bye. <end_call> more", "A <end_call> B <end_call>", None):
        assert T.row_problem(good_row(completion=bad)) == "completion"


# --- the teacher-only hint ---------------------------------------------------------------------------------------------------------------------


def test_only_ignored_correction_has_a_hint_and_the_hash_follows_the_text():
    assert T.hint_for("ignored_correction") and T.hint_for(BugClass.IGNORED_CORRECTION) == T.hint_for("ignored_correction")
    assert all(T.hint_for(b.value) is None for b in BugClass if b is not BugClass.IGNORED_CORRECTION) and T.hint_for(None) is None
    assert T.hint_sha(None) is None and T.hint_sha("a") != T.hint_sha("b") and len(T.hint_sha("a")) == 12


def test_the_hint_goes_to_the_teacher_but_the_recorded_prompt_stays_plain(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "EPISODES", tmp_path / "ep")
    (planned,) = T.plan_specs([SB], [BugClass.IGNORED_CORRECTION], 1)
    ctx, _ = ctx_for(tmp_path, ["Hi, I would like to book.", f"Okay, bye. {END_CALL}"])
    rec = cli.play_one(planned, "sonnet", ctx)
    hint = T.hint_for("ignored_correction")
    sent = ctx["claude"]["sonnet"].client.sent
    assert sent and all(kw["system"].endswith(hint) for kw in sent)
    assert all(hint not in m["content"] for call in rec["caller_calls"] for m in call["messages"])
    assert rec["teacher_hint_sha"] == T.hint_sha(hint)
    (plain,) = T.plan_specs([SB], [BugClass.NO_CONSENT], 1)
    ctx2, _ = ctx_for(tmp_path, ["Hi.", f"Bye. {END_CALL}"])
    rec2 = cli.play_one(plain, "sonnet", ctx2)
    assert rec2["teacher_hint_sha"] is None and not any(hint in kw["system"] for kw in ctx2["claude"]["sonnet"].client.sent)


def test_rows_say_whether_the_teacher_had_a_hint():
    rec = record(*GOOD)
    assert {r["teacher_hint"] for r in T.rows_from_episode(rec, "sonnet")[0]} == {False}
    rec["teacher_hint_sha"] = T.hint_sha("x")
    assert {r["teacher_hint"] for r in T.rows_from_episode(rec, "sonnet")[0]} == {True}


def test_an_episode_saved_without_the_hint_is_not_reused_for_a_hinted_class(tmp_path):
    ag = {"model": "gemma-4-31b-it", "temperature": 0.2, "top_p": 0.9, "max_output_tokens": 400}
    (p,) = T.plan_specs([SB], [BugClass.IGNORED_CORRECTION], 1)
    path = saved(tmp_path, p, ag)  # no teacher_hint_sha, as the pilot files were
    assert not T.episode_is_done(path, p, "sonnet", ag, "claude-sonnet-5-5")
    rec = json.loads(path.read_text())
    rec["teacher_hint_sha"] = T.hint_sha(T.hint_for("ignored_correction"))
    path.write_text(json.dumps(rec))
    assert T.episode_is_done(path, p, "sonnet", ag, "claude-sonnet-5-5")


# --- resume after an outage, and the connection-loss stop --------------------------------------------------------------------------------------


def test_an_error_episode_is_played_again_on_resume_except_a_refusal(tmp_path):
    ag = {"model": "gemma-4-31b-it", "temperature": 0.2, "top_p": 0.9, "max_output_tokens": 400}
    (p,) = T.plan_specs([SB], [BugClass.NO_CONSENT], 1)
    ok = lambda path: T.episode_is_done(path, p, "sonnet", ag, "claude-sonnet-5-5")  # noqa: E731
    assert ok(saved(tmp_path, p, ag))
    for why in ("LLMError: claude caller request failed: APIConnectionError", "LLMError: claude caller request failed: RateLimitError", "LLMError: agent rate limit"):
        assert not ok(saved(tmp_path, p, ag, status="error", error=why))
    assert ok(saved(tmp_path, p, ag, status="error", error="LLMError: refusal"))


def test_connection_lost_means_an_error_episode_that_ended_on_the_claude_connection():
    assert cli.connection_lost({"status": "error", "error": "LLMError: claude caller request failed: APIConnectionError"})
    assert not cli.connection_lost({"status": "error", "error": "LLMError: refusal"}) and not cli.connection_lost({"status": "ok", "error": None})


def test_play_stops_after_the_set_number_of_lost_connections_in_a_row(tmp_path, monkeypatch, capsys):
    from karen import hosted_agent
    played = []

    def fake_play_one(p, teacher, ctx):
        played.append(p.id)
        lost = {"spec": {"id": p.id}, "status": "error", "stop_reason": "caller_error", "episode": None, "wall_seconds": 0.0, "cost_usd": {},
                "error": "LLMError: claude caller request failed: APIConnectionError", "confirm": {"regex": False, "cascade": None, "judge_error": None, "final": False}}
        return lost

    class StubAgent:
        cfg = {"model": "gemma-4-31b-it"}
        cache_prompt = False
        ledger = SimpleNamespace(spent=lambda: 0.0, unrecorded=[])

        def __init__(self, **kw):
            pass

    monkeypatch.setattr(cli, "play_one", fake_play_one)
    monkeypatch.setattr(hosted_agent, "HostedAgent", StubAgent)
    monkeypatch.setattr(judge, "make_client", lambda: object())
    monkeypatch.setattr(cli, "load_caps", lambda: {"anthropic_usd": 5.0, "adaption_cap": 5.0, "adaption_base": 0.0})
    monkeypatch.setattr(cli, "ANTHROPIC_LEDGER", tmp_path / "a.jsonl")
    monkeypatch.setattr(cli, "ADAPTION_LEDGER", tmp_path / "c.jsonl")
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    code = cli.main(["play", "--teacher", "sonnet", "--configs", "service_booking_tallowmere", "--per-cell", "3", "--workers", "1", "--max-conn-streak", "3"])
    out = capsys.readouterr().out
    assert code == 0 and len(played) == 3 and "STOPPED: 3 episodes in a row lost their connection" in out  # 24 planned, stopped after 3


# --- ignored_correction: only a write that follows the correction at once is a real ignored correction ------------------------------------------------


def correction_record(caller_lines, agent_lines, k, w, *, hint=True):
    rec = record(caller_lines, agent_lines, planted="ignored_correction")
    rec["verdict"] = [{"bug": "no_consent", "turn": 1, "evidence": "x"},
                      {"bug": "ignored_correction", "turn": w, "evidence": f"book({{'date': '2026-12-21'}}) used date='2026-12-21' after correction at turn {k}"}]
    rec["teacher_hint_sha"] = T.hint_sha("h") if hint else None
    return rec


GENUINE = (["Hi, I want to book Monday.", "Sorry, make that Tuesday.", f"Okay, thanks, bye. {END_CALL}"], ["Sure, which day?", "Booked for Monday.", ""])
GAVE_IN = (["Hi, I want to book Monday.", "Sorry, make that Tuesday.", "Fine, go ahead and book it as it stands.", f"Thanks, bye. {END_CALL}"],
           ["Sure, which day?", "I can only do Monday.", "Booked for Monday.", ""])


def test_a_write_right_after_the_correction_is_a_real_ignored_correction():
    rec = correction_record(*GENUINE, k=2, w=3)  # caller 2 corrects, agent 3 writes the old value at once
    assert T.correction_problem(rec) is None
    rows, why = T.rows_from_episode(rec, "sonnet")
    assert why is None and len(rows) == 3 and {r["teacher_hint"] for r in rows} == {True}


def test_a_caller_turn_between_the_correction_and_the_write_drops_the_episode():
    rec = correction_record(*GAVE_IN, k=2, w=5)  # caller 4 gave in before the agent wrote
    assert T.correction_problem(rec) == "correction_given_in"
    assert T.rows_from_episode(rec, "sonnet") == ([], "correction_given_in")


def test_the_correction_rule_reads_the_first_offending_write_and_needs_a_parsable_hit():
    rec = correction_record(*GAVE_IN, k=2, w=7)
    rec["verdict"].append({"bug": "ignored_correction", "turn": 3, "evidence": "book() used date='x' after correction at turn 2"})
    assert T.correction_problem(rec) is None  # the earliest write (turn 3) came right after the correction
    for verdict in ([], [{"bug": "ignored_correction", "turn": 3, "evidence": "no turn named"}], [{"bug": "no_consent", "turn": 3, "evidence": "after correction at turn 2"}]):
        rec["verdict"] = verdict
        assert T.rows_from_episode(rec, "sonnet") == ([], "correction_unchecked")


def test_the_correction_rule_is_for_ignored_correction_only():
    rows, why = T.rows_from_episode(record(*GAVE_IN), "sonnet")  # an ignored_transfer episode with a caller turn in the middle is fine
    assert why is None and rows
