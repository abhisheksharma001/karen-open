"""S-13: Karen-plan: the `Plan: ... / Say: ...` completion, KarenPlanCaller (keeps only the text after `Say:`, saves the plan in the episode record, never
sends it to the agent, logs a missing `Say:`), the caller_lora_plan models.yaml block and the pair check for the karen_plan kind.

No server, no API, no key: fake clients, a fake agent, a fake llama-server transport. All text invented.
"""

import copy
import json
import logging
import os
import subprocess
from datetime import date

import httpx2 as httpx
import pytest

from karen import checker, fingerprint, karen_format as kf
from karen.briefs import make_brief
from karen.callers import CONNECT, LocalCaller, ModelCaller, build_caller_prompt
from karen.config import BugClass, load_all
from karen.llm import Reply, load_models
from karen.runner import END_CALL, EpisodeSpec, run_episode
from pathlib import Path
from shipped import shipped_only
from test_karen_lora import SERVE, kp, results_like, serve
from test_score_run import CFGS, FROZEN, FakeChat, clean_git, hosted_reply, patch_main, sr

PLAN_LORA_SHA = "2e954db0b0a882c797cb75d58ecabb117ba39ada0a8694a8f728d5711bf4bac9"  # the converted S-13 adapter (AutoScientist run 220f7747)

ROOT = Path(__file__).resolve().parents[1]
SB = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)
PLAN_CLASS = "karen.karen_format.KarenPlanCaller"
BRIEF = make_brief(SB, BugClass.NO_CONSENT, 3, TODAY)


def rep(text="", finish="stop"):
    return Reply(text, (), finish, 50, 12, "fake-karen")


class FakeClient:
    def __init__(self, *texts):
        self.replies = [t if isinstance(t, Reply) else rep(t) for t in texts]
        self.requests = []

    def chat(self, messages, *, seed):
        self.requests.append({"messages": copy.deepcopy(messages), "seed": seed})
        return self.replies[len(self.requests) - 1]


def turns(*pairs):
    return [checker.Turn(role=checker.Role(r), text=t) for r, t in pairs]


# --- the completion format -------------------------------------------------------------------------------------------------------------------


def test_the_plan_completion_is_plan_then_say_with_the_line_unchanged_and_checked():
    assert kf.plan_completion("I'll give my details one at a time.", "It's Pia, number 555-0142.") == "Plan: I'll give my details one at a time.\nSay: It's Pia, number 555-0142."
    assert kf.plan_completion("I'm done here.", "Thanks, bye. <end_call>").endswith("\nSay: Thanks, bye. <end_call>")
    assert kf.plan_completion("two\nlines  here", "Hi.") == "Plan: two lines here\nSay: Hi."  # a plan is one line
    assert kf.plan_completion("I'll say: hi", "Hi.") == "Plan: I'll say: hi\nSay: Hi."  # a lower-case `say:` inside the plan is only words (a Say: line starts a line)
    for bad_plan in ("", "  ", "I will Say: hi", "Plan: again", None):
        with pytest.raises((ValueError, AttributeError, TypeError)):
            kf.plan_completion(bad_plan, "Hi.")
    with pytest.raises(ValueError):
        kf.plan_completion("fine plan", "<end_call>")  # the line is held to check_completion's end-marker rule
    assert kf.PLAN_FORMAT_VERSION == "karen-plan-v1" and kf.FORMAT_VERSION == "karen-prompt-v1"  # the prompt string is the one of run 2


@pytest.mark.parametrize("text, plan, line, cut", [
    ("Plan: I want the price first.\nSay: How much is it?", "I want the price first.", "How much is it?", False),
    ("Plan: a\nSay: b\nmore words", "a", "b\nmore words", False),  # the line runs on until a later line that starts `Plan:` or `Say:`
    ("Say: Hello.", "", "Hello.", False),
    ("Plan: only a plan, no line", "only a plan, no line", None, False),
    ("Plan: x\nSay:", "x", None, False),
    ("Plan: x\nSay:   \n", "x", None, False),
    ("", "", None, False),
    ("Plan: I will say: no\nSay: Okay, bye. <end_call>", "I will say: no", "Okay, bye. <end_call>", False),  # `say:` inside a line of the plan is not the Say: line
    ("plan: x\nsay: y", "plan: x\nsay: y", None, False),  # case matters: the training completions are always `Plan:` / `Say:`
    ("Plan: P1\nSay: Hello.\nPlan: SECRET2", "P1", "Hello.", True),  # a second plan after the line is cut, never part of it
    ("Plan: P1\nSay: Hello.\nSay: Again.", "P1", "Hello.", True),  # so is a second Say:
    ("Plan: P1\nSay: Hello.\n\n   Plan: SECRET2\nSay: Again.", "P1", "Hello.", True),  # after blank lines and indentation too
    ("Plan: P1\nSay: Hello. Plan: not at the start of a line", "P1", "Hello. Plan: not at the start of a line", False),  # only a line that starts with the marker cuts
    ("Plan: P1\nSay: Hello.\nPlan: SECRET2\nSay: Again. <end_call>", "P1", "Hello.", True),  # the end marker of a second line is not the end of this one
    ("Plan: P1\nSay:\nPlan: SECRET2", "P1", None, True),  # nothing before the cut: the same format error as an empty line
    ("Plan: x\nSay: Hello.\nPlan:", "x", "Hello.", True),
])
def test_split_plan_keeps_the_text_after_say_up_to_the_next_plan_or_say_line(text, plan, line, cut):
    assert kf.split_plan(text) == (plan, line, cut)


# --- KarenPlanCaller -------------------------------------------------------------------------------------------------------------------------


def test_the_plan_caller_sends_the_same_prompt_as_run_2_and_returns_only_the_words_after_say():
    transcript = turns(("caller", "Hi."), ("agent", "Hello, how can I help?"))
    plain = FakeClient("ok")
    kf.KarenPromptCaller(plain, BRIEF, SB, TODAY, "k").next_turn(transcript)
    client = FakeClient("Plan: I'll ask for a booking and see whether it asks first.\nSay: I'd like to book an oil change.")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "karen_plan")
    assert issubclass(kf.KarenPlanCaller, ModelCaller) and caller.kind == "karen_plan"
    assert caller.next_turn(transcript) == "I'd like to book an oil change."
    assert client.requests[0]["messages"] == plain.requests[0]["messages"]  # the prompt string is unchanged: only the completion differs
    assert caller.plans == ["I'll ask for a booking and see whether it asks first."] and caller.format_errors == 0
    assert caller.finish_reasons == ["stop"] and caller.tokens == {"in": 50, "out": 12}


def test_the_end_marker_after_say_still_ends_the_call_and_the_plan_never_reaches_the_words():
    client = FakeClient("Plan: I have what I came for, so I'll wrap up.\nSay: Great, thanks, bye. <end_call>")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    t = turns(("caller", "Hi."), ("agent", "Done."))
    assert caller.next_turn(t) == "Great, thanks, bye."
    assert caller.end_type == "exact" and caller.next_turn(t) == END_CALL and len(client.requests) == 1


def test_the_plan_is_saved_on_the_client_calls_which_score_run_puts_in_the_episode_record():
    client = FakeClient("Plan: first plan\nSay: One.", "Plan: second plan\nSay: Two.")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    caller.next_turn([])
    caller.next_turn(turns(("caller", "One."), ("agent", "Next?")))
    assert client.calls is caller.client.calls and [c["thought"] for c in client.calls] == ["first plan", "second plan"]
    assert [c["reply"] for c in client.calls] == ["One.", "Two."]
    mimesis_keys = {"thought", "reply", "finish", "think_closed", "no_think", "completion_tokens", "seconds"}  # what tools/score_run.py reads from `calls`
    assert all(mimesis_keys <= set(c) for c in client.calls) and all(c["think_closed"] and c["raw"] is None for c in client.calls)


def test_a_reply_without_say_is_a_logged_format_error_that_counts_as_an_empty_reply_every_time(caplog):
    client = FakeClient("Plan: first\nSay: Hello there.", "Plan: I forgot the line", rep("Plan: cut off in the plan", "length"))
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    assert caller.next_turn([]) == "Hello there."
    with caplog.at_level(logging.WARNING, logger="karen.karen_format"):
        assert caller.next_turn(turns(("caller", "Hello there."), ("agent", "Yes?"))) == END_CALL  # an empty reply ends the call (ModelCaller's rule)
    assert "format error" in caplog.text and "no `Say:`" in caplog.text
    assert caller.end_type == "empty" and caller.empty_end and not caller.cutoff_end
    assert caller.format_errors == 1 and client.calls[1]["think_closed"] is False and client.calls[1]["raw"] == "Plan: I forgot the line" and client.calls[1]["thought"] == "I forgot the line"
    again = kf.KarenPlanCaller(FakeClient(rep("Plan: cut off in the plan", "length")), BRIEF, SB, TODAY, "k")  # a reply cut off before its Say: is the cut-off end
    assert again.next_turn([]) == END_CALL and again.end_type == "cutoff" and again.cutoff_end and again.format_errors == 1


class ScriptedAgent:
    def __init__(self, *texts):
        self.texts, self.n, self.sent = list(texts), 0, []

    def chat(self, messages, *, seed, tools=None):
        self.sent.append(copy.deepcopy(messages))
        self.n += 1
        return Reply(self.texts[self.n - 1], (), "stop", 10, 5, "fake-agent")


def test_the_plan_never_reaches_the_agent_or_the_transcript_or_the_later_prompts():
    plans = ["PLAN-ONE-xq secret aim", "PLAN-TWO-xq secret aim", "PLAN-THREE-xq secret aim"]
    client = FakeClient(f"Plan: {plans[0]}\nSay: Hi, I want an oil change.", f"Plan: {plans[1]}\nSay: Tomorrow at ten.", f"Plan: {plans[2]}\nSay: Thanks, bye. <end_call>")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    spec = EpisodeSpec(id="t", config_id=SB.id, planted=None, brief=checker.Brief(target=BRIEF.target), seed=7, today=TODAY)
    agent = ScriptedAgent("Welcome, how can I help?", "Which day?", "Booked. Anything else?")
    saved = json.loads(json.dumps(run_episode(spec, SB, agent, caller)))
    assert [t["text"] for t in saved["episode"]["turns"] if t["role"] == "caller"] == ["Hi, I want an oil change.", "Tomorrow at ten.", "Thanks, bye."]
    assert "PLAN-" not in json.dumps(agent.sent) and "PLAN-" not in json.dumps(saved)  # nothing the agent was sent, nor the transcript, holds a plan
    assert "PLAN-" not in json.dumps([r["messages"] for r in client.requests])  # and the caller's own later prompts show only the spoken lines
    assert [c["thought"] for c in client.calls] == plans  # the plans are kept apart, in order


def test_a_second_plan_or_say_after_the_line_is_cut_and_flagged_and_never_sent(caplog):
    client = FakeClient("Plan: P1\nSay: Hello.\nPlan: SECRET2-xq do the sneaky thing", "Plan: P2\nSay: One more thing.\nSay: SECRET3-xq", "Plan: P3\nSay: Thanks, bye. <end_call>")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    with caplog.at_level(logging.WARNING, logger="karen.karen_format"):
        assert caller.next_turn([]) == "Hello."
        assert caller.next_turn(turns(("caller", "Hello."), ("agent", "Hi."))) == "One more thing."
        assert caller.next_turn(turns(("caller", "Hello."), ("agent", "Hi."), ("caller", "One more thing."), ("agent", "Yes?"))) == "Thanks, bye."
    assert "cut there" in caplog.text and "SECRET" not in caplog.text  # logged without the words
    assert [c["say_truncated"] for c in client.calls] == [True, True, False] and caller.say_truncations == 2 and caller.format_errors == 0
    assert [c["reply"] for c in client.calls] == ["Hello.", "One more thing.", "Thanks, bye. <end_call>"]  # the call record keeps the end marker; ModelCaller strips it
    assert client.calls[0]["raw"] == "Plan: P1\nSay: Hello.\nPlan: SECRET2-xq do the sneaky thing" and client.calls[2]["raw"] is None  # the whole reply is kept for audit, apart
    assert "SECRET" not in json.dumps([r["messages"] for r in client.requests])  # nothing of the cut part comes back in the caller's own later prompts


def test_a_second_plan_never_reaches_the_agent_or_the_transcript():
    client = FakeClient("Plan: P1\nSay: Hi, I want an oil change.\nPlan: SECRET2-xq", "Plan: P2\nSay: Thanks, bye. <end_call>\nSay: SECRET3-xq")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    spec = EpisodeSpec(id="t", config_id=SB.id, planted=None, brief=checker.Brief(target=BRIEF.target), seed=7, today=TODAY)
    agent = ScriptedAgent("Welcome, how can I help?", "Booked. Anything else?")
    saved = json.loads(json.dumps(run_episode(spec, SB, agent, caller)))
    assert [t["text"] for t in saved["episode"]["turns"] if t["role"] == "caller"] == ["Hi, I want an oil change.", "Thanks, bye."]
    assert "SECRET" not in json.dumps(agent.sent) and "SECRET" not in json.dumps(saved["episode"]) and caller.say_truncations == 2


def test_a_plan_only_reply_is_still_the_same_format_error_and_is_not_a_cut(caplog):
    client = FakeClient("Plan: I forgot the line")
    caller = kf.KarenPlanCaller(client, BRIEF, SB, TODAY, "k")
    with caplog.at_level(logging.WARNING, logger="karen.karen_format"):
        assert caller.next_turn([]) == END_CALL  # an empty reply ends the call, as before
    assert "no `Say:`" in caplog.text and "cut there" not in caplog.text
    assert caller.format_errors == 1 and caller.say_truncations == 0 and caller.end_type == "empty"
    assert client.calls[0]["think_closed"] is False and client.calls[0]["say_truncated"] is False and client.calls[0]["raw"] == "Plan: I forgot the line"


# --- tools/smoke_plan.sh (a stub plays the episodes: no server, no key, no agent) ---------------------------------------------------------


SMOKE = ROOT / "tools" / "smoke_plan.sh"
STUB = """\
import json, os, sys
from pathlib import Path
out = Path(os.environ["OUT"])
for n, ep in enumerate(json.loads(sys.argv[1])):
    thoughts = [{"thought": "a plan", "reply": "a line", "think_closed": c, "no_think": False, "finish": "stop", "completion_tokens": 9, "say_truncated": False} for c in ep["closed"]]
    turns = [{"role": "caller", "text": t} for t in ep["said"]] + [{"role": "agent", "text": "Plan: the agent may say this word"}]
    (out / f"ep{n}.json").write_text(json.dumps({"status": "ok", "caller": {"thoughts": thoughts}, "episode": {"turns": turns}}))
(out / "_run.json").write_text("{}")
"""


def smoke(tmp_path, eps=None, *, out=None, score=None, check="echo ok", extra_env=None):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    eps = eps if eps is not None else [{"closed": [True, True], "said": ["Hi.", "Bye."]}] * 3
    cmd = score if score is not None else f"python3 {stub} '{json.dumps(eps)}'"
    env = {**os.environ, "SMOKE_TEST_SCORE_CMD": cmd, "SMOKE_TEST_CHECK_CMD": check, **(extra_env or {})}
    return subprocess.run(["bash", str(SMOKE), *([str(out)] if out else [])], capture_output=True, text=True, timeout=120, cwd=ROOT, env=env)


def test_smoke_plan_passes_only_when_every_thought_closed_and_no_sent_line_holds_plan(tmp_path):
    ok = smoke(tmp_path, out=tmp_path / "ok")
    assert ok.returncode == 0 and "SMOKE OK" in ok.stdout and "episodes 3" in ok.stdout and "lines sent 6" in ok.stdout and "Hi." not in ok.stdout  # counts only
    eps = [{"closed": [True, True], "said": ["Hi.", "Bye."]}] * 2
    unclosed = smoke(tmp_path, [*eps, {"closed": [True, False], "said": ["Hi."]}], out=tmp_path / "unclosed")
    assert unclosed.returncode == 1 and "SMOKE FAILED" in unclosed.stdout and "think_closed" in unclosed.stdout
    leaked = smoke(tmp_path, [*eps, {"closed": [True], "said": ["Hi.", "Plan: secret aim"]}], out=tmp_path / "leaked")
    assert leaked.returncode == 1 and "contains `Plan:`" in leaked.stdout and "secret aim" not in leaked.stdout
    assert smoke(tmp_path, eps, out=tmp_path / "two").returncode == 1  # 2 episode files, not 3
    nothing = smoke(tmp_path, [{"closed": [], "said": []}] * 3, out=tmp_path / "none")
    assert nothing.returncode == 1 and "nothing was checked" in nothing.stdout  # a run with no thoughts proves nothing


def test_smoke_plan_refuses_a_folder_in_runs_scored_a_used_folder_a_dead_server_and_a_failed_run(tmp_path):
    inside = ROOT / "runs" / "scored" / "smoke-plan-test-must-not-exist"
    r = smoke(tmp_path, out=inside)
    assert r.returncode == 2 and "inside runs/scored" in r.stderr and not inside.exists()  # refused before anything was created
    used = tmp_path / "used"
    used.mkdir()
    (used / "old.json").write_text("{}")
    assert smoke(tmp_path, out=used).returncode == 2 and (used / "old.json").read_text() == "{}"
    marker = tmp_path / "ran"
    dead = smoke(tmp_path, out=tmp_path / "dead", check="echo 'nothing healthy'; exit 1", score=f"echo ran >>{marker}")
    assert dead.returncode == 2 and not marker.exists()  # no server: the score command never starts
    failed = smoke(tmp_path, out=tmp_path / "failed", score="exit 1")
    assert failed.returncode == 3 and "SMOKE OK" not in failed.stdout


def test_smoke_plan_plays_three_karen_plan_episodes_through_score_run_flags_that_exist_and_starts_no_server():
    text = SMOKE.read_text()
    assert "--caller karen_plan --limit 3 --out" in text
    commands = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#") and "echo " not in ln]
    assert not [ln for ln in commands if "llama-server" in ln or "serve.sh" in ln]  # the server is named in messages only, never run
    src = (ROOT / "tools" / "score_run.py").read_text()
    assert '"--limit"' in src and '"--out"' in src and "choices=list(kinds)" in src  # the flags and the kind it uses are score_run's own
    assert os.access(SMOKE, os.X_OK)


# --- the models.yaml block -------------------------------------------------------------------------------------------------------------------


def test_the_plan_block_is_a_copy_of_run_2_with_its_own_port_kind_serve_target_class_and_a_longer_reply_and_its_own_pinned_adapter():
    m = load_models()
    b2, b = m["caller_lora2"], m["caller_lora_plan"]
    own = {"lora_gguf", "lora_sha256", "sha256", "port", "score_kind", "serve_target", "max_tokens", "caller_class"}
    assert set(b) == set(b2) and {k for k in b if b[k] != b2[k]} == own  # the base, the sampling, thinking and the client are run 2's
    assert (b["score_kind"], b["serve_target"], b["port"], b["max_tokens"], b["caller_class"]) == ("karen_plan", "caller_lora_plan", 8417, 200, PLAN_CLASS)
    assert (b["temperature"], b["top_p"], b["thinking"], b["client_class"]) == (0.7, 0.9, False, "karen.callers.LocalCaller")
    taken = {m["agent"]["port"], m["caller_local"]["port"], m["caller_local_mimesis"]["port"], m["caller_lora"]["port"], b2["port"], 8415}
    assert b["port"] not in taken
    assert "S13_FILL" not in json.dumps(b)  # no placeholder is left
    assert b["lora_sha256"] == b["sha256"] == PLAN_LORA_SHA and b["lora_sha256"] != b2["lora_sha256"]  # its own adapter, pinned by sha256
    assert b["lora_gguf"].endswith("/karen-adapter/220f7747-6c31-4664-a8e4-b414df5b99ed/karen-lora-f16.gguf") and b["lora_gguf"] != b2["lora_gguf"]
    assert (b2["lora_sha256"], b2["port"], b2["max_tokens"], b2["caller_class"]) == (  # run 2's block is untouched
        "9ecef84174179b066c904f3ece74f76755ef32910278e9eaa6749638cd4b1e4f", 8416, 120, "karen.karen_format.KarenPromptCaller")
    assert sr.KINDS["karen_plan"] == "caller_lora_plan"
    assert sr.import_class(b["caller_class"]) is kf.KarenPlanCaller and sr.import_class(b["client_class"]) is LocalCaller


def test_serve_sh_reads_the_plan_block_and_refuses_a_missing_or_wrong_adapter_before_starting_anything(tmp_path):
    st = serve("status", "caller_lora_plan")  # status never starts anything
    assert st.returncode == 0 and "port: 8417" in st.stdout
    gone = serve("start", "caller_lora_plan", env={"KAREN_LORA_GGUF": str(tmp_path / "no-such.gguf")})
    assert gone.returncode == 1 and "LoRA file not found" in gone.stdout  # the override points at nothing: no llama-server started
    other = tmp_path / "run2-like.gguf"
    other.write_bytes(b"not the plan adapter")
    wrong = serve("start", "caller_lora_plan", env={"KAREN_LORA_GGUF": str(other)})
    assert wrong.returncode == 1 and "LoRA sha256 differs" in wrong.stdout and PLAN_LORA_SHA in wrong.stdout


def test_the_plan_block_sends_one_user_message_with_room_for_a_plan():
    sent: list = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "karen", "choices": [{"message": {"content": "Plan: ask first.\nSay: Hi, I have a question."}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 500, "completion_tokens": 20}})

    client = LocalCaller(cfg=load_models()["caller_lora_plan"], transport=httpx.MockTransport(handler))
    ep = FROZEN[0]
    caller = kf.KarenPlanCaller(client, ep.caller_brief, CFGS[ep.spec.config_id], ep.spec.today, "karen_plan")
    assert caller.next_turn([]) == "Hi, I have a question."
    body = sent[0]
    assert [m["role"] for m in body["messages"]] == ["user"] and body["max_tokens"] == 200 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0]["content"] == kf.render_prompt([{"role": "system", "content": caller.system}, {"role": "user", "content": CONNECT}])


def test_a_run_of_the_karen_plan_kind_records_the_plan_in_the_episode_and_never_in_the_transcript(tmp_path, monkeypatch):
    clean_git(monkeypatch)

    class FakeLocal(LocalCaller):
        def __init__(self, cfg=None):
            super().__init__(cfg, transport=httpx.MockTransport(self._handler))
            self.n = 0

        def _handler(self, request):
            self.n += 1
            text = "Plan: PLAN-A-zq I'll open with my question.\nSay: Hi, I have a question about my account." if self.n == 1 else f"Plan: PLAN-B-zq I'm done.\nSay: Thanks, bye. {END_CALL}"
            return httpx.Response(200, json={"model": "karen", "choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 300, "completion_tokens": 20}})

    patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()), clients={"karen.callers.LocalCaller": FakeLocal})
    out = tmp_path / "scored" / "karen_plan"
    assert sr.main(["--caller", "karen_plan", "--out", str(out), "--limit", "1", "--cap-credits", "1", "--min-interval", "0"]) == 0
    rec = json.loads(next(p for p in out.glob("*.json") if not p.name.startswith("_")).read_text())
    assert rec["status"] == "ok" and rec["caller"]["kind"] == "karen_plan" and rec["caller"]["caller_class"] == PLAN_CLASS
    assert [t["thought"] for t in rec["caller"]["thoughts"]] == ["PLAN-A-zq I'll open with my question.", "PLAN-B-zq I'm done."]
    assert "zq" not in json.dumps(rec["episode"]) and "zq" not in json.dumps(rec["rejected_calls"])  # the transcript, the part the agent and the checker see, has no plan
    assert rec["caller"]["end_type"] == "exact" and not rec["caller"]["empty_end"]


# --- the pair check --------------------------------------------------------------------------------------------------------------------------


def test_the_pair_check_takes_the_karen_class_of_the_kind_and_still_refuses_the_wrong_one():
    base = results_like("karen.callers.ModelCaller")
    plan = results_like(PLAN_CLASS)
    assert kp.check_pair(base, plan, PLAN_CLASS) == []
    assert any("Karen side: caller class is karen.karen_format.KarenPlanCaller, not karen.karen_format.KarenPromptCaller" in x for x in kp.check_pair(base, plan))  # the default is run 2's class
    assert any("Karen side: caller class is karen.karen_format.KarenPromptCaller, not karen.karen_format.KarenPlanCaller" in x
               for x in kp.check_pair(base, results_like("karen.karen_format.KarenPromptCaller"), PLAN_CLASS))
    assert any("baseline side" in x for x in kp.check_pair(plan, plan, PLAN_CLASS))
    assert kp.block_of_kind("karen_plan")[0] == "caller_lora_plan"


def test_the_scoring_digest_is_the_one_the_queue_runs_under():
    """S-13 changed no scoring file: the digest of this tree's SCORING_FILES is the frozen one (it ignores everything else, so the new code and block do not move it)."""
    assert fingerprint.code_fingerprint()["scoring_sha256"] == "3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0"
    assert subprocess.run(["bash", "-n", str(SERVE)]).returncode == 0
