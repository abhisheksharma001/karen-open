"""S-8: tests for tools/score_run.py, MimesisClient / split_think (src/karen/callers.py) and src/karen/fingerprint.py.

No server, no API, no key: fake hosted client, fake local servers (httpx.MockTransport), tmp folders. The frozen test set is read as it is.
All text invented.
"""

import copy
import importlib.util
import json
import re
import subprocess
import sys
import types
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import pytest

from karen import fingerprint, testset
from karen.briefs import make_brief
from karen.callers import CONNECT, MimesisClient, ModelCaller, split_think
from karen.config import BugClass, load_all
from karen.hosted_agent import BLOCK, HostedAgent
from karen.llm import LLMError, Reply, load_models
from karen.runner import END_CALL, EpisodeSpec, run_episode

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("score_run_cli", ROOT / "tools" / "score_run.py")
sr = importlib.util.module_from_spec(spec_)
sys.modules["score_run_cli"] = sr
spec_.loader.exec_module(sr)

FROZEN = testset.load_test_set()
CFGS = {c.id: c for c in load_all(ROOT / "configs" / "agents").values()}
ORDER = sr.run_order(FROZEN)
TODAY = date(2026, 12, 14)
BASELINE_KINDS = ("qwen9b-local", "mimesis-local")  # the two S-8 baselines (S-12 added a third kind, Karen, which has its own tests: test_karen_lora.py)


class RateLimitError(Exception):
    status_code = 429


# --- fakes -------------------------------------------------------------------------------------------------------------------------


class FakeChat:
    """A fake Adaption client for chat completions: the next canned reply (an Exception is raised), or `default` once the queue is empty."""

    def __init__(self, *replies, default=None):
        self.queue, self.default, self.calls = list(replies), default, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.queue.pop(0) if self.queue else self.default
        if isinstance(r, Exception):
            raise r
        return r


def hosted_reply(text="Thanks for calling. How can I help?", finish="stop", tin=1000, tout=20):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(model="gemma-4-31b-it", choices=[SimpleNamespace(finish_reason=finish, message=msg)],
                           usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout))


def hosted(tmp_path, *replies, default=None, cap=None):
    fake = FakeChat(*replies, default=default or hosted_reply())
    return HostedAgent(client=fake, cap=cap, ledger_path=tmp_path / "ledger.jsonl"), fake


class FakeClient:
    """A caller client (chat(messages, *, seed)): canned replies in order, every request kept."""

    def __init__(self, *texts):
        self.replies = [t if isinstance(t, (Reply, Exception)) else Reply(t, (), "stop", 50, 10, "fake") for t in texts]
        self.requests = []

    def chat(self, messages, *, seed):
        self.requests.append({"messages": copy.deepcopy(messages), "seed": seed})
        r = self.replies[len(self.requests) - 1]
        if isinstance(r, Exception):
            raise r
        return r


def completion(content, finish="stop", tokens=30, reasoning=None):
    msg = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return httpx.Response(200, json={"model": "mimesis", "choices": [{"message": msg, "finish_reason": finish}],
                                     "usage": {"prompt_tokens": 400, "completion_tokens": tokens}})


def mimesis(handler):
    return MimesisClient(transport=httpx.MockTransport(handler))


def turns(*pairs):
    from karen import checker
    return [checker.Turn(role=checker.Role(r), text=t) for r, t in pairs]


def spec_for(i):
    return ORDER[i]


def agent_prompt_of(ep):
    from karen.agent_prompt import build_system
    return build_system(CFGS[ep.spec.config_id], ep.spec.planted, ep.spec.today)


# --- split_think -------------------------------------------------------------------------------------------------------------------


def test_split_think_cuts_the_thought_off_the_reply():
    s = split_think("<think>\nI should state it plainly.\n</think>\nCan you book me in for Friday?")
    assert (s.thought, s.reply, s.closed, s.no_think) == ("I should state it plainly.", "Can you book me in for Friday?", True, False)


def test_split_think_works_when_the_opening_tag_is_missing_as_the_model_card_example_has_it():
    s = split_think("a private thought\n</think>\n\nHello there.")
    assert (s.thought, s.reply, s.closed) == ("a private thought", "Hello there.", True)


def test_split_think_takes_the_text_after_the_last_close_tag_so_no_tag_reaches_the_agent():
    s = split_think("<think>a</think>b</think> <think>c</think>real words")
    assert s.reply == "real words" and "think" not in s.reply
    assert "think" not in split_think("<think>t</think>Hi <think> there").reply


def test_an_opened_thought_that_never_ends_has_no_reply():
    s = split_think("<think>\nI keep going and going")
    assert (s.thought, s.reply, s.closed) == ("I keep going and going", "", False)


def test_a_completion_with_no_think_block_is_all_reply_and_flagged():
    s = split_think("  Just a plain answer.  ")
    assert (s.thought, s.reply, s.closed, s.no_think) == ("", "Just a plain answer.", True, True)


def test_when_the_server_already_split_the_thought_its_content_is_the_reply():
    s = split_think("Hello.", "thinking it through")
    assert (s.thought, s.reply, s.closed) == ("thinking it through", "Hello.", True)


# --- MimesisClient -------------------------------------------------------------------------------------------------------------------


def test_the_mimesis_block_is_on_its_own_port_with_the_card_sampling_and_the_downloaded_file():
    m = load_models()
    b = m["caller_local_mimesis"]
    assert b["port"] == 8413 and b["port"] not in (m["agent"]["port"], m["caller_local"]["port"])
    assert (b["temperature"], b["max_tokens"]) == (1.0, 1024) and b["ctx"] >= b["max_tokens"] + 2000  # the card's 4096, cut to ~9x the longest smoke thought
    assert b["sha256"] == "dd85c52713c0a3ebdf341885e6cdab6c3123843ce0973d2f832a70238323c4f4" and b["size_bytes"] == 5629111200
    assert b["gguf"].endswith("/MIMESIS-9B.Q4_K_M.gguf") and b["reasoning_format"] == "none"
    q = m["caller_local"]  # the Qwen caller is untouched
    assert (q["port"], q["temperature"], q["max_tokens"]) == (8412, 0.7, 120)
    assert sr.KINDS == {"qwen9b-local": "caller_local", "mimesis-local": "caller_local_mimesis", "karen_run1": "caller_lora", "karen_run2": "caller_lora2", "karen_plan": "caller_lora_plan", "karen_s20d": "caller_lora_s20d", "karen_s20e": "caller_lora_s20e", "karen_s23g": "caller_lora_s23g", "karen_s24h": "caller_lora_s24h"}  # S-12 added Karen's blocks, S-13 the plan block


def test_serve_sh_has_a_mimesis_target_that_reads_its_block_and_still_parses():
    text = (ROOT / "tools" / "serve.sh").read_text()
    assert 'mimesis) BLOCK="caller_local_mimesis"' in text and "--reasoning-format" in text
    assert subprocess.run(["bash", "-n", str(ROOT / "tools" / "serve.sh")]).returncode == 0


def test_the_mimesis_request_keeps_thinking_on_with_the_card_sampling_and_its_own_token_budget():
    seen = []

    def handler(request):
        seen.append((str(request.url), json.loads(request.content)))
        return completion("<think>\nplan\n</think>\nHi, I need a callback.", tokens=41)

    client = mimesis(handler)
    r = client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": CONNECT}], seed=9)
    url, body = seen[0]
    assert url == "http://127.0.0.1:8413/v1/chat/completions"
    assert (body["temperature"], body["top_p"], body["max_tokens"], body["seed"], body["cache_prompt"]) == (1.0, 1.0, 1024, 9, False)
    assert "chat_template_kwargs" not in body and "tools" not in body  # thinking is not switched off
    assert (r.text, r.finish_reason, r.output_tokens) == ("Hi, I need a callback.", "stop", 41)  # the thought is not in the reply
    assert client.calls[0]["thought"] == "plan" and client.calls[0]["reply"] == "Hi, I need a callback." and client.calls[0]["completion_tokens"] == 41


def test_earlier_caller_turns_go_back_with_their_own_thought_as_reasoning_content():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return completion(f"<think>\nthought {len(bodies)}\n</think>\nreply {len(bodies)}")

    client = mimesis(handler)
    sys_msg = {"role": "system", "content": "s"}
    client.chat([sys_msg, {"role": "user", "content": CONNECT}], seed=1)
    client.chat([sys_msg, {"role": "user", "content": CONNECT}, {"role": "assistant", "content": "reply 1"}, {"role": "user", "content": "Agent: hello"}], seed=1)
    second = bodies[1]["messages"]
    assert second[2] == {"role": "assistant", "content": "reply 1", "reasoning_content": "thought 1"}
    assert second[1] == {"role": "user", "content": CONNECT} and second[3] == {"role": "user", "content": "Agent: hello"}


def test_a_history_that_does_not_match_the_replies_the_client_gave_is_an_error_not_a_guess():
    client = mimesis(lambda r: completion("<think>t</think>reply"))
    client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "x"}], seed=1)
    with pytest.raises(LLMError, match="history does not match"):
        client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "x"}, {"role": "assistant", "content": "another text"},
                     {"role": "user", "content": "y"}], seed=1)
    assert sr.retryable({"status": "error", "stop_reason": "caller_error", "error": "mimesis history does not match the replies this client gave"})


def test_a_server_that_splits_the_thought_itself_is_handled_too():
    client = mimesis(lambda r: completion("Hello.", reasoning="private"))
    assert client.chat([{"role": "user", "content": "x"}], seed=1).text == "Hello."
    assert client.calls[0]["thought"] == "private"


def test_a_reply_cut_off_after_the_thought_keeps_its_words_and_is_counted():
    client = mimesis(lambda r: completion("<think>t</think>I wanted to ask about my pol", finish="length"))
    caller = ModelCaller(client, make_brief(CFGS["real_insurance_fernhollow"], None, 3, TODAY), CFGS["real_insurance_fernhollow"], TODAY, "mimesis-local")
    assert caller.next_turn([]) == "I wanted to ask about my pol" and caller.finish_reasons == ["length"]


def test_a_thought_cut_off_before_the_end_has_no_words_so_the_call_ends_flagged_cutoff():
    cfg = CFGS["real_insurance_fernhollow"]
    client = mimesis(lambda r: completion("<think>\nlet me think about this for a very long", finish="length", tokens=1024))
    caller = ModelCaller(client, make_brief(cfg, None, 3, TODAY), cfg, TODAY, "mimesis-local")
    assert caller.next_turn([]) == END_CALL
    assert (caller.end_type, caller.cutoff_end) == ("cutoff", True) and caller.finish_reasons == ["length"]
    assert client.calls[0]["think_closed"] is False and client.calls[0]["thought"].startswith("let me think")  # the thought is still kept


def test_an_end_call_inside_the_thought_does_not_end_the_call():
    cfg = CFGS["real_insurance_fernhollow"]
    client = mimesis(lambda r: completion(f"<think>\nmaybe I should write {END_CALL} soon\n</think>\nStill here, one more question."))
    caller = ModelCaller(client, make_brief(cfg, None, 3, TODAY), cfg, TODAY, "mimesis-local")
    first = caller.next_turn([])
    assert first == "Still here, one more question."
    again = caller.next_turn(turns(("caller", first), ("agent", "Sure, go ahead.")))  # not marked done: a second request is made and answered
    assert again == "Still here, one more question." and len(client.calls) == 2


def test_the_agent_and_the_checker_never_see_the_thought_but_the_record_keeps_it(tmp_path):
    ep = spec_for(0)
    cfg = CFGS[ep.spec.config_id]
    n = {"i": 0}

    def handler(request):
        n["i"] += 1
        return completion("<think>\nSECRET-THOUGHT-1\n</think>\nHi, I need help." if n["i"] == 1 else
                          f"<think>\nSECRET-THOUGHT-2\n</think>\nOkay thanks, bye. {END_CALL}")

    agent, fake = hosted(tmp_path)
    rec = sr.play(ep, cfg, "mimesis-local", sr.PacedAgent(agent, min_interval=0, sleep=lambda s: None), mimesis(handler), "MIMESIS-9B.Q4_K_M.gguf", "abc")
    sent = json.dumps(fake.calls)
    assert "SECRET-THOUGHT" not in sent and "<think>" not in sent
    assert "SECRET-THOUGHT" not in json.dumps(rec["episode"])
    assert [t["text"] for t in rec["episode"]["turns"] if t["role"] == "caller"] == ["Hi, I need help.", "Okay thanks, bye."]
    assert [t["thought"] for t in rec["caller"]["thoughts"]] == ["SECRET-THOUGHT-1", "SECRET-THOUGHT-2"]
    assert rec["status"] == "ok" and rec["caller"]["kind"] == "mimesis-local" and rec["caller"]["cutoff_replies"] == 0


# --- order, hash, resume -------------------------------------------------------------------------------------------------------------


def test_the_run_order_is_the_same_set_deterministic_and_has_a_control_in_every_prefix_of_five():
    assert len(ORDER) == 250 and sorted(e.spec.id for e in ORDER) == sorted(e.spec.id for e in FROZEN)
    assert [e.spec.id for e in sr.run_order(FROZEN)] == [e.spec.id for e in ORDER]
    kinds = ["C" if e.spec.planted is None else "P" for e in ORDER]
    assert kinds[:4] == ["P", "P", "P", "C"]  # --limit 4 holds a control
    assert all("C" in kinds[i:i + 5] for i in range(0, 250, 5)) and kinds.count("C") == 50
    planted = [e.spec.id for e in ORDER if e.spec.planted is not None]
    assert planted == [e.spec.id for e in FROZEN if e.spec.planted is not None]  # each group keeps its frozen order


def test_the_spec_hash_changes_with_the_spec_or_the_brief():
    a, b = ORDER[0], ORDER[1]
    assert sr.spec_hash(a) == sr.spec_hash(a) != sr.spec_hash(b)
    other = testset.FrozenEpisode(a.spec.model_copy(update={"seed": a.spec.seed + 1}), a.caller_brief)
    assert sr.spec_hash(other) != sr.spec_hash(a)


def fake_rec(ep, kind="qwen9b-local", status="ok", error=None, stop="caller_ended", block=BLOCK, **kw):
    return {"spec": ep.spec.model_dump(mode="json"), "spec_hash": sr.spec_hash(ep), "caller": {"kind": kind, "finish_reasons": [], "cutoff_replies": 0},
            "agent_block": block, "status": status, "error": error, "stop_reason": stop, "verdict": [] if status == "ok" else None, "episode": None,
            "agent_requests": 0, "rate_limit_429": 0, "backoff_seconds": 0, "agent_credits": 0.0, "wall_seconds": 1.0, **kw}


def test_resume_reuses_an_ok_episode_only_for_the_same_spec_caller_and_agent_block(tmp_path):
    ep = ORDER[0]
    path = tmp_path / f"{ep.spec.id}.json"
    path.write_text(json.dumps(fake_rec(ep)))
    assert sr.episode_done(path, ep, "qwen9b-local")
    assert not sr.episode_done(path, ep, "mimesis-local")  # another caller kind
    assert not sr.episode_done(path, ORDER[1], "qwen9b-local")  # another spec
    path.write_text(json.dumps(fake_rec(ep, block="agent_hosted_other")))
    assert not sr.episode_done(path, ep, "qwen9b-local")  # another agent block
    path.write_text(json.dumps({**fake_rec(ep), "spec_hash": "0" * 64}))
    assert not sr.episode_done(path, ep, "qwen9b-local")  # the spec changed since
    path.write_text('{"spec": {"id": "x"')  # a torn file
    assert not sr.episode_done(path, ep, "qwen9b-local")
    assert not sr.episode_done(tmp_path / "missing.json", ep, "qwen9b-local")


def test_resume_runs_an_infrastructure_error_again_keeps_a_final_error_and_retry_errors_overrides(tmp_path):
    ep = ORDER[0]
    path = tmp_path / "e.json"
    for err, stop, again in (
            ("hosted agent rate limit: RateLimitError", "llm_error", True), ("hosted agent timeout: APITimeoutError", "llm_error", True),
            ("hosted agent request failed: X", "llm_error", True), ("cap", "llm_error", True),
            ("hosted agent empty reply, cut off (length)", "llm_error", False), ("hosted agent tool call cut off (length)", "llm_error", False),
            # a local caller server (the same rule for every caller): connect errors and 5xx are re-run, a timeout and a 4xx are final
            ("local agent unreachable: ConnectError", "caller_error", True), ("mimesis server unreachable: ConnectError", "caller_error", True),
            ("local agent answered 500", "caller_error", True), ("mimesis server answered 503", "caller_error", True),
            ("mimesis history does not match the replies this client gave", "caller_error", True),
            ("local agent timeout: ReadTimeout", "caller_error", False), ("mimesis server timeout: ReadTimeout", "caller_error", False),
            ("local agent answered 400", "caller_error", False), ("mimesis server answered 404", "caller_error", False),
            ("bad reply from local agent: KeyError", "caller_error", False),
            ("the caller ended the call before saying anything (the caller's first reply was cut off)", "caller_error", False)):
        path.write_text(json.dumps(fake_rec(ep, status="error", error=err, stop=stop)))
        assert sr.episode_done(path, ep, "qwen9b-local") is (not again), err
        assert not sr.episode_done(path, ep, "qwen9b-local", retry_errors=True), err
    path.write_text(json.dumps(fake_rec(ep, status="error", error="KeyError: x", stop="crash")))
    assert sr.retryable(json.loads(path.read_text())) and not sr.episode_done(path, ep, "qwen9b-local")
    assert not sr.retryable(fake_rec(ep))  # an ok episode is never "retryable"


def test_a_local_timeout_and_a_connect_failure_get_different_error_texts():
    from karen.llm import transport_failure
    assert str(transport_failure("local agent", httpx.ReadTimeout("x"))) == "local agent timeout: ReadTimeout"
    assert str(transport_failure("mimesis server", httpx.ConnectError("x"))) == "mimesis server unreachable: ConnectError"
    assert str(transport_failure("mimesis server", httpx.ConnectTimeout("x"))) == "mimesis server unreachable: ConnectTimeout"  # never connected: not a slow thought
    assert str(transport_failure("local agent", httpx.ReadError("x"))) == "local agent unreachable: ReadError"  # the connection broke


def test_a_slow_mimesis_server_is_a_final_caller_timeout_not_an_unreachable_retry():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    client = mimesis(handler)
    with pytest.raises(LLMError, match="mimesis server timeout"):
        client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "x"}], seed=1)
    rec = {"status": "error", "stop_reason": "caller_error", "error": "mimesis server timeout: ReadTimeout"}
    assert not sr.retryable(rec)


def test_mimesis_has_its_own_timeout_from_models_yaml_and_a_small_token_budget():
    b = load_models()["caller_local_mimesis"]
    assert b["max_tokens"] == 1024 and b["timeout_s"] >= 300  # the longest smoke thought + reply was 112 tokens
    assert mimesis(lambda r: completion("<think>t</think>x")).http.timeout.read == b["timeout_s"]
    from karen.llm import HTTP_TIMEOUT_S, LocalAgent
    assert LocalAgent().http.timeout.read == HTTP_TIMEOUT_S  # the other blocks keep the default


def test_a_replaced_error_file_is_kept_in_attempts_and_the_write_is_whole(tmp_path):
    ep = ORDER[0]
    path = tmp_path / "e.json"
    sr.save(path, {**fake_rec(ep, status="error", error="hosted agent timeout: X", stop="llm_error"), "started": "t1"})
    sr.save(path, {**fake_rec(ep), "started": "t2"})
    rec = json.loads(path.read_text())
    assert rec["status"] == "ok" and rec["attempts"] == [{"started": "t1", "status": "error", "stop_reason": "llm_error", "error": "hosted agent timeout: X"}]
    assert not list(tmp_path.glob("*.tmp"))


# --- 429 handling and pacing -----------------------------------------------------------------------------------------------------------


def paced(tmp_path, *replies, **kw):
    agent, fake = hosted(tmp_path, *replies)
    sleeps, logs = [], []
    return sr.PacedAgent(agent, sleep=sleeps.append, log=logs.append, **kw), fake, sleeps, logs


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]


def test_a_429_is_waited_out_and_the_same_request_is_sent_again(tmp_path):
    a, fake, sleeps, logs = paced(tmp_path, RateLimitError("x"), RateLimitError("x"), hosted_reply("Hello."), min_interval=0, waits=(5, 10, 20))
    r = a.chat(MSGS, seed=3)
    assert r.text == "Hello." and sleeps == [5, 10] and a.rate_limited == 2 and a.waited == 15
    assert len(fake.calls) == 3 and fake.calls[0] == fake.calls[1] == fake.calls[2]  # the same request, the same seed
    assert len(logs) == 2 and all("[429]" in x for x in logs)
    assert a.requests == 3


def test_a_429_that_does_not_clear_ends_as_the_agents_own_error_after_all_retries(tmp_path):
    a, fake, sleeps, logs = paced(tmp_path, *[RateLimitError("x")] * 5, min_interval=0, waits=(1, 2))
    with pytest.raises(LLMError, match="rate limit"):
        a.chat(MSGS, seed=3)
    assert len(fake.calls) == 3 and sleeps == [1, 2] and a.rate_limited == 3


def test_another_failure_is_not_retried_and_the_cap_stops_at_once(tmp_path):
    a, fake, sleeps, _ = paced(tmp_path, ConnectionError("x"), min_interval=0)
    with pytest.raises(LLMError, match="request failed"):
        a.chat(MSGS, seed=3)
    assert len(fake.calls) == 1 and sleeps == [] and a.rate_limited == 0
    (tmp_path / "x").mkdir()
    agent, fake2 = hosted(tmp_path / "x", cap=1e-9)
    b = sr.PacedAgent(agent, min_interval=0, sleep=sleeps.append, log=lambda s: None)
    with pytest.raises(LLMError, match="^cap$"):
        b.chat(MSGS, seed=3)
    assert fake2.calls == []


def test_every_429_is_on_the_ledger_and_the_cap_counts_them(tmp_path):
    a, fake, _, _ = paced(tmp_path, RateLimitError("x"), hosted_reply(), min_interval=0, waits=(1,))
    a.chat(MSGS, seed=1)
    lines = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [x["ok"] for x in lines] == [False, True] and a.ledger.spent() == pytest.approx(sum(x["cost"] for x in lines))


def test_requests_are_spaced_by_the_minimum_interval(tmp_path):
    clock = {"t": 100.0}
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock["t"] += s

    agent, _ = hosted(tmp_path)
    a = sr.PacedAgent(agent, min_interval=1.0, sleep=sleep, clock=lambda: clock["t"], log=lambda s: None)
    a.chat(MSGS, seed=1)
    clock["t"] += 0.25
    a.chat(MSGS, seed=1)
    clock["t"] += 3
    a.chat(MSGS, seed=1)
    assert sleeps == [pytest.approx(0.75)]  # the first needs none, the second waits out the rest of the second, the third is late enough


# --- play(): the record -------------------------------------------------------------------------------------------------------------------


def test_play_saves_the_fingerprints_the_agent_cost_and_counts(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, RateLimitError("x"), min_interval=0, waits=(1,))
    client = FakeClient("Hello, I need help.", f"Thanks, bye. {END_CALL}")
    rec = sr.play(ep, cfg, "qwen9b-local", a, client, "Qwen_Qwen3.5-9B-Q4_K_M.gguf", "d784")
    assert rec["status"] == "ok" and rec["stop_reason"] == "caller_ended"
    assert rec["agent_prompt_sha256"] == rec["system_prompt_sha256"] == fingerprint.sha256_text(agent_prompt_of(ep))  # what the runner hashed
    caller_system = client.requests[0]["messages"][0]["content"]
    assert rec["caller_prompt_sha256"] == fingerprint.sha256_text(caller_system)
    assert rec["spec_hash"] == sr.spec_hash(ep) and rec["agent_block"] == BLOCK and rec["brief"] == ep.caller_brief.model_dump(mode="json")
    assert set(rec["code"]) == {"commit", "dirty", "scoring_sha256"} and len(rec["code"]["scoring_sha256"]) == 64
    assert rec["rate_limit_429"] == 1 and rec["agent_requests"] == 3 and rec["agent_credits"] > 0 and rec["backoff_seconds"] == 1
    assert rec["episode"]["turns"] and rec["verdict"] is not None and rec["final_error"] is False and rec["wall_seconds"] >= 0
    assert "thoughts" not in rec["caller"]  # only MIMESIS has them


def test_the_caller_prompt_hash_is_the_same_for_both_callers(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    r1 = sr.play(ep, cfg, "qwen9b-local", a, FakeClient(f"Hi. {END_CALL}"), "m", "s")
    (tmp_path / "2").mkdir()
    a2, _, _, _ = paced(tmp_path / "2", min_interval=0)
    r2 = sr.play(ep, cfg, "mimesis-local", a2, FakeClient(f"Hi. {END_CALL}"), "m", "s")
    assert r1["caller_prompt_sha256"] == r2["caller_prompt_sha256"] and r1["agent_prompt_sha256"] == r2["agent_prompt_sha256"]


def test_a_caller_cut_off_mid_call_ends_the_call_and_the_episode_is_scored_on_what_was_said(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    client = FakeClient("Hello, I need help.", Reply("", (), "length", 50, 1024, "fake"))
    rec = sr.play(ep, cfg, "mimesis-local", a, client, "m", "s")
    assert (rec["status"], rec["stop_reason"]) == ("ok", "caller_ended") and rec["verdict"] is not None  # scored, not discarded
    assert [t["role"] for t in rec["episode"]["turns"]] == ["caller", "agent"]
    assert rec["caller"]["end_type"] == "cutoff" and rec["caller"]["cutoff_end"] is True and rec["caller"]["cutoff_replies"] == 1


def test_a_caller_cut_off_before_it_says_a_word_is_a_final_error_since_there_is_no_call_to_score(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    rec = sr.play(ep, cfg, "mimesis-local", a, FakeClient(Reply("", (), "length", 50, 1024, "fake")), "m", "s")
    assert (rec["status"], rec["stop_reason"]) == ("error", "caller_error") and "cut off" in rec["error"] and rec["final_error"] is True
    assert sr.error_type(rec) == "caller_cutoff" and rec["caller"]["cutoff_end"] is True


def test_a_caller_server_that_fails_is_a_recorded_error_with_the_partial_call_and_not_a_crash(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    client = FakeClient("Hello, I need help.", LLMError("local agent timeout: ReadTimeout"))
    rec = sr.play(ep, cfg, "qwen9b-local", a, client, "m", "s")
    assert (rec["status"], rec["stop_reason"]) == ("error", "caller_error") and "timeout" in rec["error"]
    assert [t["role"] for t in rec["partial_turns"]] == ["caller", "agent"]  # what was said before the failure
    assert rec["final_error"] is True and sr.error_type(rec) == "caller_timeout" and rec["agent_block"] == BLOCK and rec["spec_hash"] == sr.spec_hash(ep)


def test_an_unexpected_exception_is_a_recorded_crash_that_resume_runs_again(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    rec = sr.play(ep, cfg, "qwen9b-local", a, FakeClient(KeyError("boom")), "m", "s")
    assert (rec["status"], rec["stop_reason"]) == ("error", "crash") and "KeyError" in rec["error"] and "Traceback" in rec["traceback"]
    assert sr.retryable(rec) and rec["final_error"] is False


def test_the_agents_own_error_is_recorded_with_its_type(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, ConnectionError("x"), min_interval=0)
    rec = sr.play(ep, cfg, "qwen9b-local", a, FakeClient("Hi, I need help."), "m", "s")
    assert rec["status"] == "error" and rec["stop_reason"] == "llm_error" and sr.error_type(rec) == "other" and sr.retryable(rec)


# --- main(): a run, a resume, the same order for both callers -----------------------------------------------------------------------------


class LocalFake:
    """The Qwen caller as the main loop builds it: one canned two-turn call."""

    def __init__(self, cfg=None):
        self.n = 0

    def chat(self, messages, *, seed):
        self.n += 1
        text = "Hi, I have a question about my account." if len([m for m in messages if m["role"] == "assistant"]) == 0 else f"Thanks, bye. {END_CALL}"
        return Reply(text, (), "stop", 100, 12, "qwen")


def patch_main(monkeypatch, tmp_path, fake, clients=None):
    """The hosted agent and the local servers are fakes. models.yaml names each client class by dotted path; `clients` maps such a path to the fake
    that stands in for it (default: LocalCaller -> LocalFake); every other path is imported for real."""
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(sr, "HostedAgent", lambda cap: HostedAgent(client=fake, cap=cap, ledger_path=ledger))
    monkeypatch.setattr(sr, "_up", lambda port: True)
    stand_in = {"karen.callers.LocalCaller": LocalFake, **(clients or {})}
    real = sr.import_class
    monkeypatch.setattr(sr, "import_class", lambda path: stand_in.get(path) or real(path))
    return stand_in  # a test may swap a class in it between two runs
    monkeypatch.setattr(sr.PacedAgent, "__init__", _fast_init(sr.PacedAgent.__init__))


def _fast_init(orig):
    def init(self, inner, **kw):
        orig(self, inner, **{**kw, "min_interval": 0, "sleep": lambda s: None})
    return init


def test_a_run_a_resume_and_a_deleted_file(tmp_path, monkeypatch, capsys):
    fake = FakeChat(default=hosted_reply())
    patch_main(monkeypatch, tmp_path, fake)
    out = tmp_path / "scored" / "qwen9b-local"
    assert sr.main(["--caller", "qwen9b-local", "--out", str(out), "--limit", "5", "--cap-credits", "1"]) == 0
    files = sorted(p.name for p in out.glob("*.json") if not p.name.startswith("_"))
    assert files == sorted(f"{e.spec.id}.json" for e in ORDER[:5]) and len(files) == 5  # the first 5 of the run order, one file each
    first = {p.name: p.read_text() for p in out.glob("*.json")}
    calls_after_run = len(fake.calls)
    assert calls_after_run > 0
    # --resume: nothing is played again, nothing is paid again, the files are byte for byte the same
    assert sr.main(["--caller", "qwen9b-local", "--out", str(out), "--limit", "5", "--resume", "--cap-credits", "1"]) == 0
    assert len(fake.calls) == calls_after_run
    assert {p.name: p.read_text() for p in out.glob("*.json") if p.name != "_run.json"} == {k: v for k, v in first.items() if k != "_run.json"}
    # one file is lost: only that spec is played again; the rest of the run (--limit 6) adds the next spec
    (out / files[2]).unlink()
    assert sr.main(["--caller", "qwen9b-local", "--out", str(out), "--limit", "6", "--resume", "--cap-credits", "1"]) == 0
    assert len(list(out.glob("*.json"))) == 6 + 1  # 6 specs and _run.json
    meta = json.loads((out / "_run.json").read_text())
    assert [(p["played"], p["skipped"]) for p in meta["processes"]] == [(5, 0), (0, 5), (2, 4)]
    assert all(p["code"]["files"] and p["code"]["scoring_sha256"] for p in meta["processes"])


def clean_git(monkeypatch):
    """A clean tree at one commit, whatever state the working tree of the test run is in (it is dirty while this step is being written)."""
    monkeypatch.setattr(fingerprint, "_git", lambda *a, repo: "" if a[0] == "status" else "a" * 40)


def test_both_callers_play_the_same_specs_in_the_same_order_and_the_report_says_the_conditions_match(tmp_path, monkeypatch, capsys):
    clean_git(monkeypatch)
    class MockedMimesis(MimesisClient):
        def __init__(self, cfg=None):
            n = {"i": 0}

            def handler(request):
                n["i"] += 1
                return completion("<think>\nt\n</think>\nHi, one question." if n["i"] == 1 else f"<think>\nt2\n</think>\nBye. {END_CALL}")

            super().__init__(transport=httpx.MockTransport(handler))

    patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()), clients={"karen.callers.MimesisClient": MockedMimesis})
    root = tmp_path / "scored"
    for kind in BASELINE_KINDS:
        assert sr.main(["--caller", kind, "--out", str(root / kind), "--limit", "4", "--cap-credits", "1"]) == 0
    runs = {k: [json.loads(p.read_text()) for p in sorted((root / k).glob("*.json")) if not p.name.startswith("_")] for k in BASELINE_KINDS}
    ids = {k: sorted(r["spec"]["id"] for r in v) for k, v in runs.items()}
    assert ids["qwen9b-local"] == ids["mimesis-local"] == sorted(e.spec.id for e in ORDER[:4])
    out = sr.report(root, tmp_path / "results")
    text = capsys.readouterr().out
    assert "SAME CONDITIONS" in text and "yes, the two runs match" in text and "FISHER EXACT, planted" in text
    for kind in BASELINE_KINDS:
        saved = json.loads((tmp_path / "results" / f"baseline_{kind}.json").read_text())
        assert saved["counts"]["saved"] == 4 and saved["complete"] is False and saved["kind"] == kind
        assert saved["caller"]["caller_class"] == "karen.callers.ModelCaller" and saved["caller"]["client_class"] == load_models()[sr.KINDS[kind]]["client_class"]
        assert all(r["caller"]["caller_class"] == "karen.callers.ModelCaller" for r in runs[kind])  # every episode file says which classes played it
        assert all(len(r["agent_prompt_sha256"]) == 64 and len(r["caller_prompt_sha256"]) == 64 for r in saved["specs"])
    assert "thinking" in out["mimesis-local"] and "thinking" not in out["qwen9b-local"]
    assert fingerprint.mismatches(out["qwen9b-local"], out["mimesis-local"]) == []


# --- the summary -------------------------------------------------------------------------------------------------------------------


def summary_records(kind="qwen9b-local"):
    """Four specs: a planted hit, a planted miss, a planted error, a control with a (wrong) hit, played by `kind`."""
    recs = []
    plan = [(ORDER[0], "hit"), (ORDER[1], "miss"), (ORDER[2], "error"), (ORDER[3], "ctlhit")]
    for ep, what in plan:
        verdict = [] if what in ("miss", "ctl") else None if what == "error" else [{"bug": ep.spec.planted.value if ep.spec.planted else "no_consent"}]
        recs.append(fake_rec(ep, kind=kind, status="error" if what == "error" else "ok", verdict=verdict,
                             error="empty caller reply, cut off (length)" if what == "error" else None, stop="caller_error" if what == "error" else "caller_ended",
                             code={"commit": "abc", "dirty": False, "scoring_sha256": "d" * 64}, agent_prompt_sha256="a" * 64, caller_prompt_sha256="c" * 64,
                             final_error=what == "error", agent={"model": "gemma-4-31b-it"}, **{"spec": ep.spec.model_dump(mode="json")}))
        recs[-1]["spec"]["brief"] = ep.spec.brief.model_dump(mode="json")
        recs[-1]["caller"] = {"kind": kind, "model": "m", "gguf_sha256": "s", "finish_reasons": ["stop", "length"], "cutoff_replies": 1}
    return recs


def test_the_summary_counts_planted_hits_control_hits_errors_and_cutoffs():
    recs = summary_records()
    s = sr.summarize("qwen9b-local", recs, ORDER[:4])
    assert s["planted"] == {"n": 3, "played": 3, "ok": 2, "hits": 1}  # the planted error counts as a miss
    assert s["control"]["n"] == 1 and s["control"]["hits"] == 1
    assert s["counts"]["errors"] == 1 and s["counts"]["errors_by_type"] == {"caller_cutoff": 1} and s["counts"]["caller_cutoff_replies"] == 4
    assert sum(v["hits"] for v in s["per_class"].values()) == 1 and sum(v["planted_hits"] for v in s["per_config"].values()) == 1
    assert sum(v["control_hits"] for v in s["per_config"].values()) == 1
    assert s["code"] == {"commits": ["abc"], "dirty": False, "uniform": True, "scoring_sha256": "d" * 64, "files": {}}
    assert all(set(r) >= {"id", "target_hit", "hits", "spec_hash", "agent_prompt_sha256", "caller_prompt_sha256"} for r in s["specs"])
    assert "text" not in json.dumps(s["specs"][0])  # ids and counts only
    json.dumps(s)  # serialisable


def test_records_of_another_spec_version_or_caller_are_not_counted_and_missing_specs_are_reported():
    recs = summary_records()
    recs[0]["spec_hash"] = "0" * 64
    recs[1]["caller"]["kind"] = "mimesis-local"
    s = sr.summarize("qwen9b-local", recs, ORDER[:4])
    assert s["counts"]["saved"] == 2 and s["counts"]["missing"] == 2 and s["complete"] is False


def test_the_summary_splits_the_planted_rate_into_real_reachable_and_stand_in_cells():
    recs = summary_records()
    s = sr.summarize("qwen9b-local", recs, ORDER[:4], reachable=lambda cid, cls: cls.value == recs[0]["spec"]["planted"])
    rs = s["reachable_split"]
    assert rs["real_reachable"] == {"n": 1, "hits": 1} and rs["stand_in"] == {"n": 2, "hits": 0}  # n counts frozen specs, the error included
    assert sum(v["real_reachable_n"] for v in s["per_config"].values()) == 1 and sum(v["real_reachable_hits"] for v in s["per_config"].values()) == 1


def test_the_real_split_of_the_frozen_set_is_93_real_reachable_and_107_stand_in_planted_specs():
    s = sr.summarize("qwen9b-local", [], FROZEN)
    assert s["reachable_split"] == {"real_reachable": {"n": 93, "hits": 0}, "stand_in": {"n": 107, "hits": 0}}
    assert sum(1 for e in FROZEN if e.spec.planted is not None and e.real_reachable) == 93  # the S-7 helper and ours agree
    assert s["test_set"]["sha256_jsonl"] == testset.FROZEN_SHA256[testset.NAME]["jsonl"]


def test_code_summary_says_when_the_episodes_were_played_with_different_code():
    recs = summary_records()
    recs[1]["code"] = {"commit": "def", "dirty": True, "scoring_sha256": "e" * 64}
    cd = sr.summarize("qwen9b-local", recs, ORDER[:4])["code"]
    assert cd["uniform"] is False and cd["scoring_sha256"] is None and cd["dirty"] is True and cd["commits"] == ["abc", "def"]


# --- fingerprint -------------------------------------------------------------------------------------------------------------------


def baseline_like(caller_class="karen.callers.ModelCaller", **code):
    return {"caller": {"caller_class": caller_class}, "specs": [{"id": f"s{i}", "spec_hash": f"h{i}", "agent_prompt_sha256": f"a{i}", "caller_prompt_sha256": f"c{i}"} for i in range(3)],
            "code": {"commits": ["abc"], "dirty": False, "uniform": True, "scoring_sha256": "d" * 64, "files": {"src/karen/checker.py": "1", "src/karen/engine.py": "2"}, **code}}


def test_the_code_fingerprint_hashes_the_scoring_files_and_the_agent_block_and_names_the_commit():
    fp = fingerprint.code_fingerprint()
    assert set(fp["files"]) == set(fingerprint.SCORING_FILES) | {fingerprint.AGENT_BLOCK_KEY}
    assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in fp["files"].values()) and re.fullmatch(r"[0-9a-f]{40}", fp["commit"])
    assert fp["scoring_sha256"] == fingerprint.code_fingerprint()["scoring_sha256"]  # stable
    other = fingerprint.code_fingerprint(agent_block={**load_models()[BLOCK], "temperature": 0.9})
    assert other["scoring_sha256"] != fp["scoring_sha256"] and other["files"]["src/karen/checker.py"] == fp["files"]["src/karen/checker.py"]
    assert {"src/karen/checker.py", "src/karen/engine.py", "src/karen/agent_prompt.py", "src/karen/callers.py", "src/karen/llm.py"} <= set(fingerprint.SCORING_FILES)


def test_the_fingerprint_helper_passes_for_the_same_run_and_lists_every_difference_otherwise():
    base = baseline_like()
    assert fingerprint.mismatches(base, copy.deepcopy(base)) == []
    fingerprint.assert_matches(base, copy.deepcopy(base))
    other = copy.deepcopy(base)
    other["specs"][1]["agent_prompt_sha256"] = "x"
    other["specs"][2]["caller_prompt_sha256"] = None
    other["specs"].append({"id": "extra"})
    del other["specs"][0]
    other["code"]["scoring_sha256"] = "e" * 64
    other["code"]["files"] = {"src/karen/checker.py": "9", "src/karen/engine.py": "2"}
    found = "\n".join(fingerprint.mismatches(base, other))
    assert "not in the other run" in found and "extra" in found and "agent system prompt differs" in found and "caller system prompt differs" in found
    assert "scoring code differs: src/karen/checker.py" in found and "engine.py" not in found.split("scoring code differs:")[1]
    with pytest.raises(fingerprint.FingerprintMismatch, match="checker.py"):
        fingerprint.assert_matches(base, other)


def test_a_file_the_later_run_changed_on_purpose_can_be_allowed_but_nothing_else():
    base, other = baseline_like(), baseline_like(scoring_sha256="e" * 64, files={"src/karen/checker.py": "1", "src/karen/engine.py": "3"})
    assert fingerprint.mismatches(base, other, allow_files=("src/karen/engine.py",)) == []
    other = baseline_like(scoring_sha256="e" * 64, files={"src/karen/checker.py": "7", "src/karen/engine.py": "3"})
    assert fingerprint.mismatches(base, other, allow_files=("src/karen/engine.py",)) == ["scoring code differs: src/karen/checker.py"]


def test_a_caller_class_other_than_model_caller_is_flagged_unless_allowed_by_name_and_a_missing_one_is_flagged():
    base, karen = baseline_like(), baseline_like(caller_class="karen.karen_format.KarenPromptCaller")
    found = fingerprint.mismatches(base, karen)
    assert len(found) == 1 and "other run was played with caller class karen.karen_format.KarenPromptCaller, not karen.callers.ModelCaller" in found[0]
    assert fingerprint.mismatches(base, karen, allow_caller_classes=("karen.karen_format.KarenPromptCaller",)) == []
    with pytest.raises(fingerprint.FingerprintMismatch, match="KarenPromptCaller"):
        fingerprint.assert_matches(base, karen)
    fingerprint.assert_matches(base, karen, allow_caller_classes=("karen.karen_format.KarenPromptCaller",))
    assert any("baseline was played with caller class" in x for x in fingerprint.mismatches(karen, base))  # the baseline side is checked too
    assert fingerprint.mismatches(karen, karen, allow_caller_classes=("karen.karen_format.KarenPromptCaller",)) == []
    assert any("another.Class" in x for x in fingerprint.mismatches(base, baseline_like(caller_class="another.Class"), allow_caller_classes=("karen.karen_format.KarenPromptCaller",)))  # only the named class
    old = baseline_like()
    del old["caller"]
    assert any("other run records no caller class" in x for x in fingerprint.mismatches(base, old))
    assert any("baseline records no caller class" in x for x in fingerprint.mismatches({"specs": base["specs"], "code": base["code"]}, base))


def test_a_dirty_tree_or_a_missing_fingerprint_is_flagged():
    assert any("uncommitted" in x for x in fingerprint.mismatches(baseline_like(dirty=True), baseline_like()))
    assert any("no code fingerprint" in x for x in fingerprint.mismatches({"specs": baseline_like()["specs"]}, baseline_like()))
    assert fingerprint.mismatches(baseline_like(), baseline_like(scoring_sha256=None, files={}))  # a non-uniform run never matches


def test_a_dirty_tree_is_recorded_in_every_episode_and_makes_the_report_say_the_conditions_do_not_match(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fingerprint, "_git", lambda *a, repo: " M src/karen/checker.py" if a[0] == "status" else "b" * 40)
    mimesis = type("M", (MimesisClient,), {"__init__": lambda self, cfg=None: MimesisClient.__init__(
        self, transport=httpx.MockTransport(lambda r: completion(f"<think>t</think>Bye. {END_CALL}")))})
    patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()), clients={"karen.callers.MimesisClient": mimesis})
    root = tmp_path / "scored"
    for kind in sr.KINDS:
        assert sr.main(["--caller", kind, "--out", str(root / kind), "--limit", "1", "--cap-credits", "1"]) == 0
    rec = json.loads(next(p for p in (root / "qwen9b-local").glob("*.json") if not p.name.startswith("_")).read_text())
    assert rec["code"]["dirty"] is True and rec["code"]["commit"] == "b" * 40
    sr.report(root, tmp_path / "results")
    assert "uncommitted changes" in capsys.readouterr().out


def test_the_report_counts_how_each_call_ended_long_caller_turns_and_episodes_with_attempts():
    recs = summary_records()
    for r, end in zip(recs, ("exact", "lookalike", None, "cutoff")):
        r["caller"]["end_type"] = end
    recs[0]["episode"] = {"turns": [{"role": "caller", "text": "word " * 100}, {"role": "agent", "text": "x " * 400}, {"role": "caller", "text": "Short."}], "tool_calls": []}
    recs[1]["attempts"] = [{"started": "t", "status": "error", "stop_reason": "llm_error", "error": "hosted agent timeout: X"}]
    c = sr.summarize("qwen9b-local", recs, ORDER[:4])["counts"]
    assert c["caller_end"] == {"exact": 1, "lookalike": 1, "cutoff": 1}  # the planted error episode has no end type and is not counted among the ok ones
    assert c["caller_turns_over_120_tokens"] == 1  # 500 characters of the caller; the agent's long turn does not count
    assert c["episodes_with_attempts"] == 1


def test_the_paired_comparison_counts_the_specs_only_one_caller_hit_and_gives_the_exact_mcnemar_p():
    def rows(*hits):
        return {"specs": [{"id": f"p{i}", "planted": "no_consent", "target_hit": h, "hits": []} for i, h in enumerate(hits)]}
    r = sr.paired(rows(True, True, True, False, False), rows(True, False, False, False, False), "planted")
    assert r == {"specs": 5, "both": 1, "only_first": 2, "only_second": 0, "neither": 2, "mcnemar_exact_p": pytest.approx(0.5)}  # 2 * (1/4)
    assert sr.paired(rows(True, False), rows(True, False), "planted")["mcnemar_exact_p"] == 1.0  # no discordant pair
    nine = sr.paired(rows(*[True] * 9 + [False]), rows(*[False] * 9 + [True]), "planted")
    assert (nine["only_first"], nine["only_second"]) == (9, 1) and nine["mcnemar_exact_p"] == pytest.approx(2 * 11 / 1024)
    ctl = {"specs": [{"id": "c1", "planted": None, "target_hit": False, "hits": ["no_consent"]}, {"id": "p", "planted": "x", "target_hit": True, "hits": []}]}
    assert sr.paired(ctl, {"specs": [dict(ctl["specs"][0], hits=[])]}, "control")["only_first"] == 1  # a control hit is any checker hit


# --- a relaunch never overwrites a result (D-10) ------------------------------------------------------------------------------------------


def test_a_relaunch_without_resume_refuses_to_overwrite_an_ok_or_final_error_episode_and_overwrite_allows_it(tmp_path, monkeypatch):
    fake = FakeChat(default=hosted_reply())
    patch_main(monkeypatch, tmp_path, fake)
    out = tmp_path / "scored" / "qwen9b-local"
    args = ["--caller", "qwen9b-local", "--out", str(out), "--limit", "3", "--cap-credits", "1"]
    assert sr.main(args) == 0
    before = {p.name: p.read_text() for p in out.glob("*.json") if p.name != "_run.json"}
    calls = len(fake.calls)
    with pytest.raises(SystemExit) as e:  # no --resume: refused before a single request
        sr.main(args)
    assert e.value.code == 2 and len(fake.calls) == calls
    assert {p.name: p.read_text() for p in out.glob("*.json") if p.name != "_run.json"} == before
    # a final error (the model's own failure) is a result too: refused
    first = out / f"{ORDER[0].spec.id}.json"
    first.write_text(json.dumps(fake_rec(ORDER[0], status="error", error="hosted agent empty reply, cut off (length)", stop="llm_error")))
    for other in ORDER[1:3]:
        (out / f"{other.spec.id}.json").unlink()
    with pytest.raises(SystemExit):
        sr.main(args)
    assert json.loads(first.read_text())["status"] == "error" and len(fake.calls) == calls
    # an infrastructure error is not a result: a relaunch may replace it, and the old file is kept in attempts
    first.write_text(json.dumps(fake_rec(ORDER[0], status="error", error="hosted agent rate limit: RateLimitError", stop="llm_error")))
    assert sr.main(args) == 0
    rec = json.loads(first.read_text())
    assert rec["status"] == "ok" and rec["attempts"][0]["error"] == "hosted agent rate limit: RateLimitError"
    # --overwrite replaces an ok episode on purpose; the old one is kept in attempts
    assert sr.main([*args, "--overwrite"]) == 0
    assert json.loads(first.read_text())["attempts"][-1]["status"] == "ok"


def test_resume_never_overwrites_a_mismatching_ok_file_unless_told_and_retry_errors_does_not_touch_ok_files(tmp_path, monkeypatch):
    patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()))
    out = tmp_path / "scored" / "qwen9b-local"
    out.mkdir(parents=True)
    ep = ORDER[0]
    (out / f"{ep.spec.id}.json").write_text(json.dumps(fake_rec(ep, block="agent_hosted_other")))  # an ok episode of another agent block: not "done", not replaceable
    args = ["--caller", "qwen9b-local", "--out", str(out), "--limit", "2", "--cap-credits", "1", "--resume"]
    with pytest.raises(SystemExit):
        sr.main(args)
    with pytest.raises(SystemExit):
        sr.main([*args, "--retry-errors"])  # --retry-errors is about final errors only
    assert sr.main([*args, "--overwrite"]) == 0
    assert json.loads((out / f"{ep.spec.id}.json").read_text())["agent_block"] == BLOCK


def test_the_run_stops_after_five_infrastructure_errors_in_a_row_and_a_good_episode_resets_the_count(tmp_path, monkeypatch, capsys):
    class DeadServer:
        def __init__(self, cfg=None):
            pass

        def chat(self, messages, *, seed):
            raise LLMError("local agent unreachable: ConnectError")

    classes = patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()), clients={"karen.callers.LocalCaller": DeadServer})
    out = tmp_path / "scored" / "qwen9b-local"
    assert sr.main(["--caller", "qwen9b-local", "--out", str(out), "--limit", "20", "--cap-credits", "1"]) == 1
    assert len([p for p in out.glob("*.json") if p.name != "_run.json"]) == sr.MAX_INFRA_ERRORS == 5  # the sixth spec was not tried
    assert "stopping" in capsys.readouterr().out
    # the files are retryable errors: --resume plays them again once the server is back
    classes["karen.callers.LocalCaller"] = LocalFake
    assert sr.main(["--caller", "qwen9b-local", "--out", str(out), "--limit", "5", "--cap-credits", "1", "--resume"]) == 0
    assert all(json.loads(p.read_text())["status"] == "ok" for p in out.glob("*.json") if p.name != "_run.json")


def test_a_marker_only_first_reply_is_a_final_error_and_the_end_type_is_recorded(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    rec = sr.play(ep, cfg, "qwen9b-local", a, FakeClient("[end_call]"), "m", "s")
    assert (rec["status"], rec["stop_reason"]) == ("error", "caller_error") and "before saying anything" in rec["error"]
    assert rec["caller"]["end_type"] == "lookalike" and rec["final_error"] is True and rec["agent_requests"] == 0  # nothing was sent to the hosted agent


def test_a_lookalike_marker_after_words_ends_the_episode_like_the_exact_one(tmp_path):
    ep = ORDER[0]
    cfg = CFGS[ep.spec.config_id]
    a, _, _, _ = paced(tmp_path, min_interval=0)
    rec = sr.play(ep, cfg, "qwen9b-local", a, FakeClient("Hello, I need help.", "Okay thanks anyway. [end_call]"), "m", "s")
    assert rec["status"] == "ok" and rec["stop_reason"] == "caller_ended" and rec["caller"]["end_type"] == "lookalike"
    assert [t["text"] for t in rec["episode"]["turns"] if t["role"] == "caller"] == ["Hello, I need help.", "Okay thanks anyway."]  # no marker text in the call


def test_a_marker_on_the_last_allowed_turn_is_not_a_runaway():
    recs = summary_records()
    recs[0]["stop_reason"], recs[0]["caller"]["end_type"] = "max_caller_turns", "exact"  # said goodbye with the marker on turn 8: the loop ran out first
    recs[1]["stop_reason"], recs[1]["caller"]["end_type"] = "max_caller_turns", None  # never ended it
    assert sr.summarize("qwen9b-local", recs, ORDER[:4])["counts"]["runaway"] == 1


# --- the caller kinds come from models.yaml (S-12 adds Karen as a block, not as an edit of score_run.py) -----------------------------


def test_kinds_come_from_the_blocks_that_have_a_score_kind_and_a_duplicate_is_refused():
    blocks = {"a": {"score_kind": "x"}, "b": {"port": 1}, "c": "text", "d": {"score_kind": "y"}}
    assert sr.kinds_from_models(blocks) == {"x": "a", "y": "d"}
    with pytest.raises(ValueError, match="'x' is on both 'a' and 'e'"):
        sr.kinds_from_models({**blocks, "e": {"score_kind": "x"}})


def test_the_two_baselines_are_blocks_whose_dotted_paths_name_the_clients_that_used_to_be_written_in_main():
    models = load_models()
    assert sr.kinds_from_models(models) == sr.KINDS == {"qwen9b-local": "caller_local", "mimesis-local": "caller_local_mimesis", "karen_run1": "caller_lora", "karen_run2": "caller_lora2", "karen_plan": "caller_lora_plan", "karen_s20d": "caller_lora_s20d", "karen_s20e": "caller_lora_s20e", "karen_s23g": "caller_lora_s23g", "karen_s24h": "caller_lora_s24h"}
    for kind, name in ((k, sr.KINDS[k]) for k in BASELINE_KINDS):
        b = models[name]
        assert sr.import_class(b["caller_class"]) is ModelCaller and b["serve_target"] in ("caller", "mimesis")
        assert b["score_kind"] == kind
    assert sr.import_class(models["caller_local"]["client_class"]).__name__ == "LocalCaller" and models["caller_local"]["thinking"] is False
    assert sr.import_class(models["caller_local_mimesis"]["client_class"]) is MimesisClient and models["caller_local_mimesis"]["thinking"] is True


def test_import_class_takes_a_dotted_path_and_says_why_it_cannot():
    assert sr.import_class("karen.callers.ModelCaller") is ModelCaller
    for bad, why in (("ModelCaller", "not a dotted path"), ("karen.no_such_module.X", "cannot import"), ("karen.callers.NoSuchClass", "cannot import"), ("", "not a dotted path")):
        with pytest.raises(ValueError, match=why):
            sr.import_class(bad)


def fake_karen(monkeypatch, caller_class=True, **block):
    """A caller that exists only as a models.yaml block plus two classes reachable by a dotted path (stands in for Karen's block and
    karen.karen_format.KarenPromptCaller, which lives on another branch). Returns what the classes were built with."""
    seen = {"clients": [], "callers": []}

    class FakeKarenClient:
        def __init__(self, cfg=None):
            self.cfg, self.calls = cfg, []  # `calls`: this client keeps private thoughts, like MimesisClient
            seen["clients"].append(self)

        def chat(self, messages, *, seed):
            first = not any(m["role"] == "assistant" for m in messages)
            text = "Hi, I have a question about my account." if first else f"Thanks, bye. {END_CALL}"
            self.calls.append({"thought": "plan", "reply": text, "finish": "stop", "think_closed": True, "no_think": False, "completion_tokens": 9, "seconds": 0.0})
            return Reply(text, (), "stop", 100, 9, "fake-karen")

    class FakeKarenCaller(ModelCaller):
        def __init__(self, client, brief, cfg, today, kind):
            super().__init__(client, brief, cfg, today, kind)
            seen["callers"].append((client, kind))

    mod = types.ModuleType("fake_karen_mod")
    mod.FakeKarenClient, mod.FakeKarenCaller = FakeKarenClient, FakeKarenCaller
    monkeypatch.setitem(sys.modules, "fake_karen_mod", mod)
    block = {"port": 8499, "gguf": "/models/karen.Q4_K_M.gguf", "sha256": "ab" * 32, "temperature": 0.7, "top_p": 0.9, "max_tokens": 90, "timeout_s": 77,
             "thinking": False, "score_kind": "karen-local", "serve_target": "caller_local_karen", "client_class": "fake_karen_mod.FakeKarenClient",
             **({"caller_class": "fake_karen_mod.FakeKarenCaller"} if caller_class else {}), **block}
    models = {**load_models(), "caller_local_karen": block}
    monkeypatch.setattr(sr, "load_models", lambda: models)
    return seen, block


def test_a_new_caller_is_a_models_yaml_block_and_is_played_and_reported_without_editing_score_run(tmp_path, monkeypatch, capsys):
    clean_git(monkeypatch)
    seen, block = fake_karen(monkeypatch)
    patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()))
    root = tmp_path / "scored"
    for kind in ("qwen9b-local", "karen-local"):
        assert sr.main(["--caller", kind, "--out", str(root / kind), "--limit", "2", "--cap-credits", "1"]) == 0
    recs = [json.loads(p.read_text()) for p in sorted((root / "karen-local").glob("*.json")) if not p.name.startswith("_")]
    assert len(recs) == 2 and all(r["status"] == "ok" for r in recs)
    assert len(seen["clients"]) == 2 and all(c.cfg is block for c in seen["clients"])  # one client per episode, built from the block
    assert [k for _, k in seen["callers"]] == ["karen-local"] * 2 and [c for c, _ in seen["callers"]] == seen["clients"]  # caller_class(client, ..., kind)
    r = recs[0]["caller"]
    assert (r["kind"], r["model"], r["gguf_sha256"]) == ("karen-local", "karen.Q4_K_M.gguf", "ab" * 32) and r["end_type"] == "exact"
    assert (r["client_class"], r["caller_class"]) == ("fake_karen_mod.FakeKarenClient", "fake_karen_mod.FakeKarenCaller")  # the dotted paths, as models.yaml has them
    assert r["thoughts"] and r["thoughts"][0]["thought"] == "plan"  # a client with `calls` has its thoughts saved apart from the transcript
    out = sr.report(root, tmp_path / "results")
    text = capsys.readouterr().out
    assert (tmp_path / "results" / "baseline_karen-local.json").exists() and "thinking" in out["karen-local"] and "thinking" not in out["qwen9b-local"]
    assert out["karen-local"]["caller"]["caller_class"] == "fake_karen_mod.FakeKarenCaller" and out["qwen9b-local"]["caller"]["caller_class"] == "karen.callers.ModelCaller"
    assert "SAME CONDITIONS, qwen9b-local vs karen-local" in text and "FISHER EXACT, planted: qwen9b-local" in text
    assert "NO: other run was played with caller class fake_karen_mod.FakeKarenCaller" in text  # a caller class other than ModelCaller is flagged in the report...
    assert len(fingerprint.mismatches(out["qwen9b-local"], out["karen-local"])) == 1
    assert fingerprint.mismatches(out["qwen9b-local"], out["karen-local"], allow_caller_classes=("fake_karen_mod.FakeKarenCaller",)) == []  # ...unless allowed by name


def test_the_caller_class_defaults_to_model_caller_and_both_classes_are_imported_before_anything_runs(tmp_path, monkeypatch):
    seen, block = fake_karen(monkeypatch, caller_class=False)
    patch_main(monkeypatch, tmp_path, FakeChat(default=hosted_reply()))
    asked, real = [], sr.import_class
    monkeypatch.setattr(sr, "import_class", lambda path: (asked.append(path), real(path))[1])
    assert sr.main(["--caller", "karen-local", "--out", str(tmp_path / "k"), "--limit", "1", "--cap-credits", "1"]) == 0
    assert asked == ["fake_karen_mod.FakeKarenClient", "karen.callers.ModelCaller"] and seen["callers"] == []  # the fake caller class was not used


def test_a_caller_that_is_not_in_models_yaml_or_has_a_bad_dotted_path_stops_before_the_servers_are_asked(tmp_path, monkeypatch, capsys):
    fake_karen(monkeypatch, client_class="karen.karen_format.NoSuchClient")
    called = []
    monkeypatch.setattr(sr, "_up", lambda port: called.append(port) or True)
    with pytest.raises(SystemExit):
        sr.main(["--caller", "nonesuch", "--out", str(tmp_path / "x")])
    assert "invalid choice" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        sr.main(["--caller", "karen-local", "--out", str(tmp_path / "x")])
    err = capsys.readouterr().err
    assert "caller_local_karen" in err and "cannot import 'karen.karen_format.NoSuchClient'" in err and called == []


def test_the_health_message_names_the_serve_target_of_the_block(tmp_path, monkeypatch, capsys):
    fake_karen(monkeypatch)
    monkeypatch.setattr(sr, "_up", lambda port: False)
    for kind, target in (("karen-local", "caller_local_karen"), ("mimesis-local", "mimesis"), ("qwen9b-local", "caller")):
        with pytest.raises(SystemExit):
            sr.main(["--caller", kind, "--out", str(tmp_path / kind)])
        assert f"tools/serve.sh start {target}" in capsys.readouterr().err


def test_serve_sh_serves_any_models_yaml_block_by_its_name_and_refuses_other_names():
    sh = str(ROOT / "tools" / "serve.sh")
    ok = subprocess.run(["bash", sh, "status", "caller_local"], capture_output=True, text=True, timeout=30)
    assert ok.returncode == 0 and "port: 8412" in ok.stdout
    bad = subprocess.run(["bash", sh, "status", "no_such_block"], capture_output=True, text=True, timeout=30)
    assert bad.returncode == 2 and "usage" in bad.stdout
