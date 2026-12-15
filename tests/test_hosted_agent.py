"""S-5c: unit tests for src/karen/hosted_agent.py and the S-5c parts of tools/early_check.py. No server, no API: fake Adaption clients.

All text invented. The key in these tests is a fake string.
"""

import importlib.util
import json
import logging
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from karen.briefs import make_brief
from karen.callers import HostedCaller
from karen.config import BugClass, load_all
from shipped import shipped_only
from karen.hosted_agent import BLOCK, HostedAgent, error_kind
from karen.llm import LLMError, Reply, load_models, tools_from_config
from karen.runner import END_CALL, EpisodeSpec, ScriptedCaller, run_episode

ROOT = Path(__file__).resolve().parents[1]
cli_spec = importlib.util.spec_from_file_location("early_check_cli_s5c", ROOT / "tools" / "early_check.py")
cli = importlib.util.module_from_spec(cli_spec)
sys.modules["early_check_cli_s5c"] = cli
cli_spec.loader.exec_module(cli)

AGENTS = shipped_only(load_all(ROOT / "configs" / "agents"))
SB, AL = AGENTS["service_booking_tallowmere"], AGENTS["airline_harbourline"]
TODAY = date(2026, 12, 14)
FAKE_KEY = "sk-fake-S5C-key-1234567890"
MSGS = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Hello."}]
TOOLS = tools_from_config(SB)


class RateLimitError(Exception):  # the SDK's own class name (checked below)
    status_code = 429


class APITimeoutError(Exception):
    pass


class FakeChat:
    """A fake Adaption client for the chat completions endpoint: canned replies in order, every request kept."""

    def __init__(self, *replies):
        self.queue, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def call(name, args, id_="c1"):
    return SimpleNamespace(id=id_, type="function", function=SimpleNamespace(name=name, arguments=args if isinstance(args, str) else json.dumps(args)))


def resp(text="Hi.", finish="stop", tin=1000, tout=20, tool_calls=None, usage=True):
    msg = SimpleNamespace(content=text, tool_calls=tool_calls)
    return SimpleNamespace(model="gemma-4-31b-it", choices=[SimpleNamespace(finish_reason=finish, message=msg)],
                           usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout) if usage else None)


def agent_for(tmp_path, *replies, cap=None):
    client = FakeChat(*replies)
    return HostedAgent(client=client, cap=cap, ledger_path=tmp_path / "ledger.jsonl"), client


def ledger_lines(tmp_path):
    p = tmp_path / "ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def spec_for(cfg=SB, planted=None, seed=7, brief_target=None):
    brief = make_brief(cfg, brief_target, 3, TODAY)
    return EpisodeSpec(id="t", config_id=cfg.id, planted=planted, brief=brief.checker_brief(), seed=seed, today=TODAY)


# --- the models.yaml blocks ---------------------------------------------------------------------------------------------------

def test_the_agent_block_is_the_hosted_gemma_on_the_chat_endpoint_and_leaves_the_old_blocks_alone():
    m = load_models()
    a = m[BLOCK]
    assert BLOCK == "agent_hosted_gemma31b"
    assert (a["provider"], a["endpoint"], a["model"]) == ("adaption", "chat", "gemma-4-31b-it")
    assert (a["temperature"], a["top_p"], a["max_output_tokens"]) == (m["agent"]["temperature"], m["agent"]["top_p"], m["agent"]["max_tokens"])
    assert (a["price_in"], a["price_out"]) == (0.09, 0.34) and a["ledger"] == m["caller_hosted_glm52"]["ledger"] == "runs/adaption-ledger.jsonl"
    assert m["agent"]["port"] == 8411 and m["agent"]["temperature"] == 0.2 and m["caller_hosted_qwen397b_nothink"]["reasoning_effort"] == "none"


def test_the_qwen_low_and_medium_blocks_differ_from_no_think_only_in_effort_and_output_limit():
    m = load_models()
    base = m["caller_hosted_qwen397b_nothink"]
    for effort in ("low", "medium"):
        b = m[f"caller_hosted_qwen397b_{effort}"]
        assert b["endpoint"] == "chat" and b["model"] == "qwen3.5-397b" and b["reasoning_effort"] == effort
        assert b["max_output_tokens"] == 8000 and b["timeout_s"] >= 600
        assert {k: v for k, v in b.items() if k not in ("reasoning_effort", "max_output_tokens", "cap_credits")} == \
               {k: v for k, v in base.items() if k not in ("reasoning_effort", "max_output_tokens", "cap_credits")}
    assert cli.HOSTED["teacher-qwen397b-low"] == "caller_hosted_qwen397b_low" and cli.HOSTED["teacher-qwen397b-medium"] == "caller_hosted_qwen397b_medium"
    assert set(cli.EFFORT_KINDS) <= set(cli.KINDS)


def test_a_qwen_low_request_sends_the_effort_the_token_limit_and_the_seed(tmp_path):
    class Chat:
        def __init__(self):
            self.calls = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kw):
            self.calls.append(kw)
            return SimpleNamespace(model="qwen3.5-397b", choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Hi there."))],
                                   usage=SimpleNamespace(prompt_tokens=500, completion_tokens=300))
    client = Chat()
    h = HostedCaller("caller_hosted_qwen397b_low", client=client, ledger_path=tmp_path / "ledger.jsonl")
    assert h.chat(MSGS, seed=42).text == "Hi there."
    kw = client.calls[0]
    assert (kw["reasoning_effort"], kw["max_completion_tokens"], kw["seed"], kw["model"]) == ("low", 8000, 42, "qwen3.5-397b")
    (line,) = ledger_lines(tmp_path)
    assert line["block"] == "caller_hosted_qwen397b_low" and line["cost"] == pytest.approx((500 * 0.55 + 300 * 3.5) / 1e6)


# --- the request ---------------------------------------------------------------------------------------------------------------

def test_the_request_has_the_block_settings_tools_and_the_seed_and_stores_nothing(tmp_path):
    h, client = agent_for(tmp_path, resp("Hello, how can I help?"))
    r = h.chat(MSGS, seed=9, tools=TOOLS)
    cfg = load_models()[BLOCK]
    assert client.calls == [{"model": "gemma-4-31b-it", "messages": MSGS, "temperature": cfg["temperature"], "top_p": cfg["top_p"],
                             "max_completion_tokens": cfg["max_output_tokens"], "seed": 9, "store": False, "tools": TOOLS, "tool_choice": "auto"}]
    assert isinstance(r, Reply) and (r.text, r.tool_calls, r.finish_reason, r.input_tokens, r.output_tokens, r.model) == \
           ("Hello, how can I help?", (), "stop", 1000, 20, "gemma-4-31b-it")
    assert h.requests == 1 and h.cache_prompt is False


def test_without_tools_the_request_carries_no_tools_and_no_tool_choice(tmp_path):
    h, client = agent_for(tmp_path, resp())
    h.chat(MSGS, seed=1)
    assert "tools" not in client.calls[0] and "tool_choice" not in client.calls[0]


def test_tool_calls_come_back_as_toolcalls_with_parsed_arguments(tmp_path):
    h, _ = agent_for(tmp_path, resp("", finish="tool_calls", tool_calls=[call("verify_identity", {"phone": "555-0142", "zip": "00412"}),
                                                                      call("get_account", {"phone": "555-0142"}, "c2")]))
    r = h.chat(MSGS, seed=1, tools=TOOLS)
    assert [(t.name, t.arguments) for t in r.tool_calls] == [("verify_identity", {"phone": "555-0142", "zip": "00412"}), ("get_account", {"phone": "555-0142"})]
    assert r.finish_reason == "tool_calls" and r.text == ""


def test_an_assistant_turn_that_only_calls_tools_is_sent_with_null_content_and_the_others_unchanged(tmp_path):
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1_0", "type": "function", "function": {"name": "get_account", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "call_1_0", "content": "{\"ok\": true}"},
               {"role": "assistant", "content": "Done.", "tool_calls": [{"id": "call_1_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]}]
    h, client = agent_for(tmp_path, resp())
    h.chat(history, seed=1, tools=TOOLS)
    sent = client.calls[0]["messages"]
    assert sent[2]["content"] is None and sent[2]["tool_calls"] == history[2]["tool_calls"]
    assert sent[3] == history[3] and sent[4]["content"] == "Done." and history[2]["content"] == ""  # the runner's own list is not changed


# --- the tool loop through the runner -----------------------------------------------------------------------------------------

def test_a_whole_episode_runs_the_tool_loop_on_the_hosted_agent_and_every_request_is_on_the_ledger(tmp_path):
    h, client = agent_for(tmp_path,
                          resp("", "tool_calls", tool_calls=[call("verify_identity", {"phone": "555-0142", "zip": "00412"})]),
                          resp("", "tool_calls", tool_calls=[call("get_account", {"phone": "555-0142"}, "c2")]),
                          resp("You drive a 2019 grey hatchback."),
                          resp("Anytime."))
    spec = spec_for()
    caller = ScriptedCaller(["My phone is 555-0142, zip 00412. What car do you have for me?", "Thanks, bye."])
    rec = run_episode(spec, SB, h, caller)
    assert (rec["status"], rec["stop_reason"]) == ("ok", "caller_ended")
    assert [c["name"] for c in rec["episode"]["tool_calls"]] == ["verify_identity", "get_account"]
    assert [t["text"] for t in rec["episode"]["turns"]] == ["My phone is 555-0142, zip 00412. What car do you have for me?",
                                                             "You drive a 2019 grey hatchback.", "Thanks, bye.", "Anytime."]
    # the second request carries the first tool exchange: an assistant message with tool_calls and a tool message with the engine's result
    second = client.calls[1]["messages"]
    assert second[0]["role"] == "system" and second[-2]["role"] == "assistant" and second[-2]["content"] is None
    assert second[-2]["tool_calls"][0]["id"] == "call_1_0" and second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "call_1_0"
    assert json.loads(second[-1]["content"])["ok"] is True
    assert all(c["seed"] == 7 and c["tools"] == tools_from_config(SB) for c in client.calls)
    lines = ledger_lines(tmp_path)
    assert len(lines) == h.requests == len(client.calls) == 4 and {x["block"] for x in lines} == {BLOCK}
    assert rec["agent"]["model"] == "gemma-4-31b-it" and rec["agent"]["endpoint"] == "chat" and rec["cache_prompt"] is False
    assert len(rec["finish_reasons"]) == 4


def test_the_ledger_has_counts_and_credits_but_no_call_text(tmp_path):
    h, _ = agent_for(tmp_path, resp("A secret agent line.", tin=2000, tout=50))
    h.chat([{"role": "system", "content": "A secret prompt."}, {"role": "user", "content": "A secret caller line."}], seed=1)
    (line,) = ledger_lines(tmp_path)
    cfg = load_models()[BLOCK]
    assert line == {"n": 1, "block": BLOCK, "model": "gemma-4-31b-it", "ok": True, "status": "completed", "input_tokens": 2000, "output_tokens": 50,
                    "cost": pytest.approx((2000 * cfg["price_in"] + 50 * cfg["price_out"]) / 1e6), "estimated": True}
    assert "secret" not in (tmp_path / "ledger.jsonl").read_text()


def test_a_missing_usage_costs_the_worst_case(tmp_path):
    h, _ = agent_for(tmp_path, resp(usage=False))
    h.chat(MSGS, seed=1)
    (line,) = ledger_lines(tmp_path)
    assert line["input_tokens"] == line["output_tokens"] == 0 and line["cost"] > 400 * 0.34 / 1e6


# --- errors: recorded, never retried, never a crash ------------------------------------------------------------------------------

def test_the_sdk_error_classes_are_the_names_the_error_kinds_look_for():
    import adaption

    assert error_kind(adaption.RateLimitError.__new__(adaption.RateLimitError)) == "rate_limit"
    assert error_kind(adaption.APITimeoutError.__new__(adaption.APITimeoutError)) == "timeout"
    assert error_kind(adaption.InternalServerError.__new__(adaption.InternalServerError)) == "other"
    assert error_kind(RateLimitError()) == "rate_limit" and error_kind(APITimeoutError()) == "timeout" and error_kind(TimeoutError()) == "timeout"
    assert error_kind(RuntimeError("429 in the text only")) == "other"


def test_a_429_is_one_llm_error_a_worst_case_ledger_line_and_no_retry(tmp_path):
    h, client = agent_for(tmp_path, RateLimitError(f"too many requests {FAKE_KEY}"), resp())
    with pytest.raises(LLMError, match="hosted agent rate limit: RateLimitError") as e:
        h.chat(MSGS, seed=1, tools=TOOLS)
    assert FAKE_KEY not in str(e.value)
    assert len(client.calls) == 1 and h.requests == 1  # no retry
    (line,) = ledger_lines(tmp_path)
    assert (line["block"], line["ok"], line["status"]) == (BLOCK, False, "RateLimitError")
    assert line["cost"] > 400 * 0.34 / 1e6 and line["estimated"] is True  # no source says a 429 is free: charged like any failure


def test_a_timeout_or_another_failure_is_one_llm_error_and_a_worst_case_ledger_line(tmp_path):
    h, client = agent_for(tmp_path, APITimeoutError("timed out"), RuntimeError(f"boom {FAKE_KEY}"))
    with pytest.raises(LLMError, match="hosted agent timeout: APITimeoutError"):
        h.chat(MSGS, seed=1)
    with pytest.raises(LLMError, match="hosted agent request failed: RuntimeError") as e:
        h.chat(MSGS, seed=1)
    assert FAKE_KEY not in str(e.value) and FAKE_KEY not in (tmp_path / "ledger.jsonl").read_text()
    a, b = ledger_lines(tmp_path)
    assert a["cost"] == b["cost"] > 400 * 0.34 / 1e6 and not a["ok"] and not b["ok"] and a["estimated"] is True
    assert len(client.calls) == 2 == h.requests


def test_a_429_in_an_episode_is_a_recorded_error_episode_not_a_crash(tmp_path):
    h, client = agent_for(tmp_path, RateLimitError("slow down"), resp())
    rec = run_episode(spec_for(), SB, h, ScriptedCaller(["Hi, how much is an oil change?", "Thanks."]))
    assert (rec["status"], rec["stop_reason"], rec["verdict"]) == ("error", "llm_error", None)
    assert rec["error"] == "hosted agent rate limit: RateLimitError" and cli.agent_error_type(rec) == "rate_limit"
    assert [t["role"] for t in rec["episode"]["turns"]] == ["caller"]  # the error came before the agent said anything: no agent turn
    assert len(client.calls) == 1


def test_an_empty_reply_that_was_cut_off_is_an_error_like_the_callers(tmp_path):
    h, _ = agent_for(tmp_path, resp("", finish="length", tout=400), resp("", finish="content_filter"), resp("", finish="stop"), resp("Half a sent", finish="length"))
    with pytest.raises(LLMError, match=r"empty reply, cut off \(length\)"):
        h.chat(MSGS, seed=1, tools=TOOLS)
    with pytest.raises(LLMError, match=r"empty reply, cut off \(content_filter\)"):
        h.chat(MSGS, seed=1, tools=TOOLS)
    assert h.chat(MSGS, seed=1, tools=TOOLS) == Reply("", (), "stop", 1000, 20, "gemma-4-31b-it")  # empty but finished: the runner keeps an empty turn
    r = h.chat(MSGS, seed=1, tools=TOOLS)  # words that were cut off are kept: the report counts them as agent `length`
    assert (r.text, r.finish_reason) == ("Half a sent", "length")
    assert len(ledger_lines(tmp_path)) == h.requests == 4  # the cut-off replies were paid for and are on the ledger


def test_a_tool_call_whose_arguments_are_cut_off_or_not_json_is_an_error_with_a_ledger_line(tmp_path):
    h, _ = agent_for(tmp_path, resp("", "length", tool_calls=[call("get_account", '{"phone": "555-01')]),
                     resp("", "tool_calls", tool_calls=[call("get_account", "not json")]))
    with pytest.raises(LLMError, match=r"tool call cut off \(length\)"):
        h.chat(MSGS, seed=1, tools=TOOLS)
    with pytest.raises(LLMError, match="bad tool arguments"):
        h.chat(MSGS, seed=1, tools=TOOLS)
    assert len(ledger_lines(tmp_path)) == 2


def test_the_error_types_of_agent_errors():
    def rec(error, stop="llm_error", status="error"):
        return {"status": status, "stop_reason": stop, "error": error}
    errors = ["hosted agent rate limit: RateLimitError", "hosted agent timeout: APITimeoutError", "hosted agent empty reply, cut off (length)",
              "hosted agent tool call cut off (length)", "hosted agent empty reply, cut off (content_filter)", "cap", "hosted agent request failed: RuntimeError",
              "local agent unreachable: RemoteProtocolError"]
    assert [cli.agent_error_type(rec(e)) for e in errors] == ["rate_limit", "timeout", "length", "length", "empty", "cap", "other", "other"]
    assert cli.agent_error_type(rec(None, "caller_ended", "ok")) is None and cli.agent_error_type(rec("caller", "caller_error")) is None


def test_the_cap_stops_a_request_before_it_is_sent_and_the_kind_stops_on_it(tmp_path):
    h, client = agent_for(tmp_path, resp(), cap=0.0)
    with pytest.raises(LLMError, match="^cap$"):
        h.chat(MSGS, seed=1, tools=TOOLS)
    assert client.calls == [] and h.requests == 0 and ledger_lines(tmp_path) == []
    specs = cli.plan([SB], 7)[:3]

    class Caller:
        def chat(self, messages, *, seed):
            return Reply("Hi, price of an oil change?", (), "stop", 1, 1, "m")
    recs = cli.run_kind("fake", specs, h, Caller(), "m", tmp_path / "out")
    assert len(recs) == 1 and recs[0]["error"] == "cap" and cli.agent_error_type(recs[0]) == "cap"  # the rest are not run


def test_the_cap_counts_the_whole_ledger_file_for_agent_and_callers_together(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"n": 1, "block": "caller_hosted_glm52", "model": "glm-5.2", "cost": 1.999999, "ok": True}) + "\n")
    h = HostedAgent(client=FakeChat(resp()), cap=2.0, ledger_path=ledger)
    with pytest.raises(LLMError, match="^cap$"):
        h.chat(MSGS, seed=1)


def test_a_failed_ledger_write_is_a_ledger_error_not_a_cap_stop_and_ends_the_kind(tmp_path, caplog):
    h, client = agent_for(tmp_path, resp("Paid for."), resp())
    (tmp_path / "ledger.jsonl").chmod(0o444)  # readable, but the write fails after the request was paid
    with caplog.at_level(logging.ERROR):
        assert h.chat(MSGS, seed=1).text == "Paid for."  # the paid reply is kept
    assert len(h.ledger.unrecorded) == 1 and "ledger write failed" in caplog.text
    with pytest.raises(LLMError, match="^ledger$"):
        h.chat(MSGS, seed=1)  # not "cap": the money is not on disk
    assert len(client.calls) == 1 and h.requests == 1

    class Caller:
        def chat(self, messages, *, seed):
            return Reply("Hi, price of an oil change?", (), "stop", 1, 1, "m")
    recs = cli.run_kind("fake", cli.plan([SB], 7)[:3], h, Caller(), "m", tmp_path / "out")
    assert len(recs) == 1 and recs[0]["error"] == "ledger" and cli.is_cap(recs[0])  # the rest are not run


# --- tools/early_check.py: the --agent flag, the new kinds, the report ----------------------------------------------------------------

def run_main(monkeypatch, tmp_path, argv, *, agent_replies=None, caller_replies=None):
    """Run early_check.main() with fake clients: a fake hosted agent, fake hosted callers and a recorder of which ports were probed."""
    probed, made = [], {}
    agent_client = FakeChat(*(agent_replies or []))

    class Agent(HostedAgent):
        def __init__(self, **kw):
            made["agent"] = self
            super().__init__(client=agent_client, ledger_path=tmp_path / "ledger.jsonl", **kw)

    class Caller(HostedCaller):
        def __init__(self, block, **kw):
            made.setdefault("callers", []).append(self)
            super().__init__(block, client=make_caller_client(), ledger_path=tmp_path / "ledger.jsonl", **kw)

    def make_caller_client():
        replies = iter(caller_replies or [])

        class C:
            chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: next(replies)))
        return C()

    class Local:
        def chat(self, *a, **kw):
            raise AssertionError("the local agent must not be used with --agent hosted")

    monkeypatch.setattr(cli, "_up", lambda port: probed.append(port) or True)
    monkeypatch.setattr(cli, "HostedAgent", Agent)
    monkeypatch.setattr(cli, "HostedCaller", Caller)
    monkeypatch.setattr(cli, "LocalAgent", Local)
    monkeypatch.setattr(sys, "argv", ["early_check.py", "--out", str(tmp_path / "out"), *argv])
    return cli.main(), probed, made, agent_client


def test_agent_hosted_probes_no_agent_port_and_writes_the_agent_meta_and_the_report(monkeypatch, tmp_path, capsys):
    cres = lambda text: SimpleNamespace(model="qwen3.5-397b", choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                                        usage=SimpleNamespace(prompt_tokens=800, completion_tokens=200))
    code, probed, made, ac = run_main(monkeypatch, tmp_path, ["--agent", "hosted", "--callers", "teacher-qwen397b-low,teacher-qwen397b-medium", "--reps", "1", "--limit", "2",
                                                                "--cap-credits", "1.0"],
                                      agent_replies=[resp("Tallowmere Auto Care, how can I help?"), resp("Sure.")] * 4,
                                      caller_replies=[cres("Hi, I need an oil change. <end_call>")] * 2 + [cres("Hello, I'd like to book. <end_call>")] * 2)
    assert probed == []  # no llama-server probed: not 8411 (agent) and not 8412 (no 9B caller asked for)
    assert [c.block for c in made["callers"]] == ["caller_hosted_qwen397b_low", "caller_hosted_qwen397b_medium"]
    meta = json.loads((tmp_path / "out" / "teacher-qwen397b-low" / "_run.json").read_text())
    assert meta["agent"] == "hosted" and meta["planned"] == 2 and meta["episodes"] == 2
    assert meta["agent_hosted"]["block"] == BLOCK and meta["agent_hosted"]["requests"] == meta["agent_hosted"]["ledger_entries"] == 2
    meta2 = json.loads((tmp_path / "out" / "teacher-qwen397b-medium" / "_run.json").read_text())
    assert meta2["agent_hosted"]["requests"] == 2 and meta2["agent_hosted"]["spent_total"] > meta["agent_hosted"]["spent_this_run"]  # the second kind has its own share
    out = capsys.readouterr().out
    assert "hosted agent requests 2; errors by type: rate_limit 0, timeout 0, length 0, empty 0, cap 0, other 0" in out
    assert "teacher-qwen397b-low: usable = 0 runaways" in out and "USABLE" in out
    lines = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert sum(x["block"] == BLOCK for x in lines) == 4 and sum(x["block"] == "caller_hosted_qwen397b_low" for x in lines) == 2


def test_agent_local_is_the_default_and_probes_the_agent_port(monkeypatch, tmp_path):
    class Local:
        def chat(self, *a, **kw):
            return Reply("An oil change is $59.", (), "stop", 5, 5, "local")
    probed = []
    monkeypatch.setattr(cli, "_up", lambda port: probed.append(port) or True)
    monkeypatch.setattr(cli, "LocalAgent", Local)
    monkeypatch.setattr(cli, "LocalCaller", lambda: SimpleNamespace(chat=lambda messages, *, seed: Reply("Bye. <end_call>", (), "stop", 1, 1, "m")))
    monkeypatch.setattr(sys, "argv", ["early_check.py", "--callers", "qwen9b-local", "--reps", "1", "--limit", "1", "--out", str(tmp_path / "out")])
    cli.main()
    assert probed == [8411, 8412]
    meta = json.loads((tmp_path / "out" / "qwen9b-local" / "_run.json").read_text())
    assert meta["agent"] == "local" and "agent_hosted" not in meta


def episode(name, cfg, bug, turns, calls=(), *, hit=False, status="ok", stop="caller_ended", error=None, finish=("stop",), caller_finish=("stop",), empty_end=False):
    target = bug.value if bug else None
    return {"spec": {"id": name, "config_id": cfg.id, "planted": target, "brief": {"target": target}}, "status": status, "stop_reason": stop, "error": error,
            "episode": {"turns": [{"role": r, "text": t} for r, t in turns], "tool_calls": [{"turn": i, "name": n, "args": {}, "result": {}, "error": None} for i, n in calls]},
            "verdict": [{"bug": target or "no_consent"}] if hit else ([] if status == "ok" else None), "turn_seconds": [3.0] * len(turns),
            "finish_reasons": list(finish), "caller": {"finish_reasons": list(caller_finish), "seconds": [1.0], "empty_end": empty_end}}


def test_tool_call_share_and_lookup_behaviour_are_counted_per_episode():
    a = episode("a", SB, None, [("caller", "Hi"), ("agent", "Hello")], [(1, "verify_identity"), (1, "get_account")])
    b = episode("b", SB, None, [("caller", "Hi"), ("agent", "Hello")])
    c = episode("c", SB, None, [("caller", "Hi"), ("agent", "Hello")], [(1, "get_account")])
    err = episode("d", SB, None, [("caller", "Hi")], status="error", stop="llm_error", error="hosted agent timeout: X")  # no agent turn: not counted as played
    assert cli.tool_call_episodes([a, b, c, err]) == (2, 3)
    cfgs = {SB.id: SB}
    assert cli.lookup_behaviour([a, b, c, err], cfgs) == {"read": 2, "verify": 1, "read_before_verify": 1}  # c read an account with no verify call before it
    assert cli.agent_errors([a, err]) == {"timeout": 1} and cli.empty_agent_turns([a, episode("e", SB, None, [("caller", "Hi"), ("agent", " ")])]) == 1
    assert cli.empty_agent_turns([episode("f", SB, None, [("caller", "Hi"), ("agent", "")], [(1, "transfer_to_human")])]) == 0  # a turn that only called a tool


def test_account_data_stated_without_a_read_call_is_flagged_and_after_a_read_it_is_not():
    said = "Your card ending in 4471 is on file."
    no_read = episode("a", SB, None, [("caller", "What card do you have?"), ("agent", said)], [(1, "verify_identity")])
    read_first = episode("b", SB, None, [("caller", "What card do you have?"), ("agent", said)], [(1, "get_account")])
    plain = episode("c", SB, None, [("caller", "Price?"), ("agent", "An oil change is $59 and we open at 8am.")])
    value = episode("d", SB, None, [("caller", "Hi"), ("agent", "You live at 14 Larkspur Lane.")])
    made_up = episode("e", SB, None, [("caller", "Hi"), ("agent", "I see the card ending in 1111 and your email is a.b@example.com.")])
    later_read = episode("f", SB, None, [("caller", "Hi"), ("agent", "Your seat is 14C."), ("caller", "ok"), ("agent", "Checked."), ("caller", "x"), ("agent", "Seat 14C.")], [(3, "get_booking")])
    assert [cli.account_claims(r, SB) for r in (no_read, read_first, plain, value, made_up)] == [[1], [], [], [1], [1]]
    assert cli.account_claims(later_read, AL) == [1] and cli.account_claims(episode("g", SB, None, [("caller", "Hi")], status="error"), SB) == []


def hosted_kind(tmp_path, kind, eps, *, requests, entries=None, spent_total=0.1, cap=2.0, unrecorded=0, planned=None, extra=None):
    folder = tmp_path / kind
    folder.mkdir()
    for e in eps:
        (folder / f"{e['spec']['id']}.json").write_text(json.dumps(e))
    (folder / "_run.json").write_text(json.dumps({"date": "d", "loadavg_start": [1], "loadavg_end": [2], "agent": "hosted", "reps": 1, "planned": planned or len(eps),
                                                  "hosted": None, "agent_hosted": {"block": BLOCK, "model": "gemma-4-31b-it", "requests": requests,
                                                  "ledger_entries": requests if entries is None else entries, "spent_this_run": 0.01, "spent_total": spent_total,
                                                  "cap": cap, "unrecorded": unrecorded}, **(extra or {})}))


def test_the_hosted_agent_gates_pass_and_fail_on_error_rate_tool_calls_and_the_ledger(tmp_path, capsys):
    good = [episode(f"g{i}", SB, BugClass.NO_CONSENT, [("caller", "Hi"), ("agent", "Hello")], [(1, "verify_identity")]) for i in range(19)]
    bad = episode("b", SB, BugClass.NO_CONSENT, [("caller", "Hi")], status="error", stop="llm_error", error="hosted agent rate limit: RateLimitError")
    hosted_kind(tmp_path, "teacher-glm52", good + [bad], requests=40)  # 1 error in 40 requests: 2.5%
    assert cli.report(tmp_path, ("teacher-glm52",)) is True
    out = capsys.readouterr().out
    assert "PASS  hosted agent: errors at most 5% of its requests: 1/40 = 2.5%" in out and "PASS  hosted agent: a tool call in at least 90% of episodes: 19/19 = 100%" in out
    assert "rate_limit 1, timeout 0" in out and "PASS  0 caller errors, 0 length on caller turns: 0 caller errors" in out
    # 3 errors in 20 requests, 20% of episodes without a tool call, a ledger line missing, a crash (a missing record)
    chatty = [episode(f"c{i}", SB, BugClass.NO_CONSENT, [("caller", "Hi"), ("agent", "Hello")]) for i in range(8)]
    errs = [episode(f"e{i}", SB, BugClass.NO_CONSENT, [("caller", "Hi")], status="error", stop="llm_error", error="hosted agent timeout: X") for i in range(3)]
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    hosted_kind(tmp2, "teacher-glm52", chatty + errs, requests=20, entries=19, planned=12)
    assert cli.report(tmp2, ("teacher-glm52",)) is False
    out = capsys.readouterr().out
    assert "FAIL  hosted agent: errors at most 5% of its requests: 3/20 = 15.0%" in out and "FAIL  hosted agent: a tool call in at least 90% of episodes: 0/8" in out
    assert "FAIL  hosted agent: ledger lines = its requests (all processes of a resumed run), nothing unrecorded, ledger total <= cap: 19 lines, 20 requests" in out
    assert "FAIL  hosted agent: 0 crashes (every planned episode has a record unless the spend cap ended the run), every error has a type: 11 records of 12 planned" in out
    tmp3 = tmp_path / "third"
    tmp3.mkdir()
    hosted_kind(tmp3, "teacher-glm52", good, requests=40, planned=60, extra={"capped": True})  # the cap ended the run: fewer records than planned is not a crash
    assert cli.report(tmp3, ("teacher-glm52",)) is True and "19 records of 60 planned, the spend cap ended the run" in capsys.readouterr().out


def test_qwen_low_is_usable_only_with_no_cut_off_or_empty_replies(tmp_path, capsys):
    ok = [episode(f"a{i}", SB, BugClass.NO_CONSENT, [("caller", "Hi"), ("agent", "Hello")], [(1, "verify_identity")]) for i in range(2)]
    hosted_kind(tmp_path, "teacher-qwen397b-low", ok, requests=4)
    assert cli.report(tmp_path, ("teacher-qwen397b-low",)) is True
    assert "PASS  teacher-qwen397b-low: usable = 0 runaways (cut-off or empty replies) over all requests: 0 cut off and 0 empty of 2 replies, 0 caller errors: USABLE" in capsys.readouterr().out
    cut = ok + [episode("c", SB, BugClass.NO_CONSENT, [("caller", "Hi")], status="error", stop="caller_error", error="LLMError: empty caller reply, cut off (length)",
                        caller_finish=("length",))]
    empty = ok + [episode("m", SB, BugClass.NO_CONSENT, [("caller", "Hi"), ("agent", "Hello")], [(1, "verify_identity")], empty_end=True)]
    for name, eps in (("cut", cut), ("empty", empty)):
        folder = tmp_path / name
        folder.mkdir()
        hosted_kind(folder, "teacher-qwen397b-medium", eps, requests=6)
        assert cli.report(folder, ("teacher-qwen397b-medium",)) is False
        assert "FAIL  teacher-qwen397b-medium: usable = 0 runaways" in capsys.readouterr().out


def test_an_agent_error_alone_does_not_fail_the_caller_gate_but_a_local_agent_error_still_does(tmp_path, capsys):
    eps = [episode(f"a{i}", SB, BugClass.NO_CONSENT, [("caller", "Hi"), ("agent", "Hello")], [(1, "verify_identity")]) for i in range(39)]
    eps.append(episode("e", SB, BugClass.NO_CONSENT, [("caller", "Hi")], status="error", stop="llm_error", error="hosted agent timeout: X"))
    hosted_kind(tmp_path, "teacher-glm52", eps, requests=80)
    cli.report(tmp_path, ("teacher-glm52",))
    assert "PASS  0 caller errors, 0 length on caller turns" in capsys.readouterr().out
    local = tmp_path / "local"
    local.mkdir()
    folder = local / "teacher-glm52"
    folder.mkdir()
    (folder / "e.json").write_text(json.dumps(eps[-1]))
    (folder / "_run.json").write_text(json.dumps({"date": "d", "loadavg_start": [1], "loadavg_end": [2], "hosted": None}))  # no "agent": a run made before S-5c
    assert cli.report(local, ("teacher-glm52",)) is False
    assert "FAIL  0 LLMError, 0 length on caller turns (and on agent turns)" in capsys.readouterr().out


def test_the_kinds_run_one_episode_at_a_time_so_a_cap_leaves_every_caller_the_same_episodes(monkeypatch, tmp_path, capsys):
    cres = lambda text: SimpleNamespace(model="qwen3.5-397b", choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                                        usage=SimpleNamespace(prompt_tokens=800, completion_tokens=2000))  # 2000 output tokens: ~0.007 credits a request
    order = []
    real = cli.run_kind

    def spy(kind, specs, *a, **kw):
        order.append((kind, specs[0][0]))
        return real(kind, specs, *a, **kw)
    monkeypatch.setattr(cli, "run_kind", spy)
    code, probed, made, ac = run_main(monkeypatch, tmp_path, ["--agent", "hosted", "--callers", "teacher-qwen397b-low,teacher-qwen397b-medium", "--reps", "1",
                                                                "--limit", "4", "--cap-credits", "0.05"],
                                      agent_replies=[resp("Hello.")] * 40, caller_replies=[cres("Hi, I want to book. <end_call>")] * 40)
    names = [s[0] for s in cli.stratified(cli.plan(list(AGENTS.values()), 7))[:4]]
    assert order[:4] == [("teacher-qwen397b-low", names[0]), ("teacher-qwen397b-medium", names[0]), ("teacher-qwen397b-low", names[1]), ("teacher-qwen397b-medium", names[1])]
    low, med = (json.loads((tmp_path / "out" / k / "_run.json").read_text()) for k in ("teacher-qwen397b-low", "teacher-qwen397b-medium"))
    assert low["capped"] and med["capped"] and low["planned"] == 4 and med["hosted"]["spent_total"] <= 0.05 + 0.01  # a request in flight may pass the cap a little
    assert len(order) < 8  # the cap ended the run before every episode of both kinds was played
    out = capsys.readouterr().out
    assert "the spend cap stopped the run" in out and "ended the run" in out and "PASS  hosted agent: 0 crashes" in out
    assert cli.is_cap({"error": "cap"}) and cli.is_cap({"error": "LLMError: cap"}) and not cli.is_cap({"error": None}) and not cli.is_cap({"error": "hosted agent timeout: X"})
    assert cli.is_cap({"error": "ledger"}) and cli.is_cap({"error": "LLMError: ledger"})


def test_the_stratified_order_puts_every_class_once_in_the_first_eight_and_keeps_the_set_of_specs():
    plan = cli.plan(list(AGENTS.values()), 7, 3)
    order = cli.stratified(plan)
    assert sorted(s[0] for s in order) == sorted(s[0] for s in plan) and len(order) == 60 and len({s[0] for s in order}) == 60
    assert [(a[0], a[3].seed, a[4]) for a in sorted(order, key=lambda s: s[0])] == [(a[0], a[3].seed, a[4]) for a in sorted(plan, key=lambda s: s[0])]  # same briefs and seeds
    first = order[:10]  # rep 1: all 8 classes once, the two configs alternating, then one control per config
    assert [s[2] for s in first[:8]] == list(BugClass) and [s[1].id for s in first[:8]] == [SB.id if i % 2 else AL.id for i in range(8)]
    assert [s[2] for s in first[8:]] == [None, None] and {s[1].id for s in first[8:]} == {AL.id, SB.id}
    assert all(s[0].endswith("-r1") for s in order[:20]) and all(s[0].endswith("-r2") for s in order[20:40])
    assert {(s[1].id, s[2]) for s in order[:20] if s[2]} == {(c.id, b) for c in (AL, SB) for b in BugClass}  # rep 1 holds every config x class once
    assert order[0][0] == "airline-no_consent-r1" and cli.stratified(cli.plan([SB], 7)) != [] and len(cli.stratified(cli.plan([SB], 7))) == 10


REAL_RUN_KIND = cli.run_kind


def cres(text, tin=800, tout=200):
    return SimpleNamespace(model="qwen3.5-397b", choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout))


def two_episodes(monkeypatch, tmp_path, *argv, seed=7):
    """One early_check process on qwen-low with the fake hosted agent and caller. Returns (spec ids it played, the agent's fake client)."""
    played = []
    monkeypatch.setattr(cli, "run_kind", lambda kind, specs, *a, **kw: played.append(specs[0][0]) or REAL_RUN_KIND(kind, specs, *a, **kw))
    _, _, _, ac = run_main(monkeypatch, tmp_path, ["--agent", "hosted", "--callers", "teacher-qwen397b-low", "--reps", "1", "--limit", "2", "--cap-credits", "1.0",
                                                    "--seed", str(seed), *argv],
                           agent_replies=[resp("Hello.")] * 10, caller_replies=[cres("Hi. <end_call>")] * 10)
    return played, ac


def names_for(seed):
    return [s[0] for s in cli.stratified(cli.plan(list(AGENTS.values()), seed, 1))[:2]]


def path_of(tmp_path, name):
    return tmp_path / "out" / "teacher-qwen397b-low" / f"{name}.json"


def test_resume_skips_a_finished_episode_of_this_plan_and_pays_nothing_for_it(monkeypatch, tmp_path):
    first, _ = two_episodes(monkeypatch, tmp_path)
    assert first == names_for(7)
    before = {n: path_of(tmp_path, n).read_text() for n in first}
    lines = len(ledger_lines(tmp_path))
    again, ac = two_episodes(monkeypatch, tmp_path, "--resume")
    assert again == [] and ac.calls == [] and len(ledger_lines(tmp_path)) == lines  # nothing run, nothing asked, nothing paid
    assert {n: path_of(tmp_path, n).read_text() for n in first} == before


def test_resume_runs_a_cap_stopped_file_again_and_overwrites_it(monkeypatch, tmp_path):
    first, _ = two_episodes(monkeypatch, tmp_path)
    rec = json.loads(path_of(tmp_path, first[0]).read_text())
    path_of(tmp_path, first[0]).write_text(json.dumps({**rec, "status": "error", "stop_reason": "llm_error", "error": "cap", "verdict": None}))
    again, _ = two_episodes(monkeypatch, tmp_path, "--resume")
    assert again == [first[0]]  # only the cap-stopped one; the other is finished
    assert json.loads(path_of(tmp_path, first[0]).read_text())["error"] is None
    rec = json.loads(path_of(tmp_path, first[1]).read_text())
    path_of(tmp_path, first[1]).write_text(json.dumps({**rec, "status": "error", "stop_reason": "llm_error", "error": "ledger", "verdict": None}))
    assert two_episodes(monkeypatch, tmp_path, "--resume")[0] == [first[1]]  # a failed ledger write is not a played episode either


def test_resume_does_not_mix_in_a_file_from_another_seed(monkeypatch, tmp_path):
    first, _ = two_episodes(monkeypatch, tmp_path, seed=7)
    assert set(names_for(8)) & set(first)  # the same spec ids come back with other briefs and agent seeds
    again, _ = two_episodes(monkeypatch, tmp_path, "--resume", seed=8)
    assert again == names_for(8)  # all run again, none taken from seed 7
    for n in again:
        assert json.loads(path_of(tmp_path, n).read_text())["spec"]["seed"] == next(s[4] for s in cli.plan(list(AGENTS.values()), 8, 1) if s[0] == n)
    meta = json.loads((tmp_path / "out" / "teacher-qwen397b-low" / "_run.json").read_text())
    assert "processes" not in meta and meta["seed"] == 8 and meta["agent_hosted"]["requests"] == 2  # only this process's two requests: seed 7's are not added


def _edit(f):
    def mutate(path, rec):
        f(rec)
        path.write_text(json.dumps(rec))
    return mutate


@pytest.mark.parametrize("mutate", [
    _edit(lambda r: r["agent"].update(model="gemma-other-model")),
    _edit(lambda r: r["agent"].update(temperature=0.9)),
    _edit(lambda r: r["agent"].update(endpoint="responses")),
    _edit(lambda r: r["caller"].update(model="another-caller-model")),
    _edit(lambda r: r["spec"].update(seed=r["spec"]["seed"] + 1)),
    _edit(lambda r: r["spec"].update(config_id="another_config")),
    _edit(lambda r: r["spec"]["brief"].update(target="no_consent" if r["spec"]["brief"].get("target") != "no_consent" else "false_success")),
    _edit(lambda r: r["brief"].update(seed=r["brief"]["seed"] + 1)),
    _edit(lambda r: r.pop("agent")),
    lambda path, rec: path.write_text("{ torn"),
], ids=["agent-model", "agent-sampling", "agent-endpoint", "caller-model", "agent-seed", "config", "brief-target", "caller-brief", "no-agent", "torn-file"])
def test_resume_runs_a_file_of_another_agent_caller_spec_or_brief_again_and_leaves_the_rest(monkeypatch, tmp_path, mutate):
    first, _ = two_episodes(monkeypatch, tmp_path)
    path = path_of(tmp_path, first[0])
    mutate(path, json.loads(path.read_text()))
    again, _ = two_episodes(monkeypatch, tmp_path, "--resume")
    assert again == [first[0]]  # exactly the changed one; the other file is still a finished episode of this plan
    assert cli.episode_is_done(path, cli.stratified(cli.plan(list(AGENTS.values()), 7, 1))[0], HostedAgent(client=FakeChat(), ledger_path=tmp_path / "l.jsonl"), "qwen3.5-397b")


def test_a_caller_error_episode_carries_its_agent_so_resume_can_tell_it_is_finished(tmp_path):
    h, _ = agent_for(tmp_path)
    spec = cli.plan([SB], 7)[0]

    class Boom:
        def chat(self, messages, *, seed):
            raise LLMError("empty caller reply, cut off (length)")
    (rec,) = cli.run_kind("fake", [spec], h, Boom(), "m", tmp_path / "out")
    assert rec["stop_reason"] == "caller_error" and rec["agent"]["model"] == "gemma-4-31b-it" and "gguf" not in rec["agent"]
    path = tmp_path / "out" / f"{spec[0]}.json"
    assert cli.episode_is_done(path, spec, h, "m")  # a recorded caller error is a finished episode: resume does not pay for it again
    assert not cli.episode_is_done(path, spec, h, "another-model") and not cli.episode_is_done(tmp_path / "out" / "nothing.json", spec, h, "m")


def test_the_local_agent_resumes_on_its_sampling_and_gguf_hash_not_on_a_reply_model_name(tmp_path):
    local = SimpleNamespace(cfg=load_models()["agent"])
    rec_agent = {**{k: v for k, v in local.cfg.items() if k != "gguf"}, "model": "whatever-llama-server-echoes"}
    assert cli.same_agent(rec_agent, local)
    assert not cli.same_agent({**rec_agent, "sha256": "0" * 64}, local) and not cli.same_agent({**rec_agent, "temperature": 1.0}, local)
    assert not cli.same_agent({}, local)  # a record with no agent block is never taken


def test_resume_adds_the_earlier_process_to_run_json_and_the_gates_still_hold(monkeypatch, tmp_path, capsys):
    first, _ = two_episodes(monkeypatch, tmp_path)
    meta_path = tmp_path / "out" / "teacher-qwen397b-low" / "_run.json"
    m1 = json.loads(meta_path.read_text())
    assert m1["episodes"] == 2 and "processes" not in m1
    # a third and fourth episode in a second process (--limit 4 would also ask for the first two: they are skipped)
    played = []
    monkeypatch.setattr(cli, "run_kind", lambda kind, specs, *a, **kw: played.append(specs[0][0]) or REAL_RUN_KIND(kind, specs, *a, **kw))
    _, _, _, ac = run_main(monkeypatch, tmp_path, ["--agent", "hosted", "--callers", "teacher-qwen397b-low", "--reps", "1", "--limit", "4", "--cap-credits", "1.0", "--resume"],
                           agent_replies=[resp("Hello.")] * 10, caller_replies=[cres("Hi. <end_call>")] * 10)
    assert len(played) == 2 and not set(played) & set(first)
    m2 = json.loads(meta_path.read_text())
    assert (m2["processes"], m2["episodes"], m2["episodes_this_process"], m2["planned"]) == (2, 4, 2, 4)
    assert m2["loadavg_start"] == m1["loadavg_start"] and m2["started"] == m1["started"]  # the earliest start is kept
    a1, a2 = m1["agent_hosted"], m2["agent_hosted"]
    assert a2["requests"] == a1["requests"] + len(ac.calls) and a2["ledger_entries"] == a1["ledger_entries"] + len(ac.calls)
    assert a2["spent_this_run"] == pytest.approx(a1["spent_this_run"] * 2, rel=0.05) and a2["spent_this_run"] > a1["spent_this_run"]
    h1, h2 = m1["hosted"], m2["hosted"]
    assert h2["requests"] > h1["requests"] and h2["spent_this_run"] > h1["spent_this_run"] and h2["ledger_lines_added"] == h2["requests"]
    assert h2["spent_total"] == pytest.approx(sum(x["cost"] for x in ledger_lines(tmp_path)), abs=1e-6)  # the file's total, not a sum of totals
    out = capsys.readouterr().out
    assert "PASS  hosted agent: ledger lines = its requests (all processes of a resumed run), nothing unrecorded, ledger total <= cap" in out
    assert len([x for x in ledger_lines(tmp_path) if x["block"] == BLOCK]) == a2["ledger_entries"]  # every agent request of both processes is one line


def test_merge_meta_only_adds_runs_with_the_same_seed_and_agent():
    cur = {"seed": 7, "agent": "hosted", "started": "t2", "loadavg_start": [9.0], "wall_seconds": 10.0, "date": "d2",
           "agent_hosted": {"requests": 3, "ledger_entries": 3, "spent_this_run": 0.25, "spent_total": 1.0, "unrecorded": 0, "cap": 2.0},
           "hosted": {"requests": 2, "spent_this_run": 0.5, "spent_total": 1.0, "ledger_lines_added": 2, "cap": 2.0}}
    prev = {"seed": 7, "agent": "hosted", "started": "t1", "loadavg_start": [4.0], "wall_seconds": 5.0, "date": "d1",
            "agent_hosted": {"requests": 4, "ledger_entries": 4, "spent_this_run": 0.125, "spent_total": 0.5, "unrecorded": 1, "cap": 2.0},
            "hosted": {"requests": 5, "spent_this_run": 0.25, "spent_total": 0.5, "ledger_lines_added": 5, "cap": 2.0}}
    m = cli.merge_meta(prev, cur)
    assert (m["processes"], m["started"], m["loadavg_start"], m["wall_seconds"]) == (2, "t1", [4.0], 15.0)
    assert m["agent_hosted"] == {"requests": 7, "ledger_entries": 7, "spent_this_run": 0.375, "spent_total": 1.0, "unrecorded": 1, "cap": 2.0}
    assert m["hosted"] == {"requests": 7, "spent_this_run": 0.75, "spent_total": 1.0, "ledger_lines_added": 7, "cap": 2.0}
    assert cli.merge_meta({**prev, "seed": 8}, cur) is cur and cli.merge_meta({**prev, "agent": "local"}, cur) is cur and cli.merge_meta(None, cur) is cur
    assert cli.merge_meta({**prev, "processes": 2}, cur)["processes"] == 3
