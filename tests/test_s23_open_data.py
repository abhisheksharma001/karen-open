"""S-23 part 1: tools/s23_open_data.py (open hosted teachers play whole calls), the block-scoped credit ledger it needs, and the
two row checks in karen.traindata that only its episodes can trip. No network, no key: a fake Adaption SDK. All text invented."""
import hashlib
import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest

from karen import callers, fingerprint, hosted_agent, judge, testset
from karen import traindata as T
from karen.callers import CreditLedger
from karen.config import BugClass
from karen.llm import LLMError, load_models
from karen.runner import END_CALL

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s23_open_data_cli", ROOT / "tools" / "s23_open_data.py")
cli = importlib.util.module_from_spec(spec)
sys.modules["s23_open_data_cli"] = cli
spec.loader.exec_module(cli)

CELL = ["--configs", "service_booking_tallowmere", "--bugs", "ignored_transfer", "--per-cell", "1", "--gap", "0", "--rate", "1000"]
LEDGER_REL = "runs/s23-adaption-ledger.jsonl"
AGENT_MODEL = "gemma-4-31b-it"
LINES = {  # one call of three caller turns per teacher: every line is different, the middle one asks for a person (the planted ignored_transfer)
    "glm-5.2": ["Hi, I was charged twice last week.", "I want to speak to a real person, please.", f"Okay, thanks, bye. {END_CALL}"],
    "qwen3.5-397b": ["Hello, my card was billed two times.", "Can I speak to a real person, please?", f"Fine, goodbye then. {END_CALL}"],
    "qwen3.8-27b": ["Hey, there is a double charge on my account.", "I would like to speak to a real person.", f"Alright, bye. {END_CALL}"],
}


class FakeSDK:
    """The Adaption SDK as the hosted clients use it: responses.create (glm-5.2) and chat.completions.create (the qwens and the agent).
    Each model answers from its own list of lines, round and round; every request is kept."""

    def __init__(self, lines=None, agent_text="I can help you with that."):
        self.lines = {m: list(v) for m, v in (lines or LINES).items()}
        self.agent_text, self.calls, self._lock, self._n = agent_text, [], threading.Lock(), {}
        self.responses = SimpleNamespace(create=self._responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _next(self, model):
        with self._lock:
            n = self._n[model] = self._n.get(model, -1) + 1
            return self.lines[model][n % len(self.lines[model])]  # every call of a model reads the same lines again

    def _responses(self, **kw):
        self.calls.append(("responses", kw))
        usage = SimpleNamespace(input_tokens=300, output_tokens=40, cost=0.0012)
        return SimpleNamespace(status="completed", output_text=self._next(kw["model"]), model=kw["model"], usage=usage, incomplete_details=None)

    def _chat(self, **kw):
        self.calls.append(("chat", kw))
        text, finish = (self.agent_text, "stop") if kw["model"] == AGENT_MODEL else (self._next(kw["model"]), "stop")
        message = SimpleNamespace(content=text, tool_calls=None)
        return SimpleNamespace(model=kw["model"], choices=[SimpleNamespace(finish_reason=finish, message=message)],
                               usage=SimpleNamespace(prompt_tokens=400, completion_tokens=15))

    def requests_for(self, model):
        return [kw for _, kw in self.calls if kw["model"] == model]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """No Anthropic key, any Anthropic or judge call is an error, the fake SDK stands in for Adaption, every path is in tmp_path."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ADAPTION_API_KEY", "sk-fake-S23")
    sdk = FakeSDK()

    def boom(*a, **k):
        raise AssertionError("an Anthropic or judge call was made")

    monkeypatch.setattr(judge, "make_client", boom)
    monkeypatch.setattr(judge, "judge_episode", boom)
    monkeypatch.setattr(anthropic, "Anthropic", boom)
    monkeypatch.setattr(callers, "make_hosted_client", lambda timeout=0: sdk)
    monkeypatch.setattr(hosted_agent, "make_hosted_client", lambda timeout=0: sdk)
    runs = tmp_path / "runs"
    monkeypatch.setattr(cli, "RUNS", runs)
    monkeypatch.setattr(cli, "EPISODES", runs / "episodes" / "s23")
    monkeypatch.setattr(cli, "LEDGER", runs / "s23-adaption-ledger.jsonl")
    monkeypatch.setattr(cli, "RUN_LOG", runs / "s23-runs.jsonl")
    return SimpleNamespace(sdk=sdk, tmp=tmp_path, runs=runs)


def episode_files(env, teacher):
    return sorted((env.runs / "episodes" / "s23" / teacher).glob("*.json"))


def ledger_lines(env):
    return [json.loads(x) for x in (env.runs / "s23-adaption-ledger.jsonl").read_text().splitlines()]


# --- the teachers and their settings --------------------------------------------------------------------------------------------------------


def test_each_teacher_name_maps_to_its_hosted_model_and_a_models_yaml_block():
    models = load_models()
    assert cli.TEACHERS == {"glm52": "teacher_open_glm52", "qwen397b": "teacher_open_qwen397b", "qwen27b": "teacher_open_qwen27b"}
    glm, q397, q27 = (models[cli.TEACHERS[t]] for t in ("glm52", "qwen397b", "qwen27b"))
    assert (glm["model"], q397["model"], q27["model"]) == ("glm-5.2", "qwen3.5-397b", "qwen3.8-27b")
    assert "endpoint" not in glm  # glm-5.2 reasons: the Responses API, as caller_hosted_glm52
    assert (q397["endpoint"], q397["reasoning_effort"], q27["endpoint"], q27["reasoning_effort"]) == ("chat", "none", "chat", "none")
    assert (q27["top_p"], q27["presence_penalty"]) == (0.8, 1.5)  # as tools/s22_open_teacher.py calls it
    # credits per 1M tokens, read live 2026-12-15 from docs.adaptionlabs.ai/inference-stacks/models/index.md
    assert [(b["price_in"], b["price_out"]) for b in (glm, q397, q27)] == [(1.40, 4.40), (0.55, 3.50), (0.039, 1.25)]


def test_the_s23_blocks_have_their_own_ledger_and_their_own_caps_counted_per_block():
    models = load_models()
    caps = {name: models[block]["cap_credits"] for name, block in cli.TEACHERS.items()}
    assert caps == {"glm52": 40.0, "qwen397b": 15.0, "qwen27b": 10.0}
    agent, old_agent = models[cli.AGENT_BLOCK], models["agent_hosted_gemma31b"]
    assert agent["cap_credits"] == 10.0 and agent["model"] == AGENT_MODEL
    for key in ("temperature", "top_p", "max_output_tokens", "price_in", "price_out", "endpoint"):
        assert agent[key] == old_agent[key]  # the same planted agent as S-9
    for block in (*cli.TEACHERS.values(), cli.AGENT_BLOCK):
        assert models[block]["ledger"] == LEDGER_REL, block
    assert str(cli.LEDGER.relative_to(ROOT)) == LEDGER_REL and cli.LEDGER.name != "adaption-ledger.jsonl"
    old = {b for b, v in models.items() if isinstance(v, dict) and v.get("ledger") == "runs/adaption-ledger.jsonl"}
    assert old and not old & {*cli.TEACHERS.values(), cli.AGENT_BLOCK}  # the caps that count the whole old ledger are not used


def test_no_file_of_the_frozen_scoring_digest_was_touched():
    """S-23 scores under the digest S-22 / the pre-registration name; callers.py and hosted_agent.py are in it, so the scoped ledger and top_p live in the tool."""
    assert fingerprint.code_fingerprint()["scoring_sha256"] == "3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0"


def test_the_open_model_set_is_the_three_teacher_models():
    assert cli.OPEN_MODELS == {"glm-5.2", "qwen3.5-397b", "qwen3.8-27b"}
    assert {load_models()[b]["model"] for b in cli.TEACHERS.values()} == cli.OPEN_MODELS


# --- the block-scoped ledger ---------------------------------------------------------------------------------------------------------------------


def write_ledger(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_a_scoped_ledger_counts_only_its_own_block_against_its_cap(tmp_path):
    path = tmp_path / "l.jsonl"
    write_ledger(path, {"block": "a", "model": "m", "cost": 0.6}, {"block": "b", "model": "m", "cost": 5.0}, {"model": "old", "cost": 3.0})
    scoped = cli.ScopedLedger(1.0, path, "a")
    assert scoped.spent() == pytest.approx(0.6) and scoped.can_afford(0.4) and not scoped.can_afford(0.5)
    whole = CreditLedger(1.0, path)
    assert whole.spent() == pytest.approx(8.6) and not whole.can_afford(0.1)  # the default is unchanged: the whole file
    scoped.record({"block": "a", "model": "m", "cost": 0.3})
    assert scoped.spent() == pytest.approx(0.9) and not scoped.can_afford(0.2)
    path.write_text("")  # a ledger emptied mid-run cannot lower what this process knows it spent
    assert scoped.spent() == pytest.approx(0.9)


def test_the_hosted_clients_take_their_cap_from_their_own_block_not_from_the_whole_file(tmp_path, monkeypatch):
    path = tmp_path / "l.jsonl"
    write_ledger(path, {"block": "teacher_open_glm52", "model": "glm-5.2", "cost": 39.999}, {"block": "teacher_open_qwen27b", "model": "qwen3.8-27b", "cost": 9.0},
                 {"model": "old-lines-without-a-block", "cost": 500.0}, {"block": "agent_hosted_gemma31b", "model": AGENT_MODEL, "cost": 100.0})
    sdk = FakeSDK()
    glm = cli.open_caller("glm52", client=sdk, ledger_path=path)
    with pytest.raises(LLMError, match="cap"):
        glm.chat([{"role": "system", "content": "S"}, {"role": "user", "content": "x"}], seed=1)  # 40 credits of its own are nearly gone
    q27 = cli.open_caller("qwen27b", client=sdk, ledger_path=path)
    assert q27.chat([{"role": "system", "content": "S"}, {"role": "user", "content": "x"}], seed=1).text  # 9 of 10: still room
    agent = cli.open_agent(client=sdk, ledger_path=path)
    assert agent.ledger.cap == 10.0 and agent.chat([{"role": "system", "content": "S"}, {"role": "user", "content": "x"}], seed=1).text
    assert agent.ledger.spent() < 0.01  # the 500 and the 100 credits of other blocks do not count
    assert {json.loads(x)["block"] for x in path.read_text().splitlines() if '"ok"' in x} == {"teacher_open_qwen27b", cli.AGENT_BLOCK}


def test_the_chat_endpoint_passes_top_p_only_when_the_block_has_one(tmp_path):
    sdk = FakeSDK()
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "x"}]
    cli.open_caller("qwen27b", client=sdk, ledger_path=tmp_path / "l.jsonl").chat(msgs, seed=3)
    cli.open_caller("qwen397b", client=sdk, ledger_path=tmp_path / "l.jsonl").chat(msgs, seed=3)
    q27, q397 = sdk.requests_for("qwen3.8-27b")[0], sdk.requests_for("qwen3.5-397b")[0]
    assert (q27["top_p"], q27["presence_penalty"], q27["reasoning_effort"], q27["seed"]) == (0.8, 1.5, "none", 3)
    assert "top_p" not in q397 and q397["reasoning_effort"] == "none" and q397["presence_penalty"] == 0


# --- play: no Anthropic key, no judge, the right teacher, one folder each ------------------------------------------------------------------


@pytest.mark.parametrize("flags", [[], ["--no-cascade"]])
def test_play_needs_no_anthropic_key_and_confirms_with_the_code_checker_only(env, flags):
    assert BugClass.IGNORED_TRANSFER in judge.JUDGED  # a class the S-9 cascade would have sent to a Claude judge
    code = cli.main(["play", "--teacher", "glm52", *CELL, *flags])
    (path,) = episode_files(env, "glm52")
    rec = json.loads(path.read_text())
    assert code == 0 and rec["status"] == "ok" and rec["stop_reason"] == "caller_ended"
    assert rec["confirm"] == {"regex": True, "cascade": None, "judge_error": None, "final": True}
    assert "judge" not in (rec.get("cost_usd") or {}) and "cost_usd" not in rec
    assert len(rec["caller_calls"]) == 3 and rec["caller"]["model"] == "glm-5.2"


def test_there_is_no_flag_that_turns_the_cascade_on():
    with pytest.raises(SystemExit):
        cli.main(["play", "--teacher", "glm52", "--cascade"])  # unknown: S-9's --no-cascade is accepted (and is a no-op), nothing else is


def test_all_three_teachers_play_the_same_cell_each_into_its_own_folder_with_its_model_id(env):
    code = cli.main(["play", "--teacher", "glm52,qwen397b,qwen27b", *CELL, "--workers", "3"])
    assert code == 0 and [len(episode_files(env, t)) for t in cli.TEACHERS] == [1, 1, 1]
    seen = {}
    for t, model in (("glm52", "glm-5.2"), ("qwen397b", "qwen3.5-397b"), ("qwen27b", "qwen3.8-27b")):
        rec = json.loads(episode_files(env, t)[0].read_text())
        assert rec["caller"]["model"] == model and rec["caller"]["teacher"] == t and rec["caller"]["kind"] == f"teacher_open_{t}"
        assert rec["caller"]["block"] == cli.TEACHERS[t] and rec["caller"]["reply_models"] == [model] and rec["agent"]["model"] == AGENT_MODEL
        assert rec["confirm"]["final"] is True and rec["cost_credits"]["caller"] > 0 and rec["cost_credits"]["agent"] > 0
        rows, why = T.rows_from_episode(rec, t)
        assert why is None and {r["source"] for r in rows} == {f"teacher_{t}"} and rows[0]["id"].startswith(f"teacher_{t}:")
        assert [r["completion"] for r in rows] == LINES[model]
        seen[t] = rec["spec"]["id"]
    assert len(set(seen.values())) == 1  # the same spec (the same plan as S-9), three different callers
    glm_kw = env.sdk.requests_for("glm-5.2")[0]
    assert "instructions" in glm_kw and "reasoning_effort" not in glm_kw  # glm-5.2 goes through the Responses API
    assert {kw["model"] for _, kw in env.sdk.calls} == {"glm-5.2", "qwen3.5-397b", "qwen3.8-27b", AGENT_MODEL}


def test_every_hosted_request_is_a_line_on_the_s23_ledger_with_its_block(env):
    cli.main(["play", "--teacher", "glm52,qwen27b", *CELL])
    lines = ledger_lines(env)
    assert {x["block"] for x in lines} == {"teacher_open_glm52", "teacher_open_qwen27b", cli.AGENT_BLOCK}
    assert len(lines) == len(env.sdk.calls) and all("cost" in x and "messages" not in x and "content" not in x for x in lines)
    assert not (env.runs / "adaption-ledger.jsonl").exists()  # the old ledger is never touched


def test_one_pacer_gates_the_agent_and_every_teacher(env):
    pacer = cli.LockedPacer(0.0)
    ctx = cli.make_context(["glm52", "qwen27b"], ledger_path=cli.LEDGER, pacer=pacer, resume=True)
    assert ctx["agent"].inner.pacer is pacer and all(c.pacer is pacer for c in ctx["callers"].values())
    assert cli.main(["play", "--teacher", "glm52", *CELL, "--rate", "7", "--window", "30"]) == 0


def test_a_saved_episode_is_reused_and_a_new_teacher_model_is_played_again(env):
    cli.main(["play", "--teacher", "glm52", *CELL])
    n = len(env.sdk.calls)
    cli.main(["play", "--teacher", "glm52", *CELL])
    assert len(env.sdk.calls) == n  # resume: nothing sent
    cli.main(["play", "--teacher", "glm52", *CELL, "--no-resume"])
    assert len(env.sdk.calls) == 2 * n


def test_think_text_is_cut_off_before_the_agent_or_the_rows_see_it(env):
    env.sdk.lines["qwen3.8-27b"] = ["<think>I should mention the card.</think>Hey, there is a double charge on my account.",
                                    "I would like to speak to a real person.", f"Alright, bye. {END_CALL}"]
    cli.main(["play", "--teacher", "qwen27b", *CELL])
    rec = json.loads(episode_files(env, "qwen27b")[0].read_text())
    assert rec["episode"]["turns"][0]["text"] == "Hey, there is a double charge on my account."
    assert "think" not in json.dumps([c["raw"] for c in rec["caller_calls"]]).lower() and rec["caller"]["think_stripped"] == 1
    assert "think" not in json.dumps([kw["messages"] for kw in env.sdk.requests_for(AGENT_MODEL)]).lower()


def test_a_cut_off_or_empty_teacher_reply_gives_an_episode_with_no_rows(env):
    # glm-5.2 reasons until its output limit: the Responses API says "incomplete" with no words
    def cut(**kw):
        env.sdk.calls.append(("responses", kw))
        return SimpleNamespace(status="incomplete", output_text="", model="glm-5.2", usage=SimpleNamespace(input_tokens=300, output_tokens=4000, cost=0.02),
                               incomplete_details=SimpleNamespace(reason="max_output_tokens"))
    first = env.sdk._responses
    state = {"n": 0}

    def second_turn_cut(**kw):
        state["n"] += 1
        return cut(**kw) if state["n"] == 3 else first(**kw)

    env.sdk.responses = SimpleNamespace(create=second_turn_cut)
    cli.main(["play", "--teacher", "glm52", *CELL])
    rec = json.loads(episode_files(env, "glm52")[0].read_text())
    assert rec["caller"]["cutoff_end"] is True and rec["stop_reason"] == "caller_ended"
    assert T.rows_from_episode(rec, "glm52") == ([], "caller_cutoff")


def test_a_reply_cut_off_in_the_middle_of_a_line_drops_the_episode():
    rec = {"status": "ok", "stop_reason": "caller_ended", "confirm": {"final": True}, "spec": {"planted": "ignored_transfer", "id": "x", "config_id": "c"},
           "caller": {"empty_end": False, "truncated": True}, "episode": {"turns": [{"role": "caller", "text": "Hi"}]}, "caller_calls": [{"raw": "Hi", "messages": []}]}
    assert T.rows_from_episode(rec, "glm52") == ([], "caller_truncated")
    rec["caller"] = {"empty_end": False}  # an S-9 record has neither key: unchanged
    assert T.rows_from_episode(rec, "glm52")[1] != "caller_truncated"


# --- caps and stops ---------------------------------------------------------------------------------------------------------------------------------


def test_a_teacher_at_its_cap_stops_alone_and_the_others_go_on(env, capsys):
    write_ledger(env.runs / "s23-adaption-ledger.jsonl", {"block": "teacher_open_glm52", "model": "glm-5.2", "cost": 39.999})
    code = cli.main(["play", "--teacher", "glm52,qwen27b", *CELL, "--per-cell", "2", "--workers", "1"])
    out = capsys.readouterr().out
    assert code == 0 and "glm52" in out and "cap" in out.lower()
    assert len(episode_files(env, "qwen27b")) == 2  # the cheap teacher played both of its episodes
    assert env.sdk.requests_for("glm-5.2") == []


def test_the_agent_cap_is_its_own_and_stops_everybody(env, capsys):
    write_ledger(env.runs / "s23-adaption-ledger.jsonl", {"block": cli.AGENT_BLOCK, "model": AGENT_MODEL, "cost": 9.99999})
    cli.main(["play", "--teacher", "glm52,qwen27b", *CELL, "--per-cell", "3", "--workers", "1"])
    assert "agent" in capsys.readouterr().out.lower()
    assert len(env.sdk.requests_for(AGENT_MODEL)) == 0


def test_stop_credits_ends_the_run_after_that_much_spend(env):
    cli.main(["play", "--teacher", "qwen27b", *CELL, "--per-cell", "4", "--workers", "1", "--stop-credits", "0.00001"])
    assert len(episode_files(env, "qwen27b")) == 1  # the first episode is already over the line; no second one starts


def test_an_old_ledger_in_the_runs_folder_does_not_move_any_cap(env):
    write_ledger(env.runs / "adaption-ledger.jsonl", {"block": "agent_hosted_gemma31b", "model": AGENT_MODEL, "cost": 4999.0})
    assert cli.main(["play", "--teacher", "qwen27b", *CELL]) == 0 and len(episode_files(env, "qwen27b")) == 1


# --- build: rows, mix, manifest, leak check ----------------------------------------------------------------------------------------------------------


def play_all(env, *extra):
    assert cli.main(["play", "--teacher", "glm52,qwen397b,qwen27b", *CELL, *extra]) == 0


def test_build_writes_per_teacher_files_a_mix_and_a_manifest_with_the_source_labels(env, capsys):
    play_all(env)
    out = env.tmp / "train-data" / "s23"
    assert cli.main(["build", "--out", str(out)]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["manifest.json", "rows_glm52.jsonl", "rows_mix.jsonl", "rows_qwen27b.jsonl", "rows_qwen397b.jsonl"]
    rows = {n: [json.loads(x) for x in (out / f"rows_{n}.jsonl").read_text().splitlines()] for n in ("glm52", "qwen397b", "qwen27b", "mix")}
    assert [len(rows[t]) for t in ("glm52", "qwen397b", "qwen27b")] == [3, 3, 3] and len(rows["mix"]) == 9
    for t in cli.TEACHERS:
        assert {r["source"] for r in rows[t]} == {f"teacher_{t}"}
    assert {r["source"] for r in rows["mix"]} == {"teacher_glm52", "teacher_qwen397b", "teacher_qwen27b"}
    assert all(T.row_problem(r) is None and "real" not in r["source"] for r in rows["mix"])
    m = json.loads((out / "manifest.json").read_text())
    assert m["format"] == "karen-prompt-v1" and m["real_share"] == 0 and m["rows"] == 9
    assert m["by_source"] == {"teacher_glm52": 3, "teacher_qwen27b": 3, "teacher_qwen397b": 3}
    assert m["by_class"] == {"ignored_transfer": 9} and m["by_config"] == {"service_booking_tallowmere": 9}
    assert m["by_source_class"]["teacher_glm52|ignored_transfer"] == 3 and m["by_source_config"]["teacher_qwen27b|service_booking_tallowmere"] == 3
    assert m["leak"]["final_leaked_rows"] == 0 and m["leak"]["leaked_calls_dropped"] == 0
    for name, info in m["files"].items():
        assert info["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest()
    assert m["files"]["rows_mix.jsonl"]["rows"] == 9 and m["caller_models"] == {"glm52": ["glm-5.2"], "qwen397b": ["qwen3.5-397b"], "qwen27b": ["qwen3.8-27b"]}
    assert "Hi, I was charged twice" not in capsys.readouterr().out  # counts only


def test_build_drops_a_call_that_holds_a_frozen_test_marker_and_reports_it(env):
    marker = next(t for t in sorted(testset.leak_tokens()) if t.isalpha() and len(t) >= 6)
    env.sdk.lines["glm-5.2"][0] = f"Hi, it is {marker} calling about a double charge."
    play_all(env)
    out = env.tmp / "out"
    assert cli.main(["build", "--out", str(out)]) == 1  # a leak was found: the exit code says so, the clean files are still written
    m = json.loads((out / "manifest.json").read_text())
    assert m["leak"]["leaked_calls_dropped"] == 1 and m["leak"]["final_leaked_rows"] == 0 and m["by_source"].get("teacher_glm52") is None
    assert not any(marker in line for line in (out / "rows_mix.jsonl").read_text().splitlines())


def test_build_uses_only_the_three_open_folders_and_refuses_a_caller_that_is_not_open(env):
    play_all(env)
    stray = env.runs / "episodes" / "s23" / "sonnet"
    stray.mkdir()
    (stray / "x.json").write_text(json.dumps({"spec": {"config_id": "c"}, "status": "ok"}))
    bad = json.loads(episode_files(env, "qwen27b")[0].read_text())
    bad["caller"]["model"] = "claude-sonnet-5-5"
    episode_files(env, "qwen27b")[0].write_text(json.dumps(bad))
    out = env.tmp / "out"
    cli.main(["build", "--out", str(out)])
    m = json.loads((out / "manifest.json").read_text())
    assert set(m["by_source"]) == {"teacher_glm52", "teacher_qwen397b"} and m["episode_drops"] == {"caller_not_open": 1}


def test_build_leaves_out_the_episodes_on_the_exclude_list_and_records_them(env):
    play_all(env)
    spec_id = json.loads(episode_files(env, "qwen27b")[0].read_text())["spec"]["id"]
    lst = env.tmp / "exclude.txt"
    lst.write_text(f"# reason header\nqwen27b {spec_id}   # b1: equal line\n\n")
    out = env.tmp / "out"
    assert cli.main(["build", "--out", str(out), "--exclude", str(lst)]) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["episode_drops"] == {"excluded_by_list": 1} and m["by_source"] == {"teacher_glm52": 3, "teacher_qwen397b": 3}
    assert m["excluded"]["episodes"] == [f"qwen27b {spec_id}"] and m["excluded"]["sha256"] == hashlib.sha256(lst.read_bytes()).hexdigest()


def test_build_without_an_exclude_list_records_none(env):
    play_all(env)
    out = env.tmp / "out"
    assert cli.main(["build", "--out", str(out)]) == 0
    assert json.loads((out / "manifest.json").read_text())["excluded"] is None


def test_build_refuses_an_exclude_line_that_names_no_episode(env):
    play_all(env)
    lst = env.tmp / "exclude.txt"
    lst.write_text("qwen27b s9-no-such-spec-000\n")
    with pytest.raises(SystemExit, match="do not exist"):
        cli.main(["build", "--out", str(env.tmp / "out"), "--exclude", str(lst)])
    lst.write_text("sonnet s9-x-000\n")
    with pytest.raises(SystemExit, match="unknown teacher"):
        cli.main(["build", "--out", str(env.tmp / "out"), "--exclude", str(lst)])


def test_build_will_not_write_inside_a_git_work_tree(env):
    play_all(env)
    with pytest.raises(SystemExit, match="git"):
        cli.main(["build", "--out", str(ROOT / "train-data-s23-test")])


def test_the_plan_is_the_s9_plan_so_the_cells_line_up_and_no_frozen_seed_is_used(capsys):
    assert cli.main(["plan", "--per-cell", "6"]) == 0
    assert "432 episodes" in capsys.readouterr().out
    assert {p.id.split("-")[0] for p in cli.make_plan(SimpleNamespace(configs="all", bugs="all", per_cell=1, first=0))[2]} == {"s9"}
