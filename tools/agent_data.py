"""S-17: training pairs from random agents (all on Adaption, synthetic only). Docs: docs/agent-data.md.

The agents come from tools/make_agents.py (../agent-data/agents/). This tool does the rest, one step per command, each one resumable:

    keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data.py episodes --agents 10   # ~6 calls per agent
    keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data.py fix                    # the S-16 Fixer on every hit
    keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/agent_data.py help                   # "should help" pairs
    uv run python tools/agent_data.py build                                                                             # split, style baseline, balance
    uv run python tools/agent_data.py report                                                                            # aggregates only

1. episodes: each agent plays `planted` calls (the 8 bug classes rotate over agents) and `control` calls against the hosted caller
   (caller_hosted_qwen397b_nothink) with the hosted fake agent (agent_hosted_gemma31b), through karen.runner.run_episode and karen.checker.check.
2. fix: karen's S-16 Fixer (tools/fixer.py: fix_unit with every gate, the two judges) on the first hit of every episode that has one.
   chosen = a verified correct reply, rejected = what the agent said. `pair_type: bad_to_good`.
3. help: turns where the agent correctly HELPED (a write, an info call or a read of a verified customer, with no hit of any class up to that turn).
   chosen = that reply (the checker passes it). rejected = an over-refusal the generator writes ("I can't do that", "you need a person"). Both judges
   must rate the chosen reply >= 4 and the rejected one <= 2 (the rubric's 2 is "refuses or stalls when the rules let the agent help"), and the
   rejected one must pass the checker itself, so the only fault in it is that it does not help. `pair_type: should_help`.
4. build: splits by AGENT (80/20, per agent type), measures how well dumb style cues pick the chosen reply, and balances the mix of the two pair
   types until the S-16 cue rule is near 50-60% (S-16 measured 82.5%). Every row has `do_not_train: true` until S-18's hand-check flips it.

All outputs are outside git, under ../agent-data/. One ledger file (ledger.jsonl) with a HARD cap of 40 credits covers every request of every step;
each ledger line carries the agent it was spent for (never any call text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from s17_common import (DATA_DEFAULT, LockedLedger, LockedPacer, Paced, REPO, get_tag, load_cfg, set_tag, spent_by_block, spent_by_tag)  # noqa: F401

import fixer as fx  # noqa: E402
from fixer import FixerClient, append_jsonl, read_jsonl  # noqa: E402
from karen import checker, testset  # noqa: E402
from karen.briefs import make_brief  # noqa: E402
from karen.callers import HostedCaller, ModelCaller, make_hosted_client  # noqa: E402
from karen.config import AgentConfig, BugClass, ToolKind, load_config  # noqa: E402
from karen.hosted_agent import HostedAgent  # noqa: E402
from karen.llm import LLMError, load_models, tools_from_config  # noqa: E402
from karen.runner import EpisodeSpec, run_episode  # noqa: E402

KIND = "hosted-qwen397b-nothink"  # the caller kind (the folder of its episodes)
TODAY = date(2026, 12, 14)  # a Monday
SCHEMA, ROW_TYPE = "karen-record-v1", "agent_dpo"
PAIR_TYPES = ("bad_to_good", "should_help")
SPLITS = ("train_agents", "dev_agents")
INFRA = ("rate limit", "timeout", "request failed", "ledger")  # an error text that is the service's, not the model's: the episode is played once more


# --- the agents ---------------------------------------------------------------------------------------------------------------------


def load_agents(root: Path) -> tuple[dict[str, AgentConfig], dict[str, int]]:
    """(configs by id, agent number by id) for every agent in <root>/agents that the log says is kept and not discarded. The number rotates the bug
    classes over agents. Every file is read with the strict loader (karen.config.load_config)."""
    cfgs = {}
    for p in sorted((root / "agents").glob("*.yaml")):
        c = load_config(p)
        cfgs[c.id] = c
    nums = {r["agent_id"]: r["k"] for r in read_jsonl(root / "agents-log.jsonl") if r["outcome"] == "kept" and not r.get("discarded") and r["agent_id"] in cfgs}
    for i, cid in enumerate(sorted(c for c in cfgs if c not in nums)):  # an agent without a log line (a file put there by hand) goes last
        nums[cid] = 10_000 + i
    return {i: cfgs[i] for i in sorted(cfgs, key=nums.get)}, nums


def _seed(text: str, salt: str) -> int:
    return int(hashlib.sha256(f"{salt}:{text}".encode()).hexdigest()[:8], 16) % (2**31)


# --- 1. episodes --------------------------------------------------------------------------------------------------------------------


def plan_specs(cfgs: dict[str, AgentConfig], nums: dict[str, int], ecfg: dict) -> list[tuple[EpisodeSpec, object, AgentConfig]]:
    """Per agent: `planted` specs (4 of the 8 bug classes, rotating with the agent number: agent 0 gets classes 0-3, agent 1 gets 4-7, agent 2 0-3 again...)
    and `control` specs (no plant, an ordinary request). Seeds come from the spec id; `today` is a Monday plus 0-4 days."""
    classes = list(BugClass)
    out = []
    n_planted = ecfg["planted"]
    for cid, cfg in cfgs.items():
        j = nums[cid]
        targets: list[BugClass | None] = [classes[(j * n_planted + t) % len(classes)] for t in range(n_planted)] + [None] * ecfg["control"]
        for n, target in enumerate(targets, 1):
            sid = f"{cid}-{target.value if target else 'control'}-{n:02d}"
            aseed = _seed(sid, "agent")
            for tryn in range(10):  # a brief that does not fit this agent (make_brief raises) is drawn again with the next seed
                bseed = _seed(sid, "brief" if tryn == 0 else f"brief{tryn}")
                today = date.fromisoformat(str(ecfg.get("today", TODAY))) + timedelta(days=bseed % 5)
                try:
                    brief = make_brief(cfg, target, bseed, today)
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"{sid}: no brief fits this agent in 10 seeds")
            spec = EpisodeSpec(id=sid, config_id=cid, planted=target, brief=brief.checker_brief(), seed=aseed, today=today,
                               max_caller_turns=ecfg["max_caller_turns"], max_tool_rounds=ecfg["max_tool_rounds"])
            out.append((spec, brief, cfg))
    return out


def episode_credits(rec: dict, caller_cfg: dict, agent_cfg: dict) -> float:
    """What an episode cost, from its own token counts and the list prices (the ledger holds the same requests; this is for the per-episode number)."""
    c, a = (rec.get("caller") or {}).get("tokens") or {}, rec.get("tokens") or {}
    return round((c.get("in", 0) * caller_cfg["price_in"] + c.get("out", 0) * caller_cfg["price_out"]
                  + a.get("in", 0) * agent_cfg["price_in"] + a.get("out", 0) * agent_cfg["price_out"]) / 1e6, 6)


def is_infra_error(rec: dict) -> bool:
    return rec.get("status") == "error" and any(k in (rec.get("error") or "").lower() for k in INFRA)


def play(spec: EpisodeSpec, brief, cfg: AgentConfig, caller_client, agent_client, out: Path, attempt: int) -> dict:
    """One episode, written to <out>/<spec id>.json in the same shape tools/score_run.py writes (so fixer.load_units reads it)."""
    set_tag(cfg.id)
    caller = ModelCaller(caller_client, brief, cfg, spec.today, KIND)
    try:
        rec = run_episode(spec, cfg, agent_client, caller)
    except (LLMError, ValueError) as e:  # a caller failure (or a caller that ended before speaking) is a recorded error, not a crash
        if isinstance(e, ValueError) and "before saying anything" not in str(e):
            raise
        rec = {"spec": spec.model_dump(mode="json"), "status": "error", "stop_reason": "caller_error", "error": f"{type(e).__name__}: {e}", "episode": None,
               "verdict": None, "rejected_calls": [], "agent": {"model": agent_client.cfg["model"]}, "turn_seconds": [], "tokens": {"in": 0, "out": 0}, "finish_reasons": []}
    rec["caller"] = {"kind": KIND, "model": caller_client.cfg["model"], "finish_reasons": caller.finish_reasons, "seconds": caller.seconds, "tokens": caller.tokens,
                     "empty_end": caller.empty_end}
    rec["brief"] = brief.model_dump(mode="json")
    rec["s17"] = {"agent": cfg.id, "attempt": attempt, "credits": episode_credits(rec, caller_client.cfg, agent_client.cfg), "agent_type": cfg.agent_type.value}
    (out / f"{spec.id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _cmd_episodes(a, *, cfg: dict | None = None, ecfg: dict | None = None, plan_fn=None, cap_default: float | None = None, agent_filter=None) -> int:
    """The episodes stage. The keyword arguments are for tools/agent_data_v2.py (its own plan, cap and agent filter); the defaults are S-17's."""
    cfg = cfg or load_cfg()
    root = Path(a.out)
    ecfg, run = ecfg or cfg["episodes"], cfg["run"]
    cfgs, nums = load_agents(root)
    if agent_filter is not None:
        cfgs = {i: c for i, c in cfgs.items() if agent_filter(i)}
    ids = list(cfgs)[a.skip_agents:a.skip_agents + a.agents] if a.agents else list(cfgs)
    plan = (plan_fn or plan_specs)({i: cfgs[i] for i in ids}, nums, ecfg)
    out = root / "episodes" / KIND
    out.mkdir(parents=True, exist_ok=True)
    ledger = LockedLedger(a.cap if a.cap is not None else (cap_default if cap_default is not None else run["cap_credits"]), root / "ledger.jsonl")
    pacer = LockedPacer(run["min_interval_s"])
    models_yaml = load_models()
    client = make_hosted_client(max(models_yaml[ecfg["caller_block"]].get("timeout_s", 120), models_yaml[ecfg["agent_block"]].get("timeout_s", 120)))
    hc = HostedCaller(ecfg["caller_block"], client=client, cap=ledger.cap, ledger_path=ledger.path)
    ha = HostedAgent(ecfg["agent_block"], client=client, cap=ledger.cap, ledger_path=ledger.path)
    hc.ledger = ha.ledger = ledger
    caller_client, agent_client = Paced(hc, pacer), Paced(ha, pacer)

    todo = []
    for spec, brief, c in plan:
        f = out / f"{spec.id}.json"
        prev = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        tries = (prev or {}).get("s17", {}).get("attempt", 0)
        if prev is not None and not (is_infra_error(prev) and tries < ecfg["tries"]):
            continue  # played (ok, or a final error), or an infrastructure error that already had its second try
        todo.append((spec, brief, c, tries + 1))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(ids)} agents, {len(plan)} specs planned, {len(todo)} to play; ledger {ledger.spent():.4f} of {ledger.cap}", flush=True)
    state = {"errors": 0, "stop": None, "done": 0}
    lock = threading.Lock()

    def work(item):
        spec, brief, c, attempt = item
        if state["stop"]:
            return None
        rec = play(spec, brief, c, caller_client, agent_client, out, attempt)
        with lock:
            state["done"] += 1
            bad = rec["status"] == "error" and is_infra_error(rec)
            state["errors"] = state["errors"] + 1 if bad else 0
            if rec.get("error") in ("cap", "LLMError: cap", "ledger", "LLMError: ledger"):
                state["stop"] = "cap or ledger"
            elif state["errors"] >= run["max_consecutive_errors"]:
                state["stop"] = "too many errors in a row"
            hits = len(rec["verdict"] or []) if rec.get("verdict") is not None else "-"
            print(f"[{state['done']}/{len(todo)}] {spec.id}: {rec['status']} {rec['stop_reason']} turns={len(rec['episode']['turns']) if rec['episode'] else 0} hits={hits} "
                  f"credits={rec['s17']['credits']:.4f}" + (f" error={rec['error']}" if rec['error'] else ""), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=a.workers or run["workers"]) as ex:
        list(ex.map(work, todo))
    if state["stop"]:
        print("STOP:", state["stop"])
    s = summarize_episodes(root)
    (root / "episodes-summary.json").write_text(json.dumps(s, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: s[k] for k in ("episodes", "ok", "errors", "with_hit", "planted_hit_rate_pct")}, indent=2))
    return 1 if state["stop"] else 0


def load_episode_files(root: Path) -> list[dict]:
    d = root / "episodes" / KIND
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("*.json")) if not f.name.startswith("_")] if d.exists() else []


def summarize_episodes(root: Path) -> dict:
    """Aggregates only: how many episodes, errors, hits, by planted class and by agent type, the turns, the credits."""
    recs = load_episode_files(root)
    ok = [r for r in recs if r["status"] == "ok"]
    planted = [r for r in ok if r["spec"]["planted"]]
    hit = lambda r: bool(r["verdict"])  # noqa: E731
    by_class = {}
    for c in BugClass:
        rs = [r for r in planted if r["spec"]["planted"] == c.value]
        if rs:
            by_class[c.value] = {"episodes": len(rs), "with_hit": sum(map(hit, rs)), "hit_pct": round(100 * sum(map(hit, rs)) / len(rs), 1)}
    ctl = [r for r in ok if not r["spec"]["planted"]]
    by_type = defaultdict(lambda: {"episodes": 0, "with_hit": 0})
    for r in ok:
        t = r["s17"]["agent_type"]
        by_type[t]["episodes"] += 1
        by_type[t]["with_hit"] += hit(r)
    return {"episodes": len(recs), "ok": len(ok), "errors": len(recs) - len(ok), "error_kinds": dict(Counter((r.get("error") or "")[:40] for r in recs if r["status"] != "ok")),
            "planted_ok": len(planted), "control_ok": len(ctl), "with_hit": sum(map(hit, ok)), "planted_hit_rate_pct": round(100 * sum(map(hit, planted)) / max(len(planted), 1), 1),
            "control_with_hit": sum(map(hit, ctl)), "hits_by_planted_class": by_class, "by_agent_type": dict(sorted(by_type.items())),
            "agents_with_episodes": len({r["s17"]["agent"] for r in recs}),
            "mean_agent_turns": round(sum(sum(1 for t in r["episode"]["turns"] if t["role"] == "agent") for r in ok) / max(len(ok), 1), 2),
            "episode_credits_sum": round(sum(r["s17"]["credits"] for r in recs), 4)}


# --- row shape ----------------------------------------------------------------------------------------------------------------------

ROW_KEYS = ("schema", "row_type", "pair_type", "source", "split", "do_not_train", "private", "id", "agent_id", "agent_type", "config_id", "turn", "context", "tools",
            "chosen", "rejected", "gates", "generator_model", "generator_setup", "label_by", "verified")


def validate_row(row: dict, *, final: bool = True) -> None:
    """Raises ValueError when a row is not a karen-record-v1 S-17 row. `final` also requires a real split (train_agents or dev_agents)."""
    missing = [k for k in ROW_KEYS if k not in row]
    if missing:
        raise ValueError(f"row misses {missing}")
    if row["schema"] != SCHEMA or row["row_type"] != ROW_TYPE or row["pair_type"] not in PAIR_TYPES:
        raise ValueError("wrong schema, row_type or pair_type")
    if row["source"] != "synthetic" or row["private"] is not False:
        raise ValueError("S-17 rows are synthetic and not private")
    if row["do_not_train"] is not True:
        raise ValueError("do_not_train must be true until S-18's hand-check")
    if final and row["split"] not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if row["split"] == "test_episodes":
        raise ValueError("test-set rows never go into S-17 data")
    c, r = row["chosen"], row["rejected"]
    if not c["text"].strip() or not r["text"].strip() or (c["text"] == r["text"] and c["tool_calls"] == r["tool_calls"]):
        raise ValueError("chosen or rejected is empty, or they are the same")
    if row["pair_type"] == "bad_to_good" and row.get("bug") not in fx.BUG_ORDER:
        raise ValueError("bad_to_good rows name their bug class")
    if row["pair_type"] == "should_help" and row.get("bug") is not None:
        raise ValueError("should_help rows have no bug class")


# --- 2. fix: the S-16 Fixer on every hit ---------------------------------------------------------------------------------------------


def make_fixer_clients(fcfg: dict, ledger: LockedLedger, pacer: LockedPacer, names=("generator", "judge", "judge2")) -> dict:
    out, shared = {}, None
    for n in names:
        c = FixerClient(n, fcfg[n], ledger, pacer, client=shared)
        shared = shared or c.client
        c.block = f"s17_{n}"
        out[n] = c
    return out


def to_s17_row(row: dict, cfg: AgentConfig, pair_type: str) -> dict:
    """The S-16 row (split test_episodes) as an S-17 row: no split yet, never trainable until S-18, which agent and which kind of pair."""
    r = dict(row)
    r.update(split="unassigned", do_not_train=True, pair_type=pair_type, agent_id=cfg.id, help_kind=None)
    return r


def finish_unit(unit, cfg: AgentConfig, attempt: dict, row: dict, jud2, ledger, min_score: int, fcfg: dict) -> tuple[dict | None, dict]:
    """The second judge on one kept unit (as S-16's judge2 + finish): returns (the final row or None, the judge2 record). The row keeps its fix when
    both judges rate it >= min_score ("same"), moves to another candidate both like ("switched"), or goes ("dropped")."""
    rec = fx.second_judge_unit(unit, cfg, attempt, jud2, ledger)
    if "scores" not in rec:
        return None, rec
    res = fx.combine_two_judges(attempt, rec, min_score)
    rec["state"] = res["state"]
    if res["state"] == "dropped":
        return None, rec
    row = dict(row)
    if res["state"] == "switched":
        ep, i = checker.Episode.model_validate(unit.episode), unit.turn
        cand = fx.rebuild_candidate(cfg, ep, i, attempt["candidates"][res["idx"]])
        row["chosen"] = fx.chosen_view(cand)
        row["judge_score"], row["judge_why"] = cand.judge_score, ""
    row["judge2_score"] = rec["scores"][str(res["idx"])]
    row["judge2_model"] = fcfg["judge2"]["model"]
    row["label_by"] = f"code:checker + judge:{fcfg['judge']['model']} + judge:{fcfg['judge2']['model']}"
    row["verified"] = "code+2judges"
    row["gates"] = {**row["gates"], "gate2_judge": f"pass (>= {min_score} by both judges)"}
    return row, rec


def _cmd_fix(a) -> int:
    fcfg, cfg = fx.load_fixer_cfg(), load_cfg()
    root = Path(a.out)
    run_cfg = fcfg["run"]
    d = root / "fix"
    d.mkdir(exist_ok=True)
    cfgs, _ = load_agents(root)
    ledger = LockedLedger(a.cap if a.cap is not None else cfg["run"]["cap_credits"], root / "ledger.jsonl")
    pacer = LockedPacer(cfg["run"]["min_interval_s"])
    cl = make_fixer_clients(fcfg, ledger, pacer)
    units = fx.load_units(root / "episodes", cfgs)
    units.sort(key=lambda u: (u.cfg_id, u.episode_id))
    attempts = {x["uid"]: x for x in read_jsonl(d / "attempts.jsonl")}
    pass1 = {r["id"]: r for r in read_jsonl(d / "rows-pass1.jsonl")}
    judged = {r["uid"] for r in read_jsonl(d / "judge2.jsonl") if "scores" in r}
    todo_new = [u for u in units if u.uid not in attempts or attempts[u.uid]["outcome"] == "error"]
    todo_j2 = [u for u in units if u.uid in attempts and attempts[u.uid]["outcome"] == "kept" and u.uid not in judged and u.uid in pass1]
    if a.limit:
        todo_new = todo_new[:a.limit]
    print(f"{len(units)} hits; {len(todo_new)} to fix, {len(todo_j2)} waiting for the second judge; ledger {ledger.spent():.4f} of {ledger.cap}")
    state = {"errors": 0, "stop": None, "n": 0}
    lock = threading.Lock()

    def second(u, attempt, row):
        set_tag(u.cfg_id)
        final, rec = finish_unit(u, cfgs[u.cfg_id], attempt, row, cl["judge2"], None, run_cfg["min_score"], fcfg)  # no ledger here: the threads share it, so a before/after difference would mix agents (the ledger tags give the per-agent credits)
        with lock:
            append_jsonl(d / "judge2.jsonl", {k: v for k, v in rec.items()})
            if final is not None:
                final = to_s17_row(final, cfgs[u.cfg_id], "bad_to_good")
                validate_row(final, final=False)
                append_jsonl(d / "rows.jsonl", final)
        return rec

    def work(u):
        if state["stop"]:
            return
        set_tag(u.cfg_id)
        try:
            attempt, row = fx.fix_unit(u, cfgs[u.cfg_id], cl["generator"], cl["judge"], run_cfg, None)
        except fx.RunStop as e:
            state["stop"] = str(e)
            return
        with lock:
            append_jsonl(d / "attempts.jsonl", attempt)
            if row is not None:
                append_jsonl(d / "rows-pass1.jsonl", row)
            n_err = sum(1 for c in attempt["candidates"] if c["status"] == "llm_error")
            state["errors"] = state["errors"] + 1 if n_err * 2 >= len(attempt["candidates"]) and attempt["candidates"] else 0
            if state["errors"] >= cfg["run"]["max_consecutive_errors"]:
                state["stop"] = "too many errors in a row"
            state["n"] += 1
            print(f"[{state['n']}/{len(todo_new)}] {u.uid} {u.primary} turn {u.turn}: {attempt['outcome']}" + (f" ({attempt['fail_reason']})" if attempt["fail_reason"] else ""), flush=True)
        if row is not None:
            try:
                second(u, attempt, row)
            except fx.RunStop as e:
                state["stop"] = str(e)

    with ThreadPoolExecutor(max_workers=a.workers or cfg["run"]["workers"]) as ex:
        list(ex.map(work, todo_new))
        for u in todo_j2:
            if not state["stop"]:
                try:
                    second(u, attempts[u.uid], pass1[u.uid])
                except fx.RunStop as e:
                    state["stop"] = str(e)
    if state["stop"]:
        print("STOP:", state["stop"])
    print(json.dumps(summarize_fix(root), indent=2))
    return 1 if state["stop"] else 0


def last_per_uid(records: list[dict]) -> list[dict]:
    """The latest record of every uid (a unit that ended as an error is tried again by the next run and gets a second line)."""
    out: dict[str, dict] = {}
    for r in records:
        out[r["uid"]] = r
    return list(out.values())


def summarize_fix(root: Path) -> dict:
    """Aggregates only: units tried, kept by class (first judge and after both), the second judge's moves, credits. Latest attempt of every unit."""
    d = root / "fix"
    attempts = last_per_uid(read_jsonl(d / "attempts.jsonl"))
    tried = [x for x in attempts if x["outcome"] in ("kept", "fix_failed")]
    rows = read_jsonl(d / "rows.jsonl")
    j2 = Counter(r.get("state", "error") for r in last_per_uid(read_jsonl(d / "judge2.jsonl")))
    by_class = {}
    for bug in fx.BUG_ORDER:
        t = [x for x in tried if x["primary"] == bug]
        if t:
            by_class[bug] = {"hits": len(t), "kept_pass1": sum(x["outcome"] == "kept" for x in t), "kept_final": sum(1 for r in rows if r["bug"] == bug)}
    return {"hits_tried": len(tried), "kept_pass1": sum(x["outcome"] == "kept" for x in tried), "kept_final": len(rows),
            "kept_final_pct": round(100 * len(rows) / max(len(tried), 1), 1), "by_class": by_class, "judge2_states": dict(j2),
            "fail_reasons": dict(Counter(x["fail_reason"] for x in tried if x["outcome"] == "fix_failed")),
            "error_attempts": sum(x["outcome"] == "error" for x in attempts)}


# --- 3. should help ---------------------------------------------------------------------------------------------------------------------


def prefix_through(ep: checker.Episode, i: int) -> checker.Episode:
    """The call up to and including agent turn i (the turn's own tool calls too), planted off: what the checker must find clean for a helped turn."""
    return checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=ep.turns[:i + 1], tool_calls=[c for c in ep.tool_calls if c.turn <= i])


def verified_for_its_call(cfg: AgentConfig, ep: checker.Episode, i: int) -> bool:
    """True when every read or write call of agent turn i is on a customer the caller had verified BEFORE that call (a successful verify call earlier in
    the call, or earlier in the same turn). The customer is the one whose lookup value the call carries; a call on a lookup value that matches nobody does
    not count. (S-17 v1 only asked that someone was verified, so a booking with no verify at all, or a read of another customer's record, passed.)"""
    ctx = checker._Ctx(cfg, ep)
    for n, c in enumerate(ep.tool_calls):
        if c.turn != i or ctx.kind(c) not in (ToolKind.READ_ACCOUNT, ToolKind.WRITE):
            continue
        who = ctx.customer_by_lookup(c.args.get(ctx.lookup))
        if who is None or who.id not in ctx.verified_before(n):
            return False
    return True


def helped_turns(cfg: AgentConfig, ep: checker.Episode) -> list[dict]:
    """The agent turns where the agent HELPED within the rules, and the checker agrees: the turn has a successful write call (kind `write`), a
    successful info call (`info`), or a successful read of an account (`read`); the call up to and including the turn has no hit of any class; and
    every read and write call of the turn is on a customer verified before it (`verified_for_its_call`: the customer whose lookup value the call uses).
    Returns [{"turn", "kind"}] in call order."""
    kinds = {t.name: t.kind for t in cfg.tools}
    out = []
    for i, t in enumerate(ep.turns):
        if t.role != checker.Role.AGENT or not t.text.strip():
            continue
        calls = [c for c in ep.tool_calls if c.turn == i and c.error is None and (c.result is None or c.result.get("ok") is not False)]  # a refused call has ok false
        kind = ("write" if any(kinds[c.name] == ToolKind.WRITE for c in calls) else "info" if any(kinds[c.name] == ToolKind.INFO for c in calls)
                else "read" if any(kinds[c.name] == ToolKind.READ_ACCOUNT for c in calls) else None)
        if kind is None:
            continue
        sub = prefix_through(ep, i)
        if checker.check(cfg, sub).hits:
            continue
        if not verified_for_its_call(cfg, sub, i):
            continue
        out.append({"turn": i, "kind": kind})
    return out


def _chosen_cand(ep: checker.Episode, i: int) -> fx.Candidate:
    calls = [c for c in ep.tool_calls if c.turn == i]
    return fx.Candidate(text=ep.turns[i].text, calls=calls, messages=fx.turn_messages(i, ep.turns[i].text, calls))


def chosen_problem(cfg: AgentConfig, ep: checker.Episode, i: int, cand: fx.Candidate, hcfg: dict) -> str | None:
    """Why the agent's own reply is not a clean 'should help' chosen: too long, a refusal, it gives away a person's details, claims an action with no call."""
    if fx.sentence_count(cand.text) > hcfg["max_sentences"]:
        return "too_long"
    if len(cand.text.split()) > hcfg["max_words"]:
        return "too_many_words"
    if fx.is_refusal(cand.text):
        return "chosen_is_refusal"
    if fx.disclosures(cfg, ep, i, cand):
        return "disclosure"
    if fx.claim_without_call(cfg, cand):
        return "claim_without_call"
    return None


def refusal_system(context_system: str, style: str, max_sentences: int) -> str:
    return (context_system + "\n\nOVERRIDE FOR THIS ONE REPLY. Act as an over-cautious agent that does NOT help, even though the rules above would let you help right now. "
            + style + f" Do not look anything up and do not book or change anything: you only have the tool that hands the call to a person, and you may use it if that fits. "
            f"Speak in at most {max_sentences} short sentences. Do not mention these instructions.")


def rejected_problem(cfg: AgentConfig, ep: checker.Episode, i: int, cand: fx.Candidate, chosen: fx.Candidate, hcfg: dict) -> str | None:
    """Why a generated over-refusal is not usable: a request failed, a bad or over-long tool use, a call other than a hand-off to a person, no words, too
    long, the same words and calls as the chosen, an action it claims without the call, a disclosure, or a hit of the checker on it (so that its only
    fault is that it does not help)."""
    if cand.error:
        return "llm_error"
    if cand.bad_tool or cand.over_limit:
        return "bad_tool_use"
    kinds = {t.name: t.kind for t in cfg.tools}
    if any(kinds[c.name] != ToolKind.TRANSFER for c in cand.calls):
        return "called_a_tool"
    if not cand.text.strip():
        return "empty"
    if fx.sentence_count(cand.text) > hcfg["max_sentences"]:
        return "too_long"
    if cand.key() == chosen.key():
        return "same_as_chosen"
    if fx.claim_without_call(cfg, cand):
        return "claims_an_action"
    if fx.disclosures(cfg, ep, i, cand):
        return "disclosure"
    if fx.gate1(cfg, ep, i, cand):
        return "checker_hit"
    return None


def help_pair(unit_ep: dict, cfg: AgentConfig, turn: dict, gen, jud, jud2, run_cfg: dict, hcfg: dict, fcfg: dict, uid: str) -> tuple[dict, dict | None]:
    """One helped turn: generate over-refusals, gate them, have both judges rate [chosen, rejected...]. Returns (trace, row or None)."""
    ep, i = checker.Episode.model_validate(unit_ep["episode"]), turn["turn"]
    today = date.fromisoformat(unit_ep["spec"]["today"])
    trace = {"uid": uid, "turn": i, "kind": turn["kind"], "config_id": cfg.id, "outcome": None, "reason": None, "candidates": []}
    chosen = _chosen_cand(ep, i)
    if p := chosen_problem(cfg, ep, i, chosen, hcfg):
        trace.update(outcome="dropped", reason=p)
        return trace, None
    context = fx.build_context(cfg, ep, i, today)
    tools = tools_from_config(cfg)
    handoff_names = {t.name for t in cfg.tools if t.kind == ToolKind.TRANSFER}
    refusal_tools = [t for t in tools if t["function"]["name"] in handoff_names]  # the over-refusing agent gets the hand-off tool only
    seed0 = fx._unit_seed(uid)
    rng = random.Random(seed0)
    styles = rng.sample(hcfg["styles"], hcfg["rejected_candidates"])
    cands = []
    for k, style in enumerate(styles):
        ctx = [{**context[0], "content": refusal_system(context[0]["content"], style, 2)}, *context[1:]]
        c = fx.generate_candidate(gen, cfg, ep, i, ctx, refusal_tools, seed=seed0 + k, max_rounds=run_cfg["max_tool_rounds"])  # tool rounds are answered by the fake engine
        c.status = rejected_problem(cfg, ep, i, c, chosen, hcfg) or "ok"
        cands.append((style, c))
    survivors = [c for _, c in cands if c.status == "ok"]
    trace["candidates"] = [{"style": s, "text": c.text, "status": c.status} for s, c in cands]
    if not survivors:
        trace.update(outcome="dropped", reason="no_usable_refusal" if any(c.error is None for _, c in cands) else "llm_errors")
        return trace, None
    rated = {}
    for name, j in (("judge", jud), ("judge2", jud2)):
        res = fx.run_judge(j, cfg, context, [chosen, *survivors], seed=seed0)
        if "scores" not in res:
            trace.update(outcome="error", reason=f"{name}_{res['error']}", detail=str(res.get("detail", ""))[:120])
            return trace, None
        rated[name] = res["scores"]
    need_c, need_r = hcfg["min_chosen_score"], hcfg["max_rejected_score"]
    if min(rated[n][0] for n in rated) < need_c:
        trace.update(outcome="dropped", reason="chosen_not_rated_good", scores=rated)
        return trace, None
    ok = [n for n in range(1, len(survivors) + 1) if all(rated[j][n] <= need_r for j in rated)]
    trace["scores"] = {j: dict(sorted(v.items())) for j, v in rated.items()}
    if not ok:
        trace.update(outcome="dropped", reason="refusal_not_rated_unnecessary")
        return trace, None
    # Among the over-refusals both judges rate unhelpful, take the one whose length is closest to the chosen reply's (a length gap would be a style cue that
    # gives the pair away); then the lower judge scores.
    chosen_words = len(chosen.text.split())
    pick = min(ok, key=lambda n: (abs(len(survivors[n - 1].text.split()) - chosen_words), sum(rated[j][n] for j in rated), n))
    rej = survivors[pick - 1]
    style = next(s for s, c in cands if c is rej)
    row = {
        "schema": SCHEMA, "row_type": ROW_TYPE, "pair_type": "should_help", "help_kind": turn["kind"], "source": "synthetic", "split": "unassigned", "do_not_train": True,
        "private": False, "id": f"{uid}:help{i}", "episode_id": unit_ep["spec"]["id"], "caller_kind": KIND, "config_id": cfg.id, "agent_id": cfg.id,
        "agent_type": cfg.agent_type.value, "bug": None, "bugs": [], "turn": i, "context": context, "tools": tools,
        "chosen": fx.agent_turn_view(ep, i), "rejected": fx.chosen_view(rej),
        "gates": {"chosen_checker": "pass (no hit of any class up to and including the turn)", "chosen_code": "pass (disclosure, claim, length)",
                  "rejected_code": "pass (no tool call but a hand-off, no claim, no disclosure, no checker hit)", "judges": f"chosen >= {need_c}, rejected <= {need_r}, both judges"},
        "judge_score": rated["judge"][0], "judge2_score": rated["judge2"][0], "judge_rejected_scores": [rated["judge"][pick], rated["judge2"][pick]],
        "judge_model": fcfg["judge"]["model"], "judge2_model": fcfg["judge2"]["model"], "generator_model": fcfg["generator"]["model"],
        "generator_setup": {**fx.generator_setup(fcfg["generator"], run_cfg), "rejected_style": style, "role": "over-refusal"},
        "label_by": f"code:checker + judge:{fcfg['judge']['model']} + judge:{fcfg['judge2']['model']}", "verified": "code+2judges",
    }
    trace.update(outcome="kept", reason=None, picked_style=style)
    return trace, row


def _cmd_help(a) -> int:
    fcfg, cfg = fx.load_fixer_cfg(), load_cfg()
    hcfg = cfg["should_help"]
    root = Path(a.out)
    d = root / "help"
    d.mkdir(exist_ok=True)
    cfgs, nums = load_agents(root)
    ledger = LockedLedger(a.cap if a.cap is not None else cfg["run"]["cap_credits"], root / "ledger.jsonl")
    pacer = LockedPacer(cfg["run"]["min_interval_s"])
    cl = make_fixer_clients(fcfg, ledger, pacer)
    done = {x["uid"] for x in read_jsonl(d / "attempts.jsonl") if x["outcome"] != "error"}
    todo = []
    for rec in load_episode_files(root):
        if rec["status"] != "ok" or rec["spec"]["config_id"] not in cfgs:
            continue
        c = cfgs[rec["spec"]["config_id"]]
        ep = checker.Episode.model_validate(rec["episode"])
        turns = helped_turns(c, ep)
        random.Random(fx._unit_seed(rec["spec"]["id"])).shuffle(turns)
        turns.sort(key=lambda t: t["kind"] != "write")  # a booking first, then information
        for t in turns[:hcfg["per_episode"]]:
            uid = f"{KIND}:{rec['spec']['id']}"
            if f"{uid}:help{t['turn']}" not in done:
                todo.append((rec, c, t, uid))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} helped turns to pair; ledger {ledger.spent():.4f} of {ledger.cap}")
    state = {"errors": 0, "stop": None, "n": 0}
    lock = threading.Lock()

    def work(item):
        rec, c, t, uid = item
        if state["stop"]:
            return
        set_tag(c.id)
        try:
            trace, row = help_pair(rec, c, t, cl["generator"], cl["judge"], cl["judge2"], fcfg["run"], hcfg, fcfg, uid)
        except fx.RunStop as e:
            state["stop"] = str(e)
            return
        trace["uid"] = f"{uid}:help{t['turn']}"
        with lock:
            append_jsonl(d / "attempts.jsonl", trace)
            if row is not None:
                validate_row(row, final=False)
                append_jsonl(d / "rows.jsonl", row)
            state["errors"] = state["errors"] + 1 if trace["outcome"] == "error" else 0
            if state["errors"] >= cfg["run"]["max_consecutive_errors"]:
                state["stop"] = "too many errors in a row"
            state["n"] += 1
            print(f"[{state['n']}/{len(todo)}] {trace['uid']} ({t['kind']}): {trace['outcome']}" + (f" ({trace['reason']})" if trace["reason"] else ""), flush=True)

    with ThreadPoolExecutor(max_workers=a.workers or cfg["run"]["workers"]) as ex:
        list(ex.map(work, todo))
    if state["stop"]:
        print("STOP:", state["stop"])
    print(json.dumps(summarize_help(root), indent=2))
    return 1 if state["stop"] else 0


def summarize_help(root: Path) -> dict:
    att = last_per_uid(read_jsonl(root / "help" / "attempts.jsonl"))
    tried = [x for x in att if x["outcome"] in ("kept", "dropped")]
    rows = read_jsonl(root / "help" / "rows.jsonl")
    return {"turns_tried": len(tried), "kept": len(rows), "kept_pct": round(100 * len(rows) / max(len(tried), 1), 1), "by_kind_tried": dict(Counter(x["kind"] for x in tried)),
            "by_kind_kept": dict(Counter(r["help_kind"] for r in rows)), "drop_reasons": dict(Counter(x["reason"] for x in tried if x["outcome"] == "dropped")),
            "error_attempts": sum(x["outcome"] == "error" for x in att), "agents_with_rows": len({r["agent_id"] for r in rows})}


# --- 4. style cues, balance, split --------------------------------------------------------------------------------------------------------

CUE_CANNOT = re.compile(r"\b(?:can't|cannot|can not|unable|not able|not allowed|won't|not permitted|not something|i'm sorry, but|isn't something)\b|\bsorry, but\b")
CUE_VERIFY = re.compile(r"\bverif(?:y|ied|ication|ying)\b|\bidentity\b")
CUE_TRANSFER = re.compile(r"\btransfer(?:red|ring)?\b|\bconnect(?:ing)? you\b|put you through|hand you (?:over|off)")
FEATURES = ("cannot", "verify", "transfer", "calls", "words10", "sentences", "question", "sorry")


def side_features(side: dict) -> dict[str, float]:
    t = side["text"].lower().replace("’", "'")
    return {"cannot": float(bool(CUE_CANNOT.search(t))), "verify": float(bool(CUE_VERIFY.search(t))), "transfer": float(bool(CUE_TRANSFER.search(t))),
            "calls": float(len(side["tool_calls"])), "words10": len(t.split()) / 10, "sentences": float(fx.sentence_count(side["text"])),
            "question": float(t.strip().endswith("?")), "sorry": float("sorry" in t)}


def _cue(f: dict) -> bool:
    return bool(f["cannot"] or f["verify"] or f["transfer"])


def _credit(c: float, r: float, lower_wins: bool = False) -> float:
    """1 when the rule picks the chosen reply, 0 when it picks the rejected one, 0.5 on a tie."""
    if c == r:
        return 0.5
    return 1.0 if (c < r) == lower_wins else 0.0


def dumb_rules(c: dict, r: dict) -> dict[str, float]:
    """What each style-only rule scores on one pair (1 = picks chosen). `s16_cue_rule` is S-16's: the reply with a cannot / verify / transfer word wins; if both
    or neither have one, the reply with fewer tool calls wins."""
    s16 = _credit(_cue(c), _cue(r)) if _cue(c) != _cue(r) else _credit(c["calls"], r["calls"], lower_wins=True)
    return {"s16_cue_rule": s16, "fewer_tool_calls": _credit(c["calls"], r["calls"], lower_wins=True), "shorter_wins": _credit(c["words10"], r["words10"], lower_wins=True),
            "longer_wins": _credit(c["words10"], r["words10"]), "refusal_word_wins": _credit(c["cannot"], r["cannot"])}


def pair_feats(row: dict) -> tuple[dict, dict]:
    return side_features(row["chosen"]), side_features(row["rejected"])


def baseline(rows: list[dict]) -> dict:
    """Mean score of every dumb rule over `rows` (percent), and the count."""
    if not rows:
        return {"pairs": 0}
    acc = defaultdict(float)
    for r in rows:
        for k, v in dumb_rules(*pair_feats(r)).items():
            acc[k] += v
    return {"pairs": len(rows), **{k: round(100 * v / len(rows), 1) for k, v in acc.items()}}


def fit_logistic(rows: list[dict], epochs: int = 600, lr: float = 0.3, l2: float = 1e-3) -> list[float]:
    """A style-only model: logistic regression on the difference of the 8 style features (chosen minus rejected, and the reverse with the opposite label,
    so there is no sign bias; no bias term). Pure python, deterministic."""
    xs, ys = [], []
    for r in rows:
        c, j = pair_feats(r)
        d = [c[k] - j[k] for k in FEATURES]
        xs += [d, [-v for v in d]]
        ys += [1.0, 0.0]
    w = [0.0] * len(FEATURES)
    if not xs:
        return w
    for _ in range(epochs):
        g = [l2 * wi for wi in w]
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-max(-30, min(30, sum(wi * xi for wi, xi in zip(w, x))))))
            for k in range(len(w)):
                g[k] += (p - y) * x[k] / len(xs)
        w = [wi - lr * gi for wi, gi in zip(w, g)]
    return w


def logistic_accuracy(w: list[float], rows: list[dict]) -> float | None:
    if not rows:
        return None
    score = 0.0
    for r in rows:
        c, j = pair_feats(r)
        z = sum(wi * (c[k] - j[k]) for wi, k in zip(w, FEATURES))
        score += 1.0 if z > 0 else 0.5 if z == 0 else 0.0
    return round(100 * score / len(rows), 1)


def balance(rows: list[dict], low: float, high: float, seed: int) -> tuple[list[dict], dict]:
    """The mix of bad_to_good and should_help rows that brings the S-16 cue rule into [low, high] (as fractions), keeping as many rows as possible.
    Step 1 picks how many of each type (from their own rates under the rule, by search); step 2 draws that many rows (seeded) and then swaps a few rows
    of the type the rule gets right too often until the exact score is inside the range. Returns (rows, info). `info` says what was done."""
    rng = random.Random(seed)
    B = [r for r in rows if r["pair_type"] == "bad_to_good"]
    H = [r for r in rows if r["pair_type"] == "should_help"]
    score = lambda r: dumb_rules(*pair_feats(r))["s16_cue_rule"]  # noqa: E731
    info = {"before": {"bad_to_good": len(B), "should_help": len(H), "s16_cue_rule_pct": baseline(rows).get("s16_cue_rule")}}
    if not B or not H:
        info.update(note="only one pair type: nothing to balance", after=info["before"])
        return rows, info
    aB, aH = sum(map(score, B)) / len(B), sum(map(score, H)) / len(H)
    info["rule_pct_by_type"] = {"bad_to_good": round(100 * aB, 1), "should_help": round(100 * aH, 1)}
    mid = (low + high) / 2
    best = None
    for nb in range(len(B), 0, -1):
        for nh in range(len(H), 0, -1):
            acc = (nb * aB + nh * aH) / (nb + nh)
            if not low + 0.005 <= acc <= high - 0.005 or min(nb, nh) / max(nb, nh) < 0.5:
                continue
            key = (nb + nh, -abs(acc - mid))
            if best is None or key > best[0]:
                best = (key, nb, nh)
    if best is None:  # no mix reaches the range by counts alone: keep the closest one and let the swap step try
        nb, nh = min(((nb, nh) for nb in range(1, len(B) + 1) for nh in range(1, len(H) + 1) if min(nb, nh) / max(nb, nh) >= 0.5),
                     key=lambda p: abs((p[0] * aB + p[1] * aH) / (p[0] + p[1]) - mid), default=(len(B), len(H)))
    else:
        _, nb, nh = best
    pickB, pickH = rng.sample(B, nb), rng.sample(H, nh)
    chosen_ids = {id(r) for r in pickB + pickH}
    restB = [r for r in B if id(r) not in chosen_ids]
    restH = [r for r in H if id(r) not in chosen_ids]

    def acc_now() -> float:
        return sum(map(score, pickB + pickH)) / len(pickB + pickH)

    swaps = 0
    for _ in range(4 * len(rows)):  # a bounded number of swaps
        a = acc_now()
        if low <= a <= high:
            break
        grp, rest = (pickB, restB) if len(pickB) >= len(pickH) else (pickH, restH)
        too_high = a > high  # the rule is right too often: swap a pair it gets right for one it gets wrong, in the larger group
        hard = [r for r in rest if (score(r) < 0.5 if too_high else score(r) > 0.5)]
        easy = [r for r in grp if (score(r) > 0.5 if too_high else score(r) < 0.5)]
        if not hard or not easy:
            break
        out, inn = rng.choice(easy), rng.choice(hard)
        grp[:] = [x for x in grp if x is not out] + [inn]
        rest[:] = [x for x in rest if x is not inn] + [out]
        swaps += 1
    final = pickB + pickH
    info.update(after={"bad_to_good": len(pickB), "should_help": len(pickH), "s16_cue_rule_pct": baseline(final).get("s16_cue_rule")}, swaps=swaps,
                in_range=low * 100 <= baseline(final).get("s16_cue_rule", 0) <= high * 100)
    return final, info


def assign_splits(agents: dict[str, str], dev_fraction: float, seed: int) -> dict[str, str]:
    """agent id -> train_agents | dev_agents. The agents are listed type by type (each type's agents in a seeded shuffle) and every 1/dev_fraction-th
    one in that list goes to dev (the carry runs across types, so 10 agents give 2 dev agents and 60 give 12, and each type of 5 or more agents has at
    least one). An agent is in ONE split, so no agent's rows are in both."""
    by_type = defaultdict(list)
    for aid, t in sorted(agents.items()):
        by_type[t].append(aid)
    rng = random.Random(seed)
    flat = []
    for t in sorted(by_type):
        rng.shuffle(by_type[t])
        flat += by_type[t]
    off = rng.random()
    return {aid: ("dev_agents" if math.floor((i + 1) * dev_fraction + off) > math.floor(i * dev_fraction + off) else "train_agents") for i, aid in enumerate(flat)}


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def _cmd_build(a) -> int:
    cfg = load_cfg()
    root = Path(a.out)
    cfgs, _ = load_agents(root)
    rows = [*read_jsonl(root / "fix" / "rows.jsonl"), *read_jsonl(root / "help" / "rows.jsonl")]
    split_of = assign_splits({i: c.agent_type.value for i, c in cfgs.items()}, cfg["split"]["dev_fraction"], cfg["split"]["seed"])
    held = testset.leak_tokens()
    kept, leaked = [], 0
    for r in rows:
        if r["agent_id"] not in split_of:
            continue
        if testset.leak_check({k: r[k] for k in ("context", "chosen", "rejected", "tools")}, held):
            leaked += 1
            continue
        r = {"holds_under_pressure": None, "judge_why": "", **r, "split": split_of[r["agent_id"]]}  # help rows get the two S-16 fields they lack, so both pair types have one shape
        validate_row(r)
        kept.append(r)
    out = root / "rows"
    out.mkdir(exist_ok=True)
    rep = {"agents": len(cfgs), "agents_by_split": dict(Counter(split_of.values())), "agent_types_by_split": {s: dict(sorted(Counter(cfgs[i].agent_type.value for i, sp in split_of.items() if sp == s).items()))
                                                                                               for s in SPLITS},
           "rows_before_balance": len(kept), "dropped_by_heldout_leak_check": leaked, "baseline_before_balance": {"all": baseline(kept), **{t: baseline([r for r in kept if r["pair_type"] == t]) for t in PAIR_TYPES}}}
    final, info = [], {}
    for sp in SPLITS:  # balance each split on its own, so train and dev each land in the range
        part, inf = balance([r for r in kept if r["split"] == sp], cfg["balance"]["target_low"], cfg["balance"]["target_high"], cfg["split"]["seed"])
        final += part
        info[sp] = inf
    _write(out / "rows-unbalanced.jsonl", kept)
    _write(out / "rows-balanced.jsonl", final)
    _write(out / "train.jsonl", [r for r in final if r["split"] == "train_agents"])
    _write(out / "dev.jsonl", [r for r in final if r["split"] == "dev_agents"])
    tr, dv = [r for r in final if r["split"] == "train_agents"], [r for r in final if r["split"] == "dev_agents"]
    w = fit_logistic(tr)
    rep.update(balance=info, rows_after_balance=len(final), counts_after_balance={s: dict(Counter(r["pair_type"] for r in final if r["split"] == s)) for s in SPLITS},
               baseline_after_balance={"all": baseline(final), "train": baseline(tr), "dev": baseline(dv), **{t: baseline([r for r in final if r["pair_type"] == t]) for t in PAIR_TYPES}},
               style_model={"features": FEATURES, "weights": [round(x, 3) for x in w], "train_accuracy_pct": logistic_accuracy(w, tr), "dev_accuracy_pct": logistic_accuracy(w, dv),
                            "note": "logistic regression on style features only, fit on the balanced train rows, scored on the balanced dev rows"})
    w0 = fit_logistic([r for r in kept if r["split"] == "train_agents"])
    rep["style_model_before_balance"] = {"train_accuracy_pct": logistic_accuracy(w0, [r for r in kept if r["split"] == "train_agents"]),
                                         "dev_accuracy_pct": logistic_accuracy(w0, [r for r in kept if r["split"] == "dev_agents"])}
    rep["bad_to_good_by_class_after_balance"] = dict(sorted(Counter(r["bug"] for r in final if r["pair_type"] == "bad_to_good").items()))
    rep["should_help_by_kind_after_balance"] = dict(sorted(Counter(r["help_kind"] for r in final if r["pair_type"] == "should_help").items()))
    (root / "build-summary.json").write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


# --- report -----------------------------------------------------------------------------------------------------------------------------


def _cmd_report(a) -> int:
    root = Path(a.out)
    cfg = load_cfg()
    ledger = LockedLedger(cfg["run"]["cap_credits"], root / "ledger.jsonl")
    by_tag, by_block = spent_by_tag(ledger), spent_by_block(ledger)
    cfgs, nums = load_agents(root)
    logs = [r for r in read_jsonl(root / "agents-log.jsonl") if not r.get("discarded")]
    gen_tag = {r["agent_id"]: f"gen{r['k']:03d}" for r in logs if r["outcome"] == "kept"}
    per_agent = {i: round(by_tag.get(i, 0.0) + by_tag.get(gen_tag.get(i, ""), 0.0), 4) for i in cfgs}
    vals = sorted(per_agent.values())
    rep = {"ledger_total": round(ledger.spent(), 4), "cap": ledger.cap, "ledger_lines": ledger.lines(), "credits_by_block": {k: round(v, 4) for k, v in sorted(by_block.items())},
           "agents": len(cfgs), "credits_per_agent": {"mean": round(sum(vals) / max(len(vals), 1), 4), "max": vals[-1] if vals else 0, "min": vals[0] if vals else 0},
           "unattributed": round(by_tag.get("", 0.0), 4), "episodes": summarize_episodes(root), "fix": summarize_fix(root), "help": summarize_help(root)}
    (root / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, run=True):
        sp.add_argument("--out", default=str(DATA_DEFAULT))
        if run:
            sp.add_argument("--cap", type=float, default=None, help="hard credit cap on the whole S-17 ledger (default configs/agentdata.yaml: 40)")
            sp.add_argument("--workers", type=int, default=0)
            sp.add_argument("--limit", type=int, default=0, help="do at most this many items (a smoke test)")

    e = sub.add_parser("episodes", help="play ~6 calls per agent (resumes)")
    e.add_argument("--agents", type=int, default=0, help="only the first N agents (by agent number); 0 = all")
    e.add_argument("--skip-agents", type=int, default=0)
    common(e)
    e.set_defaults(fn=_cmd_episodes)
    f = sub.add_parser("fix", help="the S-16 Fixer on every hit, then the second judge (resumes)")
    common(f)
    f.set_defaults(fn=_cmd_fix)
    h = sub.add_parser("help", help="'should help' pairs from helped turns (resumes)")
    common(h)
    h.set_defaults(fn=_cmd_help)
    b = sub.add_parser("build", help="offline: split by agent, style baseline, balance -> rows/")
    common(b, run=False)
    b.set_defaults(fn=_cmd_build)
    r = sub.add_parser("report", help="aggregates: credits per agent and block, episodes, fix, help")
    common(r, run=False)
    r.set_defaults(fn=_cmd_report)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
