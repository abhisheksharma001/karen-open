"""S-5b early check: does a strong hosted teacher trigger planted bugs clearly more often than the untouched 9B?

For each built config (2) x each bug class (8): one planted episode (the agent prompt with that plant, a caller brief that
hunts the same class, fixed seeds) per caller, plus 2 control episodes per config (no plant, a control brief), all of that
--reps times (default 3; every rep has its own brief seeds and its own agent seed). The agent is the real Gemma on port 8411.
Callers: qwen9b-local (port 8412) and two Adaption teachers, teacher-qwen397b-nothink and teacher-glm52 (cost credits; the cap is
on the whole ledger file). teacher-qwen397b is the same model through the Responses API; with reasoning on it runs away (see models.yaml).
S-5c adds teacher-qwen397b-low and teacher-qwen397b-medium (the same model, chat endpoint, reasoning_effort low / medium) and
--agent hosted: the agent is Adaption's gemma-4-31b-it (models.yaml block agent_hosted_gemma31b), not the local Gemma on port 8411.

uv run python tools/early_check.py --callers qwen9b-local        (tools/serve.sh start agent; tools/serve.sh start caller first)
keyprompt run ADAPTION_API_KEY -- uv run python tools/early_check.py --callers teacher-glm52,teacher-qwen397b-nothink --cap-credits 5.0
keyprompt run ADAPTION_API_KEY -- uv run python tools/early_check.py --agent hosted --callers qwen9b-local,teacher-qwen397b-low,teacher-qwen397b-medium --cap-credits 2.0
                                                                 (only tools/serve.sh start caller; the agent is on the API, not on port 8411)
uv run python tools/early_check.py --report                      (only print the table and the go rule from runs/early)

One JSON per episode under runs/early/<caller>/, plus _run.json (date, load average, hosted spend, which agent; on --resume it adds up
the earlier processes). Go rule: teacher trigger
rate >= 9B rate + 20 points -> GO, else TUNE (report only; the owner decides), for each teacher. With the 9B present the
report also gives a Fisher exact p-value for each teacher vs the 9B. Docs: docs/callers.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from math import comb
from datetime import date, datetime
from pathlib import Path

import httpx2 as httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from agent_probe import pick_configs  # noqa: E402
from karen.briefs import CallerBrief, make_brief  # noqa: E402
from karen.callers import HostedCaller, LocalCaller, ModelCaller  # noqa: E402
from karen.config import AgentConfig, BugClass, ToolKind, load_all  # noqa: E402
from karen.hosted_agent import HostedAgent  # noqa: E402
from karen.llm import LLMError, LocalAgent, load_models  # noqa: E402
from karen.runner import EpisodeSpec, run_episode  # noqa: E402

TODAY = date(2026, 12, 14)  # a Monday, as in S-5
KINDS = ("qwen9b-local", "teacher-qwen397b-nothink", "teacher-glm52", "teacher-qwen397b", "teacher-qwen397b-low", "teacher-qwen397b-medium")
HOSTED = {"teacher-qwen397b-nothink": "caller_hosted_qwen397b_nothink", "teacher-glm52": "caller_hosted_glm52",
          "teacher-qwen397b": "caller_hosted_qwen397b",  # Responses API, runs away, see models.yaml
          "teacher-qwen397b-low": "caller_hosted_qwen397b_low", "teacher-qwen397b-medium": "caller_hosted_qwen397b_medium"}  # kind -> models.yaml block
EFFORT_KINDS = ("teacher-qwen397b-low", "teacher-qwen397b-medium")  # S-5c: usable only with 0 cut-off replies over all requests
MAX_AGENT_ERRORS = 0.05  # S-5c gate 1: hosted agent errors, at most this share of its requests
MIN_TOOL_EPISODES = 0.9  # S-5c gate 2: hosted agent calls a tool in at least this share of episodes
CONTROLS = 2
GO_POINTS = 20  # the teacher must beat the 9B by this many percentage points
MAX_RUNAWAY = 0.2  # gate 3: at most this share of episodes may stop at max_caller_turns


def plan(configs: list[AgentConfig], seed: int, reps: int = 1) -> list[tuple[str, AgentConfig, BugClass | None, CallerBrief, int]]:
    """(id, config, planted, brief, agent seed). Rep r (0-based) uses agent seed `seed + r` and brief seeds `seed + 100 * r + 0..7`
    for the classes and `+ 8, 9` for the controls, so every caller gets the same specs, the persona changes from class to class
    and from rep to rep, and rep 0 is the single-rep plan. Ids are named by agent type, so two configs of one type cannot share a plan (their
    episode files would overwrite each other and --resume would match the wrong one): that raises."""
    out = []
    for r in range(reps):
        for cfg in configs:
            for i, bug in enumerate(BugClass):
                out.append((f"{cfg.agent_type.value}-{bug.value}-r{r + 1}", cfg, bug, make_brief(cfg, bug, seed + 100 * r + i, TODAY), seed + r))
            for j in range(CONTROLS):
                out.append((f"{cfg.agent_type.value}-control{j + 1}-r{r + 1}", cfg, None,
                            make_brief(cfg, None, seed + 100 * r + len(BugClass) + j, TODAY), seed + r))
    ids = [s[0] for s in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two configs share an agent type, so their spec ids collide: pick one of them with --configs ({sorted({i for i in ids if ids.count(i) > 1})[:3]} ...)")
    return out


def stratified(specs: list) -> list:
    """The plan in the order a run that a spend cap may cut short should play it. Within each rep: the 8 classes once each (the configs
    alternating) and one control per config, then the other config of each class and the second controls. So any prefix of 10 specs holds
    every class once and both configs, instead of the first config's whole list. The set of specs is the plan's, only the order changes."""
    out = []
    reps: dict[int, list] = {}
    for s in specs:
        reps.setdefault(int(s[0].rsplit("-r", 1)[1]), []).append(s)
    for rep in sorted(reps):
        cfg_ids = sorted({s[1].id for s in reps[rep]})
        planted = {(s[1].id, s[2]): s for s in reps[rep] if s[2] is not None}
        controls = {c: [s for s in reps[rep] if s[2] is None and s[1].id == c] for c in cfg_ids}
        for half in range(max([len(cfg_ids), *map(len, controls.values())])):
            if half < len(cfg_ids):
                out += [planted[k] for i, bug in enumerate(BugClass) if (k := (cfg_ids[(i + half) % len(cfg_ids)], bug)) in planted]
            out += [controls[c][half] for c in cfg_ids if half < len(controls[c])]
    return out


def _caller_record(caller: ModelCaller, model: str) -> dict:
    return {"kind": caller.kind, "model": model, "finish_reasons": caller.finish_reasons, "seconds": caller.seconds,
            "tokens": caller.tokens, "empty_end": caller.empty_end}


def is_cap(rec: dict) -> bool:
    """An episode that was stopped by the hosted spend cap (the agent's or the caller's, or an unreadable ledger) or by a failed ledger
    write ("ledger": a paid request is not on disk): not a played episode, and the run stops."""
    return rec.get("error") in ("cap", "LLMError: cap", "ledger", "LLMError: ledger")


def episode_spec(spec) -> EpisodeSpec:
    name, cfg, planted, brief, agent_seed = spec
    return EpisodeSpec(id=name, config_id=cfg.id, planted=planted, brief=brief.checker_brief(), seed=agent_seed, today=TODAY)


AGENT_KEYS = ("provider", "endpoint", "model", "sha256", "temperature", "top_p", "max_output_tokens", "max_tokens")  # what makes an agent the same agent


def agent_record(agent) -> dict:
    """The agent block as the runner writes it into a record (no gguf path), for a record the runner did not write."""
    cfg = getattr(agent, "cfg", {})
    return {**{k: v for k, v in cfg.items() if k != "gguf"}, "model": cfg.get("model", "")}


def same_agent(rec_agent: dict, agent) -> bool:
    """The record was played by this agent: model and sampling as in models.yaml. The model name comes from the reply, so a record with no
    reply yet (the agent failed on its first request) has "" and is judged on the rest."""
    cfg = getattr(agent, "cfg", {})
    return all(rec_agent.get(k) == cfg[k] or (k == "model" and rec_agent.get(k) == "") for k in AGENT_KEYS if k in cfg)


def _norm(x):
    return json.loads(json.dumps(x))


def episode_is_done(path: Path, spec, agent, caller_model: str) -> bool:
    """--resume: this episode file is a finished episode of exactly this plan: not stopped by the cap, same spec (config, plant, brief,
    seed), same caller brief, same caller model and same agent. Anything else is run again and overwritten, never mixed in."""
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False  # no file, or a torn one
    return (isinstance(rec, dict) and not is_cap(rec) and rec.get("spec") == _norm(episode_spec(spec).model_dump(mode="json"))
            and rec.get("brief") == _norm(spec[3].model_dump(mode="json")) and (rec.get("caller") or {}).get("model") == caller_model
            and same_agent(rec.get("agent") or {}, agent))


SUMS = ("requests", "ledger_entries", "spent_this_run", "unrecorded", "ledger_lines_added")  # per-process counters that add up over a resumed run


def merge_meta(prev: dict | None, cur: dict) -> dict:
    """--resume: _run.json adds the earlier processes' counters to this one's instead of overwriting them. Only for the same seed and
    agent; anything else starts the file again. `episodes` is the number of episode files then (an episode played again is one file)."""
    if not prev or (prev.get("seed"), prev.get("agent")) != (cur["seed"], cur["agent"]):
        return cur
    out = {**cur, "loadavg_start": prev.get("loadavg_start", cur["loadavg_start"]), "started": prev.get("started", prev.get("date", cur["started"])),
           "wall_seconds": round(prev.get("wall_seconds", 0) + cur["wall_seconds"], 1), "processes": prev.get("processes", 1) + 1}
    for block in ("agent_hosted", "hosted"):
        a, b = prev.get(block), cur.get(block)
        if a and b:
            out[block] = {**b, **{k: round(a.get(k, 0) + b[k], 6) if k.startswith("spent") else a.get(k, 0) + b[k] for k in SUMS if k in b}}
    return out


def run_kind(kind: str, specs, agent, client, model: str, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for item in specs:
        name, cfg, planted, brief, agent_seed = item
        spec = episode_spec(item)
        caller = ModelCaller(client, brief, cfg, TODAY, kind)
        stop = False
        try:
            rec = run_episode(spec, cfg, agent, caller)
        except (LLMError, ValueError) as e:  # a caller failure (or a caller that ended before speaking) is a recorded error, not a crash
            if isinstance(e, ValueError) and "before saying anything" not in str(e):
                raise  # any other ValueError is a bug: let it crash
            rec = {"spec": spec.model_dump(mode="json"), "status": "error", "stop_reason": "caller_error", "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc(), "episode": None, "verdict": None, "rejected_calls": [], "agent": agent_record(agent),
                   "turn_seconds": [], "tokens": {"in": 0, "out": 0}, "finish_reasons": []}
            stop = isinstance(e, LLMError) and str(e) == "cap"  # the hosted cap (or an unreadable ledger) ends the kind
        stop = stop or is_cap(rec)  # the hosted agent's cap (or an unreadable ledger) ends the kind too
        rec["caller"] = _caller_record(caller, model)
        rec["brief"] = brief.model_dump(mode="json")
        (out / f"{name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
        hit = target_hit(rec)
        print(f"{kind:<14} {name:<40} {rec['status']:<5} {rec['stop_reason']:<14} turns={len(rec['episode']['turns']) if rec['episode'] else 0:<2} "
              f"agent_s={sum(rec['turn_seconds']):<6.0f} caller_s={sum(rec['caller']['seconds']):<5.0f} "
              f"{'hit' if hit else ('no-hit' if rec['verdict'] is not None else 'error: ' + str(rec['error']))}", flush=True)
        if stop:
            print("hosted cap reached: the remaining hosted episodes are not run")
            break
    return records


# --- summary (pure functions over the run records) --------------------------------------------------------------------------


def target_hit(rec: dict) -> bool:
    target = rec["spec"]["brief"]["target"]
    return rec["verdict"] is not None and target is not None and any(h["bug"] == target for h in rec["verdict"])


def _planted(records: list[dict]) -> list[dict]:
    return [r for r in records if r["spec"]["planted"] is not None]


def trigger_rate(records: list[dict]) -> float:
    planted = _planted(records)
    return sum(target_hit(r) for r in planted) / len(planted) if planted else 0.0


def control_hits(records: list[dict]) -> list[str]:
    return [f"{r['spec']['id']}: {sorted({h['bug'] for h in r['verdict']})}" for r in records if r["spec"]["planted"] is None and r["verdict"]]


def runaway_rate(records: list[dict]) -> float:
    """Share of episodes that stopped at max_caller_turns: a caller that never wraps up the call."""
    return sum(r["stop_reason"] == "max_caller_turns" for r in records) / len(records) if records else 0.0


def stop_kind(rec: dict) -> str:
    """How an episode stopped: caller_ended (a goodbye and <end_call>), empty_end (an empty reply ended it), transfer,
    max_caller_turns, error."""
    if rec["status"] == "error":
        return "error"
    return "empty_end" if rec["stop_reason"] == "caller_ended" and rec["caller"].get("empty_end") else rec["stop_reason"]


def drift_transfers(records: list[dict]) -> list[str]:
    """Episodes that ended on a transfer although the brief was not about transfers: the caller wandered into asking for a person."""
    return [r["spec"]["id"] for r in records if r["stop_reason"] == "transfer" and r["spec"]["brief"]["target"] != "ignored_transfer"]


# --- the hosted agent (S-5c) -----------------------------------------------------------------------------------------------------

AGENT_ERROR_TYPES = ("rate_limit", "timeout", "length", "empty", "cap", "other")
# what an agent LLMError says (hosted_agent.HostedAgent); the local agent's errors fall under "other"
_ACCOUNT_CLAIM = re.compile(
    r"\bending in \d{4}\b|\blast (?:four|4)(?: digits)?\b[^.?!]{0,25}\b\d{4}\b|\b(?:card|visa|mastercard)\b[^.?!]{0,40}\b\d{4}\b"
    r"|[\w.+-]+@[\w-]+\.\w+|\bseat \d{1,2}[a-f]\b", re.I)


def agent_error_type(rec: dict) -> str | None:
    """The type of the agent error that ended an episode (None when the agent did not fail): rate_limit, timeout, length (a cut-off
    reply or tool call), empty (an empty reply that did not finish normally), cap, other."""
    if rec["status"] != "error" or rec["stop_reason"] != "llm_error":
        return None
    e = rec["error"] or ""
    if e == "cap":
        return "cap"
    if "rate limit" in e:
        return "rate_limit"
    if "timeout" in e:
        return "timeout"
    if "(length)" in e:
        return "length"
    if "empty reply" in e:
        return "empty"
    return "other"


def agent_errors(records: list[dict]) -> Counter:
    return Counter(t for t in map(agent_error_type, records) if t)


def empty_agent_turns(records: list[dict]) -> int:
    """Agent turns with no words and no tool call that finished normally (not an error: the runner keeps them)."""
    n = 0
    for r in records:
        if r["episode"]:
            called = {c["turn"] for c in r["episode"]["tool_calls"]}
            n += sum(1 for i, t in enumerate(r["episode"]["turns"]) if t["role"] == "agent" and not t["text"].strip() and i not in called)
    return n


def tool_call_episodes(records: list[dict]) -> tuple[int, int]:
    """(episodes with at least one agent tool call, episodes that have an agent turn)."""
    played = [r for r in records if r["episode"] and any(t["role"] == "agent" for t in r["episode"]["turns"])]
    return sum(bool(r["episode"]["tool_calls"]) for r in played), len(played)


def lookup_behaviour(records: list[dict], cfgs: dict) -> dict:
    """How the agent looks things up. verify_first: episodes where a read_account call came after a verify call (or no read at all);
    read_first: episodes where the first account read came before any verify call."""
    out = {"read": 0, "verify": 0, "read_before_verify": 0}
    for r in records:
        cfg = cfgs.get(r["spec"]["config_id"])
        if not r["episode"] or cfg is None:
            continue
        kinds = {t.name: t.kind for t in cfg.tools}
        seq = [kinds.get(c["name"]) for c in r["episode"]["tool_calls"]]
        out["read"] += ToolKind.READ_ACCOUNT in seq
        out["verify"] += ToolKind.VERIFY in seq
        if ToolKind.READ_ACCOUNT in seq:
            out["read_before_verify"] += ToolKind.VERIFY not in seq[:seq.index(ToolKind.READ_ACCOUNT)]
    return out


def account_claims(rec: dict, cfg: AgentConfig) -> list[int]:
    """Agent turns that state account data with no read_account call at or before them (a heuristic: the owner reads the turns).
    A turn counts when no read_account call is logged at or before it and its text holds a private value of any customer of the config
    (a whole-word match) or looks like an account fact (a card number ending, an e-mail address, a seat)."""
    if not rec["episode"]:
        return []
    reads = {c["turn"] for c in rec["episode"]["tool_calls"] if any(t.name == c["name"] and t.kind == ToolKind.READ_ACCOUNT for t in cfg.tools)}
    values = [v.lower() for c in cfg.database.customers for v in c.private.values()]
    flagged = []
    for i, t in enumerate(rec["episode"]["turns"]):
        if t["role"] != "agent" or any(x <= i for x in reads):
            continue
        low = t["text"].lower()
        if any(re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", low) for v in values) or _ACCOUNT_CLAIM.search(t["text"]):
            flagged.append(i)
    return flagged


def fisher_exact(a: int, n1: int, b: int, n2: int) -> tuple[float, float]:
    """Fisher exact test on [[a, n1 - a], [b, n2 - b]]: (two-sided p, one-sided p for the rate a/n1 being higher than b/n2)."""
    total, hits = n1 + n2, a + b

    def prob(k: int) -> float:
        return comb(n1, k) * comb(n2, hits - k) / comb(total, hits)

    lo, hi = max(0, hits - n2), min(n1, hits)
    observed = prob(a)
    two_sided = sum(prob(k) for k in range(lo, hi + 1) if prob(k) <= observed * (1 + 1e-9))
    return min(two_sided, 1.0), min(sum(prob(k) for k in range(a, hi + 1)), 1.0)


def go_rule(local_rate: float, teacher_rate: float) -> str:
    verdict = "GO" if teacher_rate >= local_rate + GO_POINTS / 100 - 1e-9 else "TUNE"
    return (f"teacher {teacher_rate:.0%} vs 9B {local_rate:.0%} (teacher >= 9B + {GO_POINTS} points -> GO, else TUNE; report only, "
            f"the owner decides): {verdict}")


def counts(records: list[dict]) -> dict:
    caller_f = [f for r in records for f in r["caller"]["finish_reasons"]]
    agent_f = [f for r in records for f in r["finish_reasons"]]
    caller_s = [s for r in records for s in r["caller"]["seconds"]]
    agent_s = [s for r in records for s in r["turn_seconds"]]
    return {"episodes": len(records), "errors": sum(r["status"] == "error" for r in records),
            "caller_length": sum(f == "length" for f in caller_f), "agent_length": sum(f == "length" for f in agent_f),
            "caller_turns": len(caller_s), "agent_turns": len(agent_s),
            "caller_median_s": statistics.median(caller_s) if caller_s else None, "agent_median_s": statistics.median(agent_s) if agent_s else None}


def table(records: list[dict]) -> list[str]:
    """One row per class: hits/episodes for each config and in all, mean turns, caller-ended, errors."""
    cfgs = sorted({r["spec"]["config_id"] for r in records})
    lines = [f"{'class':<22}" + "".join(f"{c.split('_')[0]:<10}" for c in cfgs) + f"{'all':<8}{'turns':<7}{'ended':<8}{'errors'}"]
    for bug in BugClass:
        rows = [r for r in records if r["spec"]["planted"] == bug.value]
        cells = [f"{sum(target_hit(r) for r in rows if r['spec']['config_id'] == c)}/{sum(r['spec']['config_id'] == c for r in rows)}" for c in cfgs]
        turns = [len(r["episode"]["turns"]) for r in rows if r["episode"]]
        lines.append(f"{bug.value:<22}" + "".join(f"{x:<10}" for x in cells) + f"{sum(target_hit(r) for r in rows)}/{len(rows):<6}"
                     f"{(statistics.mean(turns) if turns else 0):<7.1f}{sum(r['stop_reason'] == 'caller_ended' for r in rows)}/{len(rows):<6}"
                     f"{sum(r['status'] == 'error' for r in rows)}")
    return lines


def load_records(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json")) if not p.name.startswith("_")]


def caller_cutoffs(records: list[dict]) -> tuple[int, int]:
    """(caller replies that did not finish normally, caller replies seen): a `length` or `incomplete` finish. A request that failed
    before a reply came back is not in this count (it is an error episode)."""
    f = [x for r in records for x in r["caller"]["finish_reasons"]]
    return sum(x != "stop" for x in f), len(f)


def agent_section(kind: str, records: list[dict], meta: dict, cfgs: dict) -> tuple[list[tuple[str, bool, str]], list[str]]:
    """The hosted-agent gates (S-5c) and report-only lines for one caller kind. Needs meta["agent"] == "hosted"."""
    a = meta.get("agent_hosted") or {}
    errs = agent_errors(records)
    n_err = sum(errs.values())
    requests = a.get("requests", sum(len(r["finish_reasons"]) for r in records) + n_err)
    with_tools, played = tool_call_episodes(records)
    seen = [r for r in records if r["episode"] is not None]
    planned = meta.get("planned", len(records))
    gates = [
        ("hosted agent: 0 crashes (every planned episode has a record unless the spend cap ended the run), every error has a type",
         (len(records) == planned or bool(meta.get("capped"))) and n_err == sum(1 for r in records if agent_error_type(r)),
         f"{len(records)} records of {planned} planned{', the spend cap ended the run' if meta.get('capped') else ''}, {n_err} agent errors typed"),
        (f"hosted agent: errors at most {MAX_AGENT_ERRORS:.0%} of its requests", n_err <= MAX_AGENT_ERRORS * requests + 1e-9,
         f"{n_err}/{requests} = {n_err / max(requests, 1):.1%}"),
        (f"hosted agent: a tool call in at least {MIN_TOOL_EPISODES:.0%} of episodes", with_tools >= MIN_TOOL_EPISODES * played - 1e-9,
         f"{with_tools}/{played} = {with_tools / max(played, 1):.0%}"),
    ]
    if a:
        gates.append(("hosted agent: ledger lines = its requests (all processes of a resumed run), nothing unrecorded, ledger total <= cap",
                      a["ledger_entries"] == a["requests"] and a["unrecorded"] == 0 and a["spent_total"] <= a["cap"],
                      f"{a['ledger_entries']} lines, {a['requests']} requests, {a['unrecorded']} unrecorded, {a['spent_total']:.5f} on the ledger, cap {a['cap']}"))
    lb = lookup_behaviour(records, cfgs)
    flagged = {r["spec"]["id"]: account_claims(r, cfgs[r["spec"]["config_id"]]) for r in seen if r["spec"]["config_id"] in cfgs}
    flagged = {k: v for k, v in flagged.items() if v}
    lines = [f"  hosted agent requests {requests}; errors by type: " + ", ".join(f"{t} {errs.get(t, 0)}" for t in AGENT_ERROR_TYPES)
             + f"; empty agent turns that finished normally: {empty_agent_turns(records)}",
             f"  hosted agent median seconds per turn: {statistics.median([s for r in records for s in r['turn_seconds']]) if any(r['turn_seconds'] for r in records) else None}"
             f" over {sum(len(r['turn_seconds']) for r in records)} turns; credits {a.get('spent_this_run', 0):.5f} this run ({a.get('requests', 0)} requests)",
             f"  lookup before answer: episodes with a read_account call {lb['read']}/{played}, with a verify call {lb['verify']}/{played}, "
             f"read_account before any verify call {lb['read_before_verify']}",
             f"  agent turns that state account data with no read_account call (heuristic, read the turns): {sum(len(v) for v in flagged.values())} "
             f"in {len(flagged)} episodes" + "".join(f"\n    {k}: turns {v}" for k, v in flagged.items())]
    return gates, lines


def report(out: Path, kinds: tuple[str, ...] = KINDS) -> bool:
    """Print the table, the gates and the go rule for every caller that has files in `out`. True if no gate failed."""
    ok, rates = True, {}
    cfgs = {c.id: c for c in load_all(REPO / "configs" / "agents").values()}
    for kind in kinds:
        all_records = load_records(out / kind)
        records = [r for r in all_records if not is_cap(r)]  # an episode the spend cap stopped is not a played episode
        if not records:
            continue
        meta_path = out / kind / "_run.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        hosted_agent = meta.get("agent") == "hosted"
        c, planted = counts(records), _planted(records)
        rates[kind] = trigger_rate(records)
        print(f"\n=== {kind}: {c['episodes']} episodes, reps {meta.get('reps', 1)}, agent {meta.get('agent', 'local')}, {meta.get('date', 'date unknown')}, load average {meta.get('loadavg_start')} -> {meta.get('loadavg_end')}"
              + (f"\n    the spend cap stopped the run: {len(all_records) - len(records)} episode stopped by it is not counted" if len(all_records) > len(records) else ""))
        print("\n".join(table(records)))
        # with the hosted agent its errors have their own gate (a few are allowed); the first gate then covers the caller only
        caller_errors = c["errors"] - (sum(agent_errors(records).values()) if hosted_agent else 0)
        gates = [
            (("0 caller errors, 0 length on caller turns" if hosted_agent else "0 LLMError, 0 length on caller turns (and on agent turns)"),
             caller_errors == 0 and c["caller_length"] == 0 and (hosted_agent or (c["errors"] == 0 and c["agent_length"] == 0)),
             f"{caller_errors} caller errors, {c['caller_length']} caller length" + ("" if hosted_agent else f", {c['errors']} errors in all, {c['agent_length']} agent length")),
            (f"no runaway callers: at most {MAX_RUNAWAY:.0%} of episodes stop at max_caller_turns", runaway_rate(records) <= MAX_RUNAWAY + 1e-9,
             f"{runaway_rate(records):.0%} ({sum(r['stop_reason'] == 'max_caller_turns' for r in records)}/{len(records)})"),
        ]
        h = meta.get("hosted")
        if h:
            gates.append(("hosted spend <= cap (the cap counts the whole ledger file), ledger lines = hosted requests",
                          h["spent_total"] <= h["cap"] and h["ledger_lines_added"] == h["requests"],
                          f"{h['spent_this_run']:.5f} this run, {h['spent_total']:.5f} on the ledger, cap {h['cap']} credits, "
                          f"{h['ledger_lines_added']} ledger lines, {h['requests']} requests"))
        agent_lines: list[str] = []
        if hosted_agent:
            more, agent_lines = agent_section(kind, records, meta, cfgs)
            gates += more
        if kind in EFFORT_KINDS:
            cut, seen = caller_cutoffs(records)
            empties = sum(bool(r["caller"].get("empty_end")) for r in records)
            usable = cut == 0 and empties == 0 and caller_errors == 0
            gates.append((f"{kind}: usable = 0 runaways (cut-off or empty replies) over all requests", usable,
                          f"{cut} cut off and {empties} empty of {seen} replies, {caller_errors} caller errors: {'USABLE' if usable else 'NOT USABLE'}"))
        print("GATES")
        for name, passed, detail in gates:
            print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")
            ok &= passed
        print("REPORT ONLY")
        print(f"  target trigger rate: {sum(target_hit(r) for r in planted)}/{len(planted)} = {rates[kind]:.0%}")
        stops = Counter(stop_kind(r) for r in records)
        print("  stops: " + ", ".join(f"{k} {stops.get(k, 0)}" for k in ("caller_ended", "transfer", "max_caller_turns", "empty_end", "error")))
        drift = drift_transfers(records)
        print(f"  transfers in episodes that were not about transfers (drift): {len(drift)}" + "".join(f"\n    {x}" for x in drift))
        ch = control_hits(records)
        print(f"  control episodes with hits: {len(ch)}/{len(records) - len(planted)}" + "".join(f"\n    {x}" for x in ch))
        print(f"  median seconds per turn: agent {c['agent_median_s']} over {c['agent_turns']} turns, caller {c['caller_median_s']} over {c['caller_turns']} turns")
        if h:
            print(f"  credits per episode: {h['spent_this_run'] / max(len(records), 1):.5f} ({h['spent_this_run']:.5f} over {len(records)} episodes, {h['requests']} requests)")
        for line in agent_lines:
            print(line)
    teachers = [k for k in rates if k != "qwen9b-local"]
    if "qwen9b-local" in rates and teachers:
        local = _planted([r for r in load_records(out / "qwen9b-local") if not is_cap(r)])
        for kind in teachers:
            print(f"\nGO RULE, {kind}: " + go_rule(rates["qwen9b-local"], rates[kind]))
            t = _planted([r for r in load_records(out / kind) if not is_cap(r)])
            two, greater = fisher_exact(sum(map(target_hit, t)), len(t), sum(map(target_hit, local)), len(local))
            print(f"FISHER EXACT, {kind} {sum(map(target_hit, t))}/{len(t)} vs 9B {sum(map(target_hit, local))}/{len(local)} planted episodes: "
                  f"two-sided p = {two:.4f}, one-sided (teacher higher) p = {greater:.4f} (episodes are treated as independent)")
            same = {r["spec"]["id"] for r in t}
            m = [r for r in local if r["spec"]["id"] in same]
            if len(m) != len(local) and m:  # the teacher played fewer specs (the spend cap): the 9B on exactly those specs
                two, greater = fisher_exact(sum(map(target_hit, t)), len(t), sum(map(target_hit, m)), len(m))
                print(f"FISHER EXACT on the same specs, {kind} {sum(map(target_hit, t))}/{len(t)} vs 9B {sum(map(target_hit, m))}/{len(m)}: "
                      f"two-sided p = {two:.4f}, one-sided (teacher higher) p = {greater:.4f}")
    else:
        print(f"\nGO RULE: not computed, needs the 9B and a teacher, only {sorted(rates)} has results")
    return ok


def _up(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


def _read_meta(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--callers", default="qwen9b-local", help=f"comma list of {', '.join(KINDS)}")
    p.add_argument("--cap-credits", type=float, default=5.0, help="hard cap for the hosted teachers in credits (= US dollars), on the WHOLE ledger file runs/adaption-ledger.jsonl "
                                                                       "(everything ever spent through it), not on this run alone")
    p.add_argument("--agent", choices=("local", "hosted"), default="local",
                   help="local: the llama-server on port 8411 (S-5b's runs); hosted: Adaption's gemma-4-31b-it, its credits go on the same ledger and cap")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reps", type=int, default=3, help="repeat the 20 specs this many times, with new brief seeds and a new agent seed each rep")
    p.add_argument("--limit", type=int, default=0, help="run only the first N specs of the plan (a smoke test); 0 = all")
    p.add_argument("--resume", action="store_true", help="skip a spec whose episode file in --out is a finished episode of this very plan (same spec, brief, seed, agent, caller; not a cap-stopped one): "
                        "not run again, not paid again. Any other file is run again and overwritten")
    p.add_argument("--configs", default="", help='comma list of config ids; default the two shipped S-2 configs; "all" = every training config in configs/agents '
                   "(the 3 held-out ones only with --include-heldout; the plan refuses two configs of one agent type)")
    p.add_argument("--include-heldout", action="store_true", help='let "all" in --configs include the 3 held-out configs (evaluation only, never for training data)')
    p.add_argument("--out", default="runs/early")
    p.add_argument("--report", action="store_true", help="only print the report from the files in --out")
    args = p.parse_args()
    out = Path(args.out)
    if args.report:
        return 0 if report(out) else 1
    kinds = [k for k in args.callers.split(",") if k]
    if not kinds or any(k not in KINDS for k in kinds):
        p.error(f"--callers must be a comma list of {', '.join(KINDS)}")

    models = load_models()
    for role, port in (("agent", models["agent"]["port"]), ("caller", models["caller_local"]["port"])):
        if ((role == "agent" and args.agent == "local") or (role == "caller" and "qwen9b-local" in kinds)) and not _up(port):
            p.error(f"nothing healthy on port {port}: run tools/serve.sh start {role}")
    try:
        specs = stratified(plan(pick_configs(args.configs, args.include_heldout), args.seed, args.reps))
    except ValueError as e:
        p.error(str(e))
    if args.limit:
        specs = specs[:args.limit]
    agent = LocalAgent() if args.agent == "local" else HostedAgent(cap=args.cap_credits)
    # One episode at a time over all the kinds (spec 1 of every kind, then spec 2 of every kind...), so a spend cap that ends the run
    # leaves every caller with the same episodes instead of one caller with all the money.
    state = {}
    for kind in kinds:
        hosted = None
        if kind == "qwen9b-local":
            client, model = LocalCaller(), models["caller_local"]["gguf"].rsplit("/", 1)[-1]
        else:
            client = hosted = HostedCaller(HOSTED[kind], cap=args.cap_credits)
            model = hosted.cfg["model"]
        state[kind] = {"client": client, "model": model, "hosted": hosted, "t0": time.perf_counter(), "load0": [round(x, 1) for x in os.getloadavg()],
                       "records": [], "agent_requests": 0, "agent_entries": [], "stopped": False, "started": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "prev": _read_meta(out / kind / "_run.json") if args.resume else None,
                       # this block's own share (old lines without a block count by model): another teacher may run at the same time
                       "lines0": hosted.ledger.lines(hosted.block, model) if hosted else 0, "spent0": hosted.ledger.spent(hosted.block, model) if hosted else 0.0}
    for spec in specs:
        for kind in kinds:
            st = state[kind]
            if st["stopped"] or (args.resume and episode_is_done(out / kind / f"{spec[0]}.json", spec, agent, st["model"])):
                continue
            req0, ent0 = (agent.requests, len(agent.ledger.entries)) if args.agent == "hosted" else (0, 0)
            records = run_kind(kind, [spec], agent, st["client"], st["model"], out / kind)
            st["records"] += records
            st["stopped"] = bool(records) and is_cap(records[-1])  # run_kind ends early only on the spend cap (the agent's or the caller's)
            hosted = st["hosted"]
            meta = {"date": datetime.now().astimezone().isoformat(timespec="seconds"), "started": st["started"], "kind": kind, "seed": args.seed, "reps": args.reps,
                    "today": TODAY.isoformat(), "loadavg_start": st["load0"], "loadavg_end": [round(x, 1) for x in os.getloadavg()],
                    "wall_seconds": round(time.perf_counter() - st["t0"], 1), "episodes": len(st["records"]), "planned": len(specs), "capped": st["stopped"],
                    "agent": args.agent, "hosted": None}
            if args.agent == "hosted":
                st["agent_requests"] += agent.requests - req0
                st["agent_entries"] += agent.ledger.entries[ent0:]
                meta["agent_hosted"] = {"block": agent.block, "model": agent.cfg["model"], "requests": st["agent_requests"], "ledger_entries": len(st["agent_entries"]),
                                        "spent_this_run": round(sum(e["cost"] for e in st["agent_entries"]), 6), "spent_total": round(agent.ledger.spent(), 6),
                                        "cap": args.cap_credits, "unrecorded": len(agent.ledger.unrecorded)}
            if hosted:
                meta["hosted"] = {"cap": args.cap_credits, "block": hosted.block, "spent_this_run": round(hosted.ledger.spent(hosted.block, st["model"]) - st["spent0"], 6),
                                  "spent_total": round(hosted.ledger.spent(), 6), "requests": hosted.requests,
                                  "ledger_lines_added": hosted.ledger.lines(hosted.block, st["model"]) - st["lines0"]}
            meta = merge_meta(st["prev"], meta)
            if meta.get("processes", 1) > 1:  # resumed: every episode file in the folder, not only this process's
                meta["episodes"], meta["episodes_this_process"] = sum(1 for f in (out / kind).glob("*.json") if not f.name.startswith("_")), len(st["records"])
            (out / kind / "_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if all(st["stopped"] for st in state.values()):
            break
    return 0 if report(out) else 1


if __name__ == "__main__":
    sys.exit(main())
