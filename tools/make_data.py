"""S-9: make the training data for Karen. Docs: docs/training-data.md. No call text is printed or written to git.

Teacher episodes (a Claude caller against the hosted planted agent gemma-4-31b-it, training configs only), resume-safe, one JSON per episode:

env -u ANTHROPIC_API_KEY keyprompt run ANTHROPIC_API_KEY -- keyprompt run ADAPTION_API_KEY -- \\
    uv run python tools/make_data.py play --teacher sonnet --configs service_booking_tallowmere,airline_harbourline --per-cell 2
uv run python tools/make_data.py plan --per-cell 8            (print the plan and the seed check, no API)
uv run python tools/make_data.py report                        (counts, trigger rates, cost, from the saved episodes, no API)

The final file (teacher rows only) and the copy of the episodes to runs-keep:
uv run python tools/make_data.py build                         (rows.jsonl + stats.json in train-data/s9/, needs no key)
uv run python tools/make_data.py keep Caps: Anthropic $20 and Adaption inference current-ledger-total + 10 credits,
both on the whole ledger file (runs/s9-anthropic-ledger.jsonl, runs/adaption-ledger.jsonl), fixed in runs/s9-caps.json on the first run.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen import judge, testset  # noqa: E402
from karen import traindata as T  # noqa: E402
from karen.callers import CreditLedger, ModelCaller  # noqa: E402
from karen.claude_caller import ClaudeCaller, LockedBudget  # noqa: E402
from karen.config import BugClass  # noqa: E402
from karen.llm import LLMError  # noqa: E402
from karen.runner import END_CALL  # noqa: E402
from karen.runner import run_episode  # noqa: E402

RUNS = REPO / "runs"
EPISODES = RUNS / "episodes" / "s9"
CAPS = RUNS / "s9-caps.json"
ANTHROPIC_LEDGER = RUNS / "s9-anthropic-ledger.jsonl"
ADAPTION_LEDGER = RUNS / "adaption-ledger.jsonl"
S6_LEDGER = REPO.parent / "karen-s6" / "runs" / "adaption-ledger.jsonl"  # the ledger as S-6 left it (2.2894 credits): copied once
ROOT = REPO.parent  # the folder that holds the repository and train-data/
OUT = ROOT / "train-data" / "s9"  # rows.jsonl, stats.json: outside git
KEEP = ROOT / "runs-keep" / "s9"
ANTHROPIC_CAP_USD = 20.0
ADAPTION_EXTRA_CREDITS = 10.0
EPISODE_KEYS = ("spec", "status", "stop_reason", "error")


def load_caps() -> dict:
    """The two caps, fixed on the first run: Anthropic 20 dollars; Adaption = the ledger total at that moment + 10 credits."""
    if CAPS.exists():
        return json.loads(CAPS.read_text())
    RUNS.mkdir(parents=True, exist_ok=True)
    if not ADAPTION_LEDGER.exists():
        if not S6_LEDGER.exists():
            raise SystemExit(f"no Adaption ledger to start from ({S6_LEDGER})")
        shutil.copyfile(S6_LEDGER, ADAPTION_LEDGER)
    base = CreditLedger(1e9, ADAPTION_LEDGER).spent()
    caps = {"anthropic_usd": ANTHROPIC_CAP_USD, "adaption_base": round(base, 6), "adaption_cap": round(base + ADAPTION_EXTRA_CREDITS, 6)}
    CAPS.write_text(json.dumps(caps, indent=1))
    return caps


def pick(configs, names: str):
    by = {c.id: c for c in configs}
    if names == "all":
        return list(configs)
    out = []
    for n in names.split(","):
        hit = [c for c in configs if c.id == n or c.id.startswith(n)]
        if len(hit) != 1:
            raise SystemExit(f"'{n}' does not name exactly one training config (the held-out ones are not allowed): {sorted(by)}")
        out.append(hit[0])
    return out


def pick_bugs(names: str) -> list[BugClass]:
    return list(BugClass) if names == "all" else [BugClass(n) for n in names.split(",")]


def make_plan(args):
    configs = pick(testset.training_configs(), args.configs)
    bugs = pick_bugs(args.bugs)
    planned = T.plan_specs(configs, bugs, args.per_cell, first=args.first)
    T.assert_no_overlap(planned, T.frozen_seeds())
    return configs, bugs, planned


# --- one episode -----------------------------------------------------------------------------------------------------------------


def error_record(spec, e: Exception, agent) -> dict:
    return {"spec": spec.model_dump(mode="json"), "status": "error", "stop_reason": "caller_error", "error": f"{type(e).__name__}: {e}",
            "episode": None, "verdict": None, "rejected_calls": [], "agent": {**getattr(agent, "cfg", {}), "model": ""}, "turn_seconds": [],
            "tokens": {"in": 0, "out": 0}, "finish_reasons": []}


def play_one(p: T.Planned, teacher: str, ctx: dict) -> dict:
    """Play, confirm and save one episode (or reuse a saved one). Returns the record."""
    folder = EPISODES / teacher
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{p.id}.json"
    claude, agent, budget = ctx["claude"][teacher], ctx["agent"], ctx["budget"]
    if ctx["resume"] and T.episode_is_done(path, p, teacher, agent.cfg, claude.model):
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["reused"] = True
        if not (rec["status"] == "ok" and rec["confirm"]["final"] is None):
            return rec
    else:
        rec = None
    budget.reset_thread()
    t0 = time.perf_counter()
    if rec is None:
        hint = T.hint_for(p.spec().planted)
        recorder = T.RecordingClient(T.HintedClient(claude, hint) if hint else claude)
        caller = ModelCaller(recorder, p.brief, p.cfg, p.today, f"teacher_{teacher}")
        try:
            rec = run_episode(p.spec(), p.cfg, agent, caller)
        except (LLMError, ValueError) as e:
            if isinstance(e, ValueError) and "before saying anything" not in str(e):
                raise
            rec = error_record(p.spec(), e, agent)
        rec["caller"] = {"kind": caller.kind, "model": claude.model, "teacher": teacher, "finish_reasons": caller.finish_reasons,
                         "seconds": caller.seconds, "tokens": caller.tokens, "empty_end": caller.empty_end}
        rec["brief"] = p.brief.model_dump(mode="json")
        rec["caller_calls"] = recorder.calls
        rec["config_sha256"] = T.config_sha(p.cfg)
        rec["teacher_hint_sha"] = T.hint_sha(hint)
        rec["cost_usd"] = {"caller": round(budget.thread_total(), 6)}
    if rec["status"] == "ok":
        before = budget.thread_total()
        try:
            rec["confirm"] = T.confirm(rec, p.cfg, ctx["judge_fn"])
        except Exception as e:  # a bug in confirming must not end the run: the episode stays unconfirmed (final None) and is confirmed again on resume
            rec["confirm"] = {"regex": T.regex_hit(rec), "cascade": None, "judge_error": f"{type(e).__name__}", "final": None}
        rec["cost_usd"]["judge"] = round(budget.thread_total() - before, 6)
    else:
        rec["confirm"] = {"regex": False, "cascade": None, "judge_error": None, "final": False}
    rec["wall_seconds"] = round(time.perf_counter() - t0, 1)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return rec


def connection_lost(rec: dict) -> bool:
    return rec["status"] == "error" and "APIConnectionError" in str(rec.get("error"))


def is_stop(rec: dict) -> bool:
    return rec.get("error") in ("cap", "LLMError: cap", "ledger", "LLMError: ledger")


def agent_error(rec: dict) -> str | None:
    if rec["status"] == "error" and rec["stop_reason"] == "llm_error":
        e = rec["error"] or ""
        return "rate_limit" if "rate limit" in e else "timeout" if "timeout" in e else "other"
    return None


def play(args) -> int:
    from karen.hosted_agent import HostedAgent

    configs, bugs, planned = make_plan(args)
    miss = T.unbuildable(configs, bugs, planned, args.first)
    caps = load_caps()
    budget = LockedBudget(caps["anthropic_usd"], ANTHROPIC_LEDGER)
    client = judge.make_client()
    agent = T.PacedAgent(HostedAgent(cap=caps["adaption_cap"], ledger_path=ADAPTION_LEDGER), gap=args.gap)
    claude = {args.teacher: ClaudeCaller(args.teacher, budget, client=client)}
    judge_fn = None if args.no_cascade else (lambda ep, cfg: judge.judge_episode(ep, cfg, client=client, budget=budget))
    ctx = {"claude": claude, "agent": agent, "budget": budget, "judge_fn": judge_fn, "resume": not args.no_resume}
    start_usd, start_cr = budget.spent, agent.inner.ledger.spent()
    print(f"plan: {len(planned)} episodes ({len(configs)} configs x {len(bugs)} classes x {args.per_cell}), teacher {args.teacher}, workers {args.workers}; "
          f"Anthropic ${start_usd:.4f} of ${caps['anthropic_usd']:.2f}, Adaption {start_cr:.4f} of {caps['adaption_cap']:.4f} credits"
          + (f"; no episode for: {', '.join(miss)}" if miss else ""), flush=True)
    stop, lock = threading.Event(), threading.Lock()
    state = {"done": 0, "429_streak": 0, "conn_streak": 0}
    t_start = time.perf_counter()

    def work(p: T.Planned):
        if stop.is_set():
            return None
        if args.stop_usd is not None and budget.spent - start_usd >= args.stop_usd:
            stop.set()
            print(f"--stop-usd {args.stop_usd} reached: no new episodes", flush=True)
            return None
        rec = play_one(p, args.teacher, ctx)
        err = agent_error(rec)
        with lock:
            state["done"] += 1
            state["429_streak"] = state["429_streak"] + 1 if err == "rate_limit" else 0
            state["conn_streak"] = state["conn_streak"] + 1 if connection_lost(rec) else 0
            if is_stop(rec) or state["429_streak"] >= args.max_429_streak or state["conn_streak"] >= args.max_conn_streak:
                stop.set()
            c = rec["confirm"]
            print(f"[{state['done']}/{len(planned)}] {rec['spec']['id']:<58} {rec['status']:<5} {rec['stop_reason']:<14} turns={len(rec['episode']['turns']) if rec['episode'] else 0:<2} "
                  f"regex={'Y' if c['regex'] else '-'} final={c['final']!s:<5} ${sum(rec.get('cost_usd', {}).values()):.4f} {rec['wall_seconds']}s"
                  + ("  (reused)" if rec.get("reused") else "") + (f"  agent_error={err}" if err else "") + (f"  error={rec['error']}" if rec["status"] == "error" and not err else ""), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        recs = [r for r in pool.map(work, planned) if r is not None]
    if state["429_streak"] >= args.max_429_streak:
        print(f"STOPPED: {state['429_streak']} episodes in a row ended on an agent rate limit", flush=True)
    if state["conn_streak"] >= args.max_conn_streak:
        print(f"STOPPED: {state['conn_streak']} episodes in a row lost their connection to the Claude API (an outage?). Run again with resume when it is back.", flush=True)
    meta = {"when": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "teacher": args.teacher, "args": vars(args), "episodes_returned": len(recs),
            "agent_stats": agent.stats, "claude_requests": claude[args.teacher].requests, "claude_retries": claude[args.teacher].retries,
            "claude_refusals": claude[args.teacher].refusals, "usd_this_process": round(budget.spent - start_usd, 4),
            "credits_this_process": round(agent.inner.ledger.spent() - start_cr, 5), "wall_seconds": round(time.perf_counter() - t_start, 1),
            "unrecorded": len(budget.unrecorded) + len(agent.inner.ledger.unrecorded)}
    with (RUNS / "s9-runs.jsonl").open("a") as f:
        f.write(json.dumps(meta) + "\n")
    print(f"done: {len(recs)} episodes, ${meta['usd_this_process']:.4f}, {meta['credits_this_process']:.4f} credits, agent {agent.stats}, "
          f"claude retries {meta['claude_retries']}, refusals {meta['claude_refusals']}, {meta['wall_seconds']}s", flush=True)
    return 1 if meta["unrecorded"] else 0


# --- report ----------------------------------------------------------------------------------------------------------------------


def report(args) -> int:
    teachers = [d.name for d in sorted(EPISODES.glob("*")) if d.is_dir()] if args.teacher == "all" else [args.teacher]
    ledger = ANTHROPIC_LEDGER
    for teacher in teachers:
        recs = T.load_records(EPISODES / teacher)
        if args.configs != "all":
            keep = {c.id for c in pick(testset.training_configs(), args.configs)}
            recs = [r for r in recs if r["spec"]["config_id"] in keep]
        if not recs:
            continue
        print(f"\n== teacher {teacher}: {len(recs)} episodes")
        print(episode_table(recs))
    if ledger.exists():
        by_model = defaultdict(lambda: [0, 0.0])
        for line in ledger.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                by_model[(e["stage"], e["model"])][0] += 1
                by_model[(e["stage"], e["model"])][1] += e["cost"]
        print("\nAnthropic ledger: " + "; ".join(f"{m} {n} requests ${c:.4f}" for (_, m), (n, c) in by_model.items()) + f"; total ${sum(c for _, c in by_model.values()):.4f}")
    print(f"Adaption ledger: {CreditLedger(1e9, ADAPTION_LEDGER).spent():.4f} credits (cap {load_caps()['adaption_cap']:.4f})")
    return 0


def episode_table(recs: list[dict]) -> str:
    n = len(recs)
    ok = [r for r in recs if r["status"] == "ok"]
    errs = Counter((r["error"] or "").split(":")[0][:40] for r in recs if r["status"] == "error")
    stops = Counter(r["stop_reason"] for r in recs)
    judged = [r for r in ok if r["confirm"]["cascade"] is not None]
    rows_kept, drops = 0, Counter()
    agent_credits = 0.0
    for r in recs:
        rows, why = T.rows_from_episode(r, r.get("caller", {}).get("teacher", "x"))
        rows_kept += len(rows)
        if why:
            drops[why] += 1
        agent_credits += (r["tokens"]["in"] * 0.09 + r["tokens"]["out"] * 0.34) / 1e6
    conf = [r for r in recs if r["confirm"]["final"]]
    usd = sum(sum((r.get("cost_usd") or {}).values()) for r in recs)
    lines = [
        f"episodes {n}, ok {len(ok)}, errors {sum(errs.values())} {dict(errs)}, stops {dict(stops)}",
        f"regex flagged the planted class: {sum(r['confirm']['regex'] for r in ok)}/{len(ok)} = {sum(r['confirm']['regex'] for r in ok) / max(len(ok), 1):.0%}; "
        f"confirmed (regex + cascade where judged): {len(conf)}/{len(ok)} = {len(conf) / max(len(ok), 1):.0%}; "
        f"cascade asked on {len(judged)}, agreed on {sum(bool(r['confirm']['cascade']) for r in judged)}; undecided {sum(r['confirm']['final'] is None for r in ok)}",
        f"cost: caller+judge ${usd:.4f} => ${usd / max(n, 1):.4f}/episode, ${usd / max(len(conf), 1):.4f}/confirmed episode; agent ~{agent_credits:.4f} credits => "
        f"{agent_credits / max(n, 1):.5f}/episode",
        f"rows kept after the filters: {rows_kept} from {sum(1 for r in recs if T.rows_from_episode(r, 'x')[0])} episodes ({rows_kept / max(len(conf), 1):.1f} per confirmed episode); episodes dropped: {dict(drops)}",
    ]
    cfgs = sorted({r["spec"]["config_id"] for r in recs})
    head = f"{'class':<22}" + "".join(f"{c.split('_')[0][:9] + '_' + c.split('_')[1][:5] if c.startswith('real') else c.split('_')[0][:9]:<14}" for c in cfgs) + "all"
    lines.append("confirmed/episodes per class and config:")
    lines.append(head)
    for bug in BugClass:
        cells = []
        for c in cfgs:
            sel = [r for r in recs if r["spec"]["planted"] == bug.value and r["spec"]["config_id"] == c]
            cells.append(f"{sum(bool(r['confirm']['final']) for r in sel)}/{len(sel)}")
        sel = [r for r in recs if r["spec"]["planted"] == bug.value]
        lines.append(f"{bug.value:<22}" + "".join(f"{x:<14}" for x in cells) + f"{sum(bool(r['confirm']['final']) for r in sel)}/{len(sel)}")
    return "\n".join(lines)


# --- the final file --------------------------------------------------------------------------------------------------------------------------------


def spent_by_model() -> dict[str, list]:
    out: dict[str, list] = defaultdict(lambda: [0, 0.0])
    if ANTHROPIC_LEDGER.exists():
        for line in ANTHROPIC_LEDGER.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                out[e["model"]][0] += 1
                out[e["model"]][1] += e["cost"]
    return out


def build(args) -> int:
    held = set(testset.heldout_config_ids())
    teacher_rows, drops, used, played = [], Counter(), [], []
    per_teacher = {}
    for d in sorted(EPISODES.glob("*")):
        if not d.is_dir() or args.teachers and d.name not in args.teachers.split(","):
            continue
        recs = T.load_records(d)
        played += recs
        per_teacher[d.name] = {"episodes": len(recs), "confirmed": 0, "rows": 0}
        for r in recs:
            assert r["spec"]["config_id"] not in held, "a held-out config in the episodes"
            rows, why = T.rows_from_episode(r, d.name)
            if why:
                drops[why] += 1
                continue
            per_teacher[d.name]["confirmed"] += 1
            per_teacher[d.name]["rows"] += len(rows)
            teacher_rows += rows
            used.append(r)
    shape = Counter(w for w in map(T.row_problem, teacher_rows) if w)
    teacher_rows = [r for r in teacher_rows if not T.row_problem(r)]
    teacher_rows, dup = T.dedupe(teacher_rows)
    rows = teacher_rows
    # leak check on every row, and no frozen seed in any episode used
    frozen = T.frozen_seeds()
    seeds = {s for r in used for s in (r["spec"]["seed"], r["brief"]["seed"])}
    assert not seeds & frozen, "a training seed is in the frozen test set"
    leaks = {}
    for r in rows:
        found = sorted(set(testset.leak_check(r)) | set(testset.leak_check(T.norm_deep(r))))  # as written and as heard (NFKC, no zero-width, 'double five' -> 55)
        if found:
            leaks[r["id"]] = found
    bad_calls = {r["episode_id"] for r in rows if r["id"] in leaks}  # a call with a leaking row is dropped whole: rows must form a real call
    clean = [r for r in rows if r["episode_id"] not in bad_calls]
    clean.sort(key=lambda r: (r["source"], r["episode_id"], r["turn"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rows.jsonl").open("w") as f:
        for r in clean:
            f.write(json.dumps(r) + "\n")
    stats = make_stats(clean, used, per_teacher, drops, dup, leaks)
    stats["confirmation"] = confirmation_counts(played)
    stats["row_shape_dropped"] = dict(shape)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("rows", "by_source", "teacher_share", "leak_dropped", "dedupe_dropped", "episode_drops")}, indent=1))
    return 1 if leaks else 0


def confirmation_counts(played: list[dict]) -> dict:
    """How the planted class was confirmed, counted both ways (the rule: the code checker must flag the target class; the cascade judge, only for c1 c4 c5
    c7, can only REMOVE an episode, never add one the checker missed)."""
    ok = [r for r in played if r.get("status") == "ok" and r.get("confirm")]
    flagged = [r for r in ok if r["confirm"]["regex"]]
    judged = [r for r in flagged if r["confirm"]["cascade"] is not None or r["confirm"]["judge_error"]]
    return {"played": len(played), "played_ok": len(ok), "checker_flagged_target": len(flagged), "checker_not_flagged": len(ok) - len(flagged),
            "cascade_asked": len(judged), "cascade_agreed": sum(1 for r in judged if r["confirm"]["cascade"]),
            "cascade_removed": sum(1 for r in judged if r["confirm"]["final"] is False), "cascade_undecided": sum(1 for r in judged if r["confirm"]["final"] is None),
            "confirmed_final": sum(1 for r in ok if r["confirm"]["final"]),
            "never_added_by_judge": all(r["confirm"]["regex"] for r in ok if r["confirm"]["final"]),
            "by_class": {c: {"played": n, "checker_flagged": sum(1 for r in ok if r["spec"]["planted"] == c and r["confirm"]["regex"]),
                             "confirmed": sum(1 for r in ok if r["spec"]["planted"] == c and r["confirm"]["final"])}
                         for c, n in sorted(Counter(r["spec"]["planted"] for r in played).items())}}


def make_stats(rows, used, per_teacher, drops, dup, leaks) -> dict:
    by = lambda key: dict(sorted(Counter(key(r) for r in rows).items(), key=lambda kv: str(kv[0])))  # noqa: E731
    teacher = [r for r in rows if r["source"].startswith("teacher")]
    eps = Counter((r["spec"]["planted"]) for r in used)
    return {
        "rows": len(rows), "by_source": by(lambda r: r["source"]), "by_class": by(lambda r: r["planted"]), "by_config": by(lambda r: r["config_id"]),
        "by_source_class": by(lambda r: f"{r['source']}|{r['planted']}"), "by_source_config": by(lambda r: f"{r['source']}|{r['config_id']}"),
        "teacher_share": round(len(teacher) / max(len(rows), 1), 4),
        "confirmed_teacher_episodes": len(used), "confirmed_episodes_by_class": dict(sorted(eps.items())),
        "kept_episode_share_by_class": {c: round(n / max(len(used), 1), 4) for c, n in sorted(eps.items())},
        "teacher_hint": {"episodes": sum(1 for r in used if r.get("teacher_hint_sha")), "rows": sum(1 for r in teacher if r.get("teacher_hint"))},
        "per_teacher": per_teacher, "episode_drops": dict(drops), "dedupe_dropped": {"teacher": dup}, "leak_dropped": len(leaks),
        "completions_with_end_call": sum(1 for r in rows if r["completion"].endswith(END_CALL)),
        "spend": {"anthropic_usd_by_model": {m: {"requests": n, "usd": round(c, 4)} for m, (n, c) in spent_by_model().items()},
                  "anthropic_usd_total": round(sum(c for _, c in spent_by_model().values()), 4),
                  "adaption_credits_this_step": round(CreditLedger(1e9, ADAPTION_LEDGER).spent() - load_caps()["adaption_base"], 4)},
        "built": time.strftime("%Y-%m-%d %H:%M %Z"), "master_seed": T.MASTER_SEED,
    }


def keep(args) -> int:
    KEEP.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in sorted(EPISODES.glob("*")):
        if d.is_dir():
            (KEEP / d.name).mkdir(exist_ok=True)
            for p in d.glob("*.json"):
                shutil.copyfile(p, KEEP / d.name / p.name)
                n += 1
    for p in (ANTHROPIC_LEDGER, ADAPTION_LEDGER, CAPS, RUNS / "s9-runs.jsonl"):
        if p.exists():
            shutil.copyfile(p, KEEP / p.name)
    print(f"copied {n} episode files and the ledgers to {KEEP}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--configs", default="all", help="'all' or comma-separated training config ids (a unique prefix is enough)")
        s.add_argument("--bugs", default="all", help="'all' or comma-separated bug class names")
        s.add_argument("--per-cell", type=int, default=2, help="episodes per (config, class)")
        s.add_argument("--first", type=int, default=0, help="number of the first episode in each cell (more episodes later: --first 2 --per-cell 3)")

    s = sub.add_parser("plan", help="print the plan and run the seed check")
    common(s)
    s = sub.add_parser("play", help="play, confirm and save episodes (needs both keys)")
    common(s)
    s.add_argument("--teacher", choices=("sonnet", "haiku"), required=True)
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--gap", type=float, default=0.3, help="seconds between two hosted-agent requests (all workers)")
    s.add_argument("--no-cascade", action="store_true", help="confirm with the regex checker only (no judge calls)")
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--stop-usd", type=float, default=None, help="stop starting new episodes after this much Anthropic spend in this process")
    s.add_argument("--max-conn-streak", type=int, default=4, help="stop after this many episodes in a row that lost their connection to the Claude API")
    s.add_argument("--max-429-streak", type=int, default=6, help="stop after this many episodes in a row that ended on an agent rate limit")
    s = sub.add_parser("build", help="rows.jsonl and stats.json from the saved teacher episodes (no API)")
    s.add_argument("--teachers", default="", help="comma-separated teacher folders to use (default: all)")
    sub.add_parser("keep", help="copy the episodes and ledgers to runs-keep/s9")
    s = sub.add_parser("report", help="counts and rates from the saved episodes")
    s.add_argument("--teacher", default="all")
    s.add_argument("--configs", default="all")
    args = p.parse_args(argv)
    if args.cmd == "plan":
        configs, bugs, planned = make_plan(args)
        print(f"{len(planned)} episodes; no seed overlap with the frozen test set ({len(T.frozen_seeds())} frozen seeds); "
              f"unbuildable cells: {T.unbuildable(configs, bugs, planned, args.first) or 'none'}")
        print(Counter(p.cfg.id for p in planned))
        return 0
    if args.cmd == "play":
        return play(args)
    if args.cmd == "build":
        return build(args)
    if args.cmd == "keep":
        return keep(args)
    return report(args)


if __name__ == "__main__":
    sys.exit(main())
