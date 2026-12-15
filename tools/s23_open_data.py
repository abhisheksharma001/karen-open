"""S-23 part 1: whole calls played by an OPEN hosted teacher, and the rows built from them. Docs: docs/preregistration-s23.md. No call text is printed.

No Claude model writes, judges or filters anything here: the caller is glm-5.2, qwen3.5-397b (thinking off) or qwen3.8-27b on Adaption hosted inference, the
planted agent is the hosted gemma-4-31b-it, and the planted class is confirmed by the code checker alone (never a cascade judge, whatever flags are passed). It
needs ADAPTION_API_KEY and no ANTHROPIC_API_KEY. This is a new file, not a flag on tools/make_data.py, so the Anthropic paths of S-9 (ClaudeCaller, the judge
client, the Anthropic ledger, caps that count the old Adaption ledger) are not reachable from here at all. It reuses make_data's plan, so the cells and the
specs are exactly S-9's (spec ids start with s9-): the 3 teachers, Sonnet and Haiku all play the same briefs.

  keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/s23_open_data.py play --teacher glm52,qwen397b,qwen27b \\
      --per-cell 6 --workers 12                       (resume-safe: run the same command again; episodes go to runs/episodes/s23/<teacher>/)
  uv run python tools/s23_open_data.py plan --per-cell 6          (the plan and the seed check, no API)
  uv run python tools/s23_open_data.py report                     (counts, trigger rates, credits, seconds, from the saved episodes, no API)
  uv run python tools/s23_open_data.py build                      (rows_<teacher>.jsonl, rows_mix.jsonl, manifest.json in train-data/s23/, no API)
  uv run python tools/s23_open_data.py ready                      (before training: exactly the three open sources in rows_mix.jsonl and at least 1000 rows; counts only)

Spend: one ledger, runs/s23-adaption-ledger.jsonl, new for S-23. Each block has its own cap on its own lines of it (ScopedLedger): glm52 40,
qwen397b 15, qwen27b 10 credits, and the hosted agent 10. Nothing counts the old runs/adaption-ledger.jsonl. The Adaption key allows 25 requests per 60 s for
the whole key, all models (docs/agent-data.md, read from the x-ratelimit headers 2026-12-12): ONE pacer in the process gates the agent and every teacher together
(23 requests in any 61 s), so run all the teachers in ONE process. Two processes on one key would fight over the same limit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from karen import callers, karen_format, testset  # noqa: E402
from karen import traindata as T  # noqa: E402
from karen.callers import CreditLedger, HostedCaller, ModelCaller, split_think  # noqa: E402
from karen.config import BugClass  # noqa: E402
from karen.hosted_agent import HostedAgent  # noqa: E402
from karen.llm import LLMError, load_models  # noqa: E402
from karen.runner import run_episode  # noqa: E402
from make_data import error_record, make_plan  # noqa: E402  (S-9's plan and error record: the same cells, the same shape)
from s17_common import LockedPacer, Paced  # noqa: E402  (the key's rate limit, built in; a 429 is sent again after the pause the server asks for)

RUNS = REPO / "runs"
EPISODES = RUNS / "episodes" / "s23"
LEDGER = RUNS / "s23-adaption-ledger.jsonl"
RUN_LOG = RUNS / "s23-runs.jsonl"
OUT = REPO.parent / "train-data" / "s23"  # outside git
TEACHERS = {"glm52": "teacher_open_glm52", "qwen397b": "teacher_open_qwen397b", "qwen27b": "teacher_open_qwen27b"}  # name -> models.yaml block
AGENT_BLOCK = "agent_s23_gemma31b"
OPEN_MODELS = {load_models()[b]["model"] for b in TEACHERS.values()}  # the model ids a kept episode may name as its caller
SOURCES = tuple(f"teacher_{t}" for t in TEACHERS)


# --- one episode ---------------------------------------------------------------------------------------------------------------------------------


class OpenClient:
    """The caller client of ONE episode: the paced hosted teacher, with any private thought cut off the reply (callers.split_think: only the words after the last
    </think> go on) and a note of the model names the service answered with and of how many replies had a thought in them."""

    def __init__(self, inner):
        self.inner, self.models, self.stripped = inner, set(), 0

    def chat(self, messages, *, seed):
        r = self.inner.chat(messages, seed=seed)
        reply = split_think(r.text).reply
        if r.model:
            self.models.add(r.model)
        if reply != r.text.strip():
            self.stripped += 1
        return replace(r, text=reply)


class ScopedLedger(CreditLedger):
    """karen.callers.CreditLedger whose cap counts only the lines of ONE models.yaml block (`scope`), so several blocks with their own caps can share one file and a
    spend of another block, or of the old unscoped lines, moves none of them. Everything else (the process floor, the unrecorded entries, the check before every
    request) is the parent's. It lives here and not in karen/callers.py because callers.py and hosted_agent.py are in the frozen scoring digest (karen.fingerprint
    SCORING_FILES, 3fb2ef41...): editing either would move the digest S-23 must score under."""

    def __init__(self, cap: float, path: str | Path, scope: str):
        self.scope = scope  # before the parent reads the file for its starting sum
        super().__init__(cap, path)

    def _file_sum(self) -> float:
        return sum(e["cost"] for e in self._read() if self._mine(e, self.scope, None))


class WithTopP:
    """The Adaption SDK client with `top_p` added to every chat completions request (HostedCaller sends none on the chat endpoint, and is not edited, see ScopedLedger).
    qwen3.8-27b runs with the Qwen card's non-thinking top_p 0.8, as tools/s22_open_teacher.py called it."""

    def __init__(self, inner, top_p: float):
        self._inner, self._top_p = inner, top_p
        self.responses = inner.responses
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        return self._inner.chat.completions.create(**kw, top_p=self._top_p)


def open_caller(teacher: str, *, ledger_path: Path, client=None) -> HostedCaller:
    """The hosted caller of one teacher (models.yaml block TEACHERS[teacher]) with its cap counted on its own block of the S-23 ledger."""
    block = TEACHERS[teacher]
    cfg = load_models()[block]
    sdk = client if client is not None else callers.make_hosted_client(cfg.get("timeout_s"))
    if "top_p" in cfg:
        sdk = WithTopP(sdk, cfg["top_p"])
    hc = HostedCaller(block, client=sdk, ledger_path=ledger_path)
    hc.ledger = ScopedLedger(cfg["cap_credits"], ledger_path, block)
    return hc


def open_agent(*, ledger_path: Path, client=None) -> HostedAgent:
    """The planted hosted agent (models.yaml block AGENT_BLOCK) with its cap of 10 credits counted on its own block of the S-23 ledger."""
    from karen import hosted_agent

    cfg = load_models()[AGENT_BLOCK]
    sdk = client if client is not None else hosted_agent.make_hosted_client(cfg.get("timeout_s"))
    agent = HostedAgent(AGENT_BLOCK, client=sdk, ledger_path=ledger_path)
    agent.ledger = ScopedLedger(cfg["cap_credits"], ledger_path, AGENT_BLOCK)
    return agent


def make_context(teachers: list[str], *, ledger_path: Path, pacer: LockedPacer, resume: bool) -> dict:
    """The hosted agent and one hosted caller per teacher, all behind the same pacer, all on the same ledger file, each with its own cap on its own block."""
    agent = T.PacedAgent(Paced(open_agent(ledger_path=ledger_path), pacer), gap=0.0)  # the pacer does the spacing; PacedAgent adds a retry for a timeout
    callers_ = {t: Paced(open_caller(t, ledger_path=ledger_path), pacer) for t in teachers}
    return {"agent": agent, "callers": callers_, "resume": resume}


def credits_of(cfg: dict, tokens: dict) -> float:
    return (tokens["in"] * cfg["price_in"] + tokens["out"] * cfg["price_out"]) / 1e6


def play_one(p: T.Planned, teacher: str, ctx: dict) -> dict:
    """Play, confirm (code checker only) and save one episode, or reuse a saved one. Returns the record."""
    folder = EPISODES / teacher
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{p.id}.json"
    hosted, agent = ctx["callers"][teacher], ctx["agent"]
    model = hosted.cfg["model"]
    if ctx["resume"] and T.episode_is_done(path, p, teacher, agent.cfg, model):
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["reused"] = True
        return rec
    t0 = time.perf_counter()
    client = OpenClient(hosted)
    hint = T.hint_for(p.spec().planted)  # S-9's teacher-only line for ignored_correction (never in a recorded prompt); the rows say when it was used
    recorder = T.RecordingClient(T.HintedClient(client, hint) if hint else client)
    caller = ModelCaller(recorder, p.brief, p.cfg, p.today, f"teacher_open_{teacher}")
    try:
        rec = run_episode(p.spec(), p.cfg, agent, caller)
    except (LLMError, ValueError) as e:
        if isinstance(e, ValueError) and "before saying anything" not in str(e):
            raise
        rec = error_record(p.spec(), e, agent)
    rec["caller"] = {"kind": caller.kind, "model": model, "block": hosted.block, "teacher": teacher, "reply_models": sorted(client.models),
                     "finish_reasons": caller.finish_reasons, "seconds": caller.seconds, "tokens": caller.tokens, "empty_end": caller.empty_end,
                     "cutoff_end": caller.cutoff_end, "truncated": any(f in ("length", "incomplete") for f in caller.finish_reasons),
                     "think_stripped": client.stripped}
    rec["brief"] = p.brief.model_dump(mode="json")
    rec["caller_calls"] = recorder.calls
    rec["config_sha256"] = T.config_sha(p.cfg)
    rec["teacher_hint_sha"] = T.hint_sha(hint)
    rec["cost_credits"] = {"caller": round(credits_of(hosted.cfg, caller.tokens), 6), "agent": round(credits_of(agent.cfg, rec["tokens"]), 6)}  # from the tokens
    if rec["status"] == "ok":
        rec["confirm"] = T.confirm(rec, p.cfg, None)  # judge_fn None: the code checker alone, always. There is no way to pass a judge in.
    else:
        rec["confirm"] = {"regex": False, "cascade": None, "judge_error": None, "final": False}
    rec["wall_seconds"] = round(time.perf_counter() - t0, 1)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return rec


def infra_error(rec: dict) -> str | None:
    """rate_limit / timeout / other when the service ended an error episode (not a rule, not a cap), else None."""
    if rec["status"] != "error":
        return None
    e = rec.get("error") or ""
    if e.removeprefix("LLMError: ") in ("cap", "ledger") or "refusal" in e:
        return None
    if "rate limit" in e or "RateLimitError" in e:
        return "rate_limit"
    return "timeout" if "imeout" in e else "other"


def parse_teachers(text: str) -> list[str]:
    names = list(TEACHERS) if text == "all" else text.split(",")
    if bad := [n for n in names if n not in TEACHERS] or not names:
        raise SystemExit(f"unknown teacher {bad or text!r}: use {', '.join(TEACHERS)} (comma-separated) or all")
    return list(dict.fromkeys(names))


def play(args) -> int:
    teachers = parse_teachers(args.teacher)
    configs, bugs, planned = make_plan(args)
    miss = T.unbuildable(configs, bugs, planned, args.first)
    pacer = LockedPacer(args.gap, per_window=args.rate, window_s=args.window)
    ctx = make_context(teachers, ledger_path=LEDGER, pacer=pacer, resume=not args.no_resume)
    agent_paced = ctx["agent"].inner
    blocks = {"agent": agent_paced, **ctx["callers"]}  # name -> Paced (its .ledger is scoped to its own block)
    start = {n: c.ledger.spent() for n, c in blocks.items()}
    jobs = [(p, t) for p in planned for t in teachers]  # every teacher plays a spec before the next spec starts: any prefix is balanced
    print(f"plan: {len(planned)} specs x {len(teachers)} teachers = {len(jobs)} episodes ({len(configs)} configs x {len(bugs)} classes x {args.per_cell}), "
          f"workers {args.workers}, at most {args.rate} requests per {args.window:g} s; "
          + "; ".join(f"{n} {start[n]:.4f} of {c.ledger.cap:g}" for n, c in blocks.items()) + " credits spent so far"
          + (f"; no episode for: {', '.join(miss)}" if miss else ""), flush=True)
    stop, lock, stopped = threading.Event(), threading.Lock(), set()
    state = {"done": 0, "429_streak": 0, "conn_streak": 0, "crash": 0}
    kinds: Counter = Counter()
    recs: list[dict] = []
    t_start = time.perf_counter()

    def spent_now() -> float:
        return sum(c.ledger.spent() - start[n] for n, c in blocks.items())

    def work(job):
        p, t = job
        if stop.is_set() or t in stopped:
            return None
        if args.stop_credits is not None and spent_now() >= args.stop_credits:
            with lock:
                if not stop.is_set():
                    stop.set()
                    print(f"--stop-credits {args.stop_credits:g} reached: no new episodes", flush=True)
            return None
        try:
            rec = play_one(p, t, ctx)
        except Exception as e:  # a bug in one episode must not end the batch unseen: named here, and three stop the run
            with lock:
                state["crash"] += 1
                print(f"CRASH {p.id} {t}: {type(e).__name__}: {str(e)[:160]}", flush=True)
                if state["crash"] >= 3:
                    stop.set()
            return None
        err = infra_error(rec)
        with lock:
            recs.append(rec)
            state["done"] += 1
            state["429_streak"] = state["429_streak"] + 1 if err == "rate_limit" else 0
            state["conn_streak"] = state["conn_streak"] + 1 if "APIConnectionError" in str(rec.get("error")) else 0
            if err:
                kinds[err] += 1
            if (rec.get("error") or "").removeprefix("LLMError: ") in ("cap", "ledger"):
                if rec["stop_reason"] == "caller_error":
                    stopped.add(t)
                    print(f"STOPPED {t}: its credit cap ({blocks[t].ledger.cap:g}) is reached, no more {t} episodes; the other teachers go on", flush=True)
                else:
                    stop.set()
                    print(f"STOPPED: the hosted agent's credit cap ({agent_paced.ledger.cap:g}) is reached, or its ledger could not be written", flush=True)
            if state["429_streak"] >= args.max_429_streak or state["conn_streak"] >= args.max_conn_streak:
                stop.set()
            c, cost = rec["confirm"], rec.get("cost_credits") or {}
            print(f"[{state['done']}/{len(jobs)}] {rec['spec']['id']:<58} {t:<8} {rec['status']:<5} {rec['stop_reason']:<14} "
                  f"turns={len(rec['episode']['turns']) if rec['episode'] else 0:<2} regex={'Y' if c['regex'] else '-'} final={c['final']!s:<5} "
                  f"{sum(cost.values()):.4f}cr {rec['wall_seconds']}s" + ("  (reused)" if rec.get("reused") else "") + (f"  infra_error={err}" if err else "")
                  + (f"  error={rec['error']}" if rec["status"] == "error" and not err else ""), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, jobs))
    if state["429_streak"] >= args.max_429_streak:
        print(f"STOPPED: {state['429_streak']} episodes in a row ended on a rate limit", flush=True)
    if state["conn_streak"] >= args.max_conn_streak:
        print(f"STOPPED: {state['conn_streak']} episodes in a row lost their connection to Adaption. Run again with resume when it is back.", flush=True)
    wall = round(time.perf_counter() - t_start, 1)
    per_teacher = {t: {"episodes": sum(1 for r in recs if r["caller"].get("teacher") == t),
                       "ok": sum(1 for r in recs if r["caller"].get("teacher") == t and r["status"] == "ok"),
                       "triggered": sum(1 for r in recs if r["caller"].get("teacher") == t and r["confirm"]["final"]),
                       "reused": sum(1 for r in recs if r["caller"].get("teacher") == t and r.get("reused"))} for t in teachers}
    credits = {n: round(c.ledger.spent() - start[n], 5) for n, c in blocks.items()}
    meta = {"when": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "teachers": teachers, "args": vars(args), "episodes_returned": len(recs), "per_teacher": per_teacher,
            "credits_this_process": credits, "infra_errors": dict(kinds), "agent_stats": ctx["agent"].stats, "rate_limited_by_client": {n: c.rate_limited for n, c in blocks.items()},
            "wall_seconds": wall, "stopped_teachers": sorted(stopped), "crashes": state["crash"],
            "unrecorded": sum(len(c.ledger.unrecorded) for c in blocks.values())}
    RUNS.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a") as f:
        f.write(json.dumps(meta) + "\n")
    print(f"done: {len(recs)} episodes in {wall}s, credits {credits} (total {sum(credits.values()):.4f}), per teacher {per_teacher}, infra errors {dict(kinds)}, "
          f"agent {ctx['agent'].stats}, 429s seen by the clients {meta['rate_limited_by_client']}", flush=True)
    return 1 if meta["unrecorded"] else 0


# --- report ------------------------------------------------------------------------------------------------------------------------------------------


def episode_table(teacher: str, recs: list[dict]) -> str:
    n, ok = len(recs), [r for r in recs if r["status"] == "ok"]
    errs = Counter((r["error"] or "").split(":")[0][:50] for r in recs if r["status"] == "error")
    drops, kept_rows, kept_eps = Counter(), 0, 0
    for r in recs:
        rows, why = T.rows_from_episode(r, teacher)
        kept_rows += len(rows)
        kept_eps += bool(rows)
        if why:
            drops[why] += 1
    trig = [r for r in ok if r["confirm"]["final"]]
    secs = sorted(r.get("wall_seconds") or 0 for r in recs)
    cost = {k: sum((r.get("cost_credits") or {}).get(k, 0.0) for r in recs) for k in ("caller", "agent")}
    fins = Counter(f for r in recs for f in (r.get("caller") or {}).get("finish_reasons", []))
    model = next((r["caller"].get("model") for r in recs if r.get("caller", {}).get("model")), "?")
    lines = [f"== {teacher} ({model}): {n} episodes, ok {len(ok)}, errors {sum(errs.values())} {dict(errs)}, stops {dict(Counter(r['stop_reason'] for r in recs))}",
             f"triggered (code checker): {len(trig)}/{len(ok)} = {len(trig) / max(len(ok), 1):.0%}; rows kept {kept_rows} from {kept_eps} episodes; "
             f"dropped {dict(drops)}",
             f"credits (from tokens): caller {cost['caller']:.4f} + agent {cost['agent']:.4f} = {sum(cost.values()):.4f} => {sum(cost.values()) / max(n, 1):.5f}/episode; "
             f"seconds/episode: median {secs[len(secs) // 2] if secs else 0}, max {secs[-1] if secs else 0}",
             f"caller finish reasons {dict(fins)}; replies with think text cut off: {sum((r.get('caller') or {}).get('think_stripped', 0) for r in recs)}",
             "triggered/episodes per class: " + ", ".join(f"{b.value} {sum(bool(r['confirm']['final']) for r in recs if r['spec']['planted'] == b.value)}/"
                                                          f"{sum(1 for r in recs if r['spec']['planted'] == b.value)}" for b in BugClass)]
    return "\n".join(lines)


def report(args) -> int:
    for teacher in TEACHERS:
        if args.teacher != "all" and teacher not in args.teacher.split(","):
            continue
        recs = T.load_records(EPISODES / teacher) if (EPISODES / teacher).is_dir() else []
        if recs:
            print(episode_table(teacher, recs))
    led = CreditLedger(1e9, LEDGER)
    print("S-23 ledger: " + "; ".join(f"{n} {led.spent(block=b):.4f} of {load_models()[b]['cap_credits']:g}" for n, b in {"agent": AGENT_BLOCK, **TEACHERS}.items()) + " credits")
    return 0


# --- build -------------------------------------------------------------------------------------------------------------------------------------------------


def outside_git(path: Path) -> None:
    p = Path(path).expanduser().resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists():
            raise SystemExit(f"{p} is inside a git work tree ({d}); pick a folder outside git")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_problem(rec: dict, teacher: str) -> str | None:
    """Why an episode may not be used (None = fine): its caller must be this teacher's open model, and no judge may have looked at it."""
    caller, conf = rec.get("caller") or {}, rec.get("confirm") or {}
    if caller.get("model") != load_models()[TEACHERS[teacher]]["model"] or caller.get("model") not in OPEN_MODELS or caller.get("teacher") != teacher:
        return "caller_not_open"
    if conf.get("cascade") is not None or conf.get("judge_error") or (rec.get("cost_usd") or {}).get("judge"):
        return "judged"
    return None


def read_exclude(path) -> set[tuple[str, str]]:
    """(teacher, spec id) pairs from a file of lines `<teacher> <spec id>  # reason`; blank lines and # comments are skipped."""
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        t, spec_id = line.split()
        if t not in TEACHERS:
            raise SystemExit(f"exclude list: unknown teacher {t}")
        out.add((t, spec_id))
    return out


def build(args) -> int:
    out = Path(args.out).expanduser()
    outside_git(out)
    held = set(testset.heldout_config_ids())
    tokens = testset.leak_tokens()
    rows, drops, used, played, per_teacher = [], Counter(), [], {}, {}
    excluded = read_exclude(args.exclude) if getattr(args, "exclude", None) else set()
    for t in TEACHERS:
        folder = EPISODES / t
        recs = T.load_records(folder) if folder.is_dir() else []
        played[t] = recs
        per_teacher[t] = {"episodes": len(recs), "kept_episodes": 0, "rows": 0}
        for r in recs:
            assert r["spec"]["config_id"] not in held, "a held-out config in the episodes"
            if why := episode_problem(r, t):
                drops[why] += 1
                continue
            if (t, r["spec"]["id"]) in excluded:
                drops["excluded_by_list"] += 1
                continue
            got, why = T.rows_from_episode(r, t)
            if why:
                drops[why] += 1
                continue
            per_teacher[t]["kept_episodes"] += 1
            per_teacher[t]["rows"] += len(got)
            rows += got
            used.append((t, r))
    if unknown := excluded - {(t, r["spec"]["id"]) for t in TEACHERS for r in played[t]}:
        raise SystemExit(f"exclude list names episodes that do not exist: {sorted(unknown)}")
    shape = Counter()
    clean_shape = []
    for r in rows:
        why = T.row_problem(r)
        if not why:
            try:
                karen_format.training_pair(r["messages"], r["completion"])  # the karen-prompt-v1 string the trained model will be shown
            except ValueError:
                why = "not_renderable"
        if why:
            shape[why] += 1
        else:
            clean_shape.append(r)
    rows, dup = T.dedupe(clean_shape)
    frozen = T.frozen_seeds()
    seeds = {s for _, r in used for s in (r["spec"]["seed"], r["brief"]["seed"])}
    assert not seeds & frozen, "a training seed is in the frozen test set"
    leaks, checked = {}, len(rows)
    for r in rows:
        found = sorted(set(testset.leak_check(r, tokens)) | set(testset.leak_check(T.norm_deep(r), tokens)))  # as written and as heard
        if found:
            leaks[r["id"]] = found
    bad_calls = {r["episode_id"] for r in rows if r["id"] in leaks}  # a call with a leaking row is dropped whole: rows must form a real call
    rows = [r for r in rows if r["episode_id"] not in bad_calls]
    final_leaks = sum(1 for r in rows if testset.leak_check(r, tokens) or testset.leak_check(T.norm_deep(r), tokens))
    assert not [r for r in rows if r["source"] not in SOURCES], "a row that is not from one of the three open teachers"
    rows.sort(key=lambda r: (r["source"], r["episode_id"], r["turn"]))
    out.mkdir(parents=True, exist_ok=True)
    files = {}

    def write(name: str, part: list[dict]) -> None:
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
        files[name] = {"rows": len(part), "sha256": sha256_of(out / name)}

    for t in TEACHERS:
        write(f"rows_{t}.jsonl", [r for r in rows if r["source"] == f"teacher_{t}"])
    write("rows_mix.jsonl", rows)
    by = lambda key: dict(sorted(Counter(key(r) for r in rows).items()))  # noqa: E731
    led = CreditLedger(1e9, LEDGER)
    live_eps = [(t, r) for t, r in used if f"{r['spec']['id']}-{t}" not in bad_calls]
    manifest = {
        "step": "S-23", "format": karen_format.FORMAT_VERSION, "built": time.strftime("%Y-%m-%d %H:%M %Z"), "master_seed": T.MASTER_SEED, "rows": len(rows),
        "real_share": 0, "by_source": by(lambda r: r["source"]), "by_class": by(lambda r: r["planted"]), "by_config": by(lambda r: r["config_id"]),
        "by_source_class": by(lambda r: f"{r['source']}|{r['planted']}"), "by_source_config": by(lambda r: f"{r['source']}|{r['config_id']}"),
        "teacher_hint_rows": sum(bool(r.get("teacher_hint")) for r in rows), "end_call_rows": sum(r["completion"].rstrip().endswith("<end_call>") for r in rows),
        "per_teacher": per_teacher, "episode_drops": dict(sorted(drops.items())), "row_shape_dropped": dict(sorted(shape.items())),
        "dedupe_dropped": dup, "caller_models": {t: sorted({r["caller"]["model"] for tt, r in live_eps if tt == t}) for t in TEACHERS},
        "leak": {"markers": len(tokens), "checked": checked, "leaked_rows_found": len(leaks), "leaked_calls_dropped": len(bad_calls),
                 "final_leaked_rows": final_leaks},
        "confirmation": {t: {"played": len(played[t]), "ok": sum(1 for r in played[t] if r["status"] == "ok"),
                             "triggered": sum(1 for r in played[t] if r["status"] == "ok" and r["confirm"]["final"]),
                             "judge_calls": sum(1 for r in played[t] if (r.get("confirm") or {}).get("cascade") is not None)} for t in TEACHERS},
        "episodes_digest": hashlib.sha256(json.dumps([r for _, r in sorted(live_eps, key=lambda x: (x[0], x[1]["spec"]["id"]))], sort_keys=True).encode()).hexdigest(),
        "spend_credits_by_block": {n: round(led.spent(block=b), 4) for n, b in {"agent": AGENT_BLOCK, **TEACHERS}.items()},
        "files": files,
        "excluded": {"file": str(args.exclude), "sha256": sha256_of(Path(args.exclude)), "episodes": sorted(f"{t} {i}" for t, i in excluded)} if excluded else None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("rows", "by_source", "by_class", "episode_drops", "dedupe_dropped", "leak", "caller_models")}, indent=1))
    return 1 if leaks else 0


# --- command line ---------------------------------------------------------------------------------------------------------------------------------------


def ready(args) -> int:
    """The check before any training: rows_mix.jsonl holds rows of exactly the three open teachers and at least --min-rows of them. Counts only. Exit 0 = READY."""
    path = Path(args.rows).expanduser() / "rows_mix.jsonl"
    if not path.is_file():
        print(f"REFUSED: {path} does not exist: build first")
        return 1
    counts = Counter(json.loads(x)["source"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip())
    n = sum(counts.values())
    shown = ", ".join(f"{s} {counts[s]}" for s in sorted(counts)) or "none"
    problems = []
    if set(counts) != set(SOURCES):
        problems.append(f"sources {shown} (need exactly {', '.join(SOURCES)})")
    if n < args.min_rows:
        problems.append(f"rows {n} (need at least {args.min_rows})")
    if problems:
        print(f"REFUSED: {'; '.join(problems)}. Counts: {shown}; rows {n}. Not training.")
        return 1
    print(f"READY: rows {n}; {shown}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--configs", default="all", help="'all' or comma-separated training config ids (a unique prefix is enough)")
        s.add_argument("--bugs", default="all", help="'all' or comma-separated bug class names")
        s.add_argument("--per-cell", type=int, default=2, help="episodes per (config, class)")
        s.add_argument("--first", type=int, default=0, help="number of the first episode in each cell (more episodes later: --first 6 --per-cell 2)")

    s = sub.add_parser("plan", help="print the plan and run the seed check")
    common(s)
    s = sub.add_parser("play", help="play, confirm (code checker only) and save episodes (needs ADAPTION_API_KEY, no Anthropic key)")
    common(s)
    s.add_argument("--teacher", required=True, help="glm52, qwen397b or qwen27b, comma-separated, or all")
    s.add_argument("--workers", type=int, default=12, help="episodes in flight at once (all teachers together); the key's rate limit, not this, sets the speed")
    s.add_argument("--gap", type=float, default=0.3, help="seconds between two request starts (all workers and teachers)")
    s.add_argument("--rate", type=int, default=23, help="at most this many requests in any --window seconds, all models together (the key allows 25 per 60 s)")
    s.add_argument("--window", type=float, default=61.0)
    s.add_argument("--no-cascade", action="store_true", help="accepted so S-9 command lines still run; it changes nothing: S-23 never calls a judge")
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--stop-credits", type=float, default=None, help="stop starting new episodes after this many credits (agent and teachers) in this process")
    s.add_argument("--max-conn-streak", type=int, default=4, help="stop after this many episodes in a row that lost their connection")
    s.add_argument("--max-429-streak", type=int, default=6, help="stop after this many episodes in a row that ended on a rate limit")
    s = sub.add_parser("report", help="counts, trigger rates, credits and seconds from the saved episodes")
    s.add_argument("--teacher", default="all")
    s = sub.add_parser("build", help="rows_<teacher>.jsonl, rows_mix.jsonl and manifest.json from the saved episodes (no API)")
    s.add_argument("--out", default=str(OUT), help="a folder outside git (default train-data/s23 next to the worktrees)")
    s.add_argument("--exclude", default=None, help="a file of `<teacher> <spec id>  # reason` lines: those episodes give no rows (prereg Amendment 3)")
    s = sub.add_parser("ready", help="the check before training: rows_mix.jsonl has exactly the three open sources and enough rows (counts only)")
    s.add_argument("--rows", default=str(OUT))
    s.add_argument("--min-rows", type=int, default=1000, help="the documented AutoScientist SFT minimum for Qwen3.5-9B")
    args = p.parse_args(argv)
    if args.cmd == "plan":
        configs, bugs, planned = make_plan(args)
        print(f"{len(planned)} episodes; no seed overlap with the frozen test set ({len(T.frozen_seeds())} frozen seeds); "
              f"unbuildable cells: {T.unbuildable(configs, bugs, planned, args.first) or 'none'}; {len(planned)} x 3 teachers = {3 * len(planned)} episodes for all three")
        print(Counter(p.cfg.id for p in planned))
        return 0
    return {"play": play, "report": report, "build": build, "ready": ready}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
