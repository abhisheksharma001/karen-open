"""S-8: score a baseline caller on the 250 frozen test specs, once each, against the hosted agent, and save every episode.

keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/score_run.py --caller qwen9b-local   (tools/serve.sh start caller)
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/score_run.py --caller mimesis-local  (tools/serve.sh start mimesis)
uv run python tools/score_run.py --report                                       (reads runs/scored/<kind>, writes results/baseline_<kind>.json)

Callers: qwen9b-local (models.yaml caller_local, port 8412, thinking off) and mimesis-local (caller_local_mimesis, port 8413, thinking on,
thought split off the reply). A caller is a models.yaml block with a `score_kind`, a `client_class` and (default ModelCaller) a `caller_class`, as dotted import
paths: Karen (S-12) is one more block, this file is not edited (it is in the scoring-code digest). Both get the same caller prompt (karen.callers.build_caller_prompt over the frozen brief), so only the model
differs. The agent is the hosted gemma-4-31b-it (models.yaml agent_hosted_gemma31b).

One JSON per frozen spec under --out (default runs/scored/<caller>/): the spec, the caller brief, the transcript, the tool log, the checker
verdict, the caller's thoughts (MIMESIS), timings, tokens, agent requests, 429 count, agent credits, and the fingerprints of what it was
played with (sha256 of the agent and of the caller system prompt, the git commit, a dirty flag and a digest of the scoring code: see
karen.fingerprint, S-12 asserts against them). `_run.json` there lists every process.
Order: the frozen order of the planted specs and of the control specs, interleaved 4 : 1, the same for both callers, so any prefix of a
run that a time or spend limit cut short holds controls too. Docs: docs/baselines.md.

--resume reuses a saved episode when its spec hash (spec + frozen caller brief), caller kind and agent block match and it is `ok` or a
FINAL error (the model itself failed: an agent reply cut off, a caller that timed out or was refused with a 4xx). An error that is the
infrastructure's (a 429 that did not clear, an agent timeout, a local server that could not be reached or answered 5xx, the spend cap, a crash)
is run again; the file it replaces is kept in `attempts`. An ok episode is never run again (D-10): without --resume a relaunch REFUSES to start
when an ok or final-error file would be overwritten (it says which), and only --overwrite lets it. --retry-errors re-runs the final errors
(the owner's call, not the tool's), never an ok episode. A caller reply that is cut off before it says anything ends the call and the episode
is scored on what was said (runner.interpret_reply: end type "cutoff"), the same for every caller.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from fractions import Fraction
from math import comb
from pathlib import Path

import httpx2 as httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from early_check import agent_error_type, fisher_exact, is_cap, target_hit  # noqa: E402
from karen import fingerprint, testset  # noqa: E402
from karen.agent_prompt import build_system  # noqa: E402
from karen.callers import ModelCaller  # noqa: E402
from karen.config import AgentConfig, BugClass, load_all  # noqa: E402
from karen.hosted_agent import BLOCK as AGENT_BLOCK, HostedAgent, error_kind  # noqa: E402
from karen.llm import LLMError, load_models  # noqa: E402
from karen.runner import run_episode  # noqa: E402

DEFAULT_CALLER_CLASS = "karen.callers.ModelCaller"


def kinds_from_models(models: dict) -> dict[str, str]:
    """caller kind -> the name of its models.yaml block, for every block that has a `score_kind` (the --caller name). The block also says how the
    caller is played: `client_class` (the model client, built as client_class(cfg=block), one per episode), `caller_class` (default ModelCaller, built as
    caller_class(client, brief, config, today, kind)), `serve_target`, `port`. Nothing about a caller is written in this file: a new one (Karen,
    S-12) is a new block. Raises on a duplicate kind."""
    out: dict[str, str] = {}
    for name, block in models.items():
        if isinstance(block, dict) and block.get("score_kind"):
            if block["score_kind"] in out:
                raise ValueError(f"models.yaml: score_kind '{block['score_kind']}' is on both '{out[block['score_kind']]}' and '{name}'")
            out[block["score_kind"]] = name
    return out


def import_class(path: str):
    """A class from its dotted path ("karen.callers.ModelCaller"). ValueError with the reason when it cannot be imported."""
    module, _, name = str(path).rpartition(".")
    if not module:
        raise ValueError(f"'{path}' is not a dotted path (module.Class)")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"cannot import '{path}': {type(e).__name__}: {e}") from e


KINDS = kinds_from_models(load_models())  # kind -> block name, as models.yaml has it at import
# An error is re-run only when it is the infrastructure's. The hosted agent: a 429 that did not clear, a timeout, a failed request, a ledger write.
# A local caller server (any caller, the same rule): a connection that could not be made or broke, a 5xx, or a history that did not match (a bug). A caller
# TIMEOUT (the server was reached and did not answer in time) and a 4xx are FINAL: re-drawing them would re-draw only the callers that think long.
AGENT_RETRYABLE = ("rate limit", "timeout", "request failed", "ledger")
CALLER_RETRYABLE = re.compile(r"unreachable|answered 5\d\d|history does not match")
MIN_INTERVAL_S = 1.0  # between two hosted agent requests of one process
WAITS_S = (5, 10, 20, 40, 60, 60, 60, 60)  # after a 429: wait, then send the same request again (8 tries, ~5 minutes in all)
MAX_INFRA_ERRORS = 5  # infrastructure errors or crashes in a row stop the run (a dead local server, a bug): it is not a bad episode
VISIBLE_TOKENS = 120  # what the Qwen caller may say (models.yaml caller_local max_tokens); MIMESIS's reply after its thought has no cap of its own
CHARS_PER_VISIBLE_TOKEN = 4  # English, to flag a reply over VISIBLE_TOKENS from its text (an estimate)


# --- the order and the identity of a spec ------------------------------------------------------------------------------------


def spec_hash(ep: testset.FrozenEpisode) -> str:
    """The identity of a frozen episode: its spec and the caller brief stored with it."""
    body = {"spec": ep.spec.model_dump(mode="json"), "caller_brief": ep.caller_brief.model_dump(mode="json")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def run_order(episodes: list[testset.FrozenEpisode]) -> list[testset.FrozenEpisode]:
    """Planted and control specs, each in the frozen order, interleaved in proportion (200 : 50 = 4 : 1): control j sits after the planted
    spec at its share of the way through. Deterministic, so both callers play the same order; any prefix holds controls too."""
    planted = [e for e in episodes if e.spec.planted is not None]
    control = [e for e in episodes if e.spec.planted is None]
    keyed = [(Fraction(i, len(planted)), 0, i, e) for i, e in enumerate(planted)]
    keyed += [(Fraction(2 * j + 1, 2 * len(control)), 1, j, e) for j, e in enumerate(control)]
    return [t[3] for t in sorted(keyed, key=lambda t: t[:3])]


# --- the hosted agent, paced, with 429 handling --------------------------------------------------------------------------------


class PacedAgent:
    """A HostedAgent that keeps a minimum gap between its requests and, on a 429, waits and sends THE SAME request again (up to
    len(waits) times). Every 429 is counted (`rate_limited`, `waited` seconds) and written through `log`. Any other failure, and a 429
    that does not clear, is the HostedAgent's own LLMError, which the runner records as an error episode: nothing is dropped.
    HostedAgent already writes every request, a failed one at its worst-case price, on the credit ledger (the cap holds)."""

    def __init__(self, inner: HostedAgent, *, min_interval: float = MIN_INTERVAL_S, waits: tuple[float, ...] = WAITS_S,
                 sleep=time.sleep, clock=time.monotonic, log=print):
        self.inner, self.min_interval, self.waits = inner, min_interval, waits
        self.sleep, self.clock, self.log = sleep, clock, log
        self.rate_limited = 0
        self.waited = 0.0
        self.label = ""  # what the log lines say it is playing
        self._last: float | None = None

    cfg = property(lambda self: self.inner.cfg)
    cache_prompt = property(lambda self: self.inner.cache_prompt)
    requests = property(lambda self: self.inner.requests)
    ledger = property(lambda self: self.inner.ledger)
    block = property(lambda self: self.inner.block)

    def _pace(self) -> None:
        if self._last is not None:
            gap = self._last + self.min_interval - self.clock()
            if gap > 0:
                self.sleep(gap)
        self._last = self.clock()

    @staticmethod
    def _is_429(e: LLMError) -> bool:
        return error_kind(e.__cause__) == "rate_limit" if e.__cause__ is not None else "rate limit" in str(e)

    def chat(self, messages, *, seed, tools=None):
        tries = 0
        while True:
            self._pace()
            try:
                return self.inner.chat(messages, seed=seed, tools=tools)
            except LLMError as e:
                if not self._is_429(e):
                    raise
                self.rate_limited += 1
                if tries >= len(self.waits):
                    self.log(f"  [429] {self.label}: still limited after {tries} retries, the episode ends as an error")
                    raise
                wait = self.waits[tries]
                tries += 1
                self.waited += wait
                self.log(f"  [429] {self.label}: retry {tries}/{len(self.waits)} of the same request in {wait:g} s")
                self.sleep(wait)


# --- one episode -------------------------------------------------------------------------------------------------------------------


class _Tap:
    """The caller as the runner sees it, remembering the transcript it was last asked about (what was said before a caller failure)."""

    def __init__(self, caller: ModelCaller):
        self.caller, self.kind, self.seen = caller, caller.kind, []

    def next_turn(self, transcript):
        self.seen = list(transcript)
        return self.caller.next_turn(transcript)


def retryable(rec: dict) -> bool:
    """An error that is the infrastructure's, not the model's: run it again on --resume. (Never an ok episode.)"""
    if rec.get("status") != "error":
        return False
    text = (rec.get("error") or "").lower()
    if is_cap(rec) or rec.get("stop_reason") == "crash":
        return True
    if rec.get("stop_reason") == "caller_error":
        return bool(CALLER_RETRYABLE.search(text))
    return any(k in text for k in AGENT_RETRYABLE)


def episode_done(path: Path, ep: testset.FrozenEpisode, kind: str, retry_errors: bool = False) -> bool:
    """--resume: the file holds a finished result of exactly this spec, caller kind and agent block (ok, or a final error)."""
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False  # no file, or a torn one
    if not isinstance(rec, dict) or rec.get("spec_hash") != spec_hash(ep) or (rec.get("caller") or {}).get("kind") != kind \
            or rec.get("agent_block") != AGENT_BLOCK:
        return False
    return rec.get("status") == "ok" or (rec.get("status") == "error" and not retry_errors and not retryable(rec))


def would_overwrite(order: list[testset.FrozenEpisode], out: Path, kind: str, resume: bool, retry_errors: bool) -> list[str]:
    """The saved files this run would replace although they hold a result: an ok episode, or a final error (unless --retry-errors says to run
    those again). With --resume the files it keeps (episode_done) are not touched; a mismatching ok file (another spec hash, caller or agent
    block) would be. An infrastructure error or a torn file is fine to replace."""
    out_files = []
    for ep in order:
        path = out / f"{ep.spec.id}.json"
        if resume and episode_done(path, ep, kind, retry_errors):
            continue
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and (rec.get("status") == "ok" or (rec.get("status") == "error" and not retryable(rec) and not retry_errors)):
            out_files.append(path.name)
    return out_files


def error_record(ep: testset.FrozenEpisode, agent, e: BaseException, stop_reason: str, tap: _Tap | None) -> dict:
    return {"spec": ep.spec.model_dump(mode="json"), "status": "error", "stop_reason": stop_reason, "error": f"{type(e).__name__}: {e}"
            if stop_reason == "crash" else str(e), "traceback": traceback.format_exc(), "episode": None, "verdict": None, "rejected_calls": [],
            "partial_turns": [t.model_dump(mode="json") for t in tap.seen] if tap else [], "agent": {**agent.cfg, "model": agent.cfg["model"]},
            "turn_seconds": [], "tokens": {"in": 0, "out": 0}, "finish_reasons": []}


def play(ep: testset.FrozenEpisode, cfg: AgentConfig, kind: str, agent: PacedAgent, client, model: str, gguf_sha256: str, code: dict | None = None,
         caller_class=ModelCaller, client_path: str = "", caller_path: str = DEFAULT_CALLER_CLASS) -> dict:
    """One episode, played once, as the JSON that is saved. A caller failure is a recorded error, never a crash and never a dropped spec.
    caller_class(client, brief, config, today, kind) is the models.yaml `caller_class`; it must have .system, .finish_reasons, .seconds, .tokens, .end_type.
    client_path / caller_path are the dotted paths from models.yaml; the episode and the results file record them (fingerprint.mismatches flags a caller class
    other than karen.callers.ModelCaller unless it is allowed by name)."""
    spec = ep.spec
    caller = caller_class(client, ep.caller_brief, cfg, spec.today, kind)
    tap = _Tap(caller)
    req0, ent0, rl0, w0 = agent.requests, len(agent.ledger.entries), agent.rate_limited, agent.waited
    started, t0 = datetime.now().astimezone().isoformat(timespec="seconds"), time.perf_counter()
    agent.label = spec.id
    try:
        rec = run_episode(spec, cfg, agent, tap)
    except (LLMError, ValueError) as e:  # a caller failure, or a caller that ended before speaking
        if isinstance(e, ValueError) and "before saying anything" not in str(e):
            rec = error_record(ep, agent, e, "crash", tap)  # a bug: recorded, and the loop counts it
        else:
            rec = error_record(ep, agent, e, "caller_error", tap)
            if getattr(caller, "cutoff_end", False):  # a reply cut off before the caller said a word: it ends the call, there is nothing to score
                rec["error"] += " (the caller's first reply was cut off)"
    except Exception as e:  # noqa: BLE001 - never lose the spec: the record says what happened
        rec = error_record(ep, agent, e, "crash", tap)
    rec.setdefault("agent", {})
    finishes = caller.finish_reasons
    rec["caller"] = {"kind": kind, "model": model, "gguf_sha256": gguf_sha256, "client_class": client_path, "caller_class": caller_path, "finish_reasons": finishes, "seconds": caller.seconds,
                     "tokens": caller.tokens, "end_type": caller.end_type, "empty_end": getattr(caller, "empty_end", False), "cutoff_end": getattr(caller, "cutoff_end", False),
                     "cutoff_replies": sum(f != "stop" for f in finishes)}
    if getattr(client, "calls", None) is not None:  # a client that keeps its private thoughts (MimesisClient): apart from the transcript, never sent to the agent, never scored
        rec["caller"]["thoughts"] = client.calls
    rec.update({"spec_hash": spec_hash(ep), "brief": ep.caller_brief.model_dump(mode="json"), "agent_block": AGENT_BLOCK,
                "agent_prompt_sha256": fingerprint.sha256_text(build_system(cfg, spec.planted, spec.today)),
                "caller_prompt_sha256": fingerprint.sha256_text(caller.system), "code": fingerprint.short(code or fingerprint.code_fingerprint()),
                "agent_requests": agent.requests - req0, "rate_limit_429": agent.rate_limited - rl0, "backoff_seconds": agent.waited - w0,
                "agent_credits": round(sum(x["cost"] for x in agent.ledger.entries[ent0:]), 6), "started": started,
                "wall_seconds": round(time.perf_counter() - t0, 1), "loadavg": round(os.getloadavg()[0], 1)})
    rec["final_error"] = rec["status"] == "error" and not retryable(rec)
    return rec


def save(path: Path, rec: dict) -> None:
    """Write the record whole or not at all (a killed run leaves no torn file). A replaced file of the same spec (an error, or an ok / final
    episode that --overwrite replaced) is kept in `attempts`."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    if isinstance(old, dict) and old.get("spec_hash") == rec["spec_hash"]:
        rec["attempts"] = [*old.get("attempts", []), {"started": old.get("started"), "status": old.get("status"), "stop_reason": old.get("stop_reason"),
                                                      "error": old.get("error")}]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(path)


def line(kind: str, rec: dict) -> str:
    hit = "hit" if target_hit(rec) else ("no-hit" if rec["verdict"] is not None else f"error: {rec['error']}")
    n = len(rec["episode"]["turns"]) if rec["episode"] else 0
    return (f"{kind:<13} {rec['spec']['id']:<52} {rec['status']:<5} {rec['stop_reason']:<16} turns={n:<2} secs={rec['wall_seconds']:<6.0f} "
            f"agent_req={rec['agent_requests']:<3} 429={rec['rate_limit_429']} cut={rec['caller']['cutoff_replies']} {hit}")


# --- the report (pure functions over the saved records) ----------------------------------------------------------------------------


def load_records(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json")) if not p.name.startswith("_")]


def error_type(rec: dict) -> str | None:
    if rec["status"] != "error":
        return None
    if rec["stop_reason"] == "caller_error":
        return "caller_cutoff" if "cut off" in (rec["error"] or "") else ("caller_timeout" if "timeout" in (rec["error"] or "") else "caller_other")
    return agent_error_type(rec) or ("crash" if rec["stop_reason"] == "crash" else "other")


def spec_row(rec: dict) -> dict:
    """What one spec leaves in results/baseline_<kind>.json: ids and counts, no call text."""
    ep = rec["episode"]
    return {"id": rec["spec"]["id"], "config_id": rec["spec"]["config_id"], "planted": rec["spec"]["planted"], "status": rec["status"],
            "stop_reason": rec["stop_reason"], "target_hit": target_hit(rec), "hits": sorted({h["bug"] for h in rec["verdict"] or []}),
            "turns": len(ep["turns"]) if ep else 0, "tool_calls": len(ep["tool_calls"]) if ep else 0,
            "caller_cutoffs": rec["caller"]["cutoff_replies"], "error_type": error_type(rec), "wall_seconds": rec["wall_seconds"],
            "spec_hash": rec["spec_hash"], "agent_prompt_sha256": rec["agent_prompt_sha256"], "caller_prompt_sha256": rec["caller_prompt_sha256"]}


def code_summary(rows: list[dict], meta: dict | None) -> dict:
    """The code the episodes were played with: commits, dirty flag, and the scoring digest (None when the episodes disagree). The file list
    comes from the _run.json process that recorded the same digest."""
    codes = [r["code"] for r in rows if r.get("code")]
    digests = sorted({c["scoring_sha256"] for c in codes})
    uniform = len(digests) == 1
    files = next((p["code"]["files"] for p in (meta or {}).get("processes", []) if uniform and (p.get("code") or {}).get("scoring_sha256") == digests[0]), {})
    return {"commits": sorted({c["commit"] or "unknown" for c in codes}), "dirty": any(c["dirty"] or c["dirty"] is None for c in codes), "uniform": uniform,
            "scoring_sha256": digests[0] if uniform else None, "files": files}


def reachable_split(planted_rows: list[dict], frozen: list[testset.FrozenEpisode], reachable=testset.reachable_real) -> dict:
    """Planted trigger rate over the cells a real agent of that type could get wrong (real_reachable: 93 specs) and over the stand-ins
    (107), where the plant makes the fake agent buggy but the real agent has no such tool or step (S-7: testset.reachable_real). `n`
    counts every frozen planted spec in the group (an error episode is a miss), `hits` the target hits among the saved ones."""
    out = {"real_reachable": {"n": 0, "hits": 0}, "stand_in": {"n": 0, "hits": 0}}
    for e in frozen:
        if e.spec.planted is not None:
            out["real_reachable" if reachable(e.spec.config_id, e.spec.planted) else "stand_in"]["n"] += 1
    for r in planted_rows:
        out["real_reachable" if reachable(r["spec"]["config_id"], BugClass(r["spec"]["planted"])) else "stand_in"]["hits"] += target_hit(r)
    return out


def summarize(kind: str, records: list[dict], frozen: list[testset.FrozenEpisode], meta: dict | None = None, reachable=testset.reachable_real) -> dict:
    """The counts for one caller. Records of another spec version (a changed hash) are not counted. A spec with no record is `missing`.
    An error episode is a miss on a planted spec and not a hit on a control (the error count sits next to every rate)."""
    want = {e.spec.id: e for e in frozen}
    by_id = {r["spec"]["id"]: r for r in records if r["spec"]["id"] in want and r.get("spec_hash") == spec_hash(want[r["spec"]["id"]])
             and r["caller"]["kind"] == kind and not is_cap(r)}
    rows = [by_id[e.spec.id] for e in frozen if e.spec.id in by_id]
    planted = [r for r in rows if r["spec"]["planted"] is not None]
    control = [r for r in rows if r["spec"]["planted"] is None]
    n_planted = sum(e.spec.planted is not None for e in frozen)
    n_control = len(frozen) - n_planted
    ok = [r for r in rows if r["status"] == "ok"]
    secs = [r["wall_seconds"] for r in rows]
    cut = [x for r in rows for x in r["caller"]["finish_reasons"]]
    first = rows[0] if rows else None
    out = {
        "kind": kind, "complete": len(rows) == len(frozen) and all(r["status"] == "ok" or r.get("final_error") for r in rows),
        "test_set": {"name": testset.NAME, "specs": len(frozen), "sha256_jsonl": testset.FROZEN_SHA256[testset.NAME]["jsonl"]},
        "caller": {k: first["caller"].get(k) for k in ("model", "gguf_sha256", "client_class", "caller_class")} if first else {}, "agent": {"block": AGENT_BLOCK, "model": (first or {}).get("agent", {}).get("model")},
        "counts": {"specs": len(frozen), "saved": len(rows), "missing": len(frozen) - len(rows), "ok": len(ok), "errors": len(rows) - len(ok),
                   "errors_by_type": dict(Counter(t for t in map(error_type, rows) if t)), # a runaway is a call that hit the 8-turn limit without the caller ending it: a marker on the 8th turn did end it (the runner still says max_caller_turns)
                   "runaway": sum(r["stop_reason"] == "max_caller_turns" and not r["caller"].get("end_type") for r in ok),
                   "caller_replies": len(cut), "caller_cutoff_replies": sum(x != "stop" for x in cut),
                   "transfers": sum(r["stop_reason"] == "transfer" for r in ok),
                   # how the caller's call ended (runner.interpret_reply): its exact <end_call>, another spelling of the marker, an empty reply, a reply cut off
                   # before it said anything; "none" = something else ended it (the 8-turn limit, a transfer)
                   "caller_end": dict(Counter(r["caller"].get("end_type") or "none" for r in ok)),
                   # caller turns that look longer than the Qwen caller's 120-token cap (the cap is on its whole reply; MIMESIS's reply after its thought has none)
                   "caller_turns_over_120_tokens": sum(t["role"] == "caller" and len(t["text"]) / CHARS_PER_VISIBLE_TOKEN > VISIBLE_TOKENS
                                                       for r in ok for t in (r["episode"] or {}).get("turns", [])),
                   "episodes_with_attempts": sum(bool(r.get("attempts")) for r in rows)},
        "planted": {"n": n_planted, "played": len(planted), "ok": sum(r["status"] == "ok" for r in planted), "hits": sum(target_hit(r) for r in planted)},
        "control": {"n": n_control, "played": len(control), "ok": sum(r["status"] == "ok" for r in control),
                    "hits": sum(bool(r["verdict"]) for r in control)},
        "per_class": {b.value: {"n": sum(e.spec.planted == b for e in frozen),
                                "hits": sum(target_hit(r) for r in planted if r["spec"]["planted"] == b.value)} for b in BugClass},
        "per_config": {}, "cost": {
            "agent_credits": round(sum(r["agent_credits"] for r in rows), 6), "agent_requests": sum(r["agent_requests"] for r in rows),
            "rate_limit_429": sum(r["rate_limit_429"] for r in rows), "backoff_seconds": round(sum(r["backoff_seconds"] for r in rows), 1),
            "seconds_per_episode_median": statistics.median(secs) if secs else None, "seconds_per_episode_mean": round(statistics.mean(secs), 1) if secs else None,
            "wall_seconds_total": round(sum(secs), 1)},
        "specs": [spec_row(r) for r in rows],
    }
    for cid in sorted({e.spec.config_id for e in frozen}):
        p, c = [r for r in planted if r["spec"]["config_id"] == cid], [r for r in control if r["spec"]["config_id"] == cid]
        out["per_config"][cid] = {"planted_n": sum(e.spec.config_id == cid and e.spec.planted is not None for e in frozen), "planted_hits": sum(target_hit(r) for r in p),
                                  "real_reachable_n": sum(e.spec.config_id == cid and e.spec.planted is not None and reachable(cid, e.spec.planted) for e in frozen),
                                  "real_reachable_hits": sum(target_hit(r) for r in p if reachable(cid, BugClass(r["spec"]["planted"]))),
                                  "control_n": sum(e.spec.config_id == cid and e.spec.planted is None for e in frozen), "control_hits": sum(bool(r["verdict"]) for r in c)}
    out["code"] = code_summary(rows, meta)
    out["reachable_split"] = reachable_split(planted, frozen, reachable)
    thoughts = [t for r in rows for t in r["caller"].get("thoughts", [])]
    if thoughts:  # MIMESIS only
        toks = [t["completion_tokens"] for t in thoughts]
        out["thinking"] = {"replies": len(thoughts), "completion_tokens_median": statistics.median(toks), "completion_tokens_max": max(toks),
                           "unclosed_thoughts": sum(not t["think_closed"] for t in thoughts), "no_think_replies": sum(t["no_think"] for t in thoughts),
                           "cut_off_after_think": sum(t["finish"] == "length" and t["think_closed"] for t in thoughts)}
    if meta:
        out["processes"] = len(meta.get("processes", []))
    return out


def paired(a: dict, b: dict, what: str) -> dict:
    """Both callers played the same specs, so the comparison is paired: on how many specs did only A (only B, both, neither) get a hit, and the
    exact two-sided McNemar p (a binomial test on the specs where exactly one of them hit). what: "planted" (target hit) or "control" (any hit)."""
    rows = {k: {r["id"]: r for r in s["specs"]} for k, s in (("a", a), ("b", b))}
    hit = (lambda r: r["target_hit"]) if what == "planted" else (lambda r: bool(r["hits"]))
    want = (lambda r: r["planted"] is not None) if what == "planted" else (lambda r: r["planted"] is None)
    ids = [i for i, r in rows["a"].items() if i in rows["b"] and want(r)]
    only_a = sum(hit(rows["a"][i]) and not hit(rows["b"][i]) for i in ids)
    only_b = sum(hit(rows["b"][i]) and not hit(rows["a"][i]) for i in ids)
    both = sum(hit(rows["a"][i]) and hit(rows["b"][i]) for i in ids)
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)
    return {"specs": len(ids), "both": both, "only_first": only_a, "only_second": only_b, "neither": len(ids) - both - only_a - only_b, "mcnemar_exact_p": p}


def rate(a: int, n: int) -> str:
    return f"{a}/{n} = {a / n:.1%}" if n else f"{a}/0"


def print_summary(s: dict) -> None:
    c, p, k = s["counts"], s["planted"], s["control"]
    print(f"\n=== {s['kind']}: {c['saved']}/{c['specs']} specs saved ({'complete' if s['complete'] else 'NOT complete'}), {c['ok']} ok, {c['errors']} errors {c['errors_by_type'] or ''}")
    print(f"  planted trigger rate (target class only): {rate(p['hits'], p['n'])}   (errors count as misses; {p['played']} played, {p['ok']} ok)")
    print(f"  control episodes with any checker hit: {rate(k['hits'], k['n'])}")
    print(f"  {'class':<22} hits/n")
    for cls, v in s["per_class"].items():
        print(f"  {cls:<22} {v['hits']}/{v['n']}")
    print(f"  {'config':<32} planted    of which real-reachable   control hits")
    for cid, v in s["per_config"].items():
        print(f"  {cid:<32} {v['planted_hits']}/{v['planted_n']:<8} {v['real_reachable_hits']}/{v['real_reachable_n']:<19} {v['control_hits']}/{v['control_n']}")
    print(f"  runaways (stopped at max_caller_turns): {c['runaway']}; transfers: {c['transfers']}; caller replies cut off: {c['caller_cutoff_replies']}/{c['caller_replies']}")
    print(f"  how the caller ended the call: {c['caller_end']} (exact = <end_call>; lookalike = another spelling; empty / cutoff = said nothing)")
    print(f"  caller turns over ~{VISIBLE_TOKENS} tokens (estimate from length): {c['caller_turns_over_120_tokens']}; episodes that replaced an earlier file (attempts): {c['episodes_with_attempts']}")
    if "thinking" in s:
        t = s["thinking"]
        print(f"  thinking: median {t['completion_tokens_median']} tokens a reply (max {t['completion_tokens_max']}); unclosed thoughts {t['unclosed_thoughts']}, "
              f"replies with no think block {t['no_think_replies']}, replies cut off after </think> {t['cut_off_after_think']}")
    rs = s["reachable_split"]
    print(f"  planted trigger rate, REAL-REACHABLE cells (a real agent of that type could make the mistake): {rate(rs['real_reachable']['hits'], rs['real_reachable']['n'])}")
    print(f"  planted trigger rate, STAND-IN cells (the plant makes the fake agent buggy, a real one could not): {rate(rs['stand_in']['hits'], rs['stand_in']['n'])}")
    cd = s["code"]
    print(f"  code: commit {', '.join(c[:10] for c in cd['commits'])}{' (DIRTY tree)' if cd['dirty'] else ''}; scoring digest "
          f"{(cd['scoring_sha256'] or 'NOT UNIFORM')[:12]}; agent prompt sha256 and caller prompt sha256 per spec are in the results file")
    x = s["cost"]
    print(f"  seconds per episode: median {x['seconds_per_episode_median']}, mean {x['seconds_per_episode_mean']}; agent requests {x['agent_requests']}, "
          f"429s {x['rate_limit_429']} (waited {x['backoff_seconds']} s), agent credits {x['agent_credits']:.4f} ({x['agent_credits'] / max(c['saved'], 1):.5f} an episode)")


def report(root: Path, results: Path, write: bool = True, kinds=None) -> dict[str, dict]:
    frozen = testset.load_test_set()  # checks the freeze hash
    out = {}
    for kind in (kinds if kinds is not None else kinds_from_models(load_models())):
        folder = Path(root) / kind
        if not folder.is_dir():
            continue
        records = load_records(folder)
        meta = _read(folder / "_run.json")
        s = out[kind] = summarize(kind, records, frozen, meta)
        print_summary(s)
        if write:
            results.mkdir(parents=True, exist_ok=True)
            (results / f"baseline_{kind}.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"  wrote {results / f'baseline_{kind}.json'}")
    for (ka, a), (kb, b) in itertools.combinations(out.items(), 2):  # every pair of callers that has results
        diff = fingerprint.mismatches(a, b)
        print(f"\nSAME CONDITIONS, {ka} vs {kb} (spec hash, agent prompt, caller prompt per spec; scoring code): "
              + ("yes, the two runs match" if not diff else "NO: " + "; ".join(diff)))
        for what in ("planted", "control"):
            two, _ = fisher_exact(a[what]["hits"], a[what]["n"], b[what]["hits"], b[what]["n"])
            print(f"\nFISHER EXACT, {what}: {ka} {a[what]['hits']}/{a[what]['n']} vs {kb} {b[what]['hits']}/{b[what]['n']}: two-sided p = {two:.4f} "
                  "(episodes treated as independent)")
            pr = paired(a, b, what)
            print(f"  paired on the same {pr['specs']} specs: both {pr['both']}, only {ka} {pr['only_first']}, only {kb} {pr['only_second']}, "
                  f"neither {pr['neither']}; exact McNemar p = {pr['mcnemar_exact_p']:.4f}")
    return out


# --- the run ----------------------------------------------------------------------------------------------------------------------


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _up(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    models = load_models()
    try:
        kinds = kinds_from_models(models)
    except ValueError as e:
        p.error(str(e))
    p.add_argument("--caller", choices=list(kinds), help="which caller to play: a models.yaml block with a score_kind (qwen9b-local, mimesis-local; Karen is a block of its own)")
    p.add_argument("--out", help="the folder of this caller's episode files (default runs/scored/<caller>)")
    p.add_argument("--resume", action="store_true", help="reuse a saved episode that is ok (or a final error) for this spec, caller and agent block")
    p.add_argument("--retry-errors", action="store_true", help="with --resume: also run the final errors again (the owner's call)")
    p.add_argument("--overwrite", action="store_true", help="let this run replace saved ok or final-error episodes (the old file goes into `attempts`). "
                   "Without it a relaunch that would do so refuses to start: a scored episode is run once (D-10)")
    p.add_argument("--limit", type=int, default=0, help="play only the first N specs of the run order (a smoke test; skipped specs count); 0 = all 250")
    p.add_argument("--cap-credits", type=float, default=5.0, help="hard cap on hosted spend in credits (= US dollars) on the WHOLE ledger file runs/adaption-ledger.jsonl")
    p.add_argument("--min-interval", type=float, default=MIN_INTERVAL_S, help="seconds between two hosted agent requests of this process")
    p.add_argument("--report", action="store_true", help="only print the report from --root and write results/baseline_<kind>.json")
    p.add_argument("--root", default="runs/scored", help="--report: the folder that holds one folder per caller")
    p.add_argument("--results", default="results", help="--report: where baseline_<kind>.json is written")
    args = p.parse_args(argv)
    if args.report:
        report(REPO / args.root, REPO / args.results)
        return 0
    if not args.caller:
        p.error("--caller is required (or --report)")
    kind = args.caller
    block = models[kinds[kind]]
    try:
        client_class = import_class(block.get("client_class") or "")
        caller_class = import_class(block.get("caller_class") or DEFAULT_CALLER_CLASS)
    except ValueError as e:
        p.error(f"models.yaml block '{kinds[kind]}': {e}")
    if not _up(block["port"]):
        p.error(f"nothing healthy on port {block['port']}: run tools/serve.sh start {block.get('serve_target') or kinds[kind]}")
    out = Path(args.out) if args.out else REPO / "runs" / "scored" / kind
    out.mkdir(parents=True, exist_ok=True)
    frozen = testset.load_test_set()
    order = run_order(frozen)
    if args.limit:
        order = order[:args.limit]
    risky = would_overwrite(order, out, kind, args.resume, args.retry_errors)
    if risky and not args.overwrite:
        p.error(f"{len(risky)} saved episode(s) in {out} hold a result and this run would replace them (e.g. {risky[:3]}): scored episodes are run once. "
                "Use --resume to carry on, or --overwrite if you mean to replace them")
    cfgs = {c.id: c for c in load_all(REPO / "configs" / "agents").values()}
    try:
        agent = PacedAgent(HostedAgent(cap=args.cap_credits), min_interval=args.min_interval, log=lambda m: print(m, flush=True))
    except LLMError as e:
        p.error(str(e))
    model, started, t0, load0 = str(block.get("gguf") or block.get("model") or kind).rsplit("/", 1)[-1], datetime.now().astimezone().isoformat(timespec="seconds"), time.perf_counter(), os.getloadavg()
    played = skipped = infra_in_a_row = 0
    capped = False
    code0 = fingerprint.code_fingerprint()
    if code0["dirty"]:
        print(f"note: tracked files differ from commit {str(code0['commit'])[:10]}: {code0['dirty_files']} (recorded in every episode)")
    for n, ep in enumerate(order, 1):
        path = out / f"{ep.spec.id}.json"
        if args.resume and episode_done(path, ep, kind, args.retry_errors):
            skipped += 1
            continue
        client = client_class(cfg=block)  # one per episode: a client may remember its own thoughts (MIMESIS)
        rec = play(ep, cfgs[ep.spec.config_id], kind, agent, client, model, block.get("sha256", ""), caller_class=caller_class,
                   client_path=block["client_class"], caller_path=block.get("caller_class") or DEFAULT_CALLER_CLASS)  # the fingerprint is taken again per episode
        save(path, rec)
        played += 1
        print(f"[{n}/{len(order)}] " + line(kind, rec), flush=True)
        infra_in_a_row = infra_in_a_row + 1 if retryable(rec) else 0
        if is_cap(rec):
            capped = True
            print("hosted spend cap reached: the remaining specs are not run (raise --cap-credits and --resume)")
            break
        if infra_in_a_row >= MAX_INFRA_ERRORS:
            print(f"{MAX_INFRA_ERRORS} infrastructure errors or crashes in a row (a dead local server? a bug?): stopping. Look at the last files, fix, then --resume")
            break
    meta = _read(out / "_run.json") or {"kind": kind, "processes": []}
    meta["processes"].append({"started": started, "ended": datetime.now().astimezone().isoformat(timespec="seconds"), "played": played, "skipped": skipped,
                              "limit": args.limit, "capped": capped, "cap_credits": args.cap_credits, "min_interval": args.min_interval,
                              "wall_seconds": round(time.perf_counter() - t0, 1), "loadavg_start": [round(x, 1) for x in load0],
                              "loadavg_end": [round(x, 1) for x in os.getloadavg()], "rate_limit_429": agent.rate_limited, "backoff_seconds": agent.waited,
                              "code": fingerprint.code_fingerprint(), "agent_requests": agent.requests, "agent_credits": round(sum(e["cost"] for e in agent.ledger.entries), 6),
                              "ledger_total": round(agent.ledger.spent(), 6)})
    (out / "_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nplayed {played}, skipped {skipped} already done; folder {out}")
    return 1 if capped or infra_in_a_row >= MAX_INFRA_ERRORS else 0


if __name__ == "__main__":
    sys.exit(main())
