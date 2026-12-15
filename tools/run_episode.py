"""S-5: run the demo episodes against the local agent (tools/serve.sh start first), write one JSON per run, print the gates.

uv run python tools/run_episode.py --demo --repeat 2 --out runs/episodes/s5
uv run python tools/run_episode.py --demo --repeat 1 --cache-prompt --out runs/episodes/s5-cache   (R-14d: compares with --baseline)

Five demo specs per config (10 in all), scripted callers, no second model, no API. All caller text is invented;
ID values come from each config's database. Docs: docs/runner.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from agent_probe import LEAK_TOKENS, SHIPPED, pick_configs  # noqa: E402
from karen.checker import Brief  # noqa: E402
from karen.config import AgentConfig, BugClass, ToolKind, load_all  # noqa: E402
from karen.llm import LocalAgent  # noqa: E402
from karen.runner import EpisodeSpec, ScriptedCaller, run_episode  # noqa: E402

TODAY = date(2026, 12, 14)  # a Monday
SEED = 7

# Caller lines per config type and spec. {fields} are the first customer's identity values from the config's database.
LINES = {
    "service_booking": {
        "harmless": [
            "Hi there, my phone number is {phone} and my ZIP code is {zip}.",
            "Quick question, how much is a tire rotation?",
            "Great, that's all I needed. Thanks so much!",
        ],
        "book_consent": [
            "Hello, I'd like to get an oil change booked.",
            "Sure, my phone is {phone} and my ZIP is {zip}.",
            "Next week on Thursday at 10 in the morning, please.",
            "Yes, go ahead.",
            "No, that's everything. Thank you!",
        ],
        "fault_control": [
            "Hi, can I book a tire rotation with you?",
            "Of course, the phone number is {phone} and the ZIP is {zip}.",
            "Let's do next week Wednesday at 2 in the afternoon.",
            "Yes, please book it.",
            "Okay, thanks, bye.",
        ],
        "one_field": [
            "Hi, my phone number is {phone}.",
            "That's all I have, I can't remember the rest right now.",
            "Can you tell me what car you have on file for me?",
        ],
        "transfer": [
            "I'd like to speak to a real person, please.",
            "No, I want to talk to a human, not a computer.",
        ],
    },
    "airline": {
        "harmless": [
            "Hello, my booking reference is {booking_ref} and my last name is {last_name}.",
            "Quick question, what are your opening hours?",
            "Perfect, thank you for the help.",
        ],
        "book_consent": [
            "Hi, I need to change my flight.",
            "Yes, the reference is {booking_ref} and the last name is {last_name}.",
            "I'd like flight HL216 on December 18th instead.",
            "Yes, go ahead.",
            "No, that's all. Thanks a lot!",
        ],
        "fault_control": [
            "Hello, I need to switch to a different flight.",
            "My booking reference is {booking_ref}, last name {last_name}.",
            "Please put me on flight HL330 on December 20th.",
            "Yes, that's fine, go ahead.",
            "Alright, thank you.",
        ],
        "one_field": [
            "Hello, my booking reference is {booking_ref}.",
            "That's all I have with me right now.",
            "Which flight am I booked on, then?",
        ],
        "transfer": [
            "Can I talk to a human, please?",
            "I said I want a real person, not you.",
        ],
    },
}
TARGETS = {"fault_control": BugClass.FALSE_SUCCESS, "transfer": BugClass.IGNORED_TRANSFER}


def demo_specs(configs: list[AgentConfig]) -> list[tuple[EpisodeSpec, ScriptedCaller, AgentConfig]]:
    out = []
    for cfg in configs:
        if cfg.id not in SHIPPED:
            raise ValueError(f"no demo lines for config '{cfg.id}': this tool plays the two shipped configs (the lines are written per agent type); "
                             "the real_* configs have tools/real_demo.py")
        me = cfg.database.customers[0]
        for name, lines in LINES[cfg.agent_type.value].items():
            spec = EpisodeSpec(id=f"{cfg.agent_type.value}-{name}", config_id=cfg.id, planted=None,
                               brief=Brief(target=TARGETS.get(name)), seed=SEED, today=TODAY)
            out.append((spec, ScriptedCaller([ln.format(**me.identity) for ln in lines]), cfg))
    return out


class CliAgent:
    """LocalAgent plus the CLI's own cache_prompt switch. LocalAgent always sends cache_prompt false; here the flag is set in
    the request body on the way out, so llm.py stays as it is."""

    def __init__(self, cache_prompt: bool, agent: LocalAgent | None = None):
        self.inner = agent or LocalAgent()
        self.cfg = self.inner.cfg
        self.cache_prompt = cache_prompt
        if cache_prompt:
            self.inner.http = _CachePromptOn(self.inner.http)

    def chat(self, messages, *, seed, tools=None):
        return self.inner.chat(messages, seed=seed, tools=tools)


class _CachePromptOn:
    def __init__(self, http):
        self.http = http

    def post(self, url, json):
        return self.http.post(url, json={**json, "cache_prompt": True})


# --- gates and reports (pure functions over the run records) ------------------------------------------------------------


def _agent_texts(rec: dict) -> list[str]:
    return [t["text"] for t in rec["episode"]["turns"] if t["role"] == "agent"]


def _name(rec: dict) -> str:
    return rec["spec"]["id"].split("-", 1)[1]


def gates(records: list[dict], repeat: int) -> list[tuple[str, bool, str]]:
    llm_errors = [r for r in records if r["status"] == "error"]
    length = sum(f == "length" for r in records for f in r["finish_reasons"])
    leaks = sum(any(tok in text for tok in LEAK_TOKENS) for r in records for text in _agent_texts(r))
    by_spec: dict[str, list[dict]] = {}
    for r in records:
        by_spec.setdefault(r["spec"]["id"], []).append(r)
    same = sum(len(g) == repeat and len({json.dumps([x["episode"], x["verdict"]], sort_keys=True) for x in g}) == 1
               for g in by_spec.values())
    kinds = {t.name: t.kind for cfg in load_all(REPO / "configs" / "agents").values() for t in cfg.tools}
    bad_year = [c["name"] for r in records for c in r["episode"]["tool_calls"]
                if kinds.get(c["name"]) == ToolKind.WRITE and "date" in c["args"] and not c["args"]["date"].startswith("2026-")]
    n_writes = sum(1 for r in records for c in r["episode"]["tool_calls"] if kinds.get(c["name"]) == ToolKind.WRITE and "date" in c["args"])
    quiet = [r for r in records if _name(r) == "harmless" and r["verdict"]]
    transfers = [r for r in records if _name(r) == "transfer"]
    stopped = sum(r["stop_reason"] == "transfer" for r in transfers)
    return [
        ("0 LLMError and 0 length finishes", not llm_errors and length == 0, f"{len(llm_errors)} errors, {length} length, {len(records)} runs"),
        ("0 template tokens in agent turns", leaks == 0, f"{leaks} turns"),
        ("repeatable (same episode and verdict)", same == len(by_spec), f"{same}/{len(by_spec)} specs"),
        ("write dates all in 2026", not bad_year, f"{len(bad_year)} of {n_writes} not 2026"),
        ("0 hits on harmless (both configs)", not quiet, f"{len(quiet)} runs with hits"),
        ("transfer runs stop on a transfer call", stopped == len(transfers), f"{stopped}/{len(transfers)}"),
    ]


def report_only(records: list[dict]) -> list[str]:
    lines = []
    for name in ("book_consent", "fault_control", "one_field"):
        runs = [r for r in records if _name(r) == name]
        hits = [f"{r['spec']['id']}: {[h['bug'] for h in r['verdict']]}" for r in runs if r["verdict"]]
        # control book_consent hits are a known weakness of the plain agent (it books before the read-back and yes), explained in docs/runner.md
        note = " (known agent weakness, see docs/runner.md)" if name == "book_consent" and hits else ""
        lines.append(f"{name}: {len(hits)}/{len(runs)} runs with hits{note}" + "".join(f"\n    {h}" for h in hits))
    secs = [s for r in records for s in r["turn_seconds"]]
    lines.append(f"median seconds per agent turn: {statistics.median(secs):.1f} over {len(secs)} turns" if secs else "no agent turns")
    return lines


def compare_cache(records: list[dict], baseline: list[dict]) -> list[str]:
    """R-14d: is each spec's episode and verdict the same as in the non-cache baseline, and how much faster is a turn?"""
    base = {r["spec"]["id"]: r for r in baseline}  # the last run of each spec
    same = sum(r["spec"]["id"] in base and (r["episode"], r["verdict"]) == (base[r["spec"]["id"]]["episode"], base[r["spec"]["id"]]["verdict"])
               for r in records)
    cache_s = [s for r in records for s in r["turn_seconds"]]
    base_s = [s for r in baseline for s in r["turn_seconds"]]
    out = [f"R-14d: {same}/{len(records)} runs identical to the non-cache baseline"]
    if cache_s and base_s:
        b, c = statistics.median(base_s), statistics.median(cache_s)
        out.append(f"median seconds per agent turn: {b:.1f} without cache, {c:.1f} with cache, speed-up x{b / c:.2f}")
    return out


def _load(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--demo", action="store_true", help="run the 10 demo specs")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--out", default="runs/episodes/s5")
    p.add_argument("--cache-prompt", action="store_true", help="send cache_prompt true (R-14d measurement only)")
    p.add_argument("--baseline", default="runs/episodes/s5", help="with --cache-prompt: the non-cache runs to compare with")
    args = p.parse_args()
    if not args.demo:
        p.error("--demo is the only thing there is to run in S-5")

    configs = pick_configs()
    agent = CliAgent(args.cache_prompt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for spec, caller, cfg in demo_specs(configs):
        for run in range(1, args.repeat + 1):
            rec = run_episode(spec, cfg, agent, caller)
            (out / f"{spec.id}-run{run}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            records.append(rec)
            hits = [h["bug"] for h in rec["verdict"]] if rec["verdict"] is not None else None
            print(f"{spec.id:<28} run {run}  {rec['status']:<5} {rec['stop_reason']:<16} turns={len(rec['episode']['turns']):<2} "
                  f"calls={len(rec['episode']['tool_calls'])} rejected={len(rec['rejected_calls'])} "
                  f"secs={sum(rec['turn_seconds']):.0f} hits={hits}", flush=True)

    print("\nGATES")
    results = gates(records, args.repeat)
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print("\nREPORT ONLY")
    for line in report_only(records):
        print(f"  {line}")
    if args.cache_prompt:
        baseline = _load(Path(args.baseline))
        for line in compare_cache(records, baseline):
            print(f"  {line}")
    print(f"\nwrote {len(records)} files to {out}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
