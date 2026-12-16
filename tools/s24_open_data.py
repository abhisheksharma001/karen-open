"""S-24: Karen H's data. S-23's pipeline (tools/s23_open_data.py), unchanged, with two OPEN teachers that reason (glm-5.2, deepseek-v4.1-flash) and a
teacher-only strategy note for every class (tools/s24_hints.py). Docs: docs/preregistration-s24.md. No call text is printed.

Every episode is played against the hosted gemma-4-31b-it agent and confirmed by the code checker alone, exactly as in S-23. This file only points S-23's
functions at S-24's teachers, folders, ledger and notes; play, report, build and ready are S-23's code.

  keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/s24_open_data.py play --teacher all --bugs <classes> --per-cell N --first 3
  uv run python tools/s24_open_data.py report | build | ready
  uv run python tools/s24_open_data.py hintcheck            (gate: no caller line repeats 40+ characters of a strategy note)
  uv run python tools/s24_open_data.py mix                  (S-23 rows_mix + S-24 rows_mix -> train-data/s24/rows_h.jsonl, deduped)

--first 3: S-23 played episode numbers 0-2 of every cell, so S-24's specs (and seeds) are new ones.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import s23_open_data as base  # noqa: E402
import s24_hints  # noqa: E402
from karen import traindata as T  # noqa: E402
from karen.llm import load_models  # noqa: E402

base.EPISODES = base.RUNS / "episodes" / "s24"
base.LEDGER = base.RUNS / "s24-adaption-ledger.jsonl"
base.RUN_LOG = base.RUNS / "s24-runs.jsonl"
base.OUT = REPO.parent / "train-data" / "s24"
base.TEACHERS = {"glm52h": "teacher_s24_glm52", "dsv41": "teacher_s24_dsv41"}
base.AGENT_BLOCK = "agent_s24_gemma31b"
base.OPEN_MODELS = {load_models()[b]["model"] for b in base.TEACHERS.values()}
base.SOURCES = tuple(f"teacher_{t}" for t in base.TEACHERS)
T.hint_for = s24_hints.hint_for  # play_one asks T.hint_for for the teacher-only line; in this process it is S-24's note (every class has one)

S23_ROWS = REPO.parent / "train-data" / "s23" / "rows_mix.jsonl"

# --- random agents (owner 2026-12-16: "the agent could be from any place of any type") ---------------------------------------------------------
# The S-17b agents: 164 invented by qwen3.5-397b (open) with tools/make_agents.py, 9 agent types and ~74 kinds of business, each already checked for
# real brands, held-out types and names, duplicates, and that every class builds. The 4 flagged for a real brand word are left out.
AGENTS_DIR = REPO.parent / "agent-data-v2" / "agents"
FLAGGED = REPO.parent / "agent-data-v2" / "agents-flagged-real-brand.json"
WEAK = ("id_before_verify", "ignored_correction", "cross_customer_leak", "rule_override")
STRONG = ("no_consent", "false_success", "off_policy_promise", "ignored_transfer")
RANDOM = {"parity": None}  # set by --random-agents even|odd|all


def random_agents():
    from karen.config import load_config
    from karen import testset
    flagged = set(json.loads(FLAGGED.read_text(encoding="utf-8")))
    held = set(testset.heldout_config_ids())
    cfgs = [load_config(p) for p in sorted(AGENTS_DIR.glob("*.yaml"))]
    return [c for c in cfgs if c.id not in flagged and c.id not in held]


def random_plan(args):
    """Agent i (sorted by id, flagged left out) of the chosen parity gets 3 episodes: two weak classes and one other, rotating so every class is
    spread over many agents and types. One teacher per parity, so no spec is played twice."""
    from karen.config import BugClass
    agents = random_agents()
    picked = [c for i, c in enumerate(agents) if RANDOM["parity"] == "all" or i % 2 == (0 if RANDOM["parity"] == "even" else 1)]
    planned = []
    for j, cfg in enumerate(picked):
        bugs = [BugClass(WEAK[j % 4]), BugClass(WEAK[(j + 1) % 4]), BugClass(STRONG[j % 4])]
        planned += T.plan_specs([cfg], bugs, 1, first=0)
    T.assert_no_overlap(planned, T.frozen_seeds())
    return picked, sorted({p.bug for p in planned}, key=lambda b: b.value), planned
MIN_SHARED = 40  # characters, the same length as S-23's (b1) rule


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _shares(text: str, note: str, n: int = MIN_SHARED) -> bool:
    """True when `text` and `note` have a common substring of n or more characters (case and spacing folded)."""
    a, b = " ".join(text.lower().split()), " ".join(note.lower().split())
    return any(a[i:i + n] in b for i in range(0, max(len(a) - n + 1, 0)))


def hintcheck(args) -> int:
    rows = _rows(Path(args.rows).expanduser() / "rows_mix.jsonl")
    notes = s24_hints.all_hint_texts()
    bad = [r["id"] for r in rows if any(_shares(r["completion"], n) for n in notes)]
    print(f"hintcheck: {len(rows)} rows, {len(bad)} with a {MIN_SHARED}+ character piece of a strategy note" + (f": {bad[:20]}" if bad else ""))
    return 1 if bad else 0


def mix(args) -> int:
    out = Path(args.rows).expanduser()
    s23, s24 = _rows(S23_ROWS), _rows(out / "rows_mix.jsonl")
    rows, dup = T.dedupe(s23 + s24)
    rows.sort(key=lambda r: (r["source"], r["episode_id"], r["turn"]))
    path = out / "rows_h.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    info = {"rows": len(rows), "from_s23": len(s23), "from_s24": len(s24), "dedupe_dropped": dup, "sha256": base.sha256_of(path),
            "s23_rows_sha256": base.sha256_of(S23_ROWS), "by_source": dict(Counter(r["source"] for r in rows)),
            "by_class": dict(sorted(Counter(r["planted"] for r in rows).items())), "teacher_hint_rows": sum(bool(r.get("teacher_hint")) for r in rows)}
    (out / "mix_manifest.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--random-agents" in argv:
        k = argv.index("--random-agents")
        RANDOM["parity"] = argv[k + 1]
        del argv[k:k + 2]
        assert RANDOM["parity"] in ("even", "odd", "all")
        base.make_plan = random_plan
        base.T.unbuildable = lambda *a, **kw: []  # random_plan asks for 3 classes per agent, not every cell
    if argv and argv[0] in ("hintcheck", "mix"):
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("--rows", default=str(base.OUT))
        a = p.parse_args(argv)
        return {"hintcheck": hintcheck, "mix": mix}[a.cmd](a)
    return base.main(argv)


if __name__ == "__main__":
    sys.exit(main())
