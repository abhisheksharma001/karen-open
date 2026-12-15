"""S-13: write the hidden plans for Karen-plan, teacher episodes only. Logic and rules: src/karen/plans.py. No row text is printed, only counts.

The input is train-data/s9/rows.jsonl (outside git). Rows whose source is not teacher_sonnet (the scrubbed real-call rows) are dropped as they are read and
never reach a request. One Message Batches request per episode, Claude Sonnet 5.5, prompt-cached system block. Hard cap $5 on the whole ledger file
(runs/s13-anthropic-ledger.jsonl): the worst case of a batch is booked before it is sent, and a batch that does not fit is refused.

uv run python tools/make_plans.py plan                                  (counts, excluded sources, worst-case booking; no API, no key)
env -u ANTHROPIC_API_KEY keyprompt run ANTHROPIC_API_KEY -- uv run python tools/make_plans.py submit --label pilot --pilot 5
env -u ANTHROPIC_API_KEY keyprompt run ANTHROPIC_API_KEY -- uv run python tools/make_plans.py collect --label pilot --wait 600
uv run python tools/make_plans.py build --out runs/s13-pilot-out         (rules, leak check, rows + stats.json; no API, no key)
env -u ANTHROPIC_API_KEY keyprompt run ANTHROPIC_API_KEY -- uv run python tools/make_plans.py submit --label rest --rest
env -u ANTHROPIC_API_KEY keyprompt run ANTHROPIC_API_KEY -- uv run python tools/make_plans.py collect --label rest --wait 3000
uv run python tools/make_plans.py build                                  (-> train-data/s13/rows_plan_teacher.jsonl + stats.json)
uv run python tools/make_plans.py report                                 (spend: booked and real)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen import plans as P  # noqa: E402

RUNS = REPO / "runs"
LEDGER = RUNS / "s13-anthropic-ledger.jsonl"
STATE = RUNS / "s13-batches.json"
RAW = RUNS / "s13-plans"
ROWS = REPO.parent / "train-data" / "s9" / "rows.jsonl"
OUT = REPO.parent / "train-data" / "s13"


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1, sort_keys=True))


def load_views(rows_path: Path) -> tuple[list[P.EpisodeView], Counter, Counter, int]:
    """(episode views, sources left out, episodes that could not be a view by reason, rows in the file)."""
    rows, left_out = P.load_teacher_rows(rows_path)
    views, bad = [], Counter()
    for rs in P.group_episodes(rows).values():
        v = P.episode_view(rs)
        if isinstance(v, str):
            bad[v] += 1
        else:
            views.append(v)
    return views, left_out, bad, len(rows) + sum(left_out.values())


def pick_pilot(views: list[P.EpisodeView], n: int) -> list[P.EpisodeView]:
    """n episodes, one class after another (round robin over the classes in name order, the first free episode of each)."""
    by_class: dict[str, list[P.EpisodeView]] = {}
    for v in sorted(views, key=lambda v: v.episode_id):
        by_class.setdefault(str(v.planted), []).append(v)
    out: list[P.EpisodeView] = []
    while len(out) < n and any(by_class.values()):
        for c in sorted(by_class):
            if by_class[c] and len(out) < n:
                out.append(by_class[c].pop(0))
    return out


def cmd_plan(a) -> int:
    views, left_out, bad, total = load_views(Path(a.rows))
    reqs = [P.build_request(v) for v in views]
    print(f"rows in file {total}; teacher rows kept {sum(v.n for v in views)}; left out by source {dict(left_out)}")
    print(f"episodes {len(views)} (could not be a view: {dict(bad)}); worst case to book for all of them ${sum(P.worst_case_usd(r) for r in reqs):.4f}; cap ${P.CAP_USD:.2f}")
    print(f"ledger now ${P.PlanLedger(a.ledger).spent():.4f}; batches in state {sorted(load_state())}")
    return 0


def cmd_submit(a) -> int:
    import anthropic

    state = load_state()
    if a.label in state:
        print(f"label '{a.label}' is already in {STATE.name}: pick a new label (or remove it by hand if its batch was never created)")
        return 2
    views, _, _, _ = load_views(Path(a.rows))
    done = {e for lab, s in state.items() if lab not in a.redo for e in s["episodes"]}
    todo = [v for v in views if v.episode_id not in done]
    if a.pilot:
        todo = pick_pilot(todo, a.pilot)
    elif not a.rest:
        print("give --pilot N or --rest")
        return 2
    if not todo:
        print("nothing to request")
        return 0
    ledger = P.PlanLedger(a.ledger)
    try:
        batch_id, booked = P.submit_batch(anthropic.Anthropic(max_retries=0), ledger, a.label, todo)
    except P.CapExceeded as e:
        print(f"REFUSED: {e}")
        return 3
    state[a.label] = {"batch_id": batch_id, "episodes": [v.episode_id for v in todo], "booked_usd": booked, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      "system_sha256": hashlib.sha256(P.PLAN_SYSTEM.encode()).hexdigest(), "model": P.MODEL}
    save_state(state)
    print(f"batch {batch_id} created for '{a.label}': {len(todo)} episodes, {sum(v.n for v in todo)} rows, booked ${booked:.4f}, ledger now ${ledger.spent():.4f}")
    return 0


def cmd_collect(a) -> int:
    import anthropic

    state = load_state()
    if a.label not in state:
        print(f"no batch labelled '{a.label}'")
        return 2
    client, batch_id, t0 = anthropic.Anthropic(), state[a.label]["batch_id"], time.monotonic()
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        print(f"{a.label}: {b.processing_status}, {dict(b.request_counts.__dict__) if hasattr(b.request_counts, '__dict__') else b.request_counts}", flush=True)
        if time.monotonic() - t0 >= a.wait:
            return 3
        time.sleep(min(a.poll, max(1, a.wait - (time.monotonic() - t0))))
    results = P.read_results(client, batch_id)
    by_custom = {P.custom_id(e): e for e in state[a.label]["episodes"]}
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / f"{a.label}.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps({"episode_id": by_custom.get(r["custom_id"]), **r}) + "\n")
    usage = Counter()
    for r in results:
        usage.update(r["usage"])
    actual = P.usage_usd(dict(usage))
    ledger = P.PlanLedger(a.ledger)
    if not any(e["kind"] == "settle" and e["label"] == a.label for e in ledger.lines()):
        ledger.settle(a.label, actual, dict(usage), batch_id=batch_id, results=len(results), counts=dict(Counter(r["type"] for r in results)))
    n = max(1, len(results))
    print(f"{a.label}: {len(results)} results {dict(Counter(r['type'] for r in results))}, stop reasons {dict(Counter(str(r['stop_reason']) for r in results))}; "
          f"usage {dict(usage)}; real ${actual:.4f} (${actual / n:.5f} per episode) vs booked ${state[a.label]['booked_usd']:.4f}; ledger ${ledger.spent():.4f}")
    return 0


def cmd_build(a) -> int:
    state = load_state()
    views, left_out, bad, total = load_views(Path(a.rows))
    asked = {e for s in state.values() for e in s["episodes"]}
    views = [v for v in views if v.episode_id in asked]
    results: dict[str, dict] = {}
    for lab in state:  # in the order the batches were made: a later label replaces an earlier one for the same episode
        p = RAW / f"{lab}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r["episode_id"] in asked:
                    results[r["episode_id"]] = r
    kept, drops = [], Counter()
    for v in views:
        rows, d = P.rows_from_result(v, results.get(v.episode_id))
        kept += rows
        drops.update(d)
    kept, leaks = P.leak_clean(kept)
    kept.sort(key=lambda r: (r["episode_id"], r["turn"]))
    out = Path(a.out) if a.out else OUT
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)
    assert all(r["source"] == P.TEACHER_SOURCE for r in kept), "a row that is not a teacher row reached the output"
    with (out / "rows_plan_teacher.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    stats = P.stats_of(total, left_out, views, results, kept, drops, leaks, P.PlanLedger(a.ledger).lines())
    stats["episodes_not_a_view"] = dict(bad)
    (out / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    rate = (stats["rows_planned"] - stats["rows_kept"]) / max(1, stats["rows_planned"])
    print(f"wrote {out / 'rows_plan_teacher.jsonl'}: {stats['rows_kept']} of {stats['rows_planned']} rows ({stats['episodes_with_rows']} of {stats['episodes']} episodes), "
          f"dropped {rate:.1%}: {stats['dropped']}, leak-check drops {leaks}")
    return 0


def cmd_report(a) -> int:
    lines = P.PlanLedger(a.ledger).lines()
    booked = sum(e["cost"] for e in lines if e["kind"] == "book")
    real = sum(e["actual_usd"] for e in lines if e["kind"] == "settle")
    print(f"ledger lines {len(lines)}; total now ${sum(e['cost'] for e in lines):.4f} of ${P.CAP_USD:.2f}; booked (worst case) ${booked:.4f}; real (settled) ${real:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", default=str(ROWS))
    p.add_argument("--ledger", default=str(LEDGER))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    s = sub.add_parser("submit")
    s.add_argument("--label", required=True)
    s.add_argument("--pilot", type=int, default=0, help="n episodes, one class after another")
    s.add_argument("--rest", action="store_true", help="every episode not in an earlier batch")
    s.add_argument("--redo", nargs="*", default=[], help="labels whose episodes count as not done (to ask for them again)")
    c = sub.add_parser("collect")
    c.add_argument("--label", required=True)
    c.add_argument("--wait", type=float, default=600, help="seconds to wait for the batch to end (exit 3 when it has not)")
    c.add_argument("--poll", type=float, default=30)
    b = sub.add_parser("build")
    b.add_argument("--out", default=None, help=f"default {OUT}")
    sub.add_parser("report")
    a = p.parse_args(argv)
    return {"plan": cmd_plan, "submit": cmd_submit, "collect": cmd_collect, "build": cmd_build, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
