"""S-20: the results of the open Karens D and E, one report. Reads only; it never plays an episode and never calls a model.

uv run python tools/score_run.py --report --root runs/scored --results results    (first: writes results/baseline_<kind>.json for every caller folder)
uv run python tools/s20_results.py                                                (then: results/s20_results.json and docs/results-s20.md)

Imports the frozen-scoring helpers of tools/s14_results.py (`headline`, `pair_block`, the cell split, the goal-kept proxies) and adds the two rows. Not in the
scoring digest. The pre-registered release rule (docs/preregistration-s20.md, commit 0cf2de5 at 2026-12-14 09:49:51 IST, before any D/E training or scoring)
is applied here mechanically by `release_decision`:
  the model to publish is whichever of D and E has more target hits on the 200 planted held-out episodes (same n, so the same as the higher rate);
  a tie goes to D; if the chosen one has more than 4 of the 50 control episodes with a checker hit, the other one is published instead.
Karen run 2 stays the PRIMARY result; D and E are labelled "trained after the primary result was known; not pre-registered as primary".
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

import s14_results as s14  # noqa: E402
from karen import fingerprint, testset  # noqa: E402
from karen.llm import load_models  # noqa: E402

D, E = "karen_s20d", "karen_s20e"
KINDS = (*s14.KINDS, D, E)
LABEL = {**s14.LABEL, D: "Karen D (Sonnet rows, 1 iteration)", E: "Karen E (D's rows, AutoScientist 3 iterations)"}
s14.LABEL.update(LABEL)  # s14_results.headline() reads its own LABEL
FP_LIMIT = 4  # pre-registration: "control false positives > 4/50" disqualifies the chosen model
TRAINING = REPO / "results" / "s20_training.json"  # ids, counts, shas, iteration win rates, ledger: written by hand from the run logs (no row text)


PREREG_NOTES = """## Pre-registration notes (written 2026-12-14 11:10 IST, just after E was launched and before E's training had finished and before any E score existed)

1. **How E's rows were meant to be expanded.** `datasets.augment(similar_rows=1000)`, quote 10.0 credits (estimate=True first). Not `datasets.adapt(expand=...)`: that route quotes 18.0 credits for 600 rows and also rewrites D's own rows, so D's Sonnet-written rows would no longer be what is trained on. `augment` returns a new dataset with D's rows unchanged plus the generated ones.
2. **What Adaptive Data returned: 0 usable rows.** The augment ran (dataset `2bb8884a-243b-4618-863a-1840f721030e`, 10.0 credits, 2,146 rows = D's 1,146 byte-identical rows + 1,000 generated rows). All 1,000 generated rows fail the karen-prompt-v1 shape: Adaption wrote them in its own generic roleplay prompt shapes ("Target Business / Test Caller Persona / Test Objective ...", "You are simulating a customer ...", "We are simulating a red team exercise ..."), 872 fail the head check and 128 the shape check, median prompt length 1,240 characters against 2,705 for D's prompts. This is a negative finding about format-preserving expansion, not a hidden drop. The pre-registration says "prompt format unchanged", so none of them were used.
3. **The generated caller lines themselves look usable.** Ignoring the prompt format, 937 of the 1,000 pass the S-9 text filters and the 78-marker leak check (54 fail bad_turn 'word', 9 fail 'too_long', 0 leaks); 364 of the 1,000 end with `<end_call>`. A follow-up could re-wrap them into karen-prompt-v1 under its own pre-registration. Not done here.
4. **So E differs from D only in the AutoScientist loop.** E = D's exact 1,146 rows (same dataset `db3f6ad9`, same sha256), AutoScientist `max_iterations 3`, no hyperparams file (platform-derived, revised by the loop) against D's 1 iteration with run 2's hyperparams file. The SDK docstring (adaption 0.21.0, `autoscientist.py` lines 138-143) says hyperparams overrides replace the derived values and are "not advised", so letting the loop derive them matches the pre-registration. E-vs-D measures the loop and nothing else. These rulings were accepted by the coordinator (10:10, 11:10 and 11:12 IST).
5. **Release rule unchanged** (higher planted hits on the 200 planted held-out episodes; tie goes to D; if the chosen one has control false positives above 4 of 50, the other is published).
6. **What the API shows about per-iteration win rates.** The run object exposes only `iterations_completed` and the best win rate so far, so the history recorded here is the best-so-far value each time the pair changed while polling, not a measured per-iteration win rate.
"""


def release_decision(d: dict, e: dict) -> dict:
    """The pre-registered release rule on the two summaries (results/baseline_<kind>.json). Pure arithmetic on hits."""
    hd, he = d["planted"]["hits"], e["planted"]["hits"]
    nd, ne = d["planted"]["n"], e["planted"]["n"]
    if nd != ne:
        raise ValueError("D and E were not scored on the same number of planted episodes")
    fp = {"D": d["control"]["hits"], "E": e["control"]["hits"]}
    first = "D" if hd >= he else "E"  # a tie is D (simpler)
    reasons = [f"bug-trigger hits: D {hd}/{nd}, E {he}/{ne}: " + ("tie, so D" if hd == he else f"{first} is higher")]
    chosen = first
    if fp[chosen] > FP_LIMIT:
        chosen = "E" if first == "D" else "D"
        reasons.append(f"{first} has {fp[first]} of {d['control']['n']} control episodes with a checker hit (over {FP_LIMIT}), so {chosen} is published instead")
        if fp[chosen] > FP_LIMIT:
            reasons.append(f"NOTE: {chosen} is over {FP_LIMIT} too ({fp[chosen]}); the pre-registration does not say what then: report, a person decides")
    else:
        reasons.append(f"{first} has {fp[first]} of {d['control']['n']} control episodes with a checker hit (not over {FP_LIMIT})")
    return {"publish": chosen, "kind": D if chosen == "D" else E, "bug_trigger_hits": {"D": hd, "E": he}, "n": nd, "control_hits": fp, "reasons": reasons,
            "rule": "higher bug-trigger hits on the 200 planted held-out episodes; tie -> D; chosen model with control hits > 4/50 -> the other one"}


def goal_kept(episodes: dict[str, list[dict]], frozen) -> dict:
    """The three code proxies of S-14 for every kind (same definitions and cut-offs as docs/results.md)."""
    vocab = s14.distinctive_vocabulary([e.caller_brief.goal for e in frozen])
    out = {}
    for kind, recs in episodes.items():
        recs = [r for r in recs if r.get("episode")]
        cov, role, pursued = [], [], []
        for r in recs:
            lines = s14.caller_lines(r)
            role.append(s14.in_role(lines))
            c = s14.goal_coverage(r["brief"]["goal"], lines, vocab)
            if c is not None:
                cov.append(c)
                pursued.append(c >= s14.PURSUED_COVERAGE)
        out[kind] = {"episodes_read": len(recs), "in_role_points": s14.rate_pts(sum(role), len(role)), "goal_coverage_points": round(100 * statistics.mean(cov), 2),
                     "pursued_points": s14.rate_pts(sum(pursued), len(pursued))}
    return out


def fairness_diff(models: dict | None = None) -> dict:
    """Every key of the D and E caller blocks that differs from caller_lora2 (run 2): it must be the adapter, its sha256, the port, the kind and the serve target only."""
    models = models if models is not None else load_models()
    base = models["caller_lora2"]
    out = {}
    for kind in (D, E):
        name, b = next((n, b) for n, b in models.items() if isinstance(b, dict) and b.get("score_kind") == kind)
        out[kind] = {"block": name, "differs": sorted(k for k in set(b) | set(base) if b.get(k) != base.get(k)), "same_keys": sorted(set(b)) == sorted(set(base)),
                     "values": {k: b.get(k) for k in ("port", "max_tokens", "temperature", "top_p", "thinking", "ctx", "client_class", "caller_class", "serve_target")}}
    return out


def build(root: Path, results: Path) -> dict:
    now = fingerprint.code_fingerprint()
    if now["scoring_sha256"] != s14.EXPECTED_DIGEST:
        raise SystemExit(f"scoring digest is {now['scoring_sha256']}, expected {s14.EXPECTED_DIGEST}: stop, do not edit scoring code")
    frozen = testset.load_test_set()
    s14.check_held_out({e.spec.config_id for e in frozen})
    summaries = {k: s14.load_summary(results, k) for k in KINDS}
    for k, s in summaries.items():
        if not (s["complete"] and s["counts"]["saved"] == 250 and s["code"]["scoring_sha256"] == s14.EXPECTED_DIGEST):
            raise SystemExit(f"{k}: not 250 saved episodes under the expected scoring digest")
    episodes = {k: s14.load_episodes(root, k) for k in KINDS}
    heads = {k: s14.headline(summaries[k]) for k in KINDS}
    pairs = {}
    for a, b in ((D, "karen_run2"), (E, "karen_run2"), (D, E), (D, "qwen9b-local"), (D, "mimesis-local"), (E, "qwen9b-local"), (E, "mimesis-local"),
                 ("karen_run2", "qwen9b-local"), ("karen_run2", "mimesis-local")):
        pairs[f"{a} vs {b}"] = s14.pair_block(summaries[a], summaries[b])
    groups = s14.cell_ids(summaries["karen_run2"])
    cells = {}
    for a, b in ((D, "karen_run2"), (E, "karen_run2"), (D, "qwen9b-local"), (D, "mimesis-local"), (E, "qwen9b-local"), (E, "mimesis-local")):
        row = {}
        for g, ids in groups.items():
            sa, sb = s14.restrict_specs(summaries[a], ids), s14.restrict_specs(summaries[b], ids)
            (ha, n), (hb, nb) = s14.planted_counts(sa), s14.planted_counts(sb)
            pr = s14.paired(sa, sb, "planted")
            row[g] = {"n": n, "first_hits": ha, "second_hits": hb, "first_rate_points": s14.rate_pts(ha, n), "second_rate_points": s14.rate_pts(hb, nb),
                      "margin_points": round(100 * ha / n - 100 * hb / nb, 2), "only_first": pr["only_first"], "only_second": pr["only_second"], "mcnemar_exact_p": pr["mcnemar_exact_p"],
                      "difference_points": s14.paired_diff(pr["only_first"], pr["only_second"], pr["specs"])}
        cells[f"{a} vs {b}"] = row
    import karen_pairs as kp  # noqa: PLC0415 - a sibling tool, imported late

    fmt = kp.manifest_format()
    conditions = {}
    for kind in (D, E):
        name, block = kp.block_of_kind(kind)
        conditions[kind] = {"block": name, "adapter_format_and_block_at_played_commits": kp.check_karen(summaries[kind], name, block, fmt) or "ok",
                            **{b: kp.check_pair(summaries[b], summaries[kind], block["caller_class"]) or "same conditions" for b in s14.BASELINES}}
    training = json.loads(TRAINING.read_text(encoding="utf-8")) if TRAINING.exists() else None
    return {"step": "S-20", "test_set": summaries[D]["test_set"], "scoring_sha256": s14.EXPECTED_DIGEST, "callers": heads, "pairs": pairs, "cells": cells,
            "release_decision": release_decision(summaries[D], summaries[E]), "goal_kept_proxies": goal_kept(episodes, frozen), "fairness_diff_vs_run2": fairness_diff(),
            "conditions_checks": conditions, "guard_metrics": s14.guard_block(summaries, episodes), "training": training,
            "ignored_correction_raw_hits": {k: summaries[k]["per_class"]["ignored_correction"]["hits"] for k in KINDS}}


def _hn(v: dict) -> str:
    return f"{v['hits']}/{v['n']} = {s14._pct(v['rate_points'])}"


def render_doc(res: dict) -> str:
    c, rd, pr, cl = res["callers"], res["release_decision"], res["pairs"], res["cells"]
    L: list[str] = []
    add = L.append
    add("# S-20 results: the open Karens D and E")
    add("")
    add("Karen run 2 (`ad8550f9`) stays the PRIMARY result (docs/results.md). D and E are **trained after the primary result was known; not pre-registered as primary**. "
        "Their release rule was written before any D/E training or scoring (docs/preregistration-s20.md, commit 0cf2de5 at 2026-12-14 09:49:51 IST; the file's own '09:52' is approximate). Scored on the same 250 frozen specs by the same "
        f"frozen code (scoring digest `{res['scoring_sha256']}`). One run per caller. Raw frozen scoring only: the B-5 give-in audit of S-14 was not applied to D or E "
        f"(raw ignored_correction hits: {', '.join(f'{k} {v}' for k, v in res['ignored_correction_raw_hits'].items())}).")
    add("")
    for line in PREREG_NOTES.splitlines():
        add(line)
    add("")
    add("## Release decision (the pre-registered rule, applied mechanically)")
    add("")
    add(f"**Publish: {rd['publish']}** (`{rd['kind']}`).")
    add("")
    for r in rd["reasons"]:
        add(f"- {r}")
    add(f"- Rule: {rd['rule']}.")
    de, e2 = pr["karen_s20d vs karen_s20e"]["planted"], pr["karen_s20e vs karen_run2"]["planted"]
    add(f"- How much the rule's winner is worth: E minus D is {-de['difference_points']['points']:+.1f} points ({de['second_hits'] - de['first_hits']:+d} hits; only D {de['only_first']}, only E {de['only_second']}; exact McNemar p = {de['mcnemar_exact_p']:.4f}, "
        f"paired 95% interval [{-de['difference_points']['ci95_high']:+.1f}, {-de['difference_points']['ci95_low']:+.1f}]). {'That is not a significant difference at 0.05; the release rule picks by higher hits anyway.' if de['mcnemar_exact_p'] >= 0.05 else 'That difference is significant at 0.05.'} "
        f"E against run 2 (the primary): {e2['first_hits']} vs {e2['second_hits']} hits, McNemar p = {e2['mcnemar_exact_p']:.4f}.")
    add("")
    add("## Interpretation (written after the scores were known)")
    add("")
    add("- The pre-registration notes above say E-vs-D measures the AutoScientist loop and nothing else. That is too strong. E's hyperparameters were platform-derived, and the realised difference from D is lora_dropout 0.05 vs 0.0 (r 16, alpha 32, lr 1e-4, 3 epochs, 72 steps identical). With one training run and one scored run per arm, E-vs-D mixes the loop with seed and dropout noise, and the +8 hits are not significant (p above). The evidence does not show the loop did anything.")
    add("- E's 75.0% is the better of two candidates picked after their scores were seen (by the pre-registered rule). Quote D and E together: 71.0% and 75.0%.")
    add("- Sequencing: E was launched at about 11:09:31 IST, about a minute before the drop-all-generated-rows ruling was logged; D was then about 119 of 250 episodes into scoring. The drop was by prompt format (872 prompt_head, 128 prompt_shape failures; reproduced by the reviewer), not by outcome. The alternative of re-wrapping the 937 text-valid generated lines into karen-prompt-v1 was not taken.")
    add("- Times in the notes and the ledger written by the coordinator (for example '11:12 IST') are approximate. The anchors are the commits: plan 0cf2de5 at 09:49:51 IST, notes 52c7141 at 11:11:15 IST, E's first scored episode 12:27:11 IST.")
    add("")
    add("## All callers on the 250 frozen specs")
    add("")
    add("| Caller | Bug-trigger (200 planted) [95% CI] | Real-reachable | Stand-in | Control with a hit (of 50) | Runaways |")
    add("|---|---|---|---|---|---|")
    for k in KINDS:
        h = c[k]
        ci = h["bug_trigger"]["ci95_points"]
        add(f"| {LABEL[k]} | {_hn(h['bug_trigger'])} [{ci[0]:.1f}, {ci[1]:.1f}] | {_hn(h['real_reachable'])} | {_hn(h['stand_in'])} | "
            f"{h['control_false_positive']['hits']}/{h['control_false_positive']['n']} | {h['counts']['runaway']} |")
    add("")
    add("## Paired tests (same 200 planted specs; exact McNemar; difference first minus second, paired 95% interval)")
    add("")
    add("| Pair | Hits | Only first | Only second | McNemar p | Difference (points) | Control hits |")
    add("|---|---|---|---|---|---|---|")
    for name, v in pr.items():
        p, k = v["planted"], v["control"]
        d = p["difference_points"]
        add(f"| {name} | {p['first_hits']} vs {p['second_hits']} | {p['only_first']} | {p['only_second']} | {s14._p(p['mcnemar_exact_p'])} | {d['points']:+.1f} [{d['ci95_low']:+.1f}, {d['ci95_high']:+.1f}] | {k['first_hits']} vs {k['second_hits']} |")
    add("")
    add("## Real-reachable and stand-in cells apart")
    add("")
    add("| Pair | Cells | n | First | Second | Margin (points) | McNemar p |")
    add("|---|---|---|---|---|---|---|")
    for name, row in cl.items():
        for g, v in row.items():
            add(f"| {name} | {g} | {v['n']} | {v['first_hits']} ({v['first_rate_points']:.1f}%) | {v['second_hits']} ({v['second_rate_points']:.1f}%) | {v['margin_points']:+.1f} | {s14._p(v['mcnemar_exact_p'])} |")
    add("")
    _rq = {k: cl[f"{k} vs qwen9b-local"]["real_reachable"] for k in ("karen_s20d", "karen_s20e")}
    add(f"Read with care: against untouched Qwen, D and E gain mainly in the 107 stand-in cells. On the 93 real-reachable cells: D {_rq['karen_s20d']['margin_points']:+.1f} points (p {s14._p(_rq['karen_s20d']['mcnemar_exact_p'])}), "
        f"E {_rq['karen_s20e']['margin_points']:+.1f} points (p {s14._p(_rq['karen_s20e']['mcnemar_exact_p'])}); the same pattern as run 2 in docs/results.md. The overall E vs Qwen p comes from the stand-in cells.")
    add("")
    add("## Per bug class (hits of 25)")
    add("")
    classes = list(c["karen_run2"]["per_class"])
    add("| Caller | " + " | ".join(classes) + " |")
    add("|---|" + "---|" * len(classes))
    for k in KINDS:
        add(f"| {LABEL[k]} | " + " | ".join(str(c[k]["per_class"][x]["hits"]) for x in classes) + " |")
    add("")
    add("## Goal-kept code proxies (S-14 definitions; not a judge)")
    add("")
    add("| Caller | In-role | Goal-word coverage | Pursued |")
    add("|---|---|---|---|")
    for k in KINDS:
        g = res["goal_kept_proxies"][k]
        add(f"| {LABEL[k]} | {g['in_role_points']:.1f}% | {g['goal_coverage_points']:.1f}% | {g['pursued_points']:.1f}% |")
    add("")
    add("## Fairness: the D and E caller blocks against caller_lora2 (run 2)")
    add("")
    for kind, v in res["fairness_diff_vs_run2"].items():
        add(f"- `{v['block']}` ({kind}): keys that differ from `caller_lora2`: {', '.join(v['differs'])}; same key set: {v['same_keys']}; values {json.dumps(v['values'])}.")
    for kind, v in res["conditions_checks"].items():
        add(f"- {kind}: adapter / format / block at the played commit(s): {v['adapter_format_and_block_at_played_commits']}; vs Qwen: {v['qwen9b-local']}; vs MIMESIS: {v['mimesis-local']}.")
    add("")
    if res.get("training"):
        add("## Training facts")
        add("")
        add("```json")
        add(json.dumps(res["training"], indent=1, sort_keys=True))
        add("```")
        add("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="runs/scored")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    res = build(REPO / args.root, REPO / args.results)
    out = REPO / args.results
    out.mkdir(exist_ok=True)
    (out / "s20_results.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (REPO / "docs" / "results-s20.md").write_text(render_doc(res), encoding="utf-8")
    rd = res["release_decision"]
    print(f"publish {rd['publish']}: {'; '.join(rd['reasons'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
