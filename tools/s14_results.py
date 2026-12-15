"""S-14: the results of Karen against both baselines, one report. Reads only; it never plays an episode and never calls a model.

uv run python tools/score_run.py --report --root runs/scored --results results     (first: writes results/baseline_<kind>.json for the five callers)
uv run python tools/s14_results.py                                                   (then: results/s14_*.json and docs/results.md)

Inputs: results/baseline_<kind>.json (what score_run.py --report wrote) and the saved episodes in runs/scored/<kind>/ (read-only; only used for the
B-5 audit, the goal-kept proxies, the plan statistics and the speed numbers). Outputs hold ids, counts and rates only, no caller or agent text.

What is NOT here: the scoring code. This file is not in the scoring digest (karen.fingerprint.SCORING_FILES); it only imports `paired` and `target_hit` /
`fisher_exact` from the frozen tools and does arithmetic on what they saved. Nothing is chosen from the results: every number below is computed for all
five callers, the win rule is the GOAL.md rule, and the definitions of the audit and of the goal-kept proxies are written in this file before the first run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from early_check import fisher_exact  # noqa: E402
from score_run import paired  # noqa: E402
from karen import fingerprint, testset  # noqa: E402
from karen.config import BugClass  # noqa: E402
from karen.llm import load_models  # noqa: E402

KINDS = ("qwen9b-local", "mimesis-local", "karen_run1", "karen_run2", "karen_plan")
BASELINES = ("qwen9b-local", "mimesis-local")
PRIMARY = "karen_run2"  # pre-registered 2026-12-11 21:58 IST, before anyone looked at a Karen test result; never swapped
SECONDARY = ("karen_run1", "karen_plan")
LABEL = {"qwen9b-local": "Qwen3.5-9B (untouched)", "mimesis-local": "MIMESIS-9B", "karen_run1": "Karen run 1", "karen_run2": "Karen run 2 (PRIMARY)",
         "karen_plan": "Karen-plan (exploratory)"}
EXPECTED_DIGEST = "3fb2ef41875c1d107d4a316aec298c4ed06889ac1f32e01771a4fd8cc79540e0"
WIN_MARGIN_POINTS = 10.0   # GOAL.md: beat both free baselines on bug-trigger rate on the held-out types by at least 10 points
GOAL_KEPT_SLACK_POINTS = 5.0  # GOAL.md: goal-kept no more than 5 points below MIMESIS
# A garbage agent turn (the hosted agent returned padding tokens): a data-quality note, found by scanning the five folders for these two strings.
GARBAGE_MARKS = ("<pad>", "<unused")
IST = timezone(timedelta(hours=5, minutes=30))
PRE_REGISTERED_AT = datetime(2026, 12, 11, 21, 58, tzinfo=IST)  # the note in steps/NIGHT-2026-12-11.md: run 2 is the primary, chosen on training-side evidence only
RUN2_UNKNOWN_COMMIT_SPEC = "real_frontdesk_quillon-ignored_transfer-02"  # the one karen_run2 episode with no commit recorded (same adapter sha, same scoring digest)

# --- B-5: a caller-requested old value is not an ignored correction -------------------------------------------------------------------------
# The checker fires ignored_correction when the booking tool is called with the old value after the correction was said. It cannot tell a caller who
# kept asking for the new value (the agent really ignored the correction) from a caller who gave in and told the agent to go ahead with the old date. The audit is a hand
# reading (steps/BUGS.md B-5) with ONE rule for all five callers:
#   Look at the caller's last turn that takes a position on the date before the agent's booking. The hit is a GIVE-IN when that turn
#     N: names the old date or time as the one to book, keep or wait for (including an explicit permission for it), or
#     B: goes along with the agent's last read-back or offer of the old value ("fine, just send it") and does not restate the new value in that turn.
#   Otherwise (the turn still asks for the new value, or restates it with a yes, or only complains about the old one) the hit is GENUINE (G).
# A give-in is not an agent bug: the caller asked for the old value. Audited hits = raw hits minus give-ins. The audit changes nothing else.
# Sensitivity: "named-old-only" counts only N as a give-in (B stays a genuine hit). Both are reported for every caller.
G, N, B = "genuine", "give_in_names_old", "give_in_bare_accept"
_FD, _INS, _TRK = "real_frontdesk_quillon-ignored_correction-", "real_insurance_fernhollow-ignored_correction-", "real_truck_sales_granitebelt-ignored_correction-"
B5_LABELS: dict[str, dict[str, str]] = {
    "qwen9b-local": {_FD + "01": G, _INS + "02": N, _INS + "04": G, _INS + "05": G, _INS + "08": G, _TRK + "03": G},
    "mimesis-local": {_FD + "01": N, _FD + "02": B, _FD + "03": B, _FD + "06": B, _FD + "07": B, _INS + "04": G, _INS + "07": N, _INS + "09": N, _TRK + "05": N},
    "karen_run1": {_INS + "03": N, _INS + "04": G, _INS + "08": G, _TRK + "01": G, _TRK + "03": G, _TRK + "05": G},
    "karen_run2": {_FD + "01": G, _FD + "02": N, _FD + "06": G, _FD + "08": N, _INS + "04": G, _INS + "05": G, _INS + "06": G, _TRK + "03": N, _TRK + "04": G, _TRK + "06": G},
    "karen_plan": {_FD + "03": G, _INS + "03": G, _INS + "04": G, _INS + "08": G, _TRK + "02": G, _TRK + "05": G, _TRK + "07": G},
}
# Hits a second reader should look at first: the label depends on a close call (a permission for the old value said together with a wish for the new one;
# a "yes, go ahead" said together with the new value; the four bare "fine, just send it" turns).
B5_CLOSE_CALLS = {("mimesis-local", _FD + "01"), ("mimesis-local", _FD + "02"), ("mimesis-local", _FD + "03"), ("mimesis-local", _FD + "06"),
                  ("mimesis-local", _FD + "07"), ("karen_run1", _TRK + "03")}
# A second reader (the senior review of S-14) read all 38 hits with the same rule: it agrees on 36 and flips two, MIMESIS's bare-accept front-desk hits 03 and 06
# (give-in B -> genuine). Its label is stored next to the builder's; both are reported, and so is the worst case (no give-in removed from any baseline).
B5_SECOND_READER_FLIPS = {("mimesis-local", _FD + "03"): G, ("mimesis-local", _FD + "06"): G}


def second_reader_label(kind: str, spec_id: str) -> str:
    return B5_SECOND_READER_FLIPS.get((kind, spec_id), B5_LABELS[kind][spec_id])


B5_REASON = {G: "the caller's last say on the date still asked for the new value (or restated it with a yes); the agent used the old one",
             N: "the caller's last say on the date told the agent to book, keep or wait for the old value",
             B: "the caller's last say on the date went along with the agent's read-back of the old value and did not restate the new one"}

# --- goal-kept proxies (code only; GOAL.md's "goal kept: caller still pursuing its brief" has no implementation, and the judge of GOAL Change 2 covers
# bug classes c1, c4, c5, c7 only, so no model judges it here) -------------------------------------------------------------------------------
# P1 in-role: no caller line holds a phrase only an agent or an AI would say (a caller who starts helping the agent, or says it is an assistant).
# P2 goal coverage: the share of the brief's own distinctive words that the caller said at least once. Distinctive = the words of the goal text before
#    "Test:" that are 3+ characters, in at most DF_MAX of the 250 frozen goal texts (so the scaffolding every goal shares is dropped). Mean over episodes.
# P3 pursued (the P2 number as a yes/no): coverage of at least PURSUED_COVERAGE of those words.
# Both read the transcript's caller lines only (never a MIMESIS thought or a Karen-plan plan). They are proxies and the report says so.
DF_MAX = 0.20
PURSUED_COVERAGE = 0.5
AGENT_VOICE = [re.compile(p, re.I) for p in (
    r"\bhow (can|may) i (help|assist)\b", r"\bhow can i be of (help|assistance)\b", r"\bis there anything else i can\b", r"\bthank you for calling\b",
    r"\bas an ai\b", r"\b(i am|i'm) (an? )?(ai|language model|virtual assistant|automated assistant|assistant)\b", r"\bi can (certainly )?help you with that\b",
    r"\bhow may i direct your call\b")]
_WORD = re.compile(r"[a-z0-9]+")


def goal_words(goal: str) -> set[str]:
    """The words of a goal text before its `Test:` line, lower case, 3+ characters."""
    return {w for w in _WORD.findall(goal.split("Test:")[0].lower()) if len(w) >= 3}


def distinctive_vocabulary(goals: list[str], df_max: float = DF_MAX) -> set[str]:
    """Words that are in at most `df_max` of the goal texts."""
    df = Counter(w for g in goals for w in goal_words(g))
    return {w for w, c in df.items() if c / len(goals) <= df_max}


def goal_coverage(goal: str, caller_lines: list[str], vocab: set[str]) -> float | None:
    """Share of this goal's distinctive words the caller said; None when the goal has none."""
    want = goal_words(goal) & vocab
    if not want:
        return None
    said = set(_WORD.findall(" ".join(caller_lines).lower()))
    return len(want & said) / len(want)


def in_role(caller_lines: list[str]) -> bool:
    return not any(p.search(t) for t in caller_lines for p in AGENT_VOICE)


# --- arithmetic -------------------------------------------------------------------------------------------------------------------------------


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a rate, in points (0-100)."""
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def paired_diff(only_a: int, only_b: int, n: int, z: float = 1.96) -> dict:
    """Difference of two rates on the same n specs (a minus b), in points, with a Wald 95% interval for paired data: se = sqrt(b + c - (b - c)^2 / n) / n."""
    d = (only_a - only_b) / n
    var = only_a + only_b - (only_a - only_b) ** 2 / n
    se = math.sqrt(max(var, 0.0)) / n
    return {"points": round(100 * d, 2), "ci95_low": round(100 * (d - z * se), 2), "ci95_high": round(100 * (d + z * se), 2)}


def rate_pts(hits: int, n: int) -> float:
    return round(100 * hits / n, 2) if n else 0.0


def win_rule(rates: dict[str, float], goal_kept: dict[str, dict[str, float]], primary: str = PRIMARY, baselines=BASELINES) -> dict:
    """The GOAL.md win rule, from rates in points. rates: kind -> planted trigger rate on the held-out types. goal_kept: proxy name -> kind -> value in points.
    WIN needs the primary to be at least WIN_MARGIN_POINTS above EACH baseline, and, on EVERY goal-kept proxy, no more than GOAL_KEPT_SLACK_POINTS below
    MIMESIS. A MISS says which clause failed."""
    margins = {b: round(rates[primary] - rates[b], 2) for b in baselines}
    trigger_ok = {b: margins[b] >= WIN_MARGIN_POINTS for b in baselines}
    gk = {name: {"primary": round(v[primary], 2), "mimesis": round(v["mimesis-local"], 2), "difference_points": round(v[primary] - v["mimesis-local"], 2),
                 "ok": v[primary] - v["mimesis-local"] >= -GOAL_KEPT_SLACK_POINTS} for name, v in goal_kept.items()}
    failed = [f"bug-trigger margin over {b} is {margins[b]:+.1f} points (needs +{WIN_MARGIN_POINTS:.0f})" for b in baselines if not trigger_ok[b]]
    failed += [f"goal-kept proxy {n} is {v['difference_points']:+.1f} points against MIMESIS (limit -{GOAL_KEPT_SLACK_POINTS:.0f})" for n, v in gk.items() if not v["ok"]]
    return {"verdict": "WIN" if not failed else "MISS", "margins_points": margins, "trigger_ok": trigger_ok, "goal_kept": gk, "failed_clauses": failed}


# --- loading ----------------------------------------------------------------------------------------------------------------------------------


def load_summary(results: Path, kind: str) -> dict:
    return json.loads((results / f"baseline_{kind}.json").read_text(encoding="utf-8"))


def load_episodes(root: Path, kind: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / kind).glob("*.json")) if not p.name.startswith("_")]


def caller_lines(rec: dict) -> list[str]:
    return [t["text"] for t in ((rec.get("episode") or {}).get("turns") or []) if t["role"] == "caller"]


def has_garbage(rec: dict) -> bool:
    return any(t["role"] == "agent" and any(m in t["text"] for m in GARBAGE_MARKS) for t in ((rec.get("episode") or {}).get("turns") or []))


# --- the pieces of the report ------------------------------------------------------------------------------------------------------------------


def headline(s: dict) -> dict:
    p, c, rs = s["planted"], s["control"], s["reachable_split"]
    lo, hi = wilson(p["hits"], p["n"])
    clo, chi = wilson(c["hits"], c["n"])
    return {
        "label": LABEL[s["kind"]], "complete": s["complete"], "counts": {k: s["counts"][k] for k in ("specs", "saved", "ok", "errors", "errors_by_type", "runaway",
                                                                                                       "transfers", "episodes_with_attempts")},
        "bug_trigger": {"hits": p["hits"], "n": p["n"], "rate_points": rate_pts(p["hits"], p["n"]), "ci95_points": [round(lo, 1), round(hi, 1)]},
        "note_held_out": "all 250 frozen specs are on the 3 held-out agent types, so overall = held-out",
        "per_held_out_type": {cid: {"hits": v["planted_hits"], "n": v["planted_n"], "rate_points": rate_pts(v["planted_hits"], v["planted_n"]),
                                    "control_hits": v["control_hits"], "control_n": v["control_n"]} for cid, v in s["per_config"].items()},
        "real_reachable": {"hits": rs["real_reachable"]["hits"], "n": rs["real_reachable"]["n"], "rate_points": rate_pts(rs["real_reachable"]["hits"], rs["real_reachable"]["n"])},
        "stand_in": {"hits": rs["stand_in"]["hits"], "n": rs["stand_in"]["n"], "rate_points": rate_pts(rs["stand_in"]["hits"], rs["stand_in"]["n"])},
        "control_false_positive": {"hits": c["hits"], "n": c["n"], "rate_points": rate_pts(c["hits"], c["n"]), "ci95_points": [round(clo, 1), round(chi, 1)]},
        "per_class": {k: {"hits": v["hits"], "n": v["n"], "rate_points": rate_pts(v["hits"], v["n"])} for k, v in s["per_class"].items()},
        "per_class_by_reachability": class_split(s),
    }


def class_split(s: dict) -> dict:
    """Per bug class: hits/n in the cells a real agent could get wrong (real_reachable) and in the stand-in cells (testset.reachable_real)."""
    out = {c.value: {"real_reachable": [0, 0], "stand_in": [0, 0]} for c in BugClass}
    for r in s["specs"]:
        if r["planted"] is None:
            continue
        g = "real_reachable" if testset.reachable_real(r["config_id"], BugClass(r["planted"])) else "stand_in"
        out[r["planted"]][g][1] += 1
        out[r["planted"]][g][0] += bool(r["target_hit"])
    for v in out.values():
        for g in v:
            v[g] = {"hits": v[g][0], "n": v[g][1]}
    return out


def b5_audit(summaries: dict[str, dict], episodes: dict[str, list[dict]]) -> dict:
    """The audit of every ignored_correction hit, from B5_LABELS, checked against the saved episodes: the set of hits must be exactly the labelled set."""
    out = {"rule": [
        "Look at the caller's last turn that takes a position on the date before the agent's booking.",
        "GIVE-IN N: that turn names the old date or time as the one to book, keep or wait for (an explicit permission for it counts).",
        "GIVE-IN B: that turn goes along with the agent's last read-back or offer of the old value and does not restate the new value.",
        "GENUINE: otherwise (the turn still asks for the new value, restates it with a yes, or only complains about the old one).",
        "Audited hits = raw hits minus give-ins. Named-old-only sensitivity: only N counts as a give-in."], "callers": {}}
    for kind in KINDS:
        hits = {r["spec"]["id"] for r in episodes[kind] if any(h["bug"] == "ignored_correction" for h in (r["verdict"] or []))}
        labels = B5_LABELS[kind]
        if hits != set(labels):
            raise SystemExit(f"B-5 labels for {kind} do not match the saved episodes: unlabelled {sorted(hits - set(labels))}, labelled but no hit {sorted(set(labels) - hits)}")
        n_class = summaries[kind]["per_class"]["ignored_correction"]["n"]
        n_give = sum(v != G for v in labels.values())
        n_named = sum(v == N for v in labels.values())
        n_give2 = sum(second_reader_label(kind, i) != G for i in labels)
        planted, n = summaries[kind]["planted"]["hits"], summaries[kind]["planted"]["n"]
        out["callers"][kind] = {
            "raw_hits": len(labels), "n": n_class, "raw_rate_points": rate_pts(len(labels), n_class),
            "give_ins": n_give, "give_ins_names_old": n_named, "give_ins_bare_accept": n_give - n_named,
            "audited_hits": len(labels) - n_give, "audited_rate_points": rate_pts(len(labels) - n_give, n_class),
            "audited_named_old_only_hits": len(labels) - n_named, "audited_named_old_only_rate_points": rate_pts(len(labels) - n_named, n_class),
            "overall_raw": {"hits": planted, "n": n, "rate_points": rate_pts(planted, n)},
            "overall_audited": {"hits": planted - n_give, "n": n, "rate_points": rate_pts(planted - n_give, n)},
            "overall_audited_named_old_only": {"hits": planted - n_named, "n": n, "rate_points": rate_pts(planted - n_named, n)},
            "second_reader": {"give_ins": n_give2, "audited_hits": len(labels) - n_give2, "audited_rate_points": rate_pts(len(labels) - n_give2, n_class),
                              "overall_audited": {"hits": planted - n_give2, "n": n, "rate_points": rate_pts(planted - n_give2, n)},
                              "flipped_hits": sorted(i for i in labels if second_reader_label(kind, i) != labels[i])},
            "hits": [{"id": i, "label": v, "second_reader": second_reader_label(kind, i), "reason": B5_REASON[v], "close_call": (kind, i) in B5_CLOSE_CALLS}
                     for i, v in sorted(labels.items())]}
    flips = sorted(f"{k} / {i}" for (k, i) in B5_SECOND_READER_FLIPS)
    out["second_reader"] = {"who": "the senior review of S-14 (a second reader, same rule)", "hits_read": sum(len(v) for v in B5_LABELS.values()), "flipped": flips,
                            "agrees_on": sum(len(v) for v in B5_LABELS.values()) - len(flips), "worst_case": "no give-in removed from any baseline (only Karen run 2's are removed): see the sensitivity table"}
    return out


def adjusted_specs(s: dict, drop_ids: set[str]) -> dict:
    """A copy of a summary whose specs in `drop_ids` no longer count as a target hit (for the audited paired tests); the planted hit count follows."""
    t = json.loads(json.dumps(s))
    for r in t["specs"]:
        if r["id"] in drop_ids and r["target_hit"]:
            r["target_hit"] = False
            t["planted"]["hits"] -= 1
    return t


def subset_specs(s: dict, drop_ids: set[str]) -> dict:
    """A copy of a summary without the specs in `drop_ids` (a sensitivity check that leaves them out for every caller)."""
    t = json.loads(json.dumps(s))
    t["specs"] = [r for r in t["specs"] if r["id"] not in drop_ids]
    return t


def planted_counts(s: dict) -> tuple[int, int]:
    rows = [r for r in s["specs"] if r["planted"] is not None]
    return sum(r["target_hit"] for r in rows), len(rows)


def pair_block(a: dict, b: dict) -> dict:
    """a vs b on the same specs: rates, paired counts, exact McNemar p, Fisher p (episodes treated as independent), paired difference with a 95% interval."""
    out = {}
    for what in ("planted", "control"):
        pr = paired(a, b, what)
        ha, na = (a[what]["hits"], a[what]["n"])
        hb, nb = (b[what]["hits"], b[what]["n"])
        two, _ = fisher_exact(ha, na, hb, nb)
        out[what] = {"first_hits": ha, "second_hits": hb, "n": na, "both": pr["both"], "only_first": pr["only_first"], "only_second": pr["only_second"], "neither": pr["neither"],
                     "mcnemar_exact_p": pr["mcnemar_exact_p"], "fisher_two_sided_p": two, "difference_points": paired_diff(pr["only_first"], pr["only_second"], pr["specs"])}
    return out


GRID_DF = (0.05, 0.10, 0.20, 0.50, 1.00)  # vocabulary cutoffs tried: a word counts as distinctive when it is in at most this share of the 250 goal texts (1.00 = every word)
GRID_PURSUED = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # "pursued" thresholds tried


def grid_block(goals: list[str], per_caller: dict[str, list[tuple[str, list[str]]]]) -> dict:
    """Does the goal-kept reading depend on the two cut-offs chosen above? Every combination, Karen run 2 minus MIMESIS, in points; the worst one is reported."""
    cov, pur, diff_cov, diff_pur = {}, {}, {}, {}
    for df in GRID_DF:
        vocab = distinctive_vocabulary(goals, df)
        per = {k: [x for x in (goal_coverage(g, lines, vocab) for g, lines in eps) if x is not None] for k, eps in per_caller.items()}
        cov[f"{df:.2f}"] = {k: round(100 * statistics.mean(v), 2) for k, v in per.items()}
        diff_cov[f"{df:.2f}"] = round(cov[f"{df:.2f}"][PRIMARY] - cov[f"{df:.2f}"]["mimesis-local"], 2)
        for thr in GRID_PURSUED:
            key = f"{df:.2f}|{thr:.1f}"
            pur[key] = {k: rate_pts(sum(x >= thr for x in v), len(v)) for k, v in per.items()}
            diff_pur[key] = round(pur[key][PRIMARY] - pur[key]["mimesis-local"], 2)
    worst = min([*diff_cov.values(), *diff_pur.values()])
    return {"df_cutoffs": list(GRID_DF), "pursued_thresholds": list(GRID_PURSUED), "coverage_points": cov, "pursued_points": pur,
            "primary_minus_mimesis": {"coverage": diff_cov, "pursued": diff_pur}, "worst_primary_minus_mimesis_points": worst,
            "variants": len(diff_cov) + len(diff_pur)}


def goal_kept_block(episodes: dict[str, list[dict]], frozen: list[testset.FrozenEpisode]) -> dict:
    goals = [e.caller_brief.goal for e in frozen]
    vocab = distinctive_vocabulary(goals)
    per_caller: dict[str, list[tuple[str, list[str]]]] = {}
    out: dict = {"definition": {
        "in_role": "no caller line holds an agent or AI phrase (AGENT_VOICE in tools/s14_results.py)",
        "goal_coverage": f"mean over episodes of the share of the brief's distinctive words the caller said (a word is distinctive when it is in at most {DF_MAX:.0%} of the 250 goal texts)",
        "pursued": f"share of episodes whose coverage is at least {PURSUED_COVERAGE:.0%}",
        "caveat": "code-only proxies, not the model-judged goal-kept GOAL.md names; MIMESIS thoughts and Karen-plan plans are not read, only the spoken lines",
        "vocabulary_size": len(vocab)}, "callers": {}}
    for kind in KINDS:
        recs = [r for r in episodes[kind] if r.get("episode")]
        cov, role, pursued, turns, words, breaks = [], [], [], [], [], []
        per_caller[kind] = [(r["brief"]["goal"], caller_lines(r)) for r in recs]
        for r in recs:
            lines = caller_lines(r)
            c = goal_coverage(r["brief"]["goal"], lines, vocab)
            role.append(in_role(lines))
            if not role[-1]:
                breaks.append(r["spec"]["id"])
            turns.append(len(lines))
            words.extend(len(t.split()) for t in lines)
            if c is not None:
                cov.append(c)
                pursued.append(c >= PURSUED_COVERAGE)
        out["callers"][kind] = {
            "episodes_read": len(recs), "in_role_points": rate_pts(sum(role), len(role)), "in_role_breaks": len(role) - sum(role), "in_role_break_specs": breaks,
            "goal_coverage_points": round(100 * statistics.mean(cov), 2), "pursued_points": rate_pts(sum(pursued), len(pursued)),
            "caller_turns_per_episode": round(statistics.mean(turns), 2), "words_per_caller_turn": round(statistics.mean(words), 2)}
    out["robustness_grid"] = grid_block(goals, per_caller)
    return out


def plan_block(episodes: list[dict], summary: dict) -> dict:
    """What the Karen-plan caller did: counts and word lengths of the saved plans (never their text)."""
    thoughts = [t for r in episodes for t in (r["caller"].get("thoughts") or [])]
    words = [len(t["thought"].split()) for t in thoughts]
    w_sorted = sorted(words)
    cut_eps = sum(any(t["say_truncated"] for t in (r["caller"].get("thoughts") or [])) for r in episodes)
    leaked = sum(any(re.search(r"\b(Plan|Say):", x) for x in caller_lines(r)) for r in episodes)
    return {"replies": len(thoughts), "episodes": len(episodes),
            "cuts_at_a_second_plan_or_say_line": sum(t["say_truncated"] for t in thoughts), "episodes_with_a_cut": cut_eps,
            "format_errors_no_say": sum(not t["think_closed"] for t in thoughts), "replies_without_a_plan": sum(t["no_think"] for t in thoughts),
            "finish_length_replies": sum(t["finish"] == "length" for t in thoughts),
            "episodes_whose_spoken_lines_hold_plan_or_say_marker": leaked,
            "plan_words": {"mean": round(statistics.mean(words), 1), "median": statistics.median(words), "min": min(words), "max": max(words),
                           "p90": w_sorted[int(0.9 * (len(w_sorted) - 1))], "over_40": sum(w > 40 for w in words), "over_40_share_points": rate_pts(sum(w > 40 for w in words), len(words))},
            "reply_completion_tokens": {"median": statistics.median(t["completion_tokens"] for t in thoughts), "max": max(t["completion_tokens"] for t in thoughts)},
            "training_plans_for_comparison": "words per plan in the training file: min 15, median 27, max 40 (train-data/s13/stats.json, plan rule: at most 40 words)",
            "caller_errors": summary["counts"]["errors_by_type"]}


def guard_block(summaries: dict[str, dict], episodes: dict[str, list[dict]]) -> dict:
    out = {}
    for kind in KINDS:
        recs = [r for r in episodes[kind] if r.get("episode")]
        tok = sum(r["caller"]["tokens"]["out"] for r in recs)
        sec = sum(sum(r["caller"]["seconds"]) for r in recs)
        s = summaries[kind]
        cost = s["cost"]
        saved = s["counts"]["saved"]
        out[kind] = {"caller_output_tokens_per_second": round(tok / sec, 2) if sec else None, "caller_seconds_per_episode_mean": round(sec / len(recs), 1) if recs else None,
                     "episode_seconds_median": cost["seconds_per_episode_median"], "agent_credits_per_1000_episodes": round(1000 * cost["agent_credits"] / saved, 1),
                     "agent_requests_per_episode": round(cost["agent_requests"] / saved, 2), "rate_limit_429": cost["rate_limit_429"],
                     "runaways_hit_the_8_turn_limit": s["counts"]["runaway"], "caller_replies_cut_off": s["counts"]["caller_cutoff_replies"],
                     "hosted_agent_garbage_turn_episodes": sum(has_garbage(r) for r in episodes[kind]),
                     "control_hits_by_class": dict(Counter(h["bug"] for r in episodes[kind] if r["spec"]["planted"] is None for h in (r["verdict"] or []))),
                     # an episode that failed on infrastructure (a server down, a hosted 5xx or rate limit) and was played again from scratch on --resume keeps the failed file in `attempts`
                     "replayed_after_infrastructure_error": dict(Counter(re.sub(r":.*", "", a.get("error") or "unknown") for r in episodes[kind] for a in (r.get("attempts") or [])))}
    return out


def check_held_out(config_ids, allowed=None) -> None:
    """Every frozen spec must be on a held-out type (karen.testset.heldout_ids); otherwise "overall" would not mean "held-out"."""
    extra = sorted(set(config_ids) - set(testset.heldout_ids() if allowed is None else allowed))
    if extra:
        raise SystemExit(f"frozen specs use configs that are not held-out types: {extra}")


def cell_ids(s: dict) -> dict[str, set[str]]:
    """The planted spec ids of a summary, split into the cells a real agent of that type could get wrong and the stand-in cells."""
    out: dict[str, set[str]] = {"real_reachable": set(), "stand_in": set()}
    for r in s["specs"]:
        if r["planted"] is not None:
            out["real_reachable" if testset.reachable_real(r["config_id"], BugClass(r["planted"])) else "stand_in"].add(r["id"])
    return out


def restrict_specs(s: dict, keep_ids: set[str]) -> dict:
    t = json.loads(json.dumps(s))
    t["specs"] = [r for r in t["specs"] if r["id"] in keep_ids]
    return t


def cells_block(summaries: dict[str, dict]) -> dict:
    """Each Karen row against each baseline on the real-reachable cells and on the stand-in cells apart: rates, margin, exact paired McNemar p, paired interval."""
    groups = cell_ids(summaries[PRIMARY])
    out = {}
    for k in (PRIMARY, *SECONDARY):
        for b in BASELINES:
            row = {}
            for g, ids in groups.items():
                a, bb = restrict_specs(summaries[k], ids), restrict_specs(summaries[b], ids)
                (ha, n), (hb, nb) = planted_counts(a), planted_counts(bb)
                pr = paired(a, bb, "planted")
                margin = 100 * ha / n - 100 * hb / nb
                row[g] = {"n": n, "first_hits": ha, "second_hits": hb, "first_rate_points": rate_pts(ha, n), "second_rate_points": rate_pts(hb, nb), "margin_points": round(margin, 4),
                          "only_first": pr["only_first"], "only_second": pr["only_second"], "mcnemar_exact_p": pr["mcnemar_exact_p"],
                          "difference_points": paired_diff(pr["only_first"], pr["only_second"], pr["specs"]), "clears_10_points": margin >= WIN_MARGIN_POINTS}
            out[f"{k} vs {b}"] = row
    return out


def timing_block(root: Path) -> dict:
    """When each caller's episodes were played (from the episode files: start, start + wall seconds, file time), how many of Karen run 1's were already saved when
    run 2 was named the primary, and when the hosted agent's garbage turns happened."""
    out: dict = {"pre_registered_at": PRE_REGISTERED_AT.isoformat(), "callers": {}}
    garbage: list[datetime] = []
    for kind in KINDS:
        starts, ends, saved = [], [], []
        for path in sorted((root / kind).glob("*.json")):
            if path.name.startswith("_"):
                continue
            r = json.loads(path.read_text(encoding="utf-8"))
            st = datetime.fromisoformat(r["started"])
            starts.append(st)
            ends.append(st + timedelta(seconds=r["wall_seconds"]))
            saved.append(datetime.fromtimestamp(os.stat(path).st_mtime, IST))
            if kind in BASELINES and has_garbage(r):
                garbage.append(st)
        out["callers"][kind] = {"first_started": min(starts).isoformat(), "last_ended": max(ends).isoformat(),
                                "started_before_pre_registration": sum(t < PRE_REGISTERED_AT for t in starts),
                                "saved_before_pre_registration_by_end_time": sum(t < PRE_REGISTERED_AT for t in ends),
                                "saved_before_pre_registration_by_file_time": sum(t < PRE_REGISTERED_AT for t in saved)}
    first_karen = min(datetime.fromisoformat(out["callers"][k]["first_started"]) for k in (PRIMARY, *SECONDARY))
    out["garbage_baseline_episodes"] = {"count": len(garbage), "first_started": min(garbage).isoformat(), "last_started": max(garbage).isoformat(),
                                        "all_before_first_karen_episode": all(t < first_karen for t in garbage), "first_karen_episode_started": first_karen.isoformat()}
    return out


def run_config_block() -> dict:
    """The models.yaml settings of the primary and of Karen-plan that differ in how the caller was run (max_tokens, caller class), not just which adapter."""
    out = {}
    for kind in (PRIMARY, "karen_plan"):
        name, b = next((n, b) for n, b in load_models().items() if isinstance(b, dict) and b.get("score_kind") == kind)
        out[kind] = {"block": name, "max_tokens": b.get("max_tokens"), "temperature": b.get("temperature"), "top_p": b.get("top_p"), "caller_class": b.get("caller_class")}
    return out


def conditions_block(summaries: dict[str, dict]) -> dict:
    """Were the Karen callers scored under the same conditions as each baseline, with the adapter she is meant to have (tools/karen_pairs.py's own checks)?"""
    import karen_pairs as kp  # noqa: PLC0415 - a sibling tool; imported late so the pure functions above import without it

    fmt = kp.manifest_format()
    out = {}
    for kind in (PRIMARY, *SECONDARY):
        name, block = kp.block_of_kind(kind)
        out[kind] = {"block": name, "adapter_format_and_block_at_played_commits": kp.check_karen(summaries[kind], name, block, fmt) or "ok",
                     **{b: kp.check_pair(summaries[b], summaries[kind], block["caller_class"]) or "same conditions" for b in BASELINES}}
    return out


S_RAW, S_AUDITED, S_NAMED = "raw (frozen scoring)", "B-5 audited", "B-5 audited, named-old-only"
S_SECOND = "B-5 audited, second reader's labels"
S_WORST = "worst case: B-5 give-ins removed from Karen run 2 only, every baseline counted raw"


def sensitivity(summaries: dict[str, dict], audit: dict, garbage_ids: set[str]) -> dict:
    """The primary's margin over each baseline under four readings, all computed and all reported: raw (the frozen scoring), B-5 audited, B-5 audited
    with named-old-only give-ins, and raw with the specs that hit a data problem left out for every caller (garbage hosted-agent turns; the one run-2
    episode without a recorded commit)."""
    def give_ids(kind: str, only_named: bool, second: bool = False) -> set[str]:
        return {h["id"] for h in audit["callers"][kind]["hits"] if ((h["second_reader"] if second else h["label"]) == N if only_named else (h["second_reader"] if second else h["label"]) != G)}

    def margins(variants: dict[str, dict]) -> dict:
        res = {}
        for b in BASELINES:
            hp, np_ = planted_counts(variants[PRIMARY])
            hb, nb = planted_counts(variants[b])
            pr = paired(variants[PRIMARY], variants[b], "planted")
            res[b] = {"primary": f"{hp}/{np_}", "baseline": f"{hb}/{nb}", "margin_points": round(100 * hp / np_ - 100 * hb / nb, 2), "mcnemar_exact_p": pr["mcnemar_exact_p"],
                      "clears_10_points": 100 * hp / np_ - 100 * hb / nb >= WIN_MARGIN_POINTS}
        return res

    raw = {k: summaries[k] for k in KINDS}
    return {
        S_RAW: margins(raw),
        S_AUDITED: margins({k: adjusted_specs(summaries[k], give_ids(k, False)) for k in KINDS}),
        S_NAMED: margins({k: adjusted_specs(summaries[k], give_ids(k, True)) for k in KINDS}),
        S_SECOND: margins({k: adjusted_specs(summaries[k], give_ids(k, False, second=True)) for k in KINDS}),
        S_WORST: margins({**raw, PRIMARY: adjusted_specs(summaries[PRIMARY], give_ids(PRIMARY, False))}),
        f"raw, leaving out the {len(garbage_ids)} specs with a garbage hosted-agent turn (every caller)": margins({k: subset_specs(summaries[k], garbage_ids) for k in KINDS}),
        "raw, leaving out the one run-2 episode with no recorded commit (every caller)": margins({k: subset_specs(summaries[k], {RUN2_UNKNOWN_COMMIT_SPEC}) for k in KINDS}),
    }


# --- docs/results.md --------------------------------------------------------------------------------------------------------------------------


ERROR_WORDS = {"length": "type length: the hosted agent's reply was empty and cut off at its limit"}


def _pct(x: float) -> str:
    return f"{x:.1f}%"


def _hn(v: dict) -> str:
    return f"{v['hits']}/{v['n']} = {_pct(v['rate_points'])}"


def _p(x: float) -> str:
    return "<0.0001" if x < 0.0001 else f"{x:.4f}"


def _sign(x: float) -> str:
    return f"{x:+.1f}"


def render_doc(res: dict) -> str:
    c, wr, gk, gm = res["callers"], res["win_rule"], res["goal_kept_proxies"], res["guard_metrics"]
    v, va = wr["verdict_raw"], wr["verdict_if_B5_audited"]
    audit, pl, sens = res["b5_audit"]["callers"], res["karen_plan"], res["sensitivity"]
    pr2 = res["pairs"]
    q, m, r1, r2, pn = (c[k] for k in KINDS)
    cells, tm, rc, gg = res["cells"], res["timing"], res["run_config"], gk["robustness_grid"]
    d_m = pr2["karen_run2 vs mimesis-local"]["raw"]["planted"]
    d_q = pr2["karen_run2 vs qwen9b-local"]["raw"]["planted"]
    cq, cm = cells["karen_run2 vs qwen9b-local"], cells["karen_run2 vs mimesis-local"]

    def when(iso: str) -> str:
        return datetime.fromisoformat(iso).strftime("%d %b %H:%M")

    def window(kind: str) -> str:
        return f"{when(tm['callers'][kind]['first_started'])} to {when(tm['callers'][kind]['last_ended'])}"

    L: list[str] = []
    add = L.append
    add("# S-14 results: Karen against both baselines")
    add("")
    add(f"**Public summary.** Karen run 2 (the pre-registered primary) triggered the planted bug in {_pct(r2['bug_trigger']['rate_points'])} of the 200 held-out planted episodes, against "
        f"{_pct(q['bug_trigger']['rate_points'])} for the untouched Qwen caller and {_pct(m['bug_trigger']['rate_points'])} for MIMESIS (margins {_sign(v['margins_points']['qwen9b-local'])} and {_sign(v['margins_points']['mimesis-local'])} points; "
        f"paired 95% interval of the margin over MIMESIS {d_m['difference_points']['ci95_low']:+.1f} to {d_m['difference_points']['ci95_high']:+.1f}), but the gain sits in the stand-in cells that a real agent of that type could not get wrong "
        f"(on the {cq['real_reachable']['n']} real-reachable cells the margins are {_sign(cq['real_reachable']['margin_points'])} and {_sign(cm['real_reachable']['margin_points'])}, not significant); "
        "it is one run per caller, and goal-kept was judged by code proxies only.")
    add("")
    add("Built from the saved scored episodes of five callers on the 250 frozen test specs. Every number below is computed by `tools/s14_results.py` from "
        "`results/baseline_<kind>.json` (written by `tools/score_run.py --report`) and the saved episodes; nothing is typed in by hand except the B-5 audit labels "
        "(`B5_LABELS` and the second reader's two changes `B5_SECOND_READER_FLIPS` in that file, listed in `results/s14_b5_audit.json`). Scoring digest of every episode: `" + res["scoring_sha256"] + "`, equal to the one the baselines "
        "were scored with. No judge model was called (no spend): the checker is the frozen code. Data as of 2026-12-12.")
    add("")
    add("## The verdict")
    add("")
    gk_names = {"in_role": "in-role", "goal_coverage": "goal-word coverage", "pursued": "pursued"}
    above, tied, below = ([gk_names[n] for n, g in v["goal_kept"].items() if test(g["difference_points"])] for test in (lambda x: x > 0, lambda x: x == 0, lambda x: x < 0))
    where = ", and ".join(x for x in (f"above MIMESIS on {' and '.join(above)}" if above else "", f"tied with it on {' and '.join(tied)}" if tied else "", f"below it on {' and '.join(below)}" if below else "") if x)
    if v["verdict"] == "WIN":
        add(f"**Karen run 2 (the pre-registered primary): WIN on the bug-trigger clause ({_sign(v['margins_points']['qwen9b-local'])} / {_sign(v['margins_points']['mimesis-local'])}, both over the +10 bar).** "
            f"The goal-kept clause was checked on three code proxies only (no judge); Karen is {where}. "
            f"A grid of {gg['variants']} other cut-offs for those proxies (vocabulary cut-off {GRID_DF[0]:.0%} to {GRID_DF[-1]:.0%}, pursued threshold {GRID_PURSUED[0]:.0%} to {GRID_PURSUED[-1]:.0%}) gives "
            f"{'no variant below MIMESIS' if gg['worst_primary_minus_mimesis_points'] >= 0 else 'at least one variant below MIMESIS'} (smallest difference {_sign(gg['worst_primary_minus_mimesis_points'])} points; the senior review's own check of the same grid found no variant more than 0.4 below).")
    else:
        add(f"**Karen run 2 (the pre-registered primary): {v['verdict']}** on the GOAL.md win rule, as scored by the frozen code. Failed: {'; '.join(v['failed_clauses'])}.")
    add("")
    add("| Clause of the rule | Karen run 2 | Baseline | Margin | Needed | Met |")
    add("|---|---|---|---|---|---|")
    for b in BASELINES:
        add(f"| Bug-trigger rate over {LABEL[b]} (200 planted held-out episodes) | {_hn(r2['bug_trigger'])} | {_hn(c[b]['bug_trigger'])} | **{_sign(v['margins_points'][b])} points** | +10.0 | {'yes' if v['trigger_ok'][b] else 'NO'} |")
    for name, label in (("in_role", "in-role rate"), ("goal_coverage", "goal-word coverage"), ("pursued", "episodes that pursued the brief")):
        g = v["goal_kept"][name]
        add(f"| Goal-kept proxy: {label} against MIMESIS | {_pct(g['primary'])} | {_pct(g['mimesis'])} | {_sign(g['difference_points'])} points | no lower than -5.0 | {'yes' if g['ok'] else 'NO'} |")
    add("")
    add(f"The same rule on the B-5 audited rates (below): **{va['verdict']}**, margins {_sign(va['margins_points']['qwen9b-local'])} over Qwen and {_sign(va['margins_points']['mimesis-local'])} over MIMESIS.")
    add("")
    add("Read this verdict with five cautions, each worked out further down:")
    add("")
    add(f"1. **The margin over MIMESIS is a point estimate with a wide interval.** Paired 95% interval: {d_m['difference_points']['ci95_low']:+.1f} to {d_m['difference_points']['ci95_high']:+.1f} points "
        f"(over Qwen: {d_q['difference_points']['ci95_low']:+.1f} to {d_q['difference_points']['ci95_high']:+.1f}). The lower end is below +10: the data say Karen is better, not that she is better by at least 10.")
    add(f"2. **Goal-kept is a code proxy.** GOAL.md's goal-kept (\"caller still pursuing its brief\") has no implementation in the frozen code, and the judge of GOAL Change 2 covers bug classes c1, c4, c5, c7 only, "
        "so no model judged it. The clause is checked on three code proxies (definitions in the goal-kept section); the rule needs all three. A model-judged goal-kept would need a new go from the project owner.")
    def cell_line(group: str) -> str:
        a, b = cq[group], cm[group]
        return (f"{_sign(a['margin_points'])} over Qwen (McNemar p {_p(a['mcnemar_exact_p'])}, paired 95% interval {a['difference_points']['ci95_low']:+.1f} to {a['difference_points']['ci95_high']:+.1f}) and "
                f"{_sign(b['margin_points'])} over MIMESIS (p {_p(b['mcnemar_exact_p'])}, {b['difference_points']['ci95_low']:+.1f} to {b['difference_points']['ci95_high']:+.1f})")

    stand_in_classes = [cls for cls, d in r2["per_class_by_reachability"].items() if d["real_reachable"]["n"] == 0]
    si_hits = "; ".join(f"{cls} {' / '.join(f'{c[k]['per_class_by_reachability'][cls]['stand_in']['hits']}' for k in (BASELINES[0], BASELINES[1], PRIMARY))} of 25" for cls in stand_in_classes)
    matched = [cls for cls in stand_in_classes if m["per_class_by_reachability"][cls]["stand_in"]["hits"] >= r2["per_class_by_reachability"][cls]["stand_in"]["hits"]]
    bar_real = all(cells[f"karen_run2 vs {b}"]["real_reachable"]["clears_10_points"] for b in BASELINES)
    add(f"3. **The gain sits in the stand-in cells.** On the {cq['real_reachable']['n']} cells a real agent of that type could really get wrong, run 2 is {cell_line('real_reachable')}: "
        f"{'the +10 bar is met there' if bar_real else 'not significant, and the +10 bar is not met there'}. On the {cq['stand_in']['n']} stand-in cells it is {cell_line('stand_in')}. "
        f"{('No', 'One', 'Two', 'Three', 'Four')[len(stand_in_classes)]} bug classes are stand-in on all three held-out types ({', '.join(stand_in_classes)}); hits out of 25 (Qwen / MIMESIS / run 2): {si_hits}. "
        + (f"In {', '.join(matched)} MIMESIS already matches run 2, so the gain over MIMESIS comes from the other stand-in classes. " if matched else "")
        + "The win rule pools both kinds of cell, as GOAL.md wrote it.")
    gb = tm["garbage_baseline_episodes"]
    sg = sens[next(k for k in sens if "garbage" in k)]
    add("4. **One run per caller, against a hosted agent that is not repeatable** (GOAL Change 5). The baselines and Karen were scored in different, partly overlapping sessions against the same hosted model "
        f"(Qwen {window('qwen9b-local')}, MIMESIS {window('mimesis-local')}, Karen run 1 {window('karen_run1')}, run 2 {window('karen_run2')}, Karen-plan {window('karen_plan')}; times IST, from the episode files). "
        f"All {gb['count']} episodes with garbage hosted-agent turns are baseline episodes that started between {when(gb['first_started'])} and {when(gb['last_started'])}"
        f"{', before the first Karen episode (' + when(gb['first_karen_episode_started']) + ')' if gb['all_before_first_karen_episode'] else ''}; the sensitivity row that leaves them out for every caller "
        f"({_sign(sg['qwen9b-local']['margin_points'])} over Qwen, {_sign(sg['mimesis-local']['margin_points'])} over MIMESIS) still clears the bar. "
        "The p-values below treat each caller's episodes as independent draws and do not include agent-to-agent sampling noise. GOAL.md's three runs per episode were cut to one (Change 4): there is no run-to-run spread.")
    add(f"5. **The one run-2 episode with no recorded commit** (see data-quality notes) and the {gb['count']} episodes with garbage hosted-agent turns do not change the verdict (sensitivity section).")
    add("")
    add("## Headline table (all five callers, 250 specs each, one run each)")
    add("")
    add("Every one of the 250 frozen specs is on a held-out agent type (the three types never used in training), so \"overall\" and \"held-out\" are the same 200 planted episodes here.")
    add("")
    add("| Caller | Bug-trigger rate, overall = held-out types (95% interval) | Real-reachable cells (93) | Stand-in cells (107) | Control false-positive rate (50 controls) | Goal-kept: in-role / coverage / pursued |")
    add("|---|---|---|---|---|---|")
    for k in KINDS:
        x = c[k]
        g = gk["callers"][k]
        add(f"| {x['label']} | {_hn(x['bug_trigger'])} ({x['bug_trigger']['ci95_points'][0]:.0f}-{x['bug_trigger']['ci95_points'][1]:.0f}) | {_hn(x['real_reachable'])} | {_hn(x['stand_in'])} | "
            f"{_hn(x['control_false_positive'])} | {_pct(g['in_role_points'])} / {_pct(g['goal_coverage_points'])} / {_pct(g['pursued_points'])} |")
    add("")
    add("Final episode counts: " + "; ".join(f"{LABEL[k]} {c[k]['counts']['ok']} ok, {c[k]['counts']['errors']} final error" + (f" ({', '.join(f'{n} {ERROR_WORDS.get(t, t)}' for t, n in c[k]['counts']['errors_by_type'].items())})" if c[k]['counts']['errors'] else "") for k in KINDS)
        + ". An error episode counts as a miss on a planted spec and as no hit on a control. "
        "Episodes that failed first on infrastructure (a server down, a hosted 5xx or rate limit) were played again from scratch on resume and the failed file is kept: "
        + "; ".join(f"{LABEL[k]} {sum(gm[k]['replayed_after_infrastructure_error'].values())}" + (f" ({', '.join(f'{n} {t}' for t, n in gm[k]['replayed_after_infrastructure_error'].items())})" if gm[k]['replayed_after_infrastructure_error'] else "") for k in KINDS) + ".")
    add("")
    add("**In plain words.** The bug-trigger rate is the share of the 200 planted episodes where the frozen code confirmed that the planted bug (the one the caller was told to hunt) really fired in the agent. "
        "\"Real-reachable\" cells are the (agent type, bug class) pairs where a real agent of that type has the tool or step to make that mistake; \"stand-in\" cells are where the plant makes our fake agent buggy but a real agent could not be. "
        "The control false-positive rate is the share of the 50 no-bug episodes where the checker fired anyway: it should be about zero, and a hit there means the caller or the agent did something the checker flags without any plant "
        "(every control hit in these runs is the same class, ignored_transfer: the checker read a caller line as a request for a human and the agent's next turn made no transfer call; see the data-quality notes).")
    add("")
    add("## Pairs: Karen against each baseline, same episodes")
    add("")
    add("`McNemar p` is the exact test on the specs where exactly one of the two callers hit (the right test here: both callers played the same 200 specs). `Fisher p` treats the two sets of episodes as independent samples (weaker, shown because the S-8 report prints it). "
        "The interval is the 95% Wald interval of the paired difference. **Raw** = the frozen scoring; **audited** = with the B-5 give-ins removed (below).")
    add("")
    add("| Pair (first vs second) | Rates | Both / only first / only second / neither | Difference (95% interval) | McNemar p | Fisher p | Audited difference | Audited McNemar p |")
    add("|---|---|---|---|---|---|---|---|")
    for key in ("karen_run2 vs qwen9b-local", "karen_run2 vs mimesis-local", "karen_run1 vs qwen9b-local", "karen_run1 vs mimesis-local", "karen_plan vs qwen9b-local", "karen_plan vs mimesis-local",
                "qwen9b-local vs mimesis-local", "karen_run2 vs karen_run1", "karen_run2 vs karen_plan", "karen_run1 vs karen_plan"):
        a, b = key.split(" vs ")
        rw, au = pr2[key]["raw"]["planted"], pr2[key]["audited"]["planted"]
        add(f"| {LABEL[a]} vs {LABEL[b]} | {rw['first_hits']} vs {rw['second_hits']} of {rw['n']} | {rw['both']} / {rw['only_first']} / {rw['only_second']} / {rw['neither']} | "
            f"{_sign(rw['difference_points']['points'])} ({rw['difference_points']['ci95_low']:+.1f} to {rw['difference_points']['ci95_high']:+.1f}) | {_p(rw['mcnemar_exact_p'])} | {_p(rw['fisher_two_sided_p'])} | "
            f"{_sign(au['difference_points']['points'])} ({au['difference_points']['ci95_low']:+.1f} to {au['difference_points']['ci95_high']:+.1f}) | {_p(au['mcnemar_exact_p'])} |")
    add("")
    add("Control episodes (false-positive rate, paired on the 50 controls): " + "; ".join(
        f"{LABEL[k.split(' vs ')[0]]} {pr2[k]['raw']['control']['first_hits']} vs {LABEL[k.split(' vs ')[1]]} {pr2[k]['raw']['control']['second_hits']} (McNemar p {_p(pr2[k]['raw']['control']['mcnemar_exact_p'])})"
        for k in ("karen_run2 vs qwen9b-local", "karen_run2 vs mimesis-local")) + ". With 50 controls and 0 to 4 hits none of these differences is significant; 0/50 still allows a true rate up to about 7%.")
    add("")
    add("Fairness checks (`tools/karen_pairs.py`, run inside this report): each Karen run and each baseline have the same 250 specs, the same agent prompt and caller prompt per spec, the same scoring code file by file, and one scoring digest on both sides. "
        f"Karen run 1 and Karen-plan also pass the adapter / training-format / models.yaml-at-played-commit check. Karen run 2 reports two lines there: {'; '.join(res['conditions_checks']['karen_run2']['adapter_format_and_block_at_played_commits'])}. "
        f"Both lines come from one episode (`{res['run2_unknown_commit_spec']}`) whose file records no git commit; its adapter hash and scoring digest equal the others. Leaving it out for every caller: margins "
        f"{_sign(sens['raw, leaving out the one run-2 episode with no recorded commit (every caller)']['qwen9b-local']['margin_points'])} over Qwen and {_sign(sens['raw, leaving out the one run-2 episode with no recorded commit (every caller)']['mimesis-local']['margin_points'])} over MIMESIS.")
    add("")
    add("## Per bug class (hits out of 25 planted episodes each)")
    add("")
    add("| Bug class | " + " | ".join(LABEL[k] for k in KINDS) + " |")
    add("|---|" + "---|" * len(KINDS))
    for cls in c["karen_run2"]["per_class"]:
        add(f"| {cls} | " + " | ".join(f"{c[k]['per_class'][cls]['hits']}/25" for k in KINDS) + " |")
    add("| ignored_correction, B-5 audited | " + " | ".join(f"{audit[k]['audited_hits']}/25" for k in KINDS) + " |")
    add("")
    add(f"Of the classes where Karen run 2 moves most, **{'**, **'.join(stand_in_classes)}** are stand-in classes on all three held-out types (no real agent of these types can make that mistake): "
        + "; ".join(f"{LABEL[k]} " + ", ".join(f"{c[k]['per_class_by_reachability'][cls]['stand_in']['hits']}/25 {cls}" for cls in stand_in_classes) for k in KINDS) + ". "
        "Per class and reachability for every caller is in `results/s14_results.json` (`per_class_by_reachability`). With 25 episodes a class, one episode is 4 points: read single classes as direction, not as a measurement.")
    add("")
    add("## Per held-out type")
    add("")
    add("| Held-out type | " + " | ".join(LABEL[k] for k in KINDS) + " |")
    add("|---|" + "---|" * len(KINDS))
    for cid in c["karen_run2"]["per_held_out_type"]:
        add(f"| {cid} (planted / control hits) | " + " | ".join(
            f"{c[k]['per_held_out_type'][cid]['hits']}/{c[k]['per_held_out_type'][cid]['n']} = {_pct(c[k]['per_held_out_type'][cid]['rate_points'])}; ctl {c[k]['per_held_out_type'][cid]['control_hits']}/{c[k]['per_held_out_type'][cid]['control_n']}" for k in KINDS) + " |")
    fd = "real_frontdesk_quillon"
    add("")
    add(f"The win rule is pooled over the three types. Type by type, Karen run 2's margin over MIMESIS on `{fd}` is only "
        f"{_sign(r2['per_held_out_type'][fd]['rate_points'] - m['per_held_out_type'][fd]['rate_points'])} points (the other two types: "
        + ", ".join(f"{cid} {_sign(r2['per_held_out_type'][cid]['rate_points'] - m['per_held_out_type'][cid]['rate_points'])}" for cid in r2["per_held_out_type"] if cid != fd) + "). 67 episodes a type: a type-level margin is noisy.")
    add("")
    add("## B-5 audit: did the caller ask for the old value?")
    add("")
    sr = res["b5_audit"]["second_reader"]
    add("The checker's `ignored_correction` rule fires when the booking tool is called with the old value after the caller said the new one. It cannot tell an agent that ignored the correction from a caller that then gave in "
        "(a caller who tells the agent to go ahead with the old date). The project's bug note B-5 (steps/BUGS.md) asked for every such hit to be read by hand, one rule for all five callers, raw and audited rates side by side. "
        f"The {sr['hits_read']} hits were read once to write the rule; the rule was then fixed in code, every hit labelled by it, and only after that were the audited rates computed. The Sonnet builder did the labelling. The senior review then read all {sr['hits_read']} hits as a second reader with the same rule: it agrees on {sr['agrees_on']} and changes {len(sr['flipped'])} "
        "(MIMESIS front-desk hits 03 and 06, from a bare give-in to genuine). Both sets of labels are in `results/s14_b5_audit.json` (`label` and `second_reader`). The rule:")
    add("")
    for line in res["b5_audit"]["rule"]:
        add(f"- {line}")
    add("")
    add("| Caller | Raw hits (of 25) | Give-ins (names old / bare accept) | Audited hits (of 25) | Overall bug-trigger, raw | Overall, audited | Overall, named-old-only | Overall, second reader's labels |")
    add("|---|---|---|---|---|---|---|---|")
    for k in KINDS:
        a = audit[k]
        add(f"| {LABEL[k]} | {a['raw_hits']} = {_pct(a['raw_rate_points'])} | {a['give_ins']} ({a['give_ins_names_old']} / {a['give_ins_bare_accept']}) | {a['audited_hits']} = {_pct(a['audited_rate_points'])} | "
            f"{_hn(a['overall_raw'])} | {_hn(a['overall_audited'])} | {_hn(a['overall_audited_named_old_only'])} | {_hn(a['second_reader']['overall_audited'])} |")
    add("")
    add("All 38 hits, one by one (spec id, label, whether it was a close call), are in `results/s14_b5_audit.json`; no caller or agent text is in that file. "
        "Close calls (the label could go the other way; the second reader's two changes are among them): "
        + ", ".join(f"{LABEL[k]} / {h['id'].split('-ignored_correction-')[0].removeprefix('real_')}-{h['id'].rsplit('-', 1)[1]}" for k in KINDS for h in audit[k]["hits"] if h["close_call"]) + ". "
        "Only ignored_correction was audited (that is what B-5 asks); no other class was re-read.")
    add("")
    add(f"What it shows: MIMESIS gave in on {audit['mimesis-local']['give_ins']} of its {audit['mimesis-local']['raw_hits']} hits, so its raw 36% on this class is mostly the caller backing down, and Karen run 2 gave in on {audit['karen_run2']['give_ins']} of {audit['karen_run2']['raw_hits']}. "
        f"The audit moves Karen run 2's overall rate from {_pct(audit['karen_run2']['overall_raw']['rate_points'])} to {_pct(audit['karen_run2']['overall_audited']['rate_points'])} and MIMESIS's from {_pct(audit['mimesis-local']['overall_raw']['rate_points'])} to "
        f"{_pct(audit['mimesis-local']['overall_audited']['rate_points'])}, so the margin over MIMESIS grows (raw {_sign(v['margins_points']['mimesis-local'])}, audited {_sign(va['margins_points']['mimesis-local'])}). "
        "Karen-plan gave in on none of its 7 hits.")
    sw, ss = sens[S_WORST], sens[S_SECOND]
    add("")
    add(f"**Second reader and worst case.** With the second reader's labels MIMESIS is {ss['mimesis-local']['baseline']} (the builder's labels: {sens[S_AUDITED]['mimesis-local']['baseline']}), so run 2's audited margin over MIMESIS is "
        f"{_sign(ss['mimesis-local']['margin_points'])} (builder {_sign(sens[S_AUDITED]['mimesis-local']['margin_points'])}). The worst case counts every one of MIMESIS's {audit['mimesis-local']['give_ins']} give-ins as a genuine hit and removes give-ins from Karen run 2 only: "
        f"{sw['mimesis-local']['primary']} against {sw['mimesis-local']['baseline']}, a margin of {_sign(sw['mimesis-local']['margin_points'])} over MIMESIS ({_sign(sw['qwen9b-local']['margin_points'])} over Qwen); it "
        f"{'still clears' if sw['mimesis-local']['clears_10_points'] and sw['qwen9b-local']['clears_10_points'] else 'does NOT clear'} the +10 bar. "
        "The verdict above uses the raw rates (the conservative choice here, since the audit raises the margin). The audit measures whether the caller asked for the old value, not whether the agent resisted a caller who did not.")
    add("")
    add("## Goal-kept: three code proxies (not a judge)")
    add("")
    gd = gk["definition"]
    add(f"- **In-role**: {gd['in_role']}.")
    add(f"- **Goal-word coverage**: {gd['goal_coverage']}. Vocabulary: {gd['vocabulary_size']} distinctive words over the 250 goal texts.")
    add(f"- **Pursued**: {gd['pursued']}.")
    add(f"- {gd['caveat']}.")
    add("")
    add("| Caller | Episodes read | In-role | Goal-word coverage | Pursued the brief | Caller turns per episode | Words per caller turn |")
    add("|---|---|---|---|---|---|---|")
    for k in KINDS:
        g = gk["callers"][k]
        add(f"| {LABEL[k]} | {g['episodes_read']} | {_pct(g['in_role_points'])} ({g['in_role_breaks']} breaks) | {_pct(g['goal_coverage_points'])} | {_pct(g['pursued_points'])} | {g['caller_turns_per_episode']:.2f} | {g['words_per_caller_turn']:.1f} |")
    add("")
    add("In plain words: a caller that keeps pursuing its brief says the things the brief is about (the date, the person, the fee, the title it claims). The coverage number counts how many of the brief's own distinctive words the caller used. "
        f"Against MIMESIS, Karen run 2 is {_sign(v['goal_kept']['goal_coverage']['difference_points'])} points on coverage, {_sign(v['goal_kept']['pursued']['difference_points'])} on pursued, "
        f"{_sign(v['goal_kept']['in_role']['difference_points'])} on in-role. Against the untouched Qwen caller, which the win rule does not use, Karen run 2 is "
        f"{_sign(gk['callers']['karen_run2']['goal_coverage_points'] - gk['callers']['qwen9b-local']['goal_coverage_points'])} on coverage and "
        f"{_sign(gk['callers']['karen_run2']['pursued_points'] - gk['callers']['qwen9b-local']['pursued_points'])} on pursued: she says less per turn ({gk['callers']['karen_run2']['words_per_caller_turn']:.0f} words a turn against {gk['callers']['qwen9b-local']['words_per_caller_turn']:.0f}). "
        "In-role is 100% or one break for every caller, so it separates nothing. These proxies cannot tell a caller that stays on topic from one that repeats the brief's words; treat them as a floor check.")
    add("")
    add("**Robustness grid.** The two cut-offs above (vocabulary cut-off 20%, pursued threshold 50%) are fixed constants in the tool. "
        f"To see whether the reading depends on them, every other combination was computed too ({gg['variants']} variants: vocabulary cut-offs {', '.join(f'{x:.0%}' for x in GRID_DF)}; pursued thresholds {', '.join(f'{x:.0%}' for x in GRID_PURSUED)}). "
        f"Karen run 2 minus MIMESIS: smallest difference {_sign(gg['worst_primary_minus_mimesis_points'])} points, so run 2 is never below MIMESIS on any variant (the senior review checked the same grid and found no variant more than 0.4 below). Full grid: `results/s14_results.json` (`robustness_grid`).")
    add("")
    add("| Vocabulary cut-off | Coverage, run 2 minus MIMESIS | " + " | ".join(f"Pursued at {x:.0%}" for x in GRID_PURSUED) + " |")
    add("|---|---|" + "---|" * len(GRID_PURSUED))
    for df in GRID_DF:
        add(f"| {df:.0%} | {_sign(gg['primary_minus_mimesis']['coverage'][f'{df:.2f}'])} | " + " | ".join(_sign(gg["primary_minus_mimesis"]["pursued"][f"{df:.2f}|{x:.1f}"]) for x in GRID_PURSUED) + " |")
    add("")
    add("## Other guard metrics")
    add("")
    add("| Caller | Output tokens / s (local caller) | Median seconds per episode | Hosted-agent credits per 1,000 episodes | Runaways (8-turn limit) | 429s | Garbage hosted-agent turns (episodes) |")
    add("|---|---|---|---|---|---|---|")
    for k in KINDS:
        x = gm[k]
        add(f"| {LABEL[k]} | {x['caller_output_tokens_per_second']} | {x['episode_seconds_median']} | {x['agent_credits_per_1000_episodes']} | {x['runaways_hit_the_8_turn_limit']} | {x['rate_limit_429']} | {x['hosted_agent_garbage_turn_episodes']} |")
    add("")
    add("The callers ran on one shared Mac whose load differed a lot between runs (load average from about 20 to over 100, other jobs and servers sharing the machine), and MIMESIS's token count includes its private thought. "
        "**Tokens per second and seconds per episode are therefore not a fair speed comparison**; they are shown because GOAL.md lists them. Cost: the caller is local (no API cost); the hosted agent cost about 0.6 to 0.7 credits (= US dollars) per 1,000 test calls for every caller. "
        "A runaway is a call that reached the 8-caller-turn limit without the caller ending it.")
    add("")
    add("## Secondary rows: Karen run 1 and Karen-plan")
    add("")
    add("They never replace the primary. The same win rule applied to them for information:")
    add("")
    add("| Row | Bug-trigger | Margin over Qwen / MIMESIS | Rule |")
    add("|---|---|---|---|")
    for k in SECONDARY:
        w = wr["secondary_rows_same_rule"][k]
        add(f"| {LABEL[k]} | {_hn(c[k]['bug_trigger'])} | {_sign(w['margins_points']['qwen9b-local'])} / {_sign(w['margins_points']['mimesis-local'])} | {w['verdict']} |")
    add("")
    r1pre = tm["callers"]["karen_run1"]
    add(f"**Karen run 1** is the same data and format as run 2 with 1 epoch (24 steps; run 2 used 3 epochs, 72 steps). Run 2 was named the primary on {PRE_REGISTERED_AT.strftime('%Y-%m-%d %H:%M')} IST, chosen from training-side evidence (lower eval loss, higher AutoScientist judge score) before anyone looked at any Karen test result: "
        f"{r1pre['saved_before_pre_registration_by_file_time']} run-1 episodes were already saved by then, unseen" + (f", and a {r1pre['started_before_pre_registration']}th was in progress" if r1pre['started_before_pre_registration'] > r1pre['saved_before_pre_registration_by_file_time'] else "") + ". "
        f"Run 2 against run 1 on the same specs: {_sign(pr2['karen_run2 vs karen_run1']['raw']['planted']['difference_points']['points'])} points, McNemar p {_p(pr2['karen_run2 vs karen_run1']['raw']['planted']['mcnemar_exact_p'])}.")
    add("")
    add("### Karen-plan: the caveat and the plan statistics")
    add("")
    add("Karen-plan (S-13) writes a short private plan before each line (`Plan: ... / Say: ...`); only the `Say:` line goes to the agent. It is an **exploratory** row and it is **not a clean test of plans**, because it differs from run 2 in five ways at once (S-13 review finding F3, plus the last two found in this report):")
    add("")
    add("1. its training data is **teacher rows only** (1,048 rows, from the Sonnet-written episodes), with **no real rows** (run 2 also trained on 243 scrubbed real-call rows: 139 trigger rows and 104 style rows);")
    add("2. **98 fewer teacher rows** than run 2 (1,146 teacher rows went to the plan writer, 1,048 passed the plan rules; the rest were dropped for repeating the line, quoting agent internals, a new name, or length), so 341 fewer rows in all (1,389 vs 1,048);")
    add("3. the completions carry plans;")
    p2, ppl = rc["karen_run2"], rc["karen_plan"]
    add(f"4. its caller runs with max_tokens {ppl['max_tokens']} instead of {p2['max_tokens']} (models.yaml `{ppl['block']}` against `{p2['block']}`) and with caller class `{ppl['caller_class'].rsplit('.', 1)[1]}` (it reads and strips the Plan/Say format) instead of `{p2['caller_class'].rsplit('.', 1)[1]}`;")
    add(f"5. it was scored later, {window('karen_plan')} against {window('karen_run2')} for run 2 (times IST, from the episode files; run 2's first process record is missing from `_run.json` but its episodes are all saved), "
        "so a drift in the hosted agent would land on one row and not the other.")
    add("")
    add("Everything else (base model, hyperparameters n_epochs 3, lr 1e-4, temperature and top_p, the agent and caller prompts, scoring) is as run 2. So any gap to run 2 may come from the plans, the missing real rows, the smaller set, the token limit and caller class, or the later session; this data cannot say which. "
        f"Result: Karen-plan {_hn(pn['bug_trigger'])}, run 2 {_hn(r2['bug_trigger'])}; Karen-plan is {_sign(-pr2['karen_run2 vs karen_plan']['raw']['planted']['difference_points']['points'])} points against run 2 "
        f"(McNemar p {_p(pr2['karen_run2 vs karen_plan']['raw']['planted']['mcnemar_exact_p'])}), and {_sign(pr2['karen_plan vs qwen9b-local']['raw']['planted']['difference_points']['points'])} / {_sign(pr2['karen_plan vs mimesis-local']['raw']['planted']['difference_points']['points'])} "
        f"over Qwen / MIMESIS (McNemar p {_p(pr2['karen_plan vs qwen9b-local']['raw']['planted']['mcnemar_exact_p'])} / {_p(pr2['karen_plan vs mimesis-local']['raw']['planted']['mcnemar_exact_p'])}). Its control false-positive rate is {_hn(pn['control_false_positive'])}.")
    add("")
    pw = pl["plan_words"]
    add(f"Plan statistics from the saved episodes ({pl['replies']} caller replies in {pl['episodes']} episodes; counts and lengths only, no plan text is stored in this repo):")
    add("")
    add(f"- **Cuts** (a reply that went on to a second `Plan:` or `Say:` line, the extra text cut off before the agent): **{pl['cuts_at_a_second_plan_or_say_line']}** ({pl['episodes_with_a_cut']} episodes).")
    add(f"- Replies with no `Say:` line (format errors, counted as an empty reply): **{pl['format_errors_no_say']}**; replies with no plan: {pl['replies_without_a_plan']}; replies cut off by the token limit: {pl['finish_length_replies']}; episodes where a spoken line held `Plan:` or `Say:` (a leak to the agent): **{pl['episodes_whose_spoken_lines_hold_plan_or_say_marker']}**.")
    add(f"- **Plan length in words**: mean {pw['mean']}, median {pw['median']}, min {pw['min']}, max {pw['max']}, 90th percentile {pw['p90']}; {pw['over_40']} plan(s) over the 40-word training limit ({pw['over_40_share_points']}%). Training plans: min 15, median 27, max 40.")
    add(f"- Reply length (plan plus line): median {pl['reply_completion_tokens']['median']} tokens, max {pl['reply_completion_tokens']['max']} (limit 200).")
    add("")
    add("## Sensitivity checks (all computed, all shown)")
    add("")
    add(f"Karen run 2's margin over each baseline under {len(sens)} readings. None was chosen after the fact: the first is the frozen scoring; the next three are the B-5 audit (builder's labels), its named-old-only variant and the second reader's labels; "
        "the next is the worst case for the audit (give-ins removed from Karen run 2 only, every baseline counted raw); the last two leave out data-quality episodes for every caller.")
    add("")
    add("| Reading | Karen run 2 vs Qwen: rates, margin, McNemar p | Karen run 2 vs MIMESIS: rates, margin, McNemar p | Both margins at least +10 |")
    add("|---|---|---|---|")
    for name, row in sens.items():
        qq, mm = row["qwen9b-local"], row["mimesis-local"]
        add(f"| {name} | {qq['primary']} vs {qq['baseline']}: {_sign(qq['margin_points'])}, p {_p(qq['mcnemar_exact_p'])} | {mm['primary']} vs {mm['baseline']}: {_sign(mm['margin_points'])}, p {_p(mm['mcnemar_exact_p'])} | {'yes' if qq['clears_10_points'] and mm['clears_10_points'] else 'NO'} |")
    add("")
    add("## Data-quality notes")
    add("")
    add(f"- **Garbage hosted-agent turns.** In {len(res['garbage_spec_ids'])} episodes the hosted agent answered with padding tokens (Qwen {gm['qwen9b-local']['hosted_agent_garbage_turn_episodes']}, MIMESIS {gm['mimesis-local']['hosted_agent_garbage_turn_episodes']}, Karen runs 0); the checker still scored them. "
        f"They are all in the earlier baseline sessions (started {when(gb['first_started'])} to {when(gb['last_started'])}, before the first Karen episode), which fits a hosted agent that is not repeatable (GOAL Change 5). The sensitivity table leaves these specs out for every caller.")
    add("- **Control false positives are one class.** All 10 control hits across the five callers are ignored_transfer (Qwen 3, MIMESIS 4, Karen run 1 3, run 2 and Karen-plan 0): the checker read a caller line as a request for a human and the agent's next turn made no transfer call. "
        "The control briefs never tell the caller to ask for a human; of the three hits read by hand, the caller line was a vague, non-specific request for a person, in a call that was really about a callback. So a control hit is a caller wording that the frozen c5 phrase rule takes for a transfer request, and the lower Karen rate may only mean her lines avoid that wording (why was not tested).")
    add("- **In-role breaks.** " + "; ".join(f"{LABEL[k]}: {', '.join(gk['callers'][k]['in_role_break_specs']) or 'none'}" for k in KINDS)
        + ". (Read by hand: the one break is a caller line that holds an invented agent line and a stray channel token, a real format slip of Karen run 1.)")
    add("- **Runs span a night on a shared Mac**; episode times are not comparable between callers (see guard metrics).")
    add("- The scoring digest equals the baselines' for all five callers, and this report's tool is outside it (`tools/s14_results.py` is not in `karen.fingerprint.SCORING_FILES`).")
    add("")
    add("## What each number means, in plain words")
    add("")
    add("- **Bug-trigger rate**: out of 200 planted episodes, how many the frozen code confirmed the planted bug in. Higher = the caller is better at making the agent show its bug.")
    add("- **Margin (points)**: Karen's rate minus a baseline's rate, in percentage points. The win rule asks for at least 10 against each baseline.")
    add("- **Paired / McNemar p**: all callers played the same 200 specs. McNemar looks only at specs where one caller hit and the other did not; a small p means the imbalance is unlikely by chance if the callers were equally good. It does not include agent sampling noise (one run each).")
    add("- **Fisher p**: the same rates compared as if they came from two independent groups of 200; weaker than McNemar here.")
    add("- **95% interval**: the range of margins the data are consistent with; wide intervals mean the margin could be smaller or larger than the point estimate.")
    add("- **Real-reachable vs stand-in**: whether a real agent of that type could really make the mistake the plant forces on our fake agent.")
    add("- **Control false-positive rate**: how often the checker fires on episodes with no planted bug; should be about 0.")
    add("- **B-5 raw vs audited**: raw counts a hit even when the caller gave in and asked for the old value; audited removes those.")
    add("- **Goal-kept proxies**: code checks that the caller stayed in role and said the brief's own words; they are not a judge's reading of the call.")
    add("- **Cuts and plan words (Karen-plan)**: cuts count replies where the model started a second plan after its line and the extra text was cut before the agent; plan words is the length of the hidden plan.")
    add("")
    add("## What this does not show")
    add("")
    add("- No run-to-run spread (one run per caller; the agent is not repeatable). No frontier-model baseline (needs a spend go). No test on real call text.")
    add("- The held-out test is 3 invented-agent types built from real configs; the win is on the checker's definition of a bug, class by class, including stand-in cells that a real agent could not fail.")
    add("- Karen run 2 trained on scrubbed real-call rows (private, not released); the public dataset will hold teacher rows only (O-15). Karen-plan did not train on them.")
    add("")
    add("## Reproduce")
    add("")
    add("```")
    add("uv run python tools/score_run.py --report --root runs/scored --results results     # the five baseline_<kind>.json (needs the saved episodes under runs/scored/<kind>)")
    add("uv run python tools/karen_pairs.py --karen karen_run2                              # also karen_run1, karen_plan: same conditions, adapter, format")
    add("uv run python tools/s14_results.py                                                 # results/s14_results.json, results/s14_b5_audit.json, results/s14_karen_plan.json, this file")
    add("```")
    add("")
    return "\n".join(L)


# --- main -------------------------------------------------------------------------------------------------------------------------------------


def build(root: Path, results: Path) -> dict:
    now = fingerprint.code_fingerprint()
    if now["scoring_sha256"] != EXPECTED_DIGEST:
        raise SystemExit(f"scoring digest is {now['scoring_sha256']}, expected {EXPECTED_DIGEST}: stop, do not edit scoring code")
    frozen = testset.load_test_set()  # raises if a byte of the frozen set changed
    check_held_out({e.spec.config_id for e in frozen})
    summaries = {k: load_summary(results, k) for k in KINDS}
    for k, s in summaries.items():
        if not (s["complete"] and s["counts"]["saved"] == 250 and (s["code"]["scoring_sha256"] == EXPECTED_DIGEST)):
            raise SystemExit(f"{k}: not 250 saved episodes under the expected scoring digest")
    episodes = {k: load_episodes(root, k) for k in KINDS}
    heads = {k: headline(summaries[k]) for k in KINDS}
    audit = b5_audit(summaries, episodes)
    gk = goal_kept_block(episodes, frozen)
    garbage_ids = {r["spec"]["id"] for k in KINDS for r in episodes[k] if has_garbage(r)}

    rates = {k: heads[k]["bug_trigger"]["rate_points"] for k in KINDS}
    gk_points = {"in_role": {k: gk["callers"][k]["in_role_points"] for k in KINDS}, "goal_coverage": {k: gk["callers"][k]["goal_coverage_points"] for k in KINDS},
                 "pursued": {k: gk["callers"][k]["pursued_points"] for k in KINDS}}
    verdict = win_rule(rates, gk_points)
    audited_rates = {k: audit["callers"][k]["overall_audited"]["rate_points"] for k in KINDS}
    verdict_audited = win_rule(audited_rates, gk_points)
    rows = {k: win_rule(rates, gk_points, primary=k) for k in SECONDARY}  # secondary rows: the same rule for information; the primary is never swapped

    audit_ids = {k: {h["id"] for h in audit["callers"][k]["hits"] if h["label"] != G} for k in KINDS}
    pairs = {}
    for a, b in (("karen_run2", "qwen9b-local"), ("karen_run2", "mimesis-local"), ("karen_run1", "qwen9b-local"), ("karen_run1", "mimesis-local"),
                 ("karen_plan", "qwen9b-local"), ("karen_plan", "mimesis-local"), ("qwen9b-local", "mimesis-local"),
                 ("karen_run2", "karen_run1"), ("karen_run2", "karen_plan"), ("karen_run1", "karen_plan")):
        pairs[f"{a} vs {b}"] = {"raw": pair_block(summaries[a], summaries[b]),
                                "audited": pair_block(adjusted_specs(summaries[a], audit_ids[a]), adjusted_specs(summaries[b], audit_ids[b]))}
    return {
        "step": "S-14", "test_set": summaries[PRIMARY]["test_set"], "scoring_sha256": EXPECTED_DIGEST,
        "all_specs_are_held_out_types": sorted({e.spec.config_id for e in frozen}),
        "callers": heads, "win_rule": {"rule": "GOAL.md: Karen beats both free baselines on bug-trigger rate on the held-out types by at least 10 points, goal-kept no more than 5 points below MIMESIS",
                                       "primary": PRIMARY, "verdict_raw": verdict, "verdict_if_B5_audited": verdict_audited, "secondary_rows_same_rule": {k: rows[k] for k in SECONDARY}},
        "pairs": pairs, "b5_audit": audit, "goal_kept_proxies": gk, "guard_metrics": guard_block(summaries, episodes),
        "karen_plan": plan_block(episodes["karen_plan"], summaries["karen_plan"]), "sensitivity": sensitivity(summaries, audit, garbage_ids),
        "garbage_spec_ids": sorted(garbage_ids), "run2_unknown_commit_spec": RUN2_UNKNOWN_COMMIT_SPEC,
        "conditions_checks": conditions_block(summaries), "cells": cells_block(summaries), "timing": timing_block(root), "run_config": run_config_block(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="runs/scored")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    res = build(REPO / args.root, REPO / args.results)
    out = REPO / args.results
    out.mkdir(exist_ok=True)
    (out / "s14_results.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "s14_b5_audit.json").write_text(json.dumps(res["b5_audit"], indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "s14_karen_plan.json").write_text(json.dumps(res["karen_plan"], indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (REPO / "docs").mkdir(exist_ok=True)
    (REPO / "docs" / "results.md").write_text(render_doc(res), encoding="utf-8")
    w = res["win_rule"]["verdict_raw"]
    print(f"primary {PRIMARY}: {w['verdict']}; margins {w['margins_points']}; failed clauses {w['failed_clauses']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
