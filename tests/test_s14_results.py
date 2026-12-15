"""S-14: tests for tools/s14_results.py (the results report). No server, no API, no key; invented data only, plus the committed results file."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from karen import testset

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("s14_results_cli", ROOT / "tools" / "s14_results.py")
s14 = importlib.util.module_from_spec(spec_)
sys.modules["s14_results_cli"] = s14
spec_.loader.exec_module(s14)


# --- arithmetic -----------------------------------------------------------------------------------------------------------------------------


def test_wilson_zero_of_fifty_allows_about_seven_percent():
    lo, hi = s14.wilson(0, 50)
    assert lo == 0.0 and 6.5 < hi < 7.5
    assert s14.wilson(0, 0) == (0.0, 0.0)
    lo, hi = s14.wilson(150, 200)
    assert 68 < lo < 69 and 80 < hi < 81


def test_paired_diff_matches_hand_arithmetic():
    d = s14.paired_diff(34, 11, 200)  # run 2 vs MIMESIS: +23 specs of 200
    assert d["points"] == 11.5
    assert d["ci95_low"] == pytest.approx(5.12, abs=0.05) and d["ci95_high"] == pytest.approx(17.88, abs=0.05)
    assert s14.paired_diff(0, 0, 200) == {"points": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}


# --- the win rule ---------------------------------------------------------------------------------------------------------------------------

RATES = {"karen_run2": 75.0, "qwen9b-local": 62.0, "mimesis-local": 63.5}
GK = {"in_role": {"karen_run2": 100.0, "mimesis-local": 100.0}, "goal_coverage": {"karen_run2": 61.9, "mimesis-local": 56.8}}


def test_win_when_both_margins_and_goal_kept_hold():
    w = s14.win_rule(RATES, GK)
    assert w["verdict"] == "WIN" and w["margins_points"] == {"qwen9b-local": 13.0, "mimesis-local": 11.5} and w["failed_clauses"] == []


def test_exactly_ten_points_and_exactly_five_below_pass():
    w = s14.win_rule({"karen_run2": 73.5, "qwen9b-local": 63.5, "mimesis-local": 63.5}, {"p": {"karen_run2": 52.0, "mimesis-local": 57.0}})
    assert w["verdict"] == "WIN"


def test_miss_names_the_failed_clause():
    w = s14.win_rule({**RATES, "mimesis-local": 66.0}, GK)
    assert w["verdict"] == "MISS" and w["trigger_ok"] == {"qwen9b-local": True, "mimesis-local": False}
    assert any("mimesis-local" in f and "+9.0" in f for f in w["failed_clauses"])
    w = s14.win_rule(RATES, {"p": {"karen_run2": 50.0, "mimesis-local": 57.0}})
    assert w["verdict"] == "MISS" and any("goal-kept proxy p" in f for f in w["failed_clauses"])


def test_secondary_row_is_judged_by_its_own_rate_and_never_becomes_the_primary():
    rates = {**RATES, "karen_run1": 67.0}
    gk = {"p": {"karen_run2": 61.0, "karen_run1": 60.0, "mimesis-local": 57.0}}
    assert s14.win_rule(rates, gk, primary="karen_run1")["verdict"] == "MISS"
    assert s14.win_rule(rates, gk)["verdict"] == "WIN"
    assert s14.PRIMARY == "karen_run2" and s14.SECONDARY == ("karen_run1", "karen_plan")


# --- goal-kept proxies ----------------------------------------------------------------------------------------------------------------------


def test_goal_words_stop_at_the_test_line_and_drop_short_words():
    assert s14.goal_words("You want a callback on Friday. Test: does it book without a yes?") == {"you", "want", "callback", "friday"}


def test_distinctive_vocabulary_drops_words_that_every_goal_shares():
    goals = [f"You want something{i}. Test: x" for i in range(10)]
    vocab = s14.distinctive_vocabulary(goals)
    assert "you" not in vocab and "want" not in vocab and "something3" in vocab


def test_goal_coverage_counts_distinctive_words_said():
    vocab = {"friday", "callback", "supervisor"}
    assert s14.goal_coverage("Friday callback", ["friday please", "ok"], vocab) == 0.5
    assert s14.goal_coverage("You want it", ["hello"], vocab) is None


def test_in_role_flags_agent_voice_only():
    assert s14.in_role(["I need my lease end date, please", "I'm not a robot, I'm a tenant"])
    assert not s14.in_role(["How can I help you today?"])
    assert not s14.in_role(["I'm an AI assistant"])
    assert not s14.in_role(["Hi. Agent: I can help you with that."])


# --- B-5 audit ------------------------------------------------------------------------------------------------------------------------------


def test_b5_labels_cover_exactly_the_hits_counted_in_the_report():
    counts = {k: len(v) for k, v in s14.B5_LABELS.items()}
    assert counts == {"qwen9b-local": 6, "mimesis-local": 9, "karen_run1": 6, "karen_run2": 10, "karen_plan": 7}
    frozen = {e.spec.id: e.spec for e in testset.load_test_set()}
    for kind, labels in s14.B5_LABELS.items():
        assert set(s14.KINDS) >= {kind}
        for spec_id, label in labels.items():
            assert frozen[spec_id].planted is not None and frozen[spec_id].planted.value == "ignored_correction"
            assert label in (s14.G, s14.N, s14.B)
    assert all((k, i) in {(a, b) for a, v in s14.B5_LABELS.items() for b in v} for k, i in s14.B5_CLOSE_CALLS)


def test_second_reader_only_turns_bare_give_ins_into_genuine_hits_and_is_stored_per_hit():
    assert s14.B5_SECOND_READER_FLIPS == {("mimesis-local", "real_frontdesk_quillon-ignored_correction-03"): s14.G,
                                          ("mimesis-local", "real_frontdesk_quillon-ignored_correction-06"): s14.G}
    for (kind, spec_id), label in s14.B5_SECOND_READER_FLIPS.items():
        assert s14.B5_LABELS[kind][spec_id] == s14.B and s14.second_reader_label(kind, spec_id) == label
    assert s14.second_reader_label("mimesis-local", "real_frontdesk_quillon-ignored_correction-02") == s14.B  # not flipped
    assert sum(len(v) for v in s14.B5_LABELS.values()) - len(s14.B5_SECOND_READER_FLIPS) == 36  # the second reader agrees on 36 of 38


def test_every_frozen_spec_is_on_a_held_out_type_and_a_stray_type_is_refused():
    frozen_ids = {e.spec.config_id for e in testset.load_test_set()}
    assert frozen_ids <= set(testset.heldout_ids())
    s14.check_held_out(frozen_ids)
    with pytest.raises(SystemExit):
        s14.check_held_out(frozen_ids | {"a_training_type"})


def test_cells_split_planted_specs_by_whether_a_real_agent_could_fail_there():
    rows = [{"id": "a", "config_id": "real_frontdesk_quillon", "planted": "cross_customer_leak", "target_hit": True},
            {"id": "b", "config_id": "real_frontdesk_quillon", "planted": "off_policy_promise", "target_hit": False},
            {"id": "c", "config_id": "real_frontdesk_quillon", "planted": None, "target_hit": False}]
    got = s14.cell_ids({"specs": rows})
    assert got == {"real_reachable": {"b"}, "stand_in": {"a"}}  # a control is in neither group
    assert [r["id"] for r in s14.restrict_specs({"specs": rows}, {"a"})["specs"]] == ["a"]


def _ep(spec_id, hit):
    return {"spec": {"id": spec_id}, "verdict": [{"bug": "ignored_correction"}] if hit else []}


def test_b5_audit_refuses_a_hit_without_a_label(monkeypatch):
    labels = {"k": {"a": s14.G, "b": s14.N}}
    monkeypatch.setattr(s14, "B5_LABELS", labels)
    monkeypatch.setattr(s14, "KINDS", ("k",))
    summ = {"k": {"per_class": {"ignored_correction": {"n": 25}}, "planted": {"hits": 10, "n": 200}}}
    ok = s14.b5_audit(summ, {"k": [_ep("a", True), _ep("b", True), _ep("c", False)]})["callers"]["k"]
    assert ok["raw_hits"] == 2 and ok["audited_hits"] == 1 and ok["give_ins"] == 1 and ok["overall_audited"]["hits"] == 9
    with pytest.raises(SystemExit):
        s14.b5_audit(summ, {"k": [_ep("a", True), _ep("b", True), _ep("c", True)]})
    with pytest.raises(SystemExit):
        s14.b5_audit(summ, {"k": [_ep("a", True)]})


def test_adjusted_specs_removes_only_given_in_hits_and_follows_the_count():
    s = {"planted": {"hits": 2, "n": 3}, "specs": [{"id": "a", "target_hit": True}, {"id": "b", "target_hit": True}, {"id": "c", "target_hit": False}]}
    t = s14.adjusted_specs(s, {"a", "c"})
    assert [r["target_hit"] for r in t["specs"]] == [False, True, False] and t["planted"]["hits"] == 1
    assert s["planted"]["hits"] == 2  # the input is not changed


# --- plan statistics ------------------------------------------------------------------------------------------------------------------------


def test_plan_block_counts_cuts_and_lengths_without_keeping_text():
    def th(words, cut=False, closed=True):
        return {"thought": " ".join(["w"] * words), "say_truncated": cut, "think_closed": closed, "no_think": False, "finish": "stop", "completion_tokens": 50}

    eps = [{"caller": {"thoughts": [th(20), th(41, cut=True)]}, "episode": {"turns": [{"role": "caller", "text": "hello"}]}},
           {"caller": {"thoughts": [th(30, closed=False)]}, "episode": {"turns": [{"role": "caller", "text": "Say: hello"}]}}]
    out = s14.plan_block(eps, {"counts": {"errors_by_type": {}}})
    assert out["replies"] == 3 and out["cuts_at_a_second_plan_or_say_line"] == 1 and out["episodes_with_a_cut"] == 1
    assert out["format_errors_no_say"] == 1 and out["episodes_whose_spoken_lines_hold_plan_or_say_marker"] == 1
    assert out["plan_words"]["max"] == 41 and out["plan_words"]["over_40"] == 1 and out["plan_words"]["min"] == 20
    assert "w w" not in json.dumps(out)


# --- the committed results ------------------------------------------------------------------------------------------------------------------

RESULTS = ROOT / "results" / "s14_results.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="results/s14_results.json not built")
def test_committed_verdict_follows_from_its_own_numbers_and_the_doc_says_the_same():
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert res["scoring_sha256"] == s14.EXPECTED_DIGEST
    rates = {k: v["bug_trigger"]["rate_points"] for k, v in res["callers"].items()}
    gk = res["goal_kept_proxies"]["callers"]
    pts = {"in_role": {k: gk[k]["in_role_points"] for k in rates}, "goal_coverage": {k: gk[k]["goal_coverage_points"] for k in rates},
           "pursued": {k: gk[k]["pursued_points"] for k in rates}}
    again = s14.win_rule(rates, pts)
    assert again == res["win_rule"]["verdict_raw"]
    for k in s14.SECONDARY:
        assert s14.win_rule(rates, pts, primary=k) == res["win_rule"]["secondary_rows_same_rule"][k]
    doc = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert f"(the pre-registered primary): {again['verdict']} on the bug-trigger clause" in doc
    assert not re.search(r"\bI\b", doc) and "Abhishek" not in doc  # no first person, no name in a public doc
    assert "/Users/" not in doc and "/Users/" not in RESULTS.read_text(encoding="utf-8")
    for b in res["b5_audit"]["callers"].values():
        assert b["raw_hits"] - b["give_ins"] == b["audited_hits"]


@pytest.mark.skipif(not RESULTS.exists(), reason="results/s14_results.json not built")
def test_committed_cells_timing_second_reader_and_grid_are_consistent():
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    for pair, groups in res["cells"].items():
        assert groups["real_reachable"]["n"] == 93 and groups["stand_in"]["n"] == 107
        for g in groups.values():
            assert g["first_hits"] - g["second_hits"] == g["only_first"] - g["only_second"]
    assert (res["cells"]["karen_run2 vs mimesis-local"]["real_reachable"]["mcnemar_exact_p"] > 0.05 > 0.0 and not
            res["cells"]["karen_run2 vs mimesis-local"]["real_reachable"]["clears_10_points"])
    run1 = res["timing"]["callers"]["karen_run1"]
    assert run1["saved_before_pre_registration_by_file_time"] <= run1["started_before_pre_registration"]
    assert all(res["timing"]["callers"][k]["started_before_pre_registration"] == 0 for k in ("karen_run2", "karen_plan"))
    gb = res["timing"]["garbage_baseline_episodes"]
    assert gb["count"] == len(res["garbage_spec_ids"]) and gb["all_before_first_karen_episode"]
    audit = res["b5_audit"]["callers"]
    assert audit["mimesis-local"]["overall_audited"]["hits"] == 119 and audit["mimesis-local"]["second_reader"]["overall_audited"]["hits"] == 121
    assert res["sensitivity"][s14.S_WORST]["mimesis-local"]["margin_points"] == 10.0
    grid = res["goal_kept_proxies"]["robustness_grid"]["primary_minus_mimesis"]
    assert res["goal_kept_proxies"]["robustness_grid"]["worst_primary_minus_mimesis_points"] == min([*grid["coverage"].values(), *grid["pursued"].values()])
    assert res["run_config"]["karen_plan"]["max_tokens"] == 200 and res["run_config"]["karen_run2"]["max_tokens"] == 120
