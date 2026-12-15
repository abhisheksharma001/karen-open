"""S-20: the pre-registered release rule and the report of tools/s20_results.py, on invented and on already-saved summaries (no network, no model)."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("s20_results_cli", ROOT / "tools" / "s20_results.py")
r20 = importlib.util.module_from_spec(spec)
sys.modules["s20_results_cli"] = r20
spec.loader.exec_module(r20)


def summ(hits, control_hits=0, n=200, control_n=50):
    return {"planted": {"hits": hits, "n": n}, "control": {"hits": control_hits, "n": control_n}}


@pytest.mark.parametrize("d, e, publish, why", [
    (summ(150), summ(160), "E", "E is higher"),
    (summ(160), summ(150), "D", "D is higher"),
    (summ(155), summ(155), "D", "tie, so D"),            # a tie is D
    (summ(150, control_hits=4), summ(150), "D", "not over 4"),   # exactly 4 of 50 is allowed
])
def test_the_release_rule_picks_the_higher_hit_count_and_a_tie_goes_to_d(d, e, publish, why):
    out = r20.release_decision(d, e)
    assert out["publish"] == publish and any(why in r for r in out["reasons"])
    assert out["kind"] == {"D": r20.D, "E": r20.E}[publish]


def test_a_chosen_model_with_more_than_four_control_hits_gives_way_to_the_other_one():
    out = r20.release_decision(summ(170, control_hits=5), summ(150))   # D wins on hits but has 5/50 control false positives
    assert out["publish"] == "E" and any("over 4" in r and "E is published instead" in r for r in out["reasons"])
    out = r20.release_decision(summ(150), summ(170, control_hits=5))
    assert out["publish"] == "D"
    both = r20.release_decision(summ(170, control_hits=5), summ(150, control_hits=6))   # the rule is silent when both are over: say so, do not decide silently
    assert any("a person decides" in r for r in both["reasons"])


def test_the_two_models_must_be_scored_on_the_same_planted_episodes():
    with pytest.raises(ValueError):
        r20.release_decision(summ(150, n=200), summ(150, n=199))


def test_the_report_adds_exactly_two_kinds_to_the_five_of_s14():
    from s14_results import KINDS as OLD
    assert r20.KINDS == (*OLD, "karen_s20d", "karen_s20e") and set(r20.LABEL) == set(r20.KINDS)
    assert r20.FP_LIMIT == 4


def test_the_preregistration_notes_say_what_adaptive_data_gave_and_that_e_differs_from_d_only_in_the_loop():
    notes = r20.PREREG_NOTES
    assert notes.startswith("## Pre-registration notes (written 2026-12-14 ")
    for must in ("0 usable rows", "2bb8884a-243b-4618-863a-1840f721030e", "872", "128", "937 of the 1,000", "364", "re-wrap them into karen-prompt-v1 under its own pre-registration", "differs from D only in the AutoScientist loop", "Release rule unchanged"):
        assert must in notes, must
    assert (Path(__file__).resolve().parents[1] / "docs" / "results-s20.md").read_text().count(notes.split("\n", 2)[0]) == 1
