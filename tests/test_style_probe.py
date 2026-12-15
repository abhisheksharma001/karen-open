"""S-17b: tests for tools/style_probe.py (the grouped-by-agent probe). Invented rows, no network."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import style_probe as sp  # noqa: E402
from test_agent_data import row  # noqa: E402

VOCAB = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
         "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu"]


def sentence(rng, n=9):
    return " ".join(rng.choice(VOCAB) for _ in range(n)) + "."


def twin_rows(n_agents=12, per_agent=6, seed=1, leak=None):
    """Both sides drawn from the same wording process (no signal), unless `leak` changes the rejected side (a function text -> text)."""
    rng = random.Random(seed)
    rows = []
    for a in range(n_agents):
        for _ in range(per_agent):
            c, r = sentence(rng), sentence(rng)
            rows.append(row(agent=f"agent{a}", ctext=c, rtext=leak(r) if leak else r))
    return rows


def test_tokens_fold_numbers_and_grams_are_uni_and_bigrams():
    assert sp.tokens("An oil change is $59.50, call 555-0142!") == ["an", "oil", "change", "is", "$", "0", "call", "0", "0"]
    g = sp.grams("Please wait here")
    assert g == {"please", "wait", "here", "please wait", "wait here"}


def test_folds_keep_an_agent_in_one_fold_and_are_even():
    groups = [f"a{i % 10}" for i in range(100)]
    fold = sp.folds_by_group(groups, 5, 3)
    by_agent = {}
    for g, f in zip(groups, fold):
        assert by_agent.setdefault(g, f) == f
    assert {sum(f == k for f in fold) for k in range(5)} == {20}
    assert sp.folds_by_group(groups, 5, 3) == fold


def test_a_pair_set_with_no_signal_sits_near_chance_for_every_variant():
    p = sp.probe(twin_rows(14, 8), 5, 0)
    assert 35 <= p["8"]["best"] <= 65  # no pair has a side that differs by design
    assert p["pairs"] == 112 and p["agents"] == 14 and len(p["oof"]["8"]) == 112


def test_a_refusal_word_only_on_the_rejected_side_is_found_by_the_features_and_the_words():
    rows = twin_rows(14, 8, leak=lambda t: "I cannot do that. " + t)
    p = sp.probe(rows, 5, 0)
    assert p["8"]["best"] >= 90 and p["8+bow"]["best"] >= 90
    assert p["s16_cue_rule"] == 0.0  # the S-16 rule bets on the OTHER direction here (cue = chosen); the probe learns the direction, so it is not fooled by it


def test_a_word_that_only_the_rejected_side_uses_is_caught_by_the_bag_of_words_not_by_the_eight_features():
    rows = twin_rows(14, 8, leak=lambda t: t.replace("alpha", "banana"))  # a rejected side that never says "alpha"; same length, same cues
    rows = [r for r in rows if "alpha" in r["chosen"]["text"] or "banana" in r["rejected"]["text"]]
    p = sp.probe(rows, 5, 0)
    assert p["8+bow"]["best"] > p["8"]["best"] and p["8+bow"]["best"] >= 80


def test_the_probe_is_deterministic_and_does_not_mix_agents_between_train_and_test():
    rows = twin_rows(10, 6)
    a, oa = sp.cv_accuracy(rows, "8+bow", 0.03, 5, 0)
    b, ob = sp.cv_accuracy(rows, "8+bow", 0.03, 5, 0)
    assert (a, oa) == (b, ob)
    # a leak that exists inside ONE agent only (its rejected sides all say "zzz") cannot be learned for other agents' pairs
    odd = [row(agent="odd", ctext=sentence(random.Random(i)), rtext="zzz zzz zzz zzz zzz zzz zzz zzz zzz.") for i in range(20)]
    acc, _ = sp.cv_accuracy(odd + twin_rows(10, 6, seed=9), "8+bow", 0.03, 5, 0)
    assert acc < 80


def test_too_few_pairs_or_agents_give_chance_not_a_crash():
    assert sp.cv_accuracy([row(agent="a")] * 3, "8", 0.03)[0] == 50.0
    assert sp.cv_accuracy([row(agent="a") for _ in range(10)], "8", 0.03)[0] == 50.0  # one agent: no held-out agent
    assert sp.interval(50.0, 0) == [0.0, 100.0]
    lo, hi = sp.interval(60.0, 100)
    assert lo < 60 < hi


def test_the_report_holds_counts_and_percentages_only_and_covers_types_and_classes():
    rows = twin_rows(10, 6)
    for k, r in enumerate(rows):
        r["bug"] = ["no_consent", "rule_override"][k % 2]
    rows += [row(pair="should_help", agent=f"agent{k % 10}", ctext=sentence(random.Random(k)), rtext=sentence(random.Random(k + 99))) for k in range(30)]
    rep = sp.report(rows, 5, 0)
    assert {"pairs", "agents", "s16_cue_rule", "8", "8+bow", "by_pair_type", "by_bug_class"} <= set(rep)
    assert set(rep["by_pair_type"]) == {"bad_to_good", "should_help"} and set(rep["by_bug_class"]) == {"no_consent", "rule_override"}
    assert "oof" not in rep and "alpha" not in str(rep)


def test_the_pure_style_variant_ignores_the_action_features():
    # the ONLY difference is an action feature (the verify word, in the chosen side): "8" sees it, "4" cannot
    rng = random.Random(4)
    rows = [row(agent=f"agent{i % 8}", ctext="Please verify your identity first. " + sentence(rng, 6), rtext="Here is your balance now. " + sentence(rng, 6)) for i in range(40)]
    assert sp.cv_accuracy(rows, "8", 0.03)[0] > 85
    assert sp.cv_accuracy(rows, "4", 0.03)[0] < 70
    assert "4" in sp.probe(rows)
