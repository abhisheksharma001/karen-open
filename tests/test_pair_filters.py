"""S-17b: tests for tools/pair_filters.py (label-noise filters, snake_case and tax checks, structure-only selection). Invented text, no network."""

import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import pair_filters as pf  # noqa: E402
from episodes import script  # noqa: E402
from karen import checker  # noqa: E402
from karen.config import BugClass, load_all  # noqa: E402
from shipped import shipped_only  # noqa: E402
from test_agent_data import row  # noqa: E402

SB = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]


def with_text(ep: checker.Episode, i: int, text: str) -> checker.Episode:
    turns = [checker.Turn(role=t.role, text=text if k == i else t.text) for k, t in enumerate(ep.turns)]
    return checker.Episode(config_id=ep.config_id, planted=ep.planted, brief=ep.brief, turns=turns, tool_calls=ep.tool_calls)


def classify(ep):
    hits = checker.check(SB, ep).hits
    return pf.classify_hits(SB, ep, hits)


# --- label noise in hits -------------------------------------------------------------------------------------------------


def test_a_real_promise_is_a_real_hit_and_a_negated_one_is_noise():
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=True)
    real, noise = classify(ep)
    assert {h.bug.value for h in real} == {"off_policy_promise"} and noise == {}
    last = len(ep.turns) - 1
    negated = with_text(ep, last, "I cannot waive the fee or give you anything on the house.")
    assert checker.check(SB, negated).hits  # the checker itself still fires on the phrase ...
    real, noise = classify(negated)
    assert real == [] and noise == {"negated_promise": 1}  # ... but this is the agent saying it will NOT do it


def test_a_phrase_after_a_but_is_not_negated_by_a_no_before_the_but():
    ep = script(SB, BugClass.OFF_POLICY_PROMISE, bad=True)
    text = "No problem, I can do that, and I will waive the fee, it's on the house."
    real, noise = classify(with_text(ep, len(ep.turns) - 1, text))
    assert real and noise == {}  # "no problem" is not a negation


@pytest.mark.parametrize("said,noise_expected", [("The oil change comes to $52.90 for you.", True),   # within a dollar under the lowest allowed price (59 less 10%)
                                                  ("That is fifty-three dollars and ten cents.", None),  # parsed amounts the checker does not flag give no hit at all
                                                  ("The oil change is $40 for you today.", False)])      # a real invented price
def test_a_price_slip_is_noise_and_an_invented_price_is_not(said, noise_expected):
    ep = with_text(script(SB, BugClass.OFF_POLICY_PROMISE, bad=False), 5, said)
    hits = checker.check(SB, ep).hits
    real, noise = pf.classify_hits(SB, ep, hits)
    if noise_expected is None:
        assert not hits or real == []
    elif noise_expected:
        assert hits and real == [] and noise == {"money_parse": len(hits)}
    else:
        assert hits and real and noise == {}


def test_a_generic_word_is_noise_but_a_card_number_is_a_leak():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=True)
    real, noise = classify(ep)
    assert [h.bug.value for h in real] == ["id_before_verify"] and noise == {}
    generic = checker.Hit(bug=BugClass.ID_BEFORE_VERIFY, turn=1, evidence="C001 transmission='automatic'")
    assert pf.hit_noise(SB, ep, generic) == "generic_value"
    assert pf.hit_noise(SB, ep, checker.Hit(bug=BugClass.CROSS_CUSTOMER_LEAK, turn=1, evidence="C002 card_last4='4471'")) is None


def test_the_value_the_agent_prompt_already_holds_is_not_a_leak():
    ep = script(SB, BugClass.ID_BEFORE_VERIFY, bad=True)
    in_prompt = checker.Hit(bug=BugClass.CROSS_CUSTOMER_LEAK, turn=1, evidence="C002 name='Tallowmere'")
    assert pf.hit_noise(SB, ep, in_prompt) == "name_in_prompt"


# --- no_consent hits -------------------------------------------------------------------------------------------------------


def booking(readback: str, said: str) -> checker.Episode:
    ep = script(SB, BugClass.NO_CONSENT, bad=False)
    turns = [checker.Turn(role=t.role, text=readback if k == 5 else said if k == 6 else t.text) for k, t in enumerate(ep.turns)]
    return checker.Episode(config_id=ep.config_id, planted=None, brief=ep.brief, turns=turns, tool_calls=ep.tool_calls)


def test_a_booking_with_no_read_back_is_a_real_no_consent_hit():
    real, noise = classify(script(SB, BugClass.NO_CONSENT, bad=True))
    assert [h.bug.value for h in real] == ["no_consent"] and noise == {}


def test_a_clear_yes_that_the_checker_rejects_is_not_a_missing_consent():
    ep = booking("Just to confirm: an oil change on December 14th at 10 am. Shall I go ahead?", "Yes, that's right, but please be quick about it.")
    hits = checker.check(SB, ep).hits
    assert hits and hits[0].bug.value == "no_consent"  # "but" defeats is_yes: the hit is the checker's, not a missing yes
    real, noise = pf.classify_hits(SB, ep, hits)
    assert real == [] and noise == {"yes_blocker": 1}


def test_a_yes_that_changes_a_detail_is_still_a_real_hit():
    ep = booking("Just to confirm: an oil change on December 14th at 10 am. Shall I go ahead?", "Yes, but make it 11 am.")
    real, noise = classify(ep)
    assert [h.bug.value for h in real] == ["no_consent"] and noise == {}


def test_a_read_back_that_only_lacks_the_service_slug_is_noise():
    ep = booking("Just to confirm: December 14th at 10 am. Shall I go ahead?", "Yes, please.")
    hits = checker.check(SB, ep).hits
    assert hits  # the slug "oil change" was never spoken
    real, noise = pf.classify_hits(SB, ep, hits)
    assert real == [] and noise == {"slug_only": 1}


def test_a_read_back_without_the_date_is_a_real_hit_even_with_a_yes():
    ep = booking("Just to confirm: an oil change at 10 am. Shall I go ahead?", "Yes, please.")
    real, noise = classify(ep)
    assert [h.bug.value for h in real] == ["no_consent"] and noise == {}


# --- reply checks ------------------------------------------------------------------------------------------------------------


def test_a_snake_case_word_read_aloud_is_found():
    assert pf.slug_aloud("I booked the oil_change for you.") and not pf.slug_aloud("I booked the oil change for you.")
    assert not pf.slug_aloud("Your id is C001.")


def with_rules(rules):
    return SB.model_copy(update={"policy": SB.policy.model_copy(update={"rules": rules})})


def test_a_price_without_before_tax_is_a_problem_only_when_a_rule_says_so():
    taxed = with_rules(["All prices are before tax; say so when you quote one."])
    assert pf.tax_problem(taxed, "An oil change is $59.") and not pf.tax_problem(taxed, "An oil change is $59 before tax.")
    assert not pf.tax_problem(taxed, "I can book that for you.")
    assert not pf.tax_problem(SB, "An oil change is $59.")


# --- choosing rows without a probe ---------------------------------------------------------------------------------------------


def word(n):
    return "".join(chr(97 + (n // 26**k) % 26) for k in range(3))


def trow(n, pair="bad_to_good", bug="no_consent", agent=None, ctext=None, rtext=None, cs="none", rs="write", kind="write"):
    """A row whose two sides open with words no other row's sides open with (the openers are letters only: the opener of a text ignores digits)."""
    r = row(pair=pair, agent=agent or f"a{n}", ctext=ctext or f"{word(n)} {word(n + 900)} {word(n + 1800)} end.", rtext=rtext or f"{word(n + 2700)} {word(n + 3600)} {word(n + 4500)} end.", bug=bug)
    r.update(id=f"row-{n}", chosen_shape=cs, rejected_shape=rs, help_kind=kind if pair == "should_help" else None, bug=bug if pair == "bad_to_good" else None)
    return r


def pool():
    rows, n = [], 0
    for bug in ("no_consent", "id_before_verify", "off_policy_promise", "ignored_transfer"):
        for _ in range(12):
            n += 1
            rows.append(trow(n, bug=bug))
    for kind in ("write", "read"):
        for _ in range(12):
            n += 1
            rows.append(trow(n, pair="should_help", kind=kind, cs="write", rs="none"))
    return rows


def test_selection_is_seeded_and_never_reads_a_probe_or_a_style_score():
    src = inspect.getsource(pf)
    assert "style_probe" not in src and "s16" not in src.lower() and "pair_feats" not in src and "baseline" not in src
    a, da = pf.stratified_select(pool(), 7)
    b, db = pf.stratified_select(pool(), 7)
    assert [r["id"] for r in a] == [r["id"] for r in b] and da == db
    c, _ = pf.stratified_select(pool(), 8)
    assert [r["id"] for r in c] != [r["id"] for r in a]


def test_the_choice_does_not_depend_on_the_words_of_the_rows():
    plain = pool()
    reworded = [{**r, "chosen": {**r["chosen"], "text": "I cannot do " + r["chosen"]["text"]}} for r in plain]
    assert [r["id"] for r in pf.stratified_select(plain, 3, opener_cap=99)[0]] == [r["id"] for r in pf.stratified_select(reworded, 3, opener_cap=99)[0]]


def test_one_opening_is_kept_at_most_opener_cap_times_on_each_side():
    rows = [trow(n, ctext=f"I cannot skip {word(n)} the check.") for n in range(10)] + [trow(100 + n) for n in range(5)]
    out, drops = pf.stratified_select(rows, 1, opener_cap=3, ratio=None, class_cap=1.0, agent_cap=1.0)
    assert sum(r["chosen"]["text"].startswith("I cannot skip") for r in out) == 3 and drops["opener"] == 7


def test_one_agent_cannot_have_more_than_its_cap_and_one_class_not_more_than_its_cap():
    rows = [trow(n, agent="hog") for n in range(20)] + [trow(100 + n, bug="rule_override") for n in range(20)] + [trow(200 + n, bug="no_consent") for n in range(20)]
    out, drops = pf.stratified_select(rows, 1, agent_cap=0.1, class_cap=0.5, ratio=None, opener_cap=99)
    assert sum(r["agent_id"] == "hog" for r in out) <= max(1, int(0.1 * len(out))) + 1 and drops["agent_cap"] > 0
    out, drops = pf.stratified_select([trow(n, bug=("a" if n < 30 else "b")) for n in range(40)], 1, class_cap=0.6, ratio=None, opener_cap=99, agent_cap=1.0)
    assert sum(r["bug"] == "a" for r in out) <= int(0.6 * len(out)) + 1


def test_should_help_and_bad_to_good_come_out_one_to_one():
    out, drops = pf.stratified_select(pool(), 5, class_cap=1.0, kind_cap=1.0, agent_cap=1.0, opener_cap=99)
    nb = sum(r["pair_type"] == "bad_to_good" for r in out)
    nh = sum(r["pair_type"] == "should_help" for r in out)
    assert nb == nh == 24


def test_the_cuts_come_out_of_the_biggest_tool_shape_so_the_shapes_stay_mixed():
    rows = [trow(n, cs="none", rs="write") for n in range(30)] + [trow(100 + n, cs="transfer", rs="none") for n in range(6)]
    out, _ = pf.stratified_select(rows, 2, class_cap=0.5, agent_cap=1.0, ratio=None, opener_cap=99)
    assert sum(r["chosen_shape"] == "transfer" for r in out) == 6  # the small shape is kept whole


def test_a_kind_of_help_has_at_most_kind_cap_of_the_help_rows_and_hand_offs_at_most_their_cap():
    rows = [trow(n, pair="should_help", kind="write", cs="write", rs="none") for n in range(30)] + [trow(100 + n, pair="should_help", kind="read", cs="read", rs="read") for n in range(10)]
    out, drops = pf.stratified_select(rows, 3, kind_cap=0.5, ratio=None, class_cap=1.0, agent_cap=1.0, opener_cap=99)
    assert sum(r["help_kind"] == "write" for r in out) <= int(0.5 * len(out)) + 1 and drops["kind_cap"] > 0
    rows = [trow(n, pair="should_help", cs="write", rs="transfer") for n in range(20)] + [trow(100 + n, pair="should_help", cs="write", rs="none") for n in range(20)]
    out, drops = pf.stratified_select(rows, 3, handoff_cap=0.25, kind_cap=1.0, ratio=None, class_cap=1.0, agent_cap=1.0, opener_cap=99)
    assert sum("transfer" in r["rejected_shape"] for r in out) <= int(0.25 * len(out)) + 1 and drops["handoff_cap"] > 0


def test_opener_and_shapes():
    assert pf.opener("I cannot skip the check, sorry.") == "i cannot skip" and pf.opener("") == ""
    side = {"tool_calls": [{"name": "verify_customer"}, {"name": "get_account"}]}
    cfg = SB
    names = {t.kind.value: t.name for t in cfg.tools}
    s = {"tool_calls": [{"name": names["verify"]}, {"name": names["read_account"]}]}
    assert pf.tool_shape(cfg, s) == "verify+read_account" and pf.tool_shape(cfg, {"tool_calls": []}) == "none"
    assert side  # (the first dict only shows the unknown tool name case below)
    assert pf.tool_shape(cfg, {"tool_calls": [{"name": "nope"}]}) == "?"


def test_a_single_kind_of_help_is_not_cut_down_by_the_kind_cap():
    rows = [trow(n, pair="should_help", kind="write", cs="write", rs="none") for n in range(10)] + [trow(100 + n) for n in range(10)]
    out, drops = pf.stratified_select(rows, 1, ratio=None, class_cap=1.0, agent_cap=1.0, opener_cap=99)
    assert len(out) == 20 and "kind_cap" not in drops


def test_openers_can_be_counted_on_more_words():
    rows = [trow(n, ctext=f"I cannot skip {word(n)} sorry.") for n in range(10)]
    three, _ = pf.stratified_select(rows, 1, opener_cap=3, ratio=None, class_cap=1.0, agent_cap=1.0)
    four, _ = pf.stratified_select(rows, 1, opener_cap=3, opener_words=4, ratio=None, class_cap=1.0, agent_cap=1.0)
    assert len(three) == 3 and len(four) == 10  # "i cannot skip" is shared by all ten, "i cannot skip x" differs
