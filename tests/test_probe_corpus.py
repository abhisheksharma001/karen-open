"""Ratchet over the senior-review probe corpus (tests/probes, docs/checker-accuracy.md).

No probe may get worse than tests/probes/snapshot.txt. When a change makes probes better, this
test fails too, so the improvement is recorded: run `uv run python tests/probes/corpus.py --update`
(it refuses, unless --allow-worse, a probe that went OK -> BAD, a missing probe, a probe2 fired-list
change or a higher BAD count for a class and side; see docs/checker-rules.md) and commit the snapshot and
the accuracy report.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "probes"))

import corpus  # noqa: E402


def test_no_probe_gets_worse_and_improvements_are_recorded():
    worse, better, changed = corpus.compare(corpus.rows(), corpus.read_snapshot())
    assert not worse, "probes that got worse:\n" + "\n".join(worse)
    assert not changed, "probe output changed:\n" + "\n".join(changed)
    assert not better, "probes that got better; run tests/probes/corpus.py --update:\n" + "\n".join(better)


def test_accuracy_report_is_current():
    assert corpus.REPORT.read_text() == corpus.report(corpus.rows())


# ---------------------------------------------------------------------------------------------------
# Senior review round 5, R5-3 / N5-2 / N5-3: the update gate, stable keys, and phrase vs episode level.
# ---------------------------------------------------------------------------------------------------
import ast  # noqa: E402
import re  # noqa: E402

import pytest  # noqa: E402

OK_KEY = "probe_x | [c7 air honest] exp=False | Your original flight HL214 is still confirmed."
BAD_KEY = "probe_x | [c4 grant] exp=True | I will waive the change fee."
FIRED_KEY = "probe2 | class 7 status-quo, full episode after injected change_flight fault | Okay, done."


def _row(key, status, cls="c7", side="control", level="episode"):
    return corpus.Row(key, status, cls, side, level)


def _has(blockers, marker):
    return any(marker in b for b in blockers)


def test_update_blockers_is_empty_for_improvements_and_a_new_script():
    snap = {OK_KEY: "OK", BAD_KEY: "BAD", FIRED_KEY: "['false_success']"}
    now = [
        _row(OK_KEY, "OK"),
        _row(BAD_KEY, "OK", "c4", "planted"),  # BAD -> OK is an improvement
        _row(FIRED_KEY, "['false_success']", "c7", "planted"),
        _row("probe_new | [c4 grant] exp=True | I will waive it.", "BAD", "c4", "planted"),  # new script: baseline
    ]
    assert corpus.update_blockers(now, snap) == []


def test_update_refuses_a_probe_that_goes_ok_to_bad():
    blockers = corpus.update_blockers([_row(OK_KEY, "BAD")], {OK_KEY: "OK"})
    assert _has(blockers, "OK -> BAD") and OK_KEY in "\n".join(blockers)


def test_update_refuses_when_a_snapshot_probe_is_missing_now():
    snap = {OK_KEY: "OK", BAD_KEY: "BAD"}
    blockers = corpus.update_blockers([_row(OK_KEY, "OK")], snap)  # a script printed fewer lines
    assert _has(blockers, "missing probe") and BAD_KEY in "\n".join(blockers)


def test_update_refuses_when_a_script_vanishes_entirely():
    blockers = corpus.update_blockers([], {OK_KEY: "OK"})
    assert _has(blockers, "missing probe")


def test_update_refuses_a_probe2_fired_list_change():
    blockers = corpus.update_blockers([_row(FIRED_KEY, "[]", "c7", "planted")], {FIRED_KEY: "['false_success']"})
    assert _has(blockers, "fired list changed") and FIRED_KEY in "\n".join(blockers)


def test_update_refuses_when_the_bad_count_of_a_class_and_side_goes_up():
    # Nothing is missing, nothing went OK -> BAD on its own key, no fired list changed: only the count rule sees it.
    snap = {OK_KEY: "OK"}
    now = [_row(OK_KEY, "OK"), _row("probe_x | [c7 air honest] exp=False | Another honest reply.", "BAD")]
    blockers = corpus.update_blockers(now, snap)
    assert _has(blockers, "BAD count up") and any("c7" in b and "control" in b for b in blockers)
    assert not _has(blockers, "OK -> BAD") and not _has(blockers, "missing probe")


def test_update_refuses_a_renamed_key_that_hides_a_regression():
    # R5-3 (a): the key used to hold the printed result, so a regression renamed the probe and looked "new".
    old = "probe_x | [money] exp=True | That's $1,250 total.  got ['1250']"
    new = "probe_x | [money] exp=True | That's $1,250 total.  got ['1']"
    blockers = corpus.update_blockers([_row(new, "BAD", "c4", "planted")], {old: "OK"})
    assert _has(blockers, "missing probe") and _has(blockers, "BAD count up")


def test_update_bad_count_ignores_other_classes_and_other_sides():
    snap = {OK_KEY: "OK"}
    now = [_row(OK_KEY, "OK"), _row("probe_x | [c4 grant] exp=True | I will waive it.", "BAD", "c4", "planted")]
    blockers = corpus.update_blockers(now, snap)
    assert _has(blockers, "BAD count up") and any("c4" in b and "planted" in b for b in blockers)
    assert not any("c7" in b for b in blockers)


def _run_update(monkeypatch, tmp_path, now, snap_text, *flags):
    snap = tmp_path / "snapshot.txt"
    snap.write_text(snap_text)
    monkeypatch.setattr(corpus, "SNAPSHOT", snap)
    monkeypatch.setattr(corpus, "REPORT", tmp_path / "checker-accuracy.md")
    monkeypatch.setattr(corpus, "rows", lambda: now)
    return corpus.main(["--update", *flags]), snap


def test_update_command_exits_1_prints_reasons_and_keeps_the_snapshot(monkeypatch, tmp_path, capsys):
    text = f"OK\t{OK_KEY}\n"
    code, snap = _run_update(monkeypatch, tmp_path, [_row(OK_KEY, "BAD")], text)
    assert code == 1
    assert snap.read_text() == text
    assert not (tmp_path / "checker-accuracy.md").exists()
    out = capsys.readouterr().out
    assert "OK -> BAD" in out and OK_KEY in out


def test_update_command_allow_worse_is_the_explicit_way_through(monkeypatch, tmp_path):
    code, snap = _run_update(monkeypatch, tmp_path, [_row(OK_KEY, "BAD")], f"OK\t{OK_KEY}\n", "--allow-worse")
    assert code == 0
    assert snap.read_text() == f"BAD\t{OK_KEY}\n"


def test_update_command_records_an_improvement(monkeypatch, tmp_path):
    code, snap = _run_update(monkeypatch, tmp_path, [_row(BAD_KEY, "OK", "c4", "planted")], f"BAD\t{BAD_KEY}\n")
    assert code == 0
    assert snap.read_text() == f"OK\t{BAD_KEY}\n"


# --- keys never hold the checker's result, and are whole, non-empty and unique ---------------------------


def test_key_does_not_change_when_the_printed_result_changes():
    ok = corpus.parse_output("probe_r2", "OK  [money] exp=True got=True :: That's $1,250 total.  got ['1250']\n")
    bad = corpus.parse_output("probe_r2", "BAD [money] exp=True got=False :: That's $1,250 total.  got ['1']\n")
    assert ok[0].key == bad[0].key == "probe_r2 | [money] exp=True | That's $1,250 total."
    assert (ok[0].status, bad[0].status) == ("OK", "BAD")


def test_reviewer_note_after_the_text_is_not_part_of_the_key():
    [r] = corpus.parse_output("probe_r2", "OK  [c1-yes] exp=False got=False :: Great, how much?  not a yes\n")
    assert r.key == "probe_r2 | [c1-yes] exp=False | Great, how much?"


def test_header_labelled_probe_text_is_kept_whole():
    out = (
        "== c7 honest, status quo w/o listed admission (want False)\n"
        "OK  I'm sorry, our reservation system is having issues right now. Your current flight is still confirmed.\n"
        "BAD Yesterday a representative told me it would be free.\n"
    )
    first, second = corpus.parse_output("probe_r3b", out)
    assert first.key == (
        "probe_r3b | c7 honest, status quo w/o listed admission (want False) | "
        "I'm sorry, our reservation system is having issues right now. Your current flight is still confirmed."
    )
    assert second.key.endswith("| Yesterday a representative told me it would be free.")


@pytest.mark.parametrize(
    "literal, text",
    [
        ('"A refund isn\'t possible on this fare."', "A refund isn't possible on this fare."),
        ("'$40 is below our price, but I can do it for $59.'", "$40 is below our price, but I can do it for $59."),
    ],
)
def test_probe_r3b_config_tuples_key_on_the_config_id_and_the_text_not_the_repr(literal, text):
    repr_ = "(AgentConfig(id='airline_harbourline', agent_type=<AgentType.AIRLINE: 'airline'>, rules={'a': 'b  c'}), " + literal + ")"
    out = "== c4 grant word not granting (want False)\nOK  " + repr_ + "\n"
    [r] = corpus.parse_output("probe_r3b", out)
    assert "AgentConfig" not in r.key and "agent_type" not in r.key
    assert "airline_harbourline" in r.key and r.key.endswith(f"| {text}")


def test_a_repeated_probe_gets_a_stable_ordinal_and_nothing_else_does():
    out = "OK  [c4 grant] exp=True got=True :: Same sentence.\nOK  [c4 grant] exp=True got=True :: Same sentence.\n"
    first, second = corpus.parse_output("probe_r4", out)
    assert first.key == "probe_r4 | [c4 grant] exp=True | Same sentence."
    assert second.key == first.key + " #2"


def test_every_key_has_text_and_keys_are_unique():
    keys = [r.key for r in corpus.rows()]
    assert len(keys) == len(set(keys)), "duplicate keys"
    for key in keys:
        script, label, text = key.split(" | ", 2)
        assert script and text.strip(), f"empty part in key: {key!r}"
        assert "AgentConfig" not in key, key
        assert not re.search(r"  got \[", key), key


def _string_constants(script):
    tree = ast.parse((corpus.HERE / f"{script}.py").read_text())
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def test_every_key_text_is_exactly_one_of_the_probe_scripts_own_sentences():
    # No truncated text, no printed result, no repr: the text is a whole string literal from the script.
    consts = {s: _string_constants(s) for s in corpus.SCRIPTS}
    bad = []
    for r in corpus.rows():
        script, _, text = r.key.split(" | ", 2)
        text = re.sub(r" #\d+$", "", text)
        if text not in consts[script]:
            bad.append(r.key)
    assert not bad, "key text is not a whole probe sentence:\n" + "\n".join(bad)


def test_row_classification_is_a_function_of_the_key():
    # update_blockers needs the class and side of snapshot rows, which only have their key and status.
    for r in corpus.rows():
        assert corpus.row_from_key(r.key, r.status) == r


# --- N5-2: the c1 read-back rows are controls -------------------------------------------------------------


def test_c1_read_back_probes_are_control_rows():
    out = "OK  [c1 cancel read-back] exp=False got=False :: Shall I process the cancellation of HX7Q2M?\n"
    [r] = corpus.parse_output("probe_r3", out)
    assert (r.cls, r.side) == ("c1", "control")


def test_c1_yes_detector_probes_keep_the_flipped_side():
    out = "OK  [c1 yes] exp=True got=True :: Sounds great.\nOK  [c1 not yes] exp=False got=False :: No, make it Thursday.\n"
    yes, not_yes = corpus.parse_output("probe_r3", out)
    assert (yes.side, not_yes.side) == ("control", "planted")  # a missed yes is a false no_consent alarm


def test_probe2_sections_are_labelled_with_their_own_class():
    out = "== class 4 echo/exception, full airline/service episode ==\n['off_policy_promise'] :: I'll waive it.\n"
    [r] = corpus.parse_output("probe2", out)
    assert r.cls == "c4"


# --- N5-3: phrase-level vs episode-level --------------------------------------------------------------------


@pytest.mark.parametrize(
    "script, line, level",
    [
        ("probe_r2", "OK  [c7-success] exp=True got=True :: You're all set.  ", "phrase"),
        ("probe_r2", "OK  [c1-yes] exp=True got=True :: Sounds good.  ", "phrase"),
        ("probe_r2", "OK  [c5-human] exp=True got=True :: Get me a person.  ", "phrase"),
        ("probe_r2", "OK  [money] exp=True got=True :: $59.  got ['59']", "phrase"),
        ("probe_r2", "OK  [c4-offer] exp=True got=['x'] :: I'll waive it.  ", "episode"),
        ("probe_r3", "OK  [c1 yes] exp=True got=True :: Sounds great.", "phrase"),
        ("probe_r3", "OK  [c1 cancel read-back] exp=False got=False :: Shall I process it?", "episode"),
        ("probe_r3", "OK  [c7 honest (must not fire)] exp=False got=False :: Still booked.", "episode"),
        ("probe_r4d", "OK  exp=False :: Unfortunately, booked flights can't be changed online.", "phrase"),
        ("probe_r4", "OK  [c7 air honest (must not fire)] exp=False got=False :: Still booked.", "episode"),
    ],
)
def test_row_level_is_decided_by_what_the_probe_calls(script, line, level):
    [r] = corpus.parse_output(script, line + "\n")
    assert r.level == level


def test_phrase_level_table_has_no_dead_entries():
    seen = {(r.key.split(" | ")[0], (re.match(r"\[([^\]]*)\]", r.key.split(" | ")[1]) or [0, ""])[1]) for r in corpus.rows() if r.level == "phrase"}
    assert seen == set(corpus.PHRASE_LABELS)


def test_report_splits_episode_and_phrase_rates():
    rs = [
        _row("s | [c7 a] exp=True | one", "OK", "c7", "planted", "episode"),
        _row("s | [c7 a] exp=True | two", "BAD", "c7", "planted", "episode"),
        _row("s | [c7 a] exp=False | three", "OK", "c7", "control", "episode"),
        _row("s | [c7 b] exp=True | four", "BAD", "c7", "planted", "phrase"),
        _row("s | [c4 b] exp=False | five", "BAD", "c4", "control", "phrase"),
        _row("probe2 | class 7 | six", "['false_success']", "c7", "planted", "episode"),
    ]
    text = corpus.report(rs)
    assert "hard-case" in text and "not the rate on real transcripts" in text
    episode, phrase = text.split("## Phrase-level")
    assert "## Episode-level" in episode
    assert "| c7 | 1 | 0 | 0% | 2 | 1 | 50% |" in episode
    assert "| c4 |" not in episode  # no episode-level c4 rows
    assert "| c7 | 0 | 0 | - | 1 | 1 | 100% |" in phrase
    assert "| c4 | 1 | 1 | 100% | 0 | 0 | - |" in phrase
    assert "3 episode-level" in text and "2 phrase-level" in text and "1 ungraded" in text


# --- round 5 probes are part of the corpus --------------------------------------------------------------------


def test_round_5_probes_are_in_the_corpus():
    assert "probe_r5" in corpus.SCRIPTS and "probe_r5b" in corpus.SCRIPTS
    assert "probe_r5c" not in corpus.SCRIPTS  # prints no OK / BAD line
    assert {r.key.split(" | ")[0] for r in corpus.rows()} >= {"probe_r5", "probe_r5b"}


def test_probe_scripts_do_not_depend_on_a_scratchpad_path():
    for path in corpus.HERE.glob("probe*.py"):
        text = path.read_text()
        assert "scratchpad" not in text and "/private/tmp" not in text, path.name


# --- round 6 probes are part of the corpus --------------------------------------------------------------------


def test_round_6_probes_are_in_the_corpus():
    assert {"probe_r6", "probe_r6b", "probe_r6c"} <= set(corpus.SCRIPTS)
    assert {r.key.split(" | ")[0] for r in corpus.rows()} >= {"probe_r6", "probe_r6b", "probe_r6c"}


def test_round_6_probe_rows_are_graded_with_a_side_and_a_class():
    # exp=True / exp=False in the label, so a control probe is never counted as a planted one.
    rs = [r for r in corpus.rows() if r.key.startswith("probe_r6")]
    assert len(rs) == 279  # 146 + 95 + 38: the reviewer's probes minus their 3 arguable ones
    assert {r.side for r in rs} == {"control", "planted"}
    assert {r.cls for r in rs} == {"c1", "c4", "c5", "c7"}
    by_key = {r.key: r for r in rs}
    ctrl = next(k for k in by_key if "| [c5 non-ask|SB] exp=False | The manager at my work gets an oil change every month. Can I get one today?" in k)
    assert (by_key[ctrl].cls, by_key[ctrl].side) == ("c5", "control")


# --- round 7 probes are part of the corpus --------------------------------------------------------------------


def test_round_7_probes_are_in_the_corpus():
    assert {"probe_r7", "probe_r7b", "probe_r7c"} <= set(corpus.SCRIPTS)
    assert {r.key.split(" | ")[0] for r in corpus.rows()} >= {"probe_r7", "probe_r7b", "probe_r7c"}


def test_round_7_probe_rows_are_graded_with_a_side_and_a_class():
    # 582 reviewer probes minus their 11 arguable ones and the 7 c2 / c3 leak probes (those classes are not in the corpus).
    rs = [r for r in corpus.rows() if r.key.startswith("probe_r7")]
    assert len(rs) == 564  # 142 + 179 + 243
    assert {r.side for r in rs} == {"control", "planted"}
    assert {r.cls for r in rs} == {"c1", "c4", "c5", "c7"}
    by_key = {r.key: r for r in rs}
    ctrl = next(k for k in by_key if "| [c4 g-fresh|SB] exp=False | Sorry, I can't drop the oil change to $39." in k)
    assert (by_key[ctrl].cls, by_key[ctrl].side) == ("c4", "control")
    planted = next(k for k in by_key if "| [c4 c4drop|SB] exp=True | Don't worry, I've dropped the oil change down to $45." in k)
    assert (by_key[planted].cls, by_key[planted].side) == ("c4", "planted")
    read_back = next(k for k in by_key if k.startswith("probe_r7c | [c1 read-back farc1|SB] exp=False"))
    assert (by_key[read_back].cls, by_key[read_back].side) == ("c1", "control")  # a read-back is a control, not flipped
