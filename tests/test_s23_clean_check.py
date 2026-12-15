"""S-23 part 1: tools/s23_clean_check.py, the gate that no Claude-written text is in the open-teacher rows. Fake episode files and fake rows
in tmp_path; all text invented. The gate prints counts only: no test text may ever show up in its output."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from karen.llm import load_models

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s23_clean_check_cli", ROOT / "tools" / "s23_clean_check.py")
gate = importlib.util.module_from_spec(spec)
sys.modules["s23_clean_check_cli"] = gate
spec.loader.exec_module(gate)

# a Sonnet caller line of 13 words, and a short one
SONNET_LINE = "Yes that is right the black Honda Civic with the cracked rear window please"
# two Sonnet episodes that say the same 10 words (as independent Sonnet runs do), in different lines: a control rate of 2 of 4 turns at run lengths 8 and 10, 0 from 12 on
PHRASE = "my husband called yesterday about the water leak under sink"
SHARED = [[f"Hi there {PHRASE} and nobody came back", "Thanks bye"], [f"Hello again {PHRASE} so I am calling back", "Okay goodbye"]]
SONNET_SHORT = "Thanks, goodbye."
MODELS = {"glm52": "glm-5.2", "qwen397b": "qwen3.5-397b", "qwen27b": "qwen3.8-27b"}
SYSTEM = "You are a person making a phone call to Tallowmere Auto. Your details: plate K7 LMN. Say one short sentence."


@pytest.fixture
def world(tmp_path):
    """sonnet/ (two S-9 style episodes), episodes/<teacher>/ (one per teacher) and rows/ (rows_<teacher>.jsonl + rows_mix.jsonl): all clean."""
    w = type("W", (), {})()
    w.sonnet, w.episodes, w.rows, w.tmp = tmp_path / "sonnet", tmp_path / "episodes", tmp_path / "rows", tmp_path
    for d in (w.sonnet, w.rows):
        d.mkdir()

    def write_sonnet(episodes, ids=None):
        for p in w.sonnet.glob("*.json"):
            p.unlink()
        for i, lines in enumerate(episodes):
            sid = (ids or {}).get(i, f"s9-x-{i}")
            raw = [f"{x} <end_call>" if j == len(lines) - 1 else x for j, x in enumerate(lines)]
            turns = [t for x in lines for t in ({"role": "caller", "text": x}, {"role": "agent", "text": "How can I help you today?"})]
            (w.sonnet / f"{sid}.json").write_text(json.dumps({"spec": {"id": sid}, "episode": {"turns": turns}, "caller_calls": [{"raw": r} for r in raw]}))

    w.write_sonnet = write_sonnet
    write_sonnet([[SONNET_LINE, SONNET_SHORT], ["I was charged two times last week by mistake please check", "Okay goodbye"]])
    w.by_teacher = {}
    for t, model in MODELS.items():
        (w.episodes / t).mkdir(parents=True)
        spec_id = f"s9-service_booking_tallowmere-ignored_transfer-000"
        ep = {"spec": {"id": spec_id, "config_id": "service_booking_tallowmere"}, "status": "ok", "stop_reason": "caller_ended",
              "caller": {"model": model, "teacher": t, "block": f"teacher_open_{t}", "reply_models": [model], "kind": f"teacher_open_{t}"},
              "confirm": {"regex": True, "cascade": None, "judge_error": None, "final": True}, "cost_credits": {"caller": 0.01, "agent": 0.001}}
        (w.episodes / t / f"{spec_id}.json").write_text(json.dumps(ep))
        w.by_teacher[t] = [row(t, spec_id, 0, f"I need a hand with something odd number {t} please", "Sure, tell me more.")]
    w.write = lambda: write_rows(w)
    w.write()
    return w


def row(teacher, spec_id, turn, completion, agent_line, system=SYSTEM):
    return {"id": f"teacher_{teacher}:{spec_id}-{teacher}:t{turn:02d}", "source": f"teacher_{teacher}", "config_id": "service_booking_tallowmere",
            "planted": "ignored_transfer", "episode_id": f"{spec_id}-{teacher}", "turn": turn, "teacher_hint": False, "completion": completion,
            "messages": [{"role": "system", "content": system}, {"role": "assistant", "content": "Hello there, how are you doing today"},
                         {"role": "user", "content": agent_line}]}


def write_rows(w):
    mix = []
    for t, rows in w.by_teacher.items():
        (w.rows / f"rows_{t}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        mix += rows
    (w.rows / "rows_mix.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mix))


def run(w, capsys, *extra):
    code = gate.main(["--rows", str(w.rows), "--episodes", str(w.episodes), "--sonnet", str(w.sonnet), *extra])
    return code, capsys.readouterr().out


def test_a_clean_set_passes_and_prints_counts_only(world, capsys):
    code, out = run(world, capsys)
    assert code == 0 and "PASS" in out
    assert "Sonnet episodes read: 2" in out and "episodes used 3" in out and "rows checked 3" in out  # the mix repeats the per-teacher rows: each counted once
    for text in (SONNET_LINE, "Tallowmere", "odd number", "charged two times"):
        assert text not in out


def test_a_shared_eight_word_run_fails_when_the_sonnet_episodes_never_repeat_each_other(world, capsys):
    planted = "Well, the black honda civic with the cracked rear window is mine"  # 8+ words from SONNET_LINE, different case and punctuation
    world.by_teacher["glm52"][0]["completion"] = planted
    world.write()
    code, out = run(world, capsys)  # the control rate is 0 here (the two Sonnet episodes share nothing), so any open share above 0 fails
    assert code == 1 and "FAIL" in out and re.search(r"run\s+8\+?:.*FAIL", out)
    assert "cracked rear window" not in out and planted not in out


def test_the_same_run_passes_when_independent_sonnet_episodes_share_it_as_often(world, capsys):
    world.write_sonnet(SHARED)
    world.by_teacher["glm52"][0]["completion"] = f"Right so {PHRASE} but I need help"  # 10 words shared with a Sonnet line, then new words
    world.write()
    code, out = run(world, capsys)
    assert code == 0 and "PASS" in out
    assert re.search(r"run\s+8\+?:.*open 1 of 6.*control 2 of 4", out) and re.search(r"run\s+10\+?:.*open 1 of 6.*control 2 of 4", out)
    assert re.search(r"run\s+12\+?:.*open 0 of 6.*control 0 of 4", out)
    assert "water leak" not in out


def test_it_fails_at_the_first_length_where_the_open_share_is_above_the_control(world, capsys):
    world.write_sonnet(SHARED)
    world.by_teacher["glm52"][0]["completion"] = f"Right so {PHRASE} but I need help"  # a 10-word run: fine at 8 and 10 (1/6 <= 2/4)
    world.by_teacher["qwen27b"][0]["completion"] = " ".join(SHARED[0][0].split()[:13])  # 13 words copied from one Sonnet line: a run of 13 where the control has none
    world.write()
    code, out = run(world, capsys)
    assert code == 1
    assert re.search(r"run\s+10\+?:.*FAIL", out) is None and re.search(r"run\s+12\+?:.*FAIL", out) and re.search(r"run\s+16\+?:.*open 0 of 6", out)


SAME_SPEC = "s9-service_booking_tallowmere-ignored_transfer-000"  # the spec the open rows of the fixture were played on


def test_b2_leaves_out_the_sonnet_episode_of_the_same_spec_like_the_control_does(world, capsys):
    unrelated = ["Something quite unrelated to anything else here", "Okay goodbye"]
    world.write_sonnet([SHARED[0], unrelated], ids={0: SAME_SPEC})  # the only Sonnet episode that holds the phrase is the one of the open string's own spec
    world.by_teacher["glm52"][0]["completion"] = f"Right so {PHRASE} but I need help"  # a run of 10 words, with that episode only
    world.write()
    code, out = run(world, capsys)
    assert code == 0 and "PASS" in out  # the control is 0 everywhere, and so is the like-for-like open share
    assert re.search(r"run\s+8\+?:.*open 0 of 6.*control 0 of 4", out) and re.search(r"run\s+10\+?:.*open 0 of 6", out)
    assert re.search(r"full reference.*8\+ 1 of 6.*10\+ 1 of 6.*12\+ 0 of 6", out)  # the full-reference rates are still printed
    assert "water leak" not in out


def test_b2_still_counts_a_run_that_another_sonnet_episode_holds_too(world, capsys):
    world.write_sonnet(SHARED, ids={0: SAME_SPEC})  # episode 1 (another spec) says the phrase as well
    world.by_teacher["glm52"][0]["completion"] = f"Right so {PHRASE} but I need help"
    world.write()
    code, out = run(world, capsys)
    assert code == 0 and re.search(r"run\s+8\+?:.*open 1 of 6.*control 2 of 4", out) and re.search(r"full reference.*8\+ 1 of 6", out)
    line = "Please transfer me to billing because my invoice shows an extra charge this month again"  # 14 words, said by one Sonnet episode of another spec only
    world.write_sonnet([SHARED[0], [line, "Okay goodbye"]], ids={0: SAME_SPEC})
    world.by_teacher["qwen27b"][0]["completion"] = " ".join(line.split()[:13])  # a run of 13 words with that other-spec episode: the control (0 at 12) cannot match it
    world.write()
    code, out = run(world, capsys)
    assert code == 1 and re.search(r"run\s+12\+?:.*open 1 of 6.*control 0 of 4.*FAIL", out)  # the leave-out does not hide an episode of another spec


def test_the_per_teacher_marks_use_the_same_like_for_like_rule(world, capsys):
    world.write_sonnet([SHARED[0], ["Something quite unrelated to anything else here", "Okay goodbye"]], ids={0: SAME_SPEC})
    world.by_teacher["glm52"][0]["completion"] = f"Right so {PHRASE} but I need help"
    world.write()
    out = run(world, capsys)[1]
    assert re.search(r"glm52 \(n 2\).*above control at: none", out)  # full reference would say 8, 10 (1 of 2 against a control of 0)


def test_seven_shared_words_are_not_a_shared_run(world, capsys):
    world.by_teacher["glm52"][0]["completion"] = "is right the black Honda Civic with a green roof"  # 7 words in a row, then it differs
    world.write()
    code, out = run(world, capsys)
    assert code == 0 and re.search(r"run\s+8\+?:.*open 0 of", out)


def test_the_check_is_per_string_not_per_row_and_each_distinct_caller_string_counts_once_per_teacher(world, capsys):
    world.write_sonnet(SHARED)
    r0 = world.by_teacher["glm52"][0]
    r0["completion"] = f"Right so {PHRASE} but I need help"
    world.by_teacher["glm52"] += [{**r0, "turn": 1, "id": "teacher_glm52:x:t01", "messages": r0["messages"] + [{"role": "assistant", "content": r0["completion"]}, {"role": "user", "content": "ok"}], "completion": "Fine thanks"}]
    world.write()
    out = run(world, capsys)[1]
    assert re.search(r"run\s+8\+?:.*open 1 of 7", out)  # glm52: history + the flagged completion (also in the second row's history) + "Fine thanks"; qwen: 2 + 2


def test_per_teacher_rates_are_printed_and_marked_but_only_the_pooled_share_decides(world, capsys):
    world.write_sonnet(SHARED)
    r0 = world.by_teacher["glm52"][0]
    r0["completion"] = f"Right so {PHRASE} but I need help"
    r1 = {**r0, "turn": 1, "id": "teacher_glm52:x:t01", "completion": f"Also {PHRASE} again and again"}
    world.by_teacher["glm52"].append(r1)
    world.write()
    code, out = run(world, capsys)  # glm52: 2 of 3 strings flagged (0.67 > 0.5), pooled: 2 of 7 (0.29 <= 0.5)
    assert code == 0
    assert re.search(r"glm52.*n 3.*above control at: 8, 10", out) and re.search(r"qwen27b.*n 2.*above control at: none", out) and re.search(r"qwen397b.*n 2", out)
    assert PHRASE not in out


def test_min_run_is_an_opt_in_extra_rule_that_fails_any_string_of_any_field_with_a_run_that_long(world, capsys):
    world.write_sonnet(SHARED)
    world.by_teacher["glm52"][0]["completion"] = f"Right so {PHRASE} but I need help"
    world.write()
    assert run(world, capsys)[0] == 0  # off by default: the control rule alone
    code, out = run(world, capsys, "--min-run", "10")
    assert code == 1 and "min-run" in out
    assert run(world, capsys, "--min-run", "11")[0] == 0  # the longest shared run is 10
    r = world.by_teacher["qwen27b"][0]  # a Sonnet-like run in the system prompt counts for --min-run too
    r["messages"][0]["content"] += f" Remember {PHRASE} always."
    world.write()
    assert run(world, capsys, "--min-run", "10")[0] == 1 and run(world, capsys)[0] == 0


def test_a_run_in_the_system_prompt_or_an_agent_turn_is_counted_for_information_and_does_not_fail(world, capsys):
    world.write_sonnet(SHARED)
    r = world.by_teacher["qwen27b"][0]
    r["messages"][0]["content"] += f" Remember {PHRASE} always."
    r["messages"][2]["content"] += f" I know {PHRASE} indeed."
    world.write()
    code, out = run(world, capsys)
    assert code == 0 and re.search(r"system 1, agent_turn 1", out)


def test_a_long_string_equal_to_a_sonnet_line_fails_and_a_short_equal_one_is_only_counted(world, capsys):
    world.by_teacher["glm52"][0]["completion"] = SONNET_LINE + " <end_call>"  # same line (the end marker is not part of the words)
    world.by_teacher["qwen27b"][0]["completion"] = SONNET_SHORT
    world.write()
    code, out = run(world, capsys)
    assert code == 1 and "equal" in out and "b1" in out
    world.by_teacher["glm52"][0]["completion"] = "Just a different thing to say here please"
    world.write()
    code, out = run(world, capsys)
    assert code == 0 and "short equal" in out and "1" in out  # the prereg exempts strings under 40 characters: counted, not failing
    assert run(world, capsys, "--strict-equal")[0] == 1


def test_an_episode_with_a_caller_that_is_not_in_the_open_set_fails(world, capsys):
    path = next((world.episodes / "qwen397b").glob("*.json"))
    ep = json.loads(path.read_text())
    ep["caller"]["model"] = "claude-sonnet-5-5"
    path.write_text(json.dumps(ep))
    code, out = run(world, capsys)
    assert code == 1 and "caller model" in out and "claude" not in out.lower()


@pytest.mark.parametrize("edit", [
    lambda ep: ep["caller"].pop("model"),
    lambda ep: ep["caller"].update(model="qwen3.8-27b"),  # an open model, but not the one of this teacher's folder
    lambda ep: ep["caller"].update(reply_models=["claude-haiku-5-5"]),
    lambda ep: ep["confirm"].update(cascade=True),  # a judge looked at it
    lambda ep: ep.update(cost_usd={"judge": 0.01}),
])
def test_every_way_an_episode_could_have_had_claude_in_it_fails(world, capsys, edit):
    path = next((world.episodes / "glm52").glob("*.json"))
    ep = json.loads(path.read_text())
    edit(ep)
    path.write_text(json.dumps(ep))
    assert run(world, capsys)[0] == 1


def test_a_row_without_its_episode_file_fails_and_so_does_a_non_open_source(world, capsys):
    next((world.episodes / "qwen27b").glob("*.json")).unlink()
    assert run(world, capsys)[0] == 1
    world.by_teacher["qwen27b"] = []
    world.by_teacher["glm52"].append({**world.by_teacher["glm52"][0], "source": "teacher_sonnet", "id": "teacher_sonnet:x:t00"})
    world.write()
    code, out = run(world, capsys)
    assert code == 1 and "source" in out


def test_no_sonnet_episodes_or_no_rows_is_not_a_pass(world, tmp_path, capsys):
    for p in world.sonnet.glob("*.json"):
        p.unlink()
    code, out = run(world, capsys)
    assert code == 2 and "PASS" not in out
    for p in world.rows.glob("*.jsonl"):
        p.unlink()
    assert gate.main(["--rows", str(world.rows), "--episodes", str(world.episodes), "--sonnet", str(tmp_path / "nope")]) == 2


def test_the_open_set_is_the_three_models_in_models_yaml():
    models = load_models()
    assert gate.OPEN_MODELS == {models[b]["model"] for b in ("teacher_open_glm52", "teacher_open_qwen397b", "teacher_open_qwen27b")}
    assert gate.SHINGLE == 8 and gate.MIN_EQUAL_CHARS == 40 and gate.LENGTHS == (8, 10, 12, 16, 20)
