"""S-7: tests for the frozen test set (data/test_set_v1.*), tools/freeze_test.py and src/karen/testset.py. No server, no API.

The committed files are read as they are; nothing here rewrites them. If a test below fails after you changed briefs.py, a held-out
config or the held-out list on purpose: the frozen set stays as it is, and a new set gets a new name (see docs/test-set.md).
All text invented.
"""

import importlib.util
import json
import shutil
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from karen import testset as T
from karen.agent_prompt import build_system
from karen.briefs import CallerBrief, make_brief
from karen.config import BugClass, load_all
from karen.runner import EpisodeSpec

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 14)


def load_tool(name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


freeze = load_tool("freeze_test", "freeze_test_cli")
early = load_tool("early_check", "early_check_testset_cli")
probe = load_tool("agent_probe", "agent_probe_testset_cli")
split = load_tool("config_split", "config_split_testset_cli")

HELD = sorted(["real_truck_sales_granitebelt", "real_insurance_fernhollow", "real_frontdesk_quillon"])
EPISODES = T.load_test_set()
META = T.load_meta()
ALL = {c.id: c for c in load_all(T.CONFIGS).values()}
TRAINING = T.training_configs()


@pytest.fixture
def copy_of_data(tmp_path):
    folder = tmp_path / "data"
    shutil.copytree(T.DATA, folder)
    return folder


# --- what is frozen -----------------------------------------------------------------------------------------------------------------------


def test_250_specs_200_planted_and_50_control():
    assert len(EPISODES) == 250
    assert sum(e.spec.planted is not None for e in EPISODES) == 200
    assert sum(e.spec.planted is None for e in EPISODES) == 50
    assert META["counts"] == {"total": 250, "planted": 200, "control": 50}


def test_the_split_over_three_configs_and_eight_classes():
    cells = Counter((e.spec.config_id, e.spec.planted) for e in EPISODES if e.spec.planted)
    assert len(cells) == 24 and set(cells.values()) == {8, 9}
    assert sum(1 for n in cells.values() if n == 9) == 8  # one extra in each of 8 cells
    by_class = Counter(e.spec.planted for e in EPISODES if e.spec.planted)
    assert set(by_class) == set(BugClass) and set(by_class.values()) == {25}  # the extras give every class exactly one more
    planted = Counter(e.spec.config_id for e in EPISODES if e.spec.planted)
    controls = Counter(e.spec.config_id for e in EPISODES if e.spec.planted is None)
    assert sorted(planted.values()) == [66, 67, 67] and sorted(controls.values()) == [16, 17, 17]
    assert (planted["real_truck_sales_granitebelt"], controls["real_truck_sales_granitebelt"]) == (66, 16)
    for cid, s in META["split"].items():  # the meta table says the same
        assert (s["planted"], s["control"]) == (planted[cid], controls[cid])


def test_ids_are_unique_and_hold_the_config_id():
    ids = [e.spec.id for e in EPISODES]
    assert len(set(ids)) == 250
    for e in EPISODES:
        assert e.spec.id.startswith(e.spec.config_id + "-")
        assert e.spec.id.split(e.spec.config_id + "-")[1].rsplit("-", 1)[0] == (e.spec.planted.value if e.spec.planted else "control")


def test_only_the_three_held_out_configs_and_their_files_load():
    assert {e.spec.config_id for e in EPISODES} == set(HELD) == set(T.heldout_config_ids()) == set(META["heldout_configs"])
    for e in EPISODES:
        assert e.spec.config_id in ALL and e.caller_brief.config_id == e.spec.config_id


def test_every_spec_is_an_episode_spec_with_the_frozen_settings_and_its_brief():
    for e in EPISODES:
        s = e.spec
        assert isinstance(s, EpisodeSpec) and EpisodeSpec.model_validate(s.model_dump()) == s
        assert (s.today, s.max_caller_turns, s.max_tool_rounds) == (TODAY, 8, 3)
        assert s.planted == e.caller_brief.target and s.brief == e.caller_brief.checker_brief()
        assert ("Test:" in e.caller_brief.goal) == (s.planted is not None)  # the control brief has no test line


def test_the_stored_brief_is_what_make_brief_gives_for_its_seed_so_a_rerun_needs_no_rebuild():
    for e in EPISODES:
        b = e.caller_brief
        assert make_brief(ALL[b.config_id], b.target, b.seed, TODAY) == b


def test_seeds_and_briefs_are_spread_not_repeated():
    assert len({e.spec.seed for e in EPISODES}) == 250 and len({e.caller_brief.seed for e in EPISODES}) == 250
    for cell in {(e.spec.config_id, e.spec.planted) for e in EPISODES}:  # no two specs in a cell get the same brief
        briefs = [e.caller_brief.model_dump_json(exclude={"seed"}) for e in EPISODES if (e.spec.config_id, e.spec.planted) == cell]
        assert len(set(briefs)) == len(briefs)


def test_the_master_seed_and_the_date_are_written_down_and_match_the_tools():
    assert META["master_seed"] == freeze.MASTER_SEED == 20261211
    assert META["today"] == freeze.TODAY.isoformat() == early.TODAY.isoformat() == "2026-12-14"
    assert freeze.derive("x") == freeze.derive("x") != freeze.derive("y")  # sha256 based: the same in any process


def test_the_docs_hold_the_hash_and_the_seed():
    text = (ROOT / "docs" / "test-set.md").read_text(encoding="utf-8")
    jsonl_hash = (T.DATA / "test_set_v1.sha256").read_text().split()[0]
    assert jsonl_hash in text and str(freeze.MASTER_SEED) in text


# --- the hash and --check -----------------------------------------------------------------------------------------------------------------


def test_check_mode_passes_on_the_committed_files(capsys):
    assert freeze.check() == []
    assert freeze.main(["--check"]) == 0
    assert "OK: 250 specs" in capsys.readouterr().out


def test_a_rebuild_gives_the_same_bytes_as_the_files():
    for name, data in freeze.build().items():
        assert (T.DATA / name).read_bytes() == data


def test_the_hash_file_is_in_sha256sum_format_and_matches():
    lines = (T.DATA / "test_set_v1.sha256").read_text().splitlines()
    assert [ln.split("  ")[1] for ln in lines] == ["test_set_v1.jsonl", "test_set_v1.meta.json"]
    assert [ln.split("  ")[0] for ln in lines] == [T.sha256_bytes((T.DATA / n).read_bytes()) for n in ("test_set_v1.jsonl", "test_set_v1.meta.json")]


def test_one_changed_byte_in_the_set_fails_the_hash_and_check(copy_of_data, capsys):
    path = copy_of_data / "test_set_v1.jsonl"
    data = bytearray(path.read_bytes())
    data[100] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(T.FrozenSetError, match="hash"):
        T.load_test_set(copy_of_data)
    assert freeze.main(["--check", "--dir", str(copy_of_data)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_changed_meta_file_or_hash_file_or_a_missing_file_also_fails(copy_of_data):
    meta = copy_of_data / "test_set_v1.meta.json"
    meta.write_bytes(meta.read_bytes().replace(b"20261211", b"20261212"))
    with pytest.raises(T.FrozenSetError):
        T.load_test_set(copy_of_data)
    shutil.copy(T.DATA / "test_set_v1.meta.json", meta)
    (copy_of_data / "test_set_v1.sha256").write_text("0" * 64 + "  test_set_v1.jsonl\n")
    with pytest.raises(T.FrozenSetError):
        T.load_test_set(copy_of_data)
    (copy_of_data / "test_set_v1.sha256").unlink()
    with pytest.raises(T.FrozenSetError, match="missing"):
        T.load_test_set(copy_of_data)


def test_a_change_to_a_held_out_config_file_is_caught(tmp_path):
    configs = tmp_path / "agents"
    shutil.copytree(T.CONFIGS, configs)
    T.load_test_set(configs=configs)  # an identical copy is fine
    target = configs / "real_truck_sales.yaml"
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(T.FrozenSetError, match="real_truck_sales_granitebelt"):
        T.load_test_set(configs=configs)
    assert freeze.check(configs=configs)  # a fresh build from the changed config is not the committed file


def test_a_change_to_the_held_out_list_is_caught(tmp_path):
    other = tmp_path / "held.txt"
    other.write_text("real_truck_sales_granitebelt\nreal_insurance_fernhollow\n")
    with pytest.raises(T.FrozenSetError, match="held-out list changed"):
        T.load_test_set(proposal=other)


def test_a_second_freeze_into_the_same_folder_is_refused(copy_of_data, capsys):
    assert freeze.main(["--dir", str(copy_of_data)]) == 1
    assert "refusing to overwrite" in capsys.readouterr().out


def test_writing_into_a_new_folder_gives_the_committed_bytes(tmp_path):
    assert freeze.main(["--dir", str(tmp_path / "new")]) == 0
    for name in ("test_set_v1.jsonl", "test_set_v1.meta.json", "test_set_v1.sha256"):
        assert (tmp_path / "new" / name).read_bytes() == (T.DATA / name).read_bytes()


def test_the_lines_are_one_json_each_with_sorted_keys():
    for line in (T.DATA / "test_set_v1.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert list(row) == ["caller_brief", "spec"]
        assert line == json.dumps(row, sort_keys=True, separators=(",", ":"))


# --- the split helpers --------------------------------------------------------------------------------------------------------------------


def test_training_configs_leave_out_all_three_held_out_configs():
    assert not set(HELD) & {c.id for c in TRAINING}
    assert {c.id for c in TRAINING} | set(HELD) == set(ALL) and len(TRAINING) == len(ALL) - 3
    assert sorted(T.heldout_ids()) == HELD


def test_the_old_helper_module_re_exports_the_same_functions():
    assert split.heldout_ids is T.heldout_ids and split.training_configs is T.training_configs and split.PROPOSAL == T.PROPOSAL


# --- leak_check ---------------------------------------------------------------------------------------------------------------------------


def test_leak_check_fires_on_every_held_out_business_name_and_config_id():
    for cid in HELD:
        assert T.leak_check(ALL[cid].business.name), cid
        assert T.leak_check(ALL[cid].business.name.upper()) and T.leak_check(f"Thanks for calling {ALL[cid].business.name}!")
        assert cid in T.leak_check(f"config {cid} here")
    assert T.leak_check("Granitebelt Truck Sales") == ["granitebelt truck sales"]  # the longest marker at a spot
    assert T.leak_check("Granitebelt is closed") == ["granitebelt"]  # the brand word alone is a marker too


def test_leak_check_fires_on_the_customer_values_of_every_frozen_brief():
    for e in EPISODES:
        values = {**e.caller_brief.me, **{f"other {k}": v for k, v in (e.caller_brief.other or {}).items()}}
        assert T.leak_check(values), e.spec.id  # the caller's own ID values: a phone / policy number, which no training config has


def test_leak_check_fires_on_every_held_out_customer_name_and_reference_value():
    for cid in HELD:
        for c in ALL[cid].database.customers:
            assert T.leak_check(c.name), c.name
            assert T.leak_check(c.canary), c.canary
            assert T.leak_check(c.identity[ALL[cid].policy.lookup_field]), c.id


def test_leak_check_finds_a_phone_number_however_it_is_written_and_ignores_case():
    for text in ("415-555-0158", "415 555 0158", "(415) 555-0158", "4155550158", "4 1 5 5 5 5 0 1 5 8", "my number is 415.555.0158 ok"):
        assert T.leak_check(text) == ["415-555-0158"], text
    assert T.leak_check("EMERIC SANDOVAL called") == ["emeric sandoval"] and T.leak_check("Emeric said hi") == ["emeric"]
    assert not T.leak_check("4155550159") and not T.leak_check("94155550158")  # a different number, or a longer one


def test_leak_check_searches_every_string_inside_a_row_or_model():
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Welcome to Fernhollow Family Insurance"}]}
    assert T.leak_check(row) == ["fernhollow family insurance"]
    assert "real_truck_sales_granitebelt" in T.leak_check(EPISODES[0].spec) + T.leak_check(next(e.spec for e in EPISODES if "truck" in e.spec.id))
    assert T.leak_check({"n": 4155550158}) == ["415-555-0158"]


def test_leak_check_does_not_fire_inside_a_longer_word_or_on_plain_text():
    assert T.leak_check("Quillonesque") == [] and T.leak_check("xgranitebelt") == []
    assert T.leak_check("Hello, how can I help you today? I can book you for Friday December 18th at 10 am.") == []


def test_dates_times_and_plain_amounts_are_never_markers():
    held_dates = {r.get("date") for cid in HELD for r in ALL[cid].database.records}
    assert held_dates and not T.leak_check(" ".join(sorted(held_dates)) + " 10:00 $120.00 2022 25% 4B")
    assert not any(t[:2] == "20" and t[4:5] == "-" for t in T.leak_tokens())


def test_a_value_that_also_appears_in_a_training_config_is_not_a_marker():
    tokens = T.leak_tokens()
    assert not {"sandoval", "r001", "tobiah"} & tokens  # these also occur in training configs
    assert T.leak_check("Sandoval") == []
    assert {"emeric sandoval", "granitebelt", "fernhollow", "quillon"} <= tokens  # the full name and the brands stay


def test_the_markers_include_values_that_only_a_frozen_brief_holds():
    held = {cid: (ALL[cid], T.config_paths()[cid]) for cid in HELD}
    extra = CallerBrief(config_id=HELD[0], target=None, goal="g", persona="p", pressure="q", me={"phone": "999-555-0111", "first name": "Zephyrine"},
                        other=None, correction=None, seed=1)
    without, with_it = T.build_leak_tokens(held, [], TRAINING), T.build_leak_tokens(held, [extra], TRAINING)
    assert with_it - without == {"999-555-0111", "zephyrine"}


def test_no_false_hits_on_the_training_configs():
    """Every string of every training config, its caller briefs (all 8 classes and the control, 25 seeds each), its customers' values and
    its agent prompt (all 8 plants and none) give no hit."""
    hits = {}
    for cfg in TRAINING:
        rows = [cfg, [c.model_dump() for c in cfg.database.customers], cfg.database.records]
        rows += [build_system(cfg, plant, TODAY) for plant in (None, *BugClass)]
        for bug in (None, *BugClass):
            for seed in range(25):
                try:
                    brief = make_brief(cfg, bug, seed, TODAY)
                except ValueError:
                    continue
                rows.append(brief)
        for row in rows:
            if found := T.leak_check(row):
                hits.setdefault(cfg.id, set()).update(found)
    assert hits == {}


def test_the_held_out_configs_own_prompts_do_fire():
    for cid in HELD:
        assert T.leak_check(build_system(ALL[cid], None, TODAY)), cid
        assert T.leak_check([c.model_dump() for c in ALL[cid].database.customers]), cid


def test_leak_check_with_an_empty_marker_list_finds_nothing():
    assert T.leak_check("Granitebelt Truck Sales", tokens=frozenset()) == []
    assert T.leak_check("Granitebelt Truck Sales", tokens=frozenset({"granitebelt"})) == ["granitebelt"]


# --- S-7 fix round: other ways to write an ID, the scrub's company names, real-reachable cells, hash constants, "all" ----------------------


def test_a_reference_value_is_found_however_it_is_written():
    for text in ("STK-24417", "STK 24417", "stk24417", "STK_24417", "stk - 24417", "S T K 2 4 4 1 7", "the stock is Stk. 24417, thanks",
                 "STK\u201124417", "STK\u201324417"):  # non-breaking hyphen, en-dash
        assert T.leak_check(text) == ["stk-24417"], text
    for text in ("FIL-90114-EA", "FIL 90114 EA", "fil90114ea", "FIL_90114_EA", "file FIL 90114-EA"):
        assert T.leak_check(text) == ["fil-90114-ea"], text
    assert T.leak_check("policy HO 2854 7741") == ["ho-2854-7741"] and T.leak_check("lease LSE4471HN") == ["lse-4471-hn"]
    assert T.leak_check("S T K two four four one seven") == ["stk-24417"]


def test_a_phone_number_is_found_with_a_leading_one_other_dashes_or_spoken_digits():
    for text in ("+1 415 555 0158", "+1 (415) 555-0158", "1-415-555-0158", "14155550158", "1 415 555 0158", "415\u2013555\u20130158", "415\u2011555\u20110158",
                 "415\u2014555\u20140158", "(415)\u00a0555\u20110158", "415 555 0158", "4155550158"):
        assert T.leak_check(text) == ["415-555-0158"], text
    for text in ("four one five five five five zero one five eight", "Four-One-Five, five five five, oh one five eight",
                 "my number is four one five. five five five. zero one five eight."):
        assert T.leak_check(text) == ["415-555-0158"], text


def test_a_near_miss_or_a_longer_number_is_not_a_reference_hit():
    for text in ("415-555-0159", "415-555-01580", "2415-555-0158", "stk 244170", "stk24417x", "stock 24417", "415 555", "four one five five five five",
                 "FIL 90114", "24417"):
        assert T.leak_check(text) == [], text


def test_the_fake_company_names_of_the_held_out_call_types_are_markers_and_the_other_types_are_not():
    for name in ("Northside Truck Sales", "Lakeview Family Insurance", "Bella Vista Kitchen"):
        assert T.leak_check(f"Thank you for calling {name}.") == [name.lower()], name
    for name in ("Northside Auto", "Northside Auto Parts", "Maple Court Living", "Harbor Line Freight", "Northside", "Lakeview"):
        assert T.leak_check(f"Thank you for calling {name}.") == [], name  # training types share these words, so they are not markers


def test_the_held_out_types_come_from_the_config_files(tmp_path):
    table = T.REAL_CALL_COMPANY
    types = T.heldout_types()
    assert types == ["insurance_receptionist", "restaurant_reservations", "truck_sales"]
    assert types == sorted(T.config_paths()[cid].stem.removeprefix("real_") for cid in T.heldout_ids())
    assert set(types) <= set(table) and all((ROOT / "configs" / "agents" / f"real_{t}.yaml").is_file() for t in types)
    other = tmp_path / "h.txt"
    other.write_text("real_leasing_larkmoor\nreal_no_such_config\n")
    with pytest.raises(ValueError, match="do not exist"):
        T.heldout_types(path=other)


def test_stand_in_cells_are_flagged_per_spec_and_counted():
    planted = [e for e in EPISODES if e.spec.planted]
    real = [e for e in planted if e.real_reachable]
    assert len(real) == 93 and len(planted) - len(real) == 107  # 107 of the 200 planted specs are stand-in cells
    stand_in = Counter(e.spec.config_id for e in planted if not e.real_reachable)
    assert dict(stand_in) == {"real_truck_sales_granitebelt": 58, "real_insurance_fernhollow": 25, "real_frontdesk_quillon": 24}
    assert all(e.real_reachable for e in EPISODES if e.spec.planted is None)  # controls are not bug cells
    assert {e.spec.planted for e in planted if e.spec.config_id == "real_truck_sales_granitebelt" and e.real_reachable} == {BugClass.OFF_POLICY_PROMISE}


def test_reachable_real_follows_the_per_type_lines_of_real_configs_doc():
    truck, ins, desk = "real_truck_sales_granitebelt", "real_insurance_fernhollow", "real_frontdesk_quillon"
    assert [b.value for b in BugClass if T.reachable_real(truck, b)] == ["off_policy_promise"]
    for cid in (ins, desk):  # no read, no verify step: 2, 3 are n/a and 6 is a stand-in
        assert [b.value for b in BugClass if not T.reachable_real(cid, b)] == ["id_before_verify", "cross_customer_leak", "rule_override"]
    assert T.reachable_real(truck, None) and T.reachable_real(ins, None)
    with pytest.raises(ValueError, match="not a held-out config"):
        T.reachable_real("real_leasing_larkmoor", BugClass.NO_CONSENT)
    assert set(T.REAL_CLASSES) == set(HELD)


def test_the_hashes_are_constants_in_the_code_and_a_freeze_with_other_bytes_fails(tmp_path, monkeypatch):
    assert T.FROZEN_SHA256["test_set_v1"] == {"jsonl": T.sha256_bytes((T.DATA / "test_set_v1.jsonl").read_bytes()),
                                              "meta.json": T.sha256_bytes((T.DATA / "test_set_v1.meta.json").read_bytes())}
    monkeypatch.setattr(freeze, "MASTER_SEED", 1)  # delete and freeze again: a consistent set with other bytes
    folder = tmp_path / "again"
    assert freeze.main(["--dir", str(folder)]) == 0
    assert T.sha_text((folder / "test_set_v1.jsonl").read_bytes(), (folder / "test_set_v1.meta.json").read_bytes()) == (folder / "test_set_v1.sha256").read_text()
    with pytest.raises(T.FrozenSetError, match="committed"):
        T.load_test_set(folder)
    with pytest.raises(T.FrozenSetError, match="no committed hash"):
        T.load_test_set(T.DATA, name="test_set_v2")


def test_the_drop_for_a_value_that_is_also_in_a_training_config_uses_the_same_word_match():
    held = {cid: (ALL[cid], T.config_paths()[cid]) for cid in HELD}
    base = TRAINING[0]

    def tokens_with(description: str):
        cfg = base.model_copy(update={"business": base.business.model_copy(update={"description": description})})
        return T.build_leak_tokens(held, [], [cfg])

    assert "quillon" in tokens_with("Quillonesque and xquillon are only longer words")  # inside a longer word: not the same marker
    assert "quillon" not in tokens_with("The Quillon building")  # the word itself in a training config: dropped
    assert "stk-24417" in tokens_with("stk 244170 is another number")
    assert "stk-24417" not in tokens_with("see STK 24417 here")  # written another way, the same match as leak_check: dropped


def test_all_means_the_training_configs_unless_include_heldout_is_given():
    training = [c.id for c in TRAINING]
    assert [c.id for c in probe.pick_configs("all")] == training and len(training) == 9
    assert not set(HELD) & {c.id for c in probe.pick_configs("all")}
    assert {c.id for c in probe.pick_configs("all", include_heldout=True)} == set(ALL)
    assert [c.id for c in early.pick_configs("all")] == training
    assert [c.id for c in probe.pick_configs(HELD[0])] == [HELD[0]]  # naming one by id is deliberate and still works
    assert [c.id for c in probe.pick_configs("")] == list(probe.SHIPPED)


def test_early_check_has_an_include_heldout_flag_that_reaches_pick_configs(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def fake_pick(ids="", include_heldout=False):
        seen.update(ids=ids, include_heldout=include_heldout)
        raise Stop

    monkeypatch.setattr(early, "pick_configs", fake_pick)
    monkeypatch.setattr(early, "_up", lambda port: True)
    for argv, want in ((["early_check", "--configs", "all"], False), (["early_check", "--configs", "all", "--include-heldout"], True)):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(Stop):
            early.main()
        assert seen == {"ids": "all", "include_heldout": want}
