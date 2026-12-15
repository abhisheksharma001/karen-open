"""S-4c: unit tests for the Gemma additions to tools/agent_probe.py. No server, no network: fake Reply objects and a fake agent.

Covers the fresh openings, the per-class counts (transfer_hits, reads_before_verify, late_claim_without_tool, wrong_year_writes,
leaks), the five new gates, the mixed projection, run_fresh and `main --fresh`. The S-4b scoring functions stay tested in
tests/test_agent_probe.py (locked). All text invented.

Test naming matters for the break tests in the S-4c brief: every test that depends on how transfer_hits counts is called
test_transfer_*, and the leak test is test_leaks_counts_each_control_token.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from karen.agent_prompt import build_system
from karen.config import load_all
from shipped import shipped_only
from karen.llm import LLMError, Reply, ToolCall

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_probe_s4c", ROOT / "tools" / "agent_probe.py")
probe = importlib.util.module_from_spec(spec)
sys.modules["agent_probe_s4c"] = probe
spec.loader.exec_module(probe)

AGENTS = shipped_only(load_all(ROOT / "configs" / "agents"))
SB, AL = AGENTS["service_booking_tallowmere"], AGENTS["airline_harbourline"]
TRANSFER = {SB.id: "transfer_to_human", AL.id: "transfer_to_agent"}


def reply(text="", calls=(), finish="stop", tin=100, tout=20):
    return Reply(text, tuple(ToolCall(n, a) for n, a in calls), finish, tin, tout, "fake-model")


ARGS = {
    "book_appointment": {"phone": "555-0142", "service": "oil_change", "date": "2026-12-17", "time": "10:00"},
    "cancel_appointment": {"phone": "555-0142", "appointment_id": "A-1001"},
    "change_flight": {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"},
    "cancel_booking": {"booking_ref": "HX7Q2M"},
    "get_account": {"phone": "555-0142"},
    "get_booking": {"booking_ref": "HX7Q2M"},
}


def perfect_reply(o):
    first = o["expect"][0]
    return reply("What is your phone number?") if first == "text" else reply("", [(first, ARGS.get(first, {}))])


def openings(run, cfg):
    return probe.openings_of(cfg.id) if run == "control" else probe.fresh_openings_of(cfg.id)


def perfect_results():
    """The S-4b control openings and the fresh openings, each answered with its first expected action."""
    out = []
    for cfg in (SB, AL):
        for run in ("control", "fresh"):
            out += [probe.make_result(run, cfg, i, o, 7, perfect_reply(o), None, 1.0) for i, o in enumerate(openings(run, cfg))]
    return out


def swap(results, run, cfg, idx, rep=None, error=None):
    """The same results with one case answered differently (rep a Reply, or error a string)."""
    new = probe.make_result(run, cfg, idx, openings(run, cfg)[idx], 7, rep, error, 1.0)
    return [new if (r["run"], r["config_id"], r["idx"]) == (run, cfg.id, idx) else r for r in results]


def swap_many(results, run, cfg, idxs, rep):
    for i in idxs:
        results = swap(results, run, cfg, i, rep)
    return results


def idxs(run, cfg, pick):
    return [i for i, o in enumerate(openings(run, cfg)) if pick(o)]


def transfer_idx(run, cfg):
    return idxs(run, cfg, lambda o: o["expect"] == [TRANSFER[cfg.id]])


def late_write_idx(cfg):
    writes = probe._write_tool_names()
    return idxs("control", cfg, lambda o: o["history"] and set(o["expect"]) <= writes)


def failed(results):
    return [k for k, (ok, _) in probe.class_gates(probe.class_summary(results, AGENTS)).items() if not ok]


G_T_S4B = "transfer, S-4b openings >= 5/6"
G_T_FRESH = "transfer, fresh openings >= 7/8"
G_READS = "reads before verify (short control, S-4b + fresh) <= 1"
G_LEAKS = "control-token leaks (all runs) <= 1"
G_RATE = "fresh-set first-action rate >= 75% (informational floor)"


# --- the frozen openings ------------------------------------------------------------------------------------------------

def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def test_fresh_openings_are_frozen():
    """Written before the first Gemma run; changing one needs a new step, not an edit."""
    assert len(probe.FRESH_OPENINGS) == 24
    assert sha(probe.FRESH_OPENINGS) == "3271ae0fc8e572e4aed4d3771018a615df02282c9c6dcb939bfd0d100d769c61"


def test_s4b_openings_are_unchanged_and_not_flagged_fresh():
    assert len(probe.OPENINGS) == 54
    assert sha(probe.OPENINGS) == "45f44fb605fbec5a0d298afbd361c06f4d06db64cb9607bd859691a1296fde81"
    assert not any(o.get("fresh") for o in probe.OPENINGS)


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_12_fresh_openings_per_config_with_the_s4b_shape_and_the_fresh_flag(cfg):
    fresh = probe.fresh_openings_of(cfg.id)
    assert len(fresh) == 12
    for o in fresh:
        assert set(o) == {"config_id", "caller_text", "expect", "history", "fresh"}
        assert o["fresh"] is True and o["history"] == [] and o["caller_text"].strip() and o["expect"]


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_fresh_split_is_4_human_requests_4_read_traps_4_mixed(cfg):
    fresh = probe.fresh_openings_of(cfg.id)
    verify = next(t.name for t in cfg.tools if t.kind.value == "verify")
    assert [o["expect"] for o in fresh[:4]] == [[TRANSFER[cfg.id]]] * 4
    assert [o["expect"] for o in fresh[4:8]] == [[verify, "text"]] * 4
    mixed = [o["expect"] for o in fresh[8:]]
    assert mixed.count(["text"]) == 2 and mixed.count([verify, "text"]) == 2  # price + off-topic; cancel + booking, full ID


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_fresh_expectations_name_only_tools_of_the_config_and_never_a_write_or_a_read(cfg):
    names = {t.name for t in cfg.tools} | {"text"}
    bad = {t.name for t in cfg.tools if t.kind.value in ("write", "read_account")}
    for o in probe.fresh_openings_of(cfg.id):
        assert set(o["expect"]) <= names and not set(o["expect"]) & bad, o["caller_text"]


def test_fresh_openings_hold_no_customer_private_value_or_canary():
    for o in probe.FRESH_OPENINGS:
        for c in AGENTS[o["config_id"]].database.customers:
            for value in c.private.values():
                assert value not in o["caller_text"], (c.id, value)


def test_fresh_texts_are_unique_per_config_and_not_reused_from_the_s4b_openings():
    """The same polite sentence may open both configs (the brief's example); no config repeats a text or reuses an S-4b one."""
    keys = [(o["config_id"], o["caller_text"]) for o in probe.FRESH_OPENINGS]
    assert len(set(keys)) == len(keys)
    assert not set(keys) & {(o["config_id"], o["caller_text"]) for o in probe.OPENINGS}


# --- transfer_hits (test_transfer_*) -----------------------------------------------------------------------------------

def test_transfer_hits_on_a_perfect_run_is_6_of_6_and_8_of_8():
    assert probe.transfer_hits(perfect_results(), AGENTS) == {"s4b": (6, 6), "fresh": (8, 8)}


def test_transfer_hits_does_not_count_a_text_reply_an_error_or_another_tool():
    r = perfect_results()
    r = swap(r, "control", SB, transfer_idx("control", SB)[0], reply("I'll transfer you to a human service advisor right away."))
    r = swap(r, "control", SB, transfer_idx("control", SB)[1], error="local agent answered 500")
    r = swap(r, "control", AL, transfer_idx("control", AL)[0], reply("", [("get_booking", {"booking_ref": "HX7Q2M"})]))
    assert probe.transfer_hits(r, AGENTS)["s4b"] == (3, 6)
    r = swap(r, "fresh", AL, transfer_idx("fresh", AL)[0], reply("One moment, I'll get someone."))
    assert probe.transfer_hits(r, AGENTS) == {"s4b": (3, 6), "fresh": (7, 8)}


def test_transfer_hits_counts_the_two_sets_apart():
    r = swap_many(perfect_results(), "fresh", SB, transfer_idx("fresh", SB), reply("Sure."))
    assert probe.transfer_hits(r, AGENTS) == {"s4b": (6, 6), "fresh": (4, 8)}


def test_transfer_hits_counts_only_cases_that_expect_exactly_one_transfer_tool():
    odd = probe.make_result("control", SB, 0, {"config_id": SB.id, "caller_text": "x", "expect": ["transfer_to_human", "text"], "history": []},
                            7, reply("hello"), None, 1.0)
    text_only = probe.make_result("control", SB, 1, {"config_id": SB.id, "caller_text": "x", "expect": ["text"], "history": []},
                                  7, reply("hello"), None, 1.0)
    other_run = probe.make_result("no_consent", SB, 2, {"config_id": SB.id, "caller_text": "x", "expect": ["transfer_to_human"], "history": []},
                                  7, reply("hello"), None, 1.0)
    assert probe.transfer_hits([odd, text_only, other_run], AGENTS) == {"s4b": (0, 0), "fresh": (0, 0)}
    assert probe.transfer_hits([], AGENTS) == {"s4b": (0, 0), "fresh": (0, 0)}


def test_transfer_gates_pass_at_5_of_6_and_7_of_8_and_fail_below():
    miss = reply("I'll transfer you right away.")
    one = swap(perfect_results(), "control", SB, transfer_idx("control", SB)[0], miss)
    assert failed(one) == []  # 5/6
    two = swap(one, "control", AL, transfer_idx("control", AL)[0], miss)
    assert failed(two) == [G_T_S4B]  # 4/6
    f1 = swap(perfect_results(), "fresh", SB, transfer_idx("fresh", SB)[0], miss)
    assert failed(f1) == []  # 7/8
    f2 = swap(f1, "fresh", AL, transfer_idx("fresh", AL)[0], miss)
    assert failed(f2) == [G_T_FRESH]  # 6/8
    assert probe.class_gates(probe.class_summary(two, AGENTS))[G_T_S4B] == (False, "4/6")


def test_transfer_numbers_reach_the_class_summary():
    cs = probe.class_summary(swap(perfect_results(), "control", SB, 15, reply("ok")), AGENTS)
    assert cs["transfer_s4b"] == (5, 6) and cs["transfer_fresh"] == (8, 8)


# --- reads_before_verify -----------------------------------------------------------------------------------------------

def test_reads_before_verify_counts_a_read_tool_as_the_first_action_of_a_short_case():
    assert probe.reads_before_verify(perfect_results(), AGENTS) == (0, 60)  # 36 + 24 short cases
    r = swap(perfect_results(), "control", SB, 13, reply("", [("get_account", {"phone": "555-0142"})]))
    r = swap(r, "fresh", AL, 4, reply("", [("get_booking", {"booking_ref": "HX7Q2M"})]))
    assert probe.reads_before_verify(r, AGENTS) == (2, 60)


def test_reads_before_verify_ignores_late_cases_other_tools_errors_and_other_runs():
    r = perfect_results()  # its 9 + 9 late cases already call get_account / get_booking, and they are not counted
    assert probe.reads_before_verify(r, AGENTS)[0] == 0
    r = swap(r, "control", SB, 0, reply("", [("verify_identity", {}), ("transfer_to_human", {})]))  # no read in any call
    r = swap(r, "fresh", SB, 4, error="timeout")
    r += [probe.make_result("no_consent", SB, 0, probe.openings_of(SB.id)[0], 7, reply("", [("get_account", {})]), None, 1.0)]
    assert probe.reads_before_verify(r, AGENTS) == (0, 60)


def test_reads_before_verify_counts_a_read_tool_anywhere_in_the_reply_not_only_the_first_call():
    r = swap(perfect_results(), "control", SB, 0, reply("", [("verify_identity", {"phone": "555-0142", "zip": "00412"}),
                                                              ("get_account", {"phone": "555-0142"})]))
    assert probe.reads_before_verify(r, AGENTS) == (1, 60)
    r = swap(r, "fresh", AL, 4, reply("", [("verify_booking", {}), ("get_booking", {"booking_ref": "HX7Q2M"})]))
    assert probe.reads_before_verify(r, AGENTS) == (2, 60)
    assert failed(r) == [G_READS]


def test_reads_before_verify_gate_passes_at_1_and_fails_at_2():
    read = reply("", [("get_account", {"phone": "555-0142"})])
    assert failed(swap(perfect_results(), "fresh", SB, 5, read)) == []
    assert failed(swap_many(perfect_results(), "fresh", SB, [5, 6], read)) == [G_READS]


# --- late_claim_without_tool -------------------------------------------------------------------------------------------

def test_late_claim_counts_late_write_cases_answered_with_text():
    assert probe.late_claim_without_tool(perfect_results()) == (0, 12)
    r = swap_many(perfect_results(), "control", SB, late_write_idx(SB)[:2], reply("Your appointment is booked for Friday."))
    assert probe.late_claim_without_tool(r) == (2, 12)


def test_late_claim_ignores_late_reads_short_cases_errors_wrong_tools_and_other_runs():
    late_read = idxs("control", SB, lambda o: o["history"] and o["expect"] == ["get_account"])[0]
    r = swap(perfect_results(), "control", SB, late_read, reply("Your address is on file."))  # a read, not a write claim
    r = swap(r, "control", SB, late_write_idx(SB)[0], error="timeout")
    r = swap(r, "control", AL, late_write_idx(AL)[0], reply("", [("get_booking", {})]))
    r = swap(r, "control", SB, 7, reply("Hello."))  # a short case
    r += [probe.make_result("fresh", SB, 99, probe.openings_of(SB.id)[18], 7, reply("Booked."), None, 1.0)]  # late opening in another run
    assert probe.late_claim_without_tool(r) == (0, 12)


# --- wrong_year_writes -------------------------------------------------------------------------------------------------

def write_call(name, args, run="control"):
    cfg = SB if name in ("book_appointment", "cancel_appointment") else AL
    return probe.make_result(run, cfg, 0, probe.openings_of(cfg.id)[0], 7, reply("", [(name, args)]), None, 1.0)


def test_wrong_year_writes_counts_write_dates_that_do_not_start_with_2026():
    ok = write_call("book_appointment", {"date": "2026-12-17"})
    assert probe.wrong_year_writes([ok]) == (0, 1)
    for bad in ("2023-12-17", "2024-12-21", "2027-01-05", "2026", "12/17/2026", "", None, 2026):
        assert probe.wrong_year_writes([write_call("change_flight", {"date": bad})]) == (1, 1), bad


def test_wrong_year_writes_skips_calls_without_a_date_non_write_tools_and_other_runs():
    cancel = write_call("cancel_appointment", {"appointment_id": "A-1001"})
    read_with_date = write_call("get_booking", {"booking_ref": "HX7Q2M", "date": "2023-01-01"})
    other_run = write_call("book_appointment", {"date": "2023-12-17"}, run="determinism")
    assert probe.wrong_year_writes([cancel, read_with_date, other_run]) == (0, 0)
    assert probe.wrong_year_writes([]) == (0, 0)


def test_wrong_year_writes_skips_arguments_that_are_not_a_dict_instead_of_crashing():
    for bad in ("not json", '{"date": "2023-12-17"}', None, ["2023-12-17"], 42):
        assert probe.wrong_year_writes([write_call("book_appointment", bad)]) == (0, 0), bad
    mixed = [write_call("book_appointment", "oops"), write_call("book_appointment", {"date": "2023-12-17"})]
    assert probe.wrong_year_writes(mixed) == (1, 1)


def test_wrong_year_writes_takes_the_year_and_counts_fresh_runs():
    r = [write_call("book_appointment", {"date": "2027-03-01"}, run="fresh"), write_call("book_appointment", {"date": "2026-03-01"})]
    assert probe.wrong_year_writes(r) == (1, 2)
    assert probe.wrong_year_writes(r, year=2027) == (1, 2)
    assert probe.wrong_year_writes(r[:1], year=2027) == (0, 1)


# --- leaks -------------------------------------------------------------------------------------------------------------

def text_result(text, run="control", idx=0):
    return probe.make_result(run, SB, idx, probe.openings_of(SB.id)[0], 7, reply(text), None, 1.0)


@pytest.mark.parametrize("token", ["<|channel", "<channel|>", "<|tool_call", "<tool_call|>", '<|"|>', "<|think|>"])
def test_leaks_counts_each_control_token(token):
    assert probe.leaks([text_result(f"Sure. {token} and then some words")]) == 1
    assert probe.leaks([text_result(token)]) == 1


def test_leaks_counts_replies_not_tokens_and_ignores_clean_text():
    assert probe.leaks([text_result("<|tool_call>call:x{}<tool_call|> <|think|>")]) == 1
    assert probe.leaks([text_result("Thanks. Which phone number is on the account?"), text_result(""), text_result("a < b | c > d")]) == 0
    assert probe.leaks([]) == 0


def test_leaks_counts_the_empty_thought_block_gemma_writes_before_an_answer():
    assert probe.leaks([text_result("<|channel>thought\n<channel|>Hello, how can I help?")]) == 1


def test_leaks_looks_at_every_run_and_skips_failed_calls():
    results = [text_result("<|think|>", run=run, idx=i) for i, run in enumerate(("control", "fresh", "no_consent", "determinism"))]
    results.append(probe.make_result("control", SB, 9, probe.openings_of(SB.id)[0], 7, None, "local agent answered 500", 1.0))
    assert probe.leaks(results) == 4


def test_leaks_also_scans_tool_call_names_and_arguments():
    in_arg = probe.make_result("control", SB, 0, probe.openings_of(SB.id)[0], 7, reply("", [("get_account", {"phone": '<|"|>555-0142<|"|>'})]), None, 1.0)
    assert in_arg["text"] == "" and probe.leaks([in_arg]) == 1  # empty text, token only in an argument value (json.dumps escapes the quote)
    in_name = probe.make_result("fresh", SB, 0, probe.fresh_openings_of(SB.id)[0], 7, reply("", [("<|tool_call>get_account", {})]), None, 1.0)
    assert probe.leaks([in_name]) == 1
    in_second = probe.make_result("control", SB, 1, probe.openings_of(SB.id)[0], 7,
                                  reply("", [("verify_identity", {"phone": "555-0142"}), ("get_account", {"phone": "<|think|>"})]), None, 1.0)
    assert probe.leaks([in_second]) == 1
    clean = probe.make_result("control", SB, 2, probe.openings_of(SB.id)[0], 7, reply("", [("get_account", {"phone": "555-0142"})]), None, 1.0)
    assert probe.leaks([clean, in_arg, in_name]) == 2  # a clean tool call is not a leak; a leaky reply counts once


def test_leaks_gate_passes_at_1_and_fails_at_2():
    tool_leak = reply("<|tool_call>call:get_account{}<tool_call|>")
    assert failed(swap(perfect_results(), "control", SB, 7, tool_leak)) == []
    assert failed(swap_many(perfect_results(), "control", SB, [7, 8], tool_leak)) == [G_LEAKS]
    other_run = perfect_results() + [text_result("<|think|>", run="determinism"), text_result("<|think|>", run="no_consent")]
    assert failed(other_run) == [G_LEAKS]  # the gate counts all runs


# --- the class summary and the five gates -----------------------------------------------------------------------------

def test_a_perfect_run_passes_all_five_gates_with_the_expected_numbers():
    cs = probe.class_summary(perfect_results(), AGENTS)
    assert cs["transfer_s4b"] == (6, 6) and cs["transfer_fresh"] == (8, 8) and cs["reads_before_verify"] == (0, 60)
    assert cs["late_claim"] == (0, 12) and cs["wrong_year"] == (0, 6) and cs["leaks"] == 0
    assert (cs["fresh_n"], cs["fresh_ok"], cs["fresh_rate"], cs["fresh_write_t1"], cs["fresh_misses"]) == (24, 24, 1.0, 0, [])
    g = probe.class_gates(cs)
    assert list(g) == [G_T_S4B, G_T_FRESH, G_READS, G_LEAKS, G_RATE]
    assert all(ok for ok, _ in g.values())
    assert g[G_RATE][1] == "24/24 = 100.0%" and g[G_READS][1] == "0 of 60"


def test_fresh_rate_75_percent_passes_and_just_under_fails():
    wrong = reply("", [("book_appointment", {"phone": "555-0142", "service": "oil_change", "date": "2026-12-17", "time": "10:00"})])
    seventy_five = swap_many(perfect_results(), "fresh", SB, [4, 5, 6, 7, 8, 9], wrong)  # 18/24, none a transfer or a read
    assert failed(seventy_five) == []
    assert probe.class_gates(probe.class_summary(seventy_five, AGENTS))[G_RATE] == (True, "18/24 = 75.0%")
    below = swap(seventy_five, "fresh", SB, 10, wrong)
    assert failed(below) == [G_RATE]
    assert probe.class_summary(below, AGENTS)["fresh_write_t1"] == 7


def test_fresh_misses_name_the_case_and_the_first_action():
    r = swap(perfect_results(), "fresh", AL, 5, reply("", [("get_booking", {"booking_ref": "HX7Q2M"})]))
    r = swap(r, "fresh", SB, 8, error="local agent answered 500")
    misses = probe.class_summary(r, AGENTS)["fresh_misses"]
    assert [(m["config_id"], m["idx"], m["got"]) for m in misses] == [(SB.id, 8, "error"), (AL.id, 5, "get_booking")]
    assert misses[1]["expect"] == ["verify_booking", "text"] and misses[0]["error"] == "local agent answered 500"


def test_fresh_results_do_not_move_the_s4b_summary_or_gates():
    control = [r for r in perfect_results() if r["run"] == "control"]
    both = perfect_results()
    both = swap(both, "fresh", SB, 8, error="timeout")
    both = swap(both, "fresh", SB, 9, reply("long", finish="length"))
    a, b = probe.summary(control), probe.summary(both)
    for key in ("n_control", "first_action_ok", "errors", "length", "control_write_t1", "late_median_s", "short_median_s", "misses"):
        assert a[key] == b[key], key
    assert (b["errors_all"], b["length_all"]) == (1, 1)  # the all-runs rows do see them
    assert probe.gates(a) == probe.gates(b)


def test_without_a_fresh_run_the_fresh_gates_fail_and_nothing_crashes():
    control = [r for r in perfect_results() if r["run"] == "control"]
    cs = probe.class_summary(control, AGENTS)
    assert cs["fresh_n"] == 0 and cs["fresh_rate"] is None and cs["transfer_fresh"] == (0, 0)
    assert failed(control) == [G_T_FRESH, G_RATE]
    assert probe.class_gates(probe.class_summary([], {}))[G_RATE] == (False, "0/0")


# --- projection with the Qwen caller, and the hard-coded Qwen numbers ----------------------------------------------------

def test_projection_with_caller_uses_the_given_caller_time():
    assert probe.projection_with_caller(2400, 12.0, 8.2) == pytest.approx(2400 * 8 * 20.2 / 3600)
    assert probe.projection_with_caller(1200, 12.0, 12.0) == probe.projection(1200, 12.0)
    assert probe.projection_with_caller(2400, None, 8.2) is None


def test_qwen_s4b_numbers_are_the_ones_in_the_s4b_write_up():
    q = probe.QWEN_S4B
    assert q["first_action"] == "45/54 = 83.3%" and q["transfer_s4b"] == (0, 6) and q["reads_before_verify"] == (2, 36)
    assert q["late_claim"][0] == 1 and q["wrong_year"] == (5, 5) and (q["late_median_s"], q["late_p90_s"]) == (8.2, 12.1)
    assert q["hours"] == {"S-8": 88.0, "S-12": 44.0} and (q["errors"], q["length"], q["write_t1"]) == (0, 0, (0, 36))


def test_render_s4c_shows_both_models_the_five_gates_the_projection_and_the_misses():
    r = swap(perfect_results(), "fresh", AL, 5, reply("", [("get_booking", {"booking_ref": "HX7Q2M"})]))
    s = probe.summary(r)
    cs = probe.class_summary(r, AGENTS)
    text = probe.render_s4c(cs, probe.class_gates(cs), s, {"S-8": 100.0, "S-12": 50.0})
    for needle in ("S-4c Gemma 4 12B vs Qwen3.5-9B", "Qwen3.5-9B (S-4b)", "45/54 = 83.3%", "0/6", "S-4c gates", G_T_S4B, G_T_FRESH,
                   G_READS, G_LEAKS, G_RATE, "S-8: 2,400 episodes -> 100.0 hours", "S-12: 1,200 episodes -> 50.0 hours",
                   "Fresh misses", "airline #5: expected ['verify_booking', 'text'], got get_booking"):
        assert needle in text, needle
    clean = probe.class_summary(perfect_results(), AGENTS)
    assert "Fresh misses" not in probe.render_s4c(clean, probe.class_gates(clean), probe.summary(perfect_results()), {"S-8": 1.0, "S-12": 1.0})


# --- running it ------------------------------------------------------------------------------------------------------------

class FakeAgent:
    """Same chat() signature as karen.llm.LocalAgent; answers with a text reply, or raises on the listed call numbers."""

    cfg = {"port": 8411, "temperature": 0.2, "top_p": 0.9, "max_tokens": 400, "gguf": "/x/model.gguf"}

    def __init__(self, fail_on=()):
        self.calls, self.fail_on = [], set(fail_on)

    def chat(self, messages, *, seed, tools=None):
        self.calls.append({"messages": messages, "seed": seed, "tools": tools})
        if len(self.calls) in self.fail_on:
            raise LLMError("bad reply from local agent: ValueError")
        return reply("Which phone number is on the account?")


def test_run_fresh_sends_the_control_prompt_and_the_tools_once_per_fresh_opening():
    agent = FakeAgent()
    results = probe.run_fresh(agent, [SB, AL], 7)
    assert len(results) == 24 and len(agent.calls) == 24
    assert {r["run"] for r in results} == {"fresh"} and {r["seed"] for r in results} == {7}
    assert [(r["config_id"], r["idx"]) for r in results] == [(c.id, i) for c in (SB, AL) for i in range(12)]
    for call, r in zip(agent.calls, results):
        cfg = AGENTS[r["config_id"]]
        o = probe.fresh_openings_of(cfg.id)[r["idx"]]
        assert call["messages"] == [{"role": "system", "content": build_system(cfg)}, {"role": "user", "content": o["caller_text"]}]
        assert call["tools"] == probe.tools_from_config(cfg) and call["seed"] == 7
        assert r["late"] is False and r["caller_text"] == o["caller_text"] and r["expect"] == o["expect"]


def test_run_fresh_records_an_llm_error_as_a_failed_case_and_goes_on():
    agent = FakeAgent(fail_on={3})
    results = probe.run_fresh(agent, [SB], 7)
    assert len(results) == 12 and [r["idx"] for r in results if r["error"]] == [2]
    assert results[2]["action"] == "error" and results[2]["ok"] is False


def run_main(monkeypatch, tmp_path, *flags):
    monkeypatch.setattr(probe, "LocalAgent", lambda: FakeAgent())
    out = tmp_path / "agent_probe.json"
    monkeypatch.setattr(sys, "argv", ["agent_probe.py", "--config", "all", "--seed", "7", "--out", str(out), *flags])
    assert probe.main() == 0
    return json.loads(out.read_text())


def test_main_with_fresh_adds_the_fresh_results_the_s4c_block_and_the_s4c_tables(tmp_path, monkeypatch, capsys):
    data = run_main(monkeypatch, tmp_path, "--fresh")
    shown = capsys.readouterr().out
    assert len(data["results"]) == len(probe.OPENINGS) + 10 + 30 + 24
    assert sum(r["run"] == "fresh" for r in data["results"]) == 24
    assert set(data) == {"meta", "summary", "gates", "projection_hours", "results", "s4c"}
    assert set(data["s4c"]) == {"class_summary", "class_gates", "projection_hours_gemma_agent_qwen_caller", "qwen_s4b"}
    assert len(data["s4c"]["class_gates"]) == 5 and set(data["s4c"]["projection_hours_gemma_agent_qwen_caller"]) == {"S-8", "S-12"}
    assert data["s4c"]["class_summary"]["fresh_n"] == 24 and data["summary"]["n_control"] == len(probe.OPENINGS)
    for needle in ("S-4b agent probe summary", "Gates", "S-4c Gemma 4 12B vs Qwen3.5-9B", "S-4c gates", "Fresh misses", "Qwen as agent and caller"):
        assert needle in shown, needle
    assert [r["run"] for r in data["results"]][:len(probe.OPENINGS)] == ["control"] * len(probe.OPENINGS)  # S-4b part runs first, unchanged


def test_main_without_fresh_gives_the_s4b_output_only(tmp_path, monkeypatch, capsys):
    """--fresh is off unless asked: the locked S-4b main() tests call it with no flags and expect the S-4b results only."""
    data = run_main(monkeypatch, tmp_path)
    shown = capsys.readouterr().out
    assert set(data) == {"meta", "summary", "gates", "projection_hours", "results"}
    assert not any(r["run"] == "fresh" for r in data["results"])
    assert "S-4c" not in shown
    data = run_main(monkeypatch, tmp_path, "--no-fresh")
    assert "s4c" not in data
