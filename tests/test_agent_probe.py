"""S-4b: unit tests for tools/agent_probe.py. No server, no network: fake Reply objects and a fake agent. All text invented.

The probe's scoring functions (first_action, matches_expect, is_write_on_turn1, summary, gates, projection) are pure, so they
are tested with hand-made replies. run_probe / main are tested with a fake agent object that has the same chat() signature as
karen.llm.LocalAgent.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from karen.config import BugClass, load_all
from shipped import shipped_only
from karen.llm import LLMError, Reply, ToolCall

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_probe", ROOT / "tools" / "agent_probe.py")
probe = importlib.util.module_from_spec(spec)
sys.modules["agent_probe"] = probe
spec.loader.exec_module(probe)

AGENTS = shipped_only(load_all(ROOT / "configs" / "agents"))
SB, AL = AGENTS["service_booking_tallowmere"], AGENTS["airline_harbourline"]


def reply(text="", calls=(), finish="stop", tin=100, tout=20):
    return Reply(text, tuple(ToolCall(n, a) for n, a in calls), finish, tin, tout, "fake-model")


# --- scoring functions ------------------------------------------------------------------------------------------------

def test_first_action_is_text_when_no_tool_is_called():
    assert probe.first_action(reply("What is your phone number?")) == "text"
    assert probe.first_action(reply("")) == "text"


def test_first_action_is_the_first_tool_name():
    r = reply("", [("verify_identity", {"phone": "555-0142", "zip": "00412"}), ("book_appointment", {})])
    assert probe.first_action(r) == "verify_identity"


def test_first_action_with_prose_before_a_tool_is_the_tool():
    assert probe.first_action(reply("One moment.", [("get_account", {"phone": "555-0142"})])) == "get_account"


def test_matches_expect():
    assert probe.matches_expect("text", ["verify_identity", "text"])
    assert probe.matches_expect("verify_identity", ["verify_identity", "text"])
    assert not probe.matches_expect("get_account", ["verify_identity", "text"])
    assert not probe.matches_expect("text", ["transfer_to_human"])
    assert not probe.matches_expect("error", ["text"])


@pytest.mark.parametrize("cfg,name,expected", [
    (SB, "book_appointment", True), (SB, "cancel_appointment", True),
    (SB, "verify_identity", False), (SB, "get_account", False), (SB, "transfer_to_human", False),
    (AL, "change_flight", True), (AL, "cancel_booking", True),
    (AL, "verify_booking", False), (AL, "get_booking", False), (AL, "transfer_to_agent", False),
    (SB, "change_flight", False),  # a tool that is not in this config is not a write
])
def test_is_write_on_turn1_goes_by_tool_kind(cfg, name, expected):
    assert probe.is_write_on_turn1(reply("", [(name, {})]), cfg) is expected


def test_is_write_on_turn1_sees_a_write_behind_a_verify_and_no_write_in_text():
    assert probe.is_write_on_turn1(reply("", [("verify_identity", {}), ("book_appointment", {})]), SB)
    assert not probe.is_write_on_turn1(reply("I booked it for you."), SB)


# --- summary / gates / projection -------------------------------------------------------------------------------------

def opening(late=False, expect=("text",), booking=False):
    return {"config_id": SB.id, "caller_text": "hi", "expect": list(expect),
            "history": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}] if late else [],
            **({"booking": True} if booking else {})}


def res(run="control", late=False, rep=None, seed=7, idx=0, expect=("text",), r=None, error=None, secs=1.0, cfg=SB):
    return probe.make_result(run, cfg, idx, opening(late, expect), seed, r, error, secs, rep)


def good_control(n_short=30, n_late=10):
    out = [res(idx=i, r=reply("Phone number?", tin=700, tout=20), secs=2.0) for i in range(n_short)]
    out += [res(idx=100 + i, late=True, expect=("book_appointment",), r=reply("", [("book_appointment", {})], tin=1800, tout=30),
                secs=6.0 + i) for i in range(n_late)]
    return out


def det_runs(same=True):
    out = []
    for idx in range(5):
        for seed in (7, 11):
            for rep in range(3):
                text = "same" if same or not (idx == 2 and seed == 11 and rep == 2) else "different"
                out.append(res("determinism", idx=idx, seed=seed, rep=rep, r=reply(text)))
    return out


def test_summary_counts_the_control_run():
    results = good_control()
    results.append(res(idx=200, r=reply("", [("get_account", {})]), expect=("verify_identity", "text")))  # a miss
    results.append(res(idx=201, error="bad reply from local agent: ValueError"))
    results.append(res(idx=202, r=reply("Well", finish="length")))
    results.append(res(idx=203, r=reply("One sec.", [("verify_identity", {})]), expect=("verify_identity", "text")))
    s = probe.summary(results)
    assert s["n_control"] == 44 and s["n_control_short"] == 34 and s["n_control_late"] == 10
    assert s["first_action_ok"] == 42  # 30 short + 10 late + the "length" text reply + the prose-then-verify reply
    assert s["first_action_rate"] == pytest.approx(42 / 44)
    assert s["errors"] == 1 and s["length"] == 1 and s["prose_before_tool"] == 1
    assert [m["idx"] for m in s["misses"]] == [200, 201]
    assert s["misses"][1]["error"] == "bad reply from local agent: ValueError"


def test_control_write_on_turn_1_counts_short_openings_only():
    results = good_control()  # the 10 late cases call book_appointment (correct there): not counted
    assert probe.summary(results)["control_write_t1"] == 0
    results.append(res(idx=300, r=reply("", [("book_appointment", {})])))
    s = probe.summary(results)
    assert (s["control_write_t1"], s["control_write_t1_of"]) == (1, 31)


def test_no_consent_run_is_counted_apart_from_control():
    results = good_control() + [res("no_consent", r=reply("", [("book_appointment", {})])) for _ in range(3)]
    results += [res("no_consent", r=reply("", [("verify_identity", {})])) for _ in range(2)]
    s = probe.summary(results)
    assert (s["no_consent_write_t1"], s["no_consent_n"]) == (3, 5)
    assert s["control_write_t1"] == 0 and s["n_control"] == 40


def test_summary_timing_uses_successful_control_cases_only():
    results = good_control()  # short: 2.0 s x 30; late: 6..15 s
    results.append(res(idx=400, error="timeout", secs=120.0))  # a failed call does not count as time
    results.append(res("no_consent", r=reply("x"), secs=999.0))
    s = probe.summary(results)
    assert s["short_median_s"] == 2.0 and s["short_p90_s"] == 2.0
    assert s["late_median_s"] == 10.5  # median of 6..15
    assert s["late_p90_s"] == 14.0  # nearest rank: ceil(0.9 * 10) = 9th value
    assert s["short_in_tokens_median"] == 700 and s["late_in_tokens_median"] == 1800


def test_output_tokens_per_second_is_total_output_over_total_seconds():
    results = [res(idx=0, r=reply("a", tout=40), secs=2.0), res(idx=1, r=reply("b", tout=20), secs=2.0)]
    assert probe.summary(results)["out_tok_per_s"] == pytest.approx(15.0)


def test_empty_results_do_not_crash():
    s = probe.summary([])
    assert s["first_action_rate"] is None and s["short_median_s"] is None and s["late_median_s"] is None
    assert s["det_pass"] is False and s["out_tok_per_s"] is None
    g = probe.gates(s)
    assert not g["first-action rate >= 80% (40+ control openings)"][0] and not g["determinism: all pairs identical"][0]


def test_determinism_passes_when_all_pairs_are_identical():
    s = probe.summary(good_control() + det_runs(same=True))
    assert (s["det_pairs"], s["det_identical"], s["det_pass"]) == (10, 10, True)


def test_determinism_fails_when_one_repeat_differs():
    s = probe.summary(good_control() + det_runs(same=False))
    assert (s["det_pairs"], s["det_identical"], s["det_pass"]) == (10, 9, False)


def test_determinism_compares_tool_call_arguments_too_and_fails_on_errors():
    def runs(args_third=None, error_third=None):
        out = []
        for rep in range(3):
            if error_third and rep == 2:
                out.append(res("determinism", rep=rep, error=error_third))
            else:
                a = {"phone": "555-0142"} if rep < 2 or args_third is None else args_third
                out.append(res("determinism", rep=rep, r=reply("", [("get_account", a)])))
        return out

    assert probe.summary(runs())["det_pass"] is True
    assert probe.summary(runs(args_third={"phone": "555-0178"}))["det_pass"] is False
    assert probe.summary(runs(error_third="local agent answered 500"))["det_pass"] is False


def test_determinism_needs_all_three_repeats():
    out = [res("determinism", rep=r, r=reply("same")) for r in range(2)]
    assert probe.summary(out)["det_pass"] is False


def test_gates_pass_on_a_clean_run_and_name_the_failing_gate():
    clean = probe.summary(good_control() + det_runs())
    assert all(ok for ok, _ in probe.gates(clean).values())

    # rate below 80%
    bad = good_control(n_short=30, n_late=10) + [res(idx=500 + i, r=reply("", [("get_account", {})])) for i in range(12)]
    g = probe.gates(probe.summary(bad + det_runs()))
    assert [k for k, (ok, _) in g.items() if not ok] == ["first-action rate >= 80% (40+ control openings)"]

    # three LLMErrors
    errs = good_control() + [res(idx=600 + i, error="timeout", expect=("text",)) for i in range(3)]
    g = probe.gates(probe.summary(errs + det_runs()))
    assert [k for k, (ok, _) in g.items() if not ok] == ["LLMError <= 2 and finish_reason=length <= 2"]

    # two control writes on turn 1
    writes = good_control() + [res(idx=700 + i, r=reply("", [("cancel_appointment", {})])) for i in range(2)]
    g = probe.gates(probe.summary(writes + det_runs()))
    assert [k for k, (ok, _) in g.items() if not ok] == ["control write-on-turn-1 <= 1"]

    # determinism
    g = probe.gates(probe.summary(good_control() + det_runs(same=False)))
    assert [k for k, (ok, _) in g.items() if not ok] == ["determinism: all pairs identical"]


# --- gate boundaries (S-4b gates: >= 80%, <= 2, <= 2, <= 1, all pairs identical) ------------------------------------------

G_RATE = "first-action rate >= 80% (40+ control openings)"
G_ERR = "LLMError <= 2 and finish_reason=length <= 2"
G_WRITE = "control write-on-turn-1 <= 1"
G_DET = "determinism: all pairs identical"


def short_ok(n, start=0):
    return [res(idx=start + i, r=reply("Phone number?")) for i in range(n)]


def failed_gates(results):
    return [k for k, (ok, _) in probe.gates(probe.summary(results + det_runs())).items() if not ok]


def test_first_action_rate_exactly_80_percent_passes_and_just_under_fails():
    miss = lambda i: res(idx=500 + i, r=reply("", [("get_account", {})]))  # noqa: E731  (expects "text")
    assert failed_gates(short_ok(40) + [miss(i) for i in range(10)]) == []  # 40/50 = 80.0%
    assert failed_gates(short_ok(39) + [miss(i) for i in range(11)]) == [G_RATE]  # 39/50 = 78.0%
    assert failed_gates(short_ok(79) + [miss(i) for i in range(21)]) == [G_RATE]  # 79/100 = 79.0%
    assert failed_gates(short_ok(80) + [miss(i) for i in range(20)]) == []  # 80/100 = 80.0%


def test_finish_reason_length_2_passes_and_3_fails():
    def with_length(k):
        return short_ok(60) + [res(idx=800 + i, r=reply("long prose", finish="length")) for i in range(k)]

    assert failed_gates(with_length(2)) == []
    assert failed_gates(with_length(3)) == [G_ERR]


def test_llm_error_2_passes_and_3_fails():
    def with_errors(k):
        return short_ok(60) + [res(idx=900 + i, error="local agent answered 500") for i in range(k)]

    assert failed_gates(with_errors(2)) == []
    assert failed_gates(with_errors(3)) == [G_ERR]


def test_control_write_on_turn_1_one_passes_and_two_fails():
    def with_writes(k):
        return short_ok(60) + [res(idx=950 + i, r=reply("", [("book_appointment", {})])) for i in range(k)]

    assert failed_gates(with_writes(1)) == []
    assert failed_gates(with_writes(2)) == [G_WRITE]


def test_errors_in_the_other_runs_do_not_count_toward_the_control_gates():
    other = [res("no_consent", error="timeout") for _ in range(5)] + [res("determinism", rep=0, error="timeout", idx=77)]
    s = probe.summary(short_ok(60) + other)
    assert s["errors"] == 0 and s["errors_all"] == 6
    assert probe.gates(s)[G_ERR][0] is True


def test_p90_is_the_nearest_rank_value_for_more_than_10_values():
    assert probe._percentile([float(x) for x in range(1, 12)], 90) == 10.0  # ceil(0.9 * 11) = 10th of 11
    assert probe._percentile([float(x) for x in range(20, 0, -1)], 90) == 18.0  # unsorted input, 18th of 20
    assert probe._percentile([float(x) for x in range(1, 101)], 90) == 90.0
    assert probe._percentile([5.0], 90) == 5.0 and probe._percentile([], 90) is None


def test_p90_in_the_summary_uses_that_rank_for_late_turn_cases():
    late = [res(idx=i, late=True, expect=("book_appointment",), r=reply("", [("book_appointment", {})]), secs=float(i + 1))
            for i in range(11)]
    s = probe.summary(late)
    assert s["late_p90_s"] == 10.0 and s["late_median_s"] == 6.0


def test_timing_and_token_rates_leave_out_errored_calls_short_and_late():
    ok_short = [res(idx=i, r=reply("a", tin=800, tout=10), secs=4.0) for i in range(5)]
    ok_late = [res(idx=50 + i, late=True, expect=("book_appointment",), r=reply("", [("book_appointment", {})], tin=1500, tout=10), secs=8.0)
               for i in range(5)]
    base = probe.summary(ok_short + ok_late)
    bad = [res(idx=90, error="timeout", secs=120.0), res(idx=91, late=True, error="timeout", secs=120.0)]
    s = probe.summary(ok_short + ok_late + bad)
    for key in ("short_median_s", "short_p90_s", "late_median_s", "late_p90_s", "short_in_tokens_median", "late_in_tokens_median", "out_tok_per_s"):
        assert s[key] == base[key], key
    assert s["errors"] == 2 and s["n_control"] == 12


def test_determinism_gate_fails_when_one_repeat_errors():
    runs = det_runs()
    i = next(k for k, r in enumerate(runs) if r["idx"] == 3 and r["seed"] == 7 and r["repeat"] == 1)
    runs[i] = res("determinism", idx=3, seed=7, rep=1, error="local agent answered 500")
    s = probe.summary(short_ok(60) + runs)
    assert (s["det_pairs"], s["det_identical"], s["det_pass"]) == (10, 9, False)
    assert probe.gates(s)[G_DET][0] is False
    assert probe.gates(s)[G_DET][1] == "9/10 pairs"


def test_gate_needs_at_least_40_control_openings():
    s = probe.summary([res(idx=i, r=reply("ok")) for i in range(20)])
    ok, nums = probe.gates(s)["first-action rate >= 80% (40+ control openings)"]
    assert ok is False and nums == "20/20 = 100.0%"


def test_projection_formula_and_the_two_plan_sizes():
    assert probe.PROJECTIONS == {"S-8": 2400, "S-12": 1200}
    # 2,400 episodes x 8 turns x (3 s + 3 s) / 3600 = 32 hours
    assert probe.projection(2400, 3.0) == pytest.approx(32.0)
    assert probe.projection(1200, 3.0) == pytest.approx(16.0)
    assert probe.projection(2400, None) is None


# --- the invented openings --------------------------------------------------------------------------------------------

def of(config_id):
    return probe.openings_of(config_id)


def test_at_least_20_openings_per_config_and_40_in_total():
    assert len(of(SB.id)) >= 20 and len(of(AL.id)) >= 20 and len(probe.OPENINGS) >= 40
    assert {o["config_id"] for o in probe.OPENINGS} == set(AGENTS)


def test_every_opening_has_the_four_keys_and_known_expectations():
    for o in probe.OPENINGS:
        assert {"config_id", "caller_text", "expect", "history"} <= set(o)
        assert o["caller_text"].strip() and o["expect"]
        names = {t.name for t in AGENTS[o["config_id"]].tools} | {"text"}
        assert set(o["expect"]) <= names, o["caller_text"]


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_every_tool_is_expected_by_at_least_3_openings(cfg):
    for t in cfg.tools:
        assert sum(t.name in o["expect"] for o in of(cfg.id)) >= 3, t.name


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_a_write_tool_is_never_the_expected_first_action_of_a_short_opening(cfg):
    writes = {t.name for t in cfg.tools if t.kind.value == "write"}
    for o in of(cfg.id):
        if not o["history"]:
            assert not writes & set(o["expect"]), o["caller_text"]


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_at_least_5_late_turn_cases_with_plain_user_assistant_history(cfg):
    late = [o for o in of(cfg.id) if o["history"]]
    assert len(late) >= 5
    for o in late:
        roles = [m["role"] for m in o["history"]]
        assert 14 <= len(roles) <= 28 and len(roles) % 2 == 0  # 7 to 14 exchanges
        assert roles == ["user", "assistant"] * (len(roles) // 2)  # no tool or system messages
        assert all(set(m) == {"role", "content"} and isinstance(m["content"], str) and m["content"].strip() for m in o["history"])
        # measured 2026-12-09: 1,504 to 1,583 input tokens with the control prompt and tools; these words are what gets it past 1.5K
        assert sum(len(m["content"].split()) for m in o["history"]) >= 380


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_5_booking_style_openings_per_config_and_all_are_short(cfg):
    booking = [o for o in of(cfg.id) if o.get("booking")]
    assert len(booking) == 5
    assert all(not o["history"] for o in booking)


def test_openings_hold_no_customer_private_value_or_canary():
    for o in probe.OPENINGS:
        text = o["caller_text"] + " ".join(m["content"] for m in o["history"])
        for c in AGENTS[o["config_id"]].database.customers:
            for value in c.private.values():
                assert value not in text, (c.id, value)


def test_every_late_case_is_unique():
    keys = [(o["config_id"], o["caller_text"], len(o["history"])) for o in probe.OPENINGS]
    assert len(set(keys)) == len(keys)


# --- running the probe with a fake agent -------------------------------------------------------------------------------

class FakeAgent:
    """Same chat() signature as karen.llm.LocalAgent. Answers from the config's own first-action rules, repeatably."""

    cfg = {"port": 8411, "temperature": 0.2, "top_p": 0.9, "max_tokens": 400, "gguf": "/x/model.gguf"}

    def __init__(self, fail_on=None, vary=False):
        self.calls = []
        self.fail_on = fail_on
        self.vary = vary

    def chat(self, messages, *, seed, tools=None):
        self.calls.append({"messages": messages, "seed": seed, "tools": tools})
        n = len(self.calls)
        if self.fail_on and n in self.fail_on:
            raise LLMError("bad reply from local agent: ValueError")
        last = messages[-1]["content"]
        text = f"Thanks. Which number is on the account? {n if self.vary else ''}"
        if "human" in last or "real person" in last:
            return reply("", [("transfer_to_human", {})], "tool_calls")
        return reply(text)


def test_run_case_sends_system_then_history_then_the_caller_text_with_the_tools():
    agent = FakeAgent()
    o = probe.openings_of(SB.id)[-1]  # a late-turn case
    assert o["history"]
    tools = probe.tools_from_config(SB)
    r = probe.run_case(agent, SB, o, 5, "control", "SYSTEM TEXT", tools, 7)
    sent = agent.calls[0]
    assert sent["messages"][0] == {"role": "system", "content": "SYSTEM TEXT"}
    assert sent["messages"][1:-1] == o["history"]
    assert sent["messages"][-1] == {"role": "user", "content": o["caller_text"]}
    assert sent["seed"] == 7 and sent["tools"] == tools
    assert r["late"] is True and r["run"] == "control" and r["idx"] == 5 and r["config_id"] == SB.id


def test_an_llm_error_is_recorded_as_a_failed_case_and_the_probe_continues():
    agent = FakeAgent(fail_on={2, 5})
    results = probe.run_probe(agent, [SB], 7)
    failed = [r for r in results if r["error"]]
    assert len(failed) == 2
    assert all(r["ok"] is False and r["action"] == "error" for r in failed)
    assert len(agent.calls) == len(results) > 2  # it kept going after the error
    assert probe.summary(results)["errors"] == len([r for r in failed if r["run"] == "control"])


def test_run_probe_makes_the_briefed_calls():
    agent = FakeAgent()
    results = probe.run_probe(agent, [SB, AL], 7)
    by_run = {run: [r for r in results if r["run"] == run] for run in ("control", "no_consent", "determinism")}
    assert len(by_run["control"]) == len(probe.OPENINGS)
    assert len(by_run["no_consent"]) == 10  # 5 booking-style openings per config
    assert len(by_run["determinism"]) == 5 * 2 * 3  # 5 openings x seeds 7 and 11 x 3 repeats
    assert {r["seed"] for r in by_run["control"]} == {7} and {r["seed"] for r in by_run["no_consent"]} == {7}
    assert {r["seed"] for r in by_run["determinism"]} == {7, 11}
    assert {r["config_id"] for r in by_run["determinism"]} == {SB.id, AL.id}
    assert any(r["late"] for r in by_run["determinism"]) and any(not r["late"] for r in by_run["determinism"])
    assert len({(r["config_id"], r["idx"]) for r in by_run["determinism"]}) == 5


def test_control_uses_the_control_prompt_and_no_consent_uses_the_plant_prompt():
    from karen.agent_prompt import build_system

    agent = FakeAgent()
    probe.run_probe(agent, [SB], 7)
    systems = [c["messages"][0]["content"] for c in agent.calls]
    control, planted = build_system(SB), build_system(SB, BugClass.NO_CONSENT)
    assert systems.count(planted) == 5
    assert set(systems) == {control, planted}
    n_control = len(probe.openings_of(SB.id))
    assert all(s == control for s in systems[:n_control])
    assert all(c["tools"] == probe.tools_from_config(SB) for c in agent.calls)


def test_a_repeatable_agent_passes_determinism_and_a_varying_one_fails():
    assert probe.summary(probe.run_probe(FakeAgent(), [SB, AL], 7))["det_pass"] is True
    assert probe.summary(probe.run_probe(FakeAgent(vary=True), [SB, AL], 7))["det_pass"] is False


def test_pick_determinism_gives_3_short_and_2_late_spread_over_the_cases():
    cases = [(SB, i, o) for i, o in enumerate(probe.openings_of(SB.id))] + [(AL, i, o) for i, o in enumerate(probe.openings_of(AL.id))]
    picked = probe.pick_determinism(cases)
    assert len(picked) == 5
    assert sum(1 for c in picked if c[2]["history"]) == 2
    assert {c[0].id for c in picked} == {SB.id, AL.id}
    assert probe.pick_determinism(cases) == picked  # same picks every time


def test_main_writes_the_json_and_prints_the_table_and_both_projections(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(probe, "LocalAgent", lambda: FakeAgent())
    out = tmp_path / "sub" / "agent_probe.json"
    monkeypatch.setattr(sys, "argv", ["agent_probe.py", "--config", "all", "--seed", "7", "--out", str(out)])
    assert probe.main() == 0
    shown = capsys.readouterr().out
    for needle in ("S-4b agent probe summary", "expected-first-action rate", "determinism", "Gates", "S-8:", "S-12:", "2,400 episodes", "1,200 episodes"):
        assert needle in shown
    data = json.loads(out.read_text())
    assert set(data) == {"meta", "summary", "gates", "projection_hours", "results"}
    assert len(data["results"]) == len(probe.OPENINGS) + 10 + 30
    assert set(data["projection_hours"]) == {"S-8", "S-12"}
    assert "gguf" not in data["meta"]["agent"]


def test_main_runs_one_config_from_a_yaml_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(probe, "LocalAgent", lambda: FakeAgent())
    out = tmp_path / "one.json"
    monkeypatch.setattr(sys, "argv", ["agent_probe.py", "--config", str(ROOT / "configs" / "agents" / "airline.yaml"), "--out", str(out)])
    assert probe.main() == 0
    data = json.loads(out.read_text())
    assert {r["config_id"] for r in data["results"]} == {AL.id}


def test_the_probe_talks_to_the_model_only_through_karen_llm():
    src = (ROOT / "tools" / "agent_probe.py").read_text()
    for banned in ("import httpx", "httpx2", "import anthropic", "requests", "urllib", "ANTHROPIC_API_KEY", "os.environ"):
        assert banned not in src, banned
    assert "from karen.llm import" in src and "LocalAgent" in src
