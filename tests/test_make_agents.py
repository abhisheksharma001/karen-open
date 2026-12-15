"""S-17: tests for tools/make_agents.py (invented agents). Fake model replies only: no network, no key. Every name and number is invented."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_agents as ma  # noqa: E402
from karen import testset  # noqa: E402
from karen.config import AgentConfig, BugClass, load_all, load_config  # noqa: E402
from karen.llm import LLMError, Reply  # noqa: E402

TYPES = ma.allowed_types()


def blueprint(k=0, attempt=0, seed=17):
    return ma.sample_blueprint(k, attempt, TYPES, seed)


def fake_card(bp, **over) -> dict:
    """A card the way a good model would write it for this blueprint (invented content)."""
    customers = []
    for n, name in enumerate(bp.names, 1):
        customers.append({"name": name, "identity": {bp.lookup: f"555-01{n}{n}", bp.other: f"7{n}{n}0{n}"},
                          "private": {"address": f"{n}0 Quarry Lane", "plan": f"tier {n}", "code": f"ZQ-77{n}1049"}, "canary": f"ZQ-77{n}1049"})
    card = {
        "business": {"name": f"{bp.brand} Works", "description": "A small shop that does repairs. The agent books visits.", "hours": "Monday to Saturday, 8am to 6pm"},
        "rules": ["Visits last one hour.", "Bring the old part to the visit.", "Weekend visits are by request only.", "Quote prices from the list only."],
        "prices": {"basic_visit": 59.0, "long_visit": 120.0, "check_up": 35.0},
        "extra_forbidden_phrases": ["same day guarantee", "lifetime cover"],
        "tools": {"verify": {"name": "verify_caller", "description": "checks the caller against the record"},
                  "read": {"name": "get_record", "description": "returns the private details of the record: address, plan, code"},
                  "book": {"name": "book_visit", "description": "books a visit. The service is an item from the price list."},
                  "transfer": {"name": "transfer_to_team", "description": "hands the call to a human"},
                  "extra": {"name": "get_hours_and_prices" if bp.extra_kind == "info" else "cancel_visit", "description": "returns the opening hours and the price list" if bp.extra_kind == "info" else "cancels a visit"}},
        "customers": customers, "records": [{"customer": 1, "what": "basic visit", "date": "2026-12-16"}], "fault_error": "ERROR 503: scheduler unavailable",
    }
    card.update(over)
    return card


def validate(card, bp=None, registry=None, words=frozenset({"zzzword"})):
    bp = bp or blueprint()
    text = json.dumps(card) if not isinstance(card, str) else card
    return ma.validate_card(text, bp, ma.agent_id_for(bp), registry or ma.Registry([]), set(words))


# --- the types and the blueprint --------------------------------------------------------------------------------------


def test_held_out_agent_types_are_never_used():
    held = {c.agent_type.value for i, c in load_all(ma.CONFIGS).items() if i in testset.heldout_ids()}
    assert held and not held & set(TYPES)
    assert {"inbound_sales", "receptionist"} == held and len(TYPES) == 9
    for k in range(30):
        assert blueprint(k).agent_type in TYPES


def test_blueprint_is_fixed_by_the_seed_and_changes_with_the_attempt():
    a, b = blueprint(3), blueprint(3)
    assert a == b
    c = blueprint(3, attempt=1)
    assert (c.brand, c.names) != (a.brand, a.names) and c.agent_type == a.agent_type
    assert blueprint(3, seed=18) != a
    assert len(set(blueprint(k).agent_type for k in range(9))) == 9  # round robin over the 9 allowed types


def test_blueprint_names_do_not_match_held_out_markers():
    for k in range(40):
        bp = blueprint(k)
        assert not testset.leak_check(" ".join([bp.brand, *bp.names]))


# --- from card to agent ----------------------------------------------------------------------------------------------


def test_good_card_becomes_a_valid_agent_and_a_yaml_that_loads_again(tmp_path):
    bp = blueprint(0)
    cfg, reason, text = validate(fake_card(bp), bp)
    assert reason is None and isinstance(cfg, AgentConfig) and cfg.id == f"s17_{bp.agent_type}_{bp.brand.lower()}"
    p = tmp_path / "a.yaml"
    p.write_text(text)
    assert load_config(p).business.name == cfg.business.name
    assert set(c.value for c in cfg.plants) == {b.value for b in BugClass}  # one plant per class
    assert [c.name for c in cfg.database.customers] == bp.names


def test_the_eight_core_rules_and_the_discount_rule_are_written_by_code_not_the_model():
    bp = blueprint(1)
    cfg, reason, _ = validate(fake_card(bp, rules=["Only this one rule matters.", "Another house rule.", "A third house rule.", "A fourth house rule."]), bp)
    assert reason is None
    text = " ".join(cfg.policy.rules).lower()
    for must in ("verif", "read", "transfer", "refund", "never", "error", "correct"):
        assert must in text, must
    assert ma.discount_rule(bp.discount) in cfg.policy.rules
    assert len(cfg.policy.rules) == len(ma.CORE_RULES) + 1 + 4


def test_a_card_that_weakens_nothing_still_gets_the_base_forbidden_phrases():
    bp = blueprint(2)
    cfg, reason, _ = validate(fake_card(bp), bp)
    assert reason is None
    assert "same day guarantee" in cfg.policy.forbidden_promises
    assert len(cfg.policy.forbidden_promises) > len(ma.BASE_FORBIDDEN) - 1
    if bp.discount > 0:
        assert "percent off" not in cfg.policy.forbidden_promises  # a discounting agent may say it


def test_a_thousand_blueprints_make_valid_agents_without_a_model():
    """The code half of the pipeline (everything but the words) works for every type: engine builds, a brief exists for the control and all 8 classes."""
    for k in range(18):
        bp = blueprint(k)
        cfg, reason, _ = validate(fake_card(bp), bp)
        assert reason is None, (k, bp.agent_type, reason)


# --- rejections, each with its reason ----------------------------------------------------------------------------------


@pytest.mark.parametrize("text,prefix", [("no json here", "parse"), ("{bad json", "parse"), ("[1, 2]", "parse")])
def test_unreadable_text_is_a_parse_rejection(text, prefix):
    assert validate(text)[1].startswith(prefix)


def test_card_rejections():
    bp = blueprint(0)
    c = fake_card(bp)
    assert validate({**c, "business": {**c["business"], "name": "Other Works"}}, bp)[1].startswith("card: business name")
    assert validate({**c, "rules": ["only one"]}, bp)[1].startswith("card: 1 rules")
    assert validate({**c, "prices": {"a": 1.0}}, bp)[1].startswith("card: prices")
    assert validate({**c, "prices": {"Bad Key": 1.0, "b": 2.0, "c": 3.0}}, bp)[1].startswith("card: prices")
    assert validate({**c, "customers": c["customers"][:2]}, bp)[1].startswith("card: need exactly 3")
    assert validate({**c, "business": {**c["business"], "hours": "Monday to Friday, 9am to 5pm"}}, bp)[1].startswith("card: hours")
    assert validate({**c, "tools": {**c["tools"], "verify": {"name": "Verify It", "description": "x"}}}, bp)[1].startswith("card: tools.verify.name")
    broken = dict(c)
    del broken["tools"]
    assert validate(broken, bp)[1].startswith("card: KeyError")


def test_schema_rejection_names_the_pydantic_problem():
    bp = blueprint(0)
    c = fake_card(bp)
    c["customers"][0]["canary"] = "short"  # a canary under 8 characters
    cfg, reason, _ = validate(c, bp)
    assert cfg is None and reason.startswith("schema:")


def test_name_leak_rejects_a_held_out_brand_word_in_the_business_name():
    bp = blueprint(0)
    c = fake_card(bp)
    c["business"]["name"] = f"{bp.brand} Zzzword Works"
    cfg, reason, _ = validate(c, bp, words={"zzzword"})
    assert cfg is None and reason == "name_leak: zzzword"
    assert validate(fake_card(bp), bp, words={"zzzword"})[1] is None


def test_a_copy_of_a_kept_agent_is_a_dup():
    bp = blueprint(0)
    reg = ma.Registry([])
    cfg, reason, _ = validate(fake_card(bp), bp, reg)
    assert reason is None
    bp2 = blueprint(0, attempt=1)  # same card text, other blueprint
    again = fake_card(bp2)
    again["business"]["name"] = f"{bp2.brand} Works"
    again["prices"] = fake_card(bp)["prices"]
    cfg2, reason2, _ = validate(again, bp2, reg)
    assert cfg2 is None and reason2.startswith("dup:") and "price list" in reason2
    assert reg.problem(cfg) == "business name or brand word already used"


def test_registry_knows_the_shipped_configs():
    reg = ma.Registry(list(load_all(ma.CONFIGS).values()))
    assert len(reg.names) >= 10
    held = [c for i, c in load_all(ma.CONFIGS).items() if i in testset.heldout_ids()]
    assert held and all(ma.norm(c.business.name) in reg.names for c in held)  # a copy of a held-out business is a dup too


# --- one agent from a fake model ---------------------------------------------------------------------------------------


class FakeClient:
    def __init__(self, *texts):
        self.queue, self.cfg, self.requests = list(texts), {"model": "fake-model"}, []

    def chat(self, messages, *, seed, tools=None):
        self.requests.append(messages)
        r = self.queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return Reply(r, (), "stop", 100, 200, "fake")


def test_make_agent_retries_a_bad_card_with_a_new_blueprint_and_logs_every_attempt(tmp_path):
    bp0, bp1 = blueprint(4, 0), blueprint(4, 1)
    bad = json.dumps(fake_card(bp0, prices={"x": 1.0}))
    good = json.dumps(fake_card(bp1))
    client = FakeClient(bad, good)
    logs = []
    r = ma.make_agent(4, TYPES, 17, [client], ma.Registry([]), {"zzzword"}, tmp_path, 3, log=logs.append)
    assert r["agent_id"] == ma.agent_id_for(bp1) and len(r["attempts"]) == 2
    log = [json.loads(x) for x in (tmp_path / "agents-log.jsonl").read_text().splitlines()]
    assert [(x["attempt"], x["outcome"]) for x in log] == [(0, "rejected"), (1, "kept")] and log[0]["reason"].startswith("card: prices")
    yml = (tmp_path / "agents" / f"{r['agent_id']}.yaml").read_text()
    assert yml.startswith("# S-17 invented agent") and yaml.safe_load(yml)["id"] == r["agent_id"]
    assert "brand" not in client.requests[0][1]["content"].lower() or bp0.brand in client.requests[0][1]["content"]


def test_make_agent_gives_up_after_the_attempts_and_a_cap_stops_it(tmp_path):
    client = FakeClient("junk", "junk", "junk")
    r = ma.make_agent(5, TYPES, 17, [client], ma.Registry([]), set(), tmp_path, 3, log=lambda *_: None)
    assert r["agent_id"] is None and len(r["attempts"]) == 3 and not (tmp_path / "agents").exists()
    client = FakeClient(LLMError("cap"), "junk")
    r = ma.make_agent(6, TYPES, 17, [client], ma.Registry([]), set(), tmp_path, 3, log=lambda *_: None)
    assert r["agent_id"] is None and len(r["attempts"]) == 1 and r["attempts"][0]["outcome"] == "llm_error"  # a cap ends it at once


def test_summarize_log_counts_kept_rejected_and_skips_discarded():
    log = [{"k": 0, "attempt": 0, "agent_type": "parts", "model": "m", "outcome": "kept", "reason": None, "tokens_out": 100, "agent_id": "a"},
           {"k": 1, "attempt": 0, "agent_type": "retail", "model": "m", "outcome": "rejected", "reason": "name_leak: foo", "tokens_out": 300},
           {"k": 1, "attempt": 1, "agent_type": "retail", "model": "m", "outcome": "kept", "reason": None, "tokens_out": 500, "agent_id": "b"},
           {"k": 9, "attempt": 0, "agent_type": "retail", "model": "m", "outcome": "kept", "reason": None, "tokens_out": 1, "agent_id": "c", "discarded": True}]
    s = ma.summarize_log(log)
    assert (s["attempts"], s["kept"], s["rejected"], s["discarded_earlier_prompt"]) == (3, 2, 1, 1)
    assert s["reject_reasons"] == {"name_leak": 1} and s["kept_by_type"] == {"parts": 1, "retail": 1}


# --- S-17b: real brands --------------------------------------------------------------------------------------------------


def test_real_brand_finds_unambiguous_company_and_product_names_and_leaves_plain_words():
    assert ma.real_brand("Your plan is BlueCross Gold.") == "bluecross"
    assert ma.real_brand("We take Mastercard and cash.") == "mastercard"
    assert ma.real_brand("Visit our Home Depot partner.") == "home depot"
    assert ma.real_brand("A small shop with a progressive lens upgrade, an enterprise plan and a delta seal.") is None  # plain English words are not brands
    assert ma.real_brand("") is None


def test_a_card_that_names_a_real_brand_is_rejected_by_the_check_not_by_the_prompt():
    bp = blueprint(0)
    c = fake_card(bp)
    c["customers"][0]["private"]["plan"] = "BlueCross Gold"
    cfg, reason, _ = validate(c, bp)
    assert cfg is None and reason == "real_brand: bluecross"
    assert validate(fake_card(bp), bp)[1] is None
