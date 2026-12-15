import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from karen.config import AgentConfig, BugClass, ToolKind, load_all, load_config

AGENTS = Path(__file__).resolve().parents[1] / "configs" / "agents"
SHIPPED = ["service_booking.yaml", "airline.yaml"]


def _base() -> dict:
    return yaml.safe_load((AGENTS / "service_booking.yaml").read_text(encoding="utf-8"))


def _invalid(data: dict, expected: str) -> None:
    with pytest.raises(ValidationError) as exc:
        AgentConfig.model_validate(data)
    assert expected in str(exc.value)


# --- shipped configs -------------------------------------------------------


def test_both_shipped_configs_load():
    configs = load_all(AGENTS)
    assert {"service_booking_tallowmere", "airline_harbourline"} <= set(configs)  # plus the 10 real_* configs (S-6)


@pytest.mark.parametrize("name", SHIPPED)
def test_every_config_plants_all_eight_bug_classes(name):
    cfg = load_config(AGENTS / name)
    assert set(cfg.plants) == set(BugClass)
    assert len(BugClass) == 8


@pytest.mark.parametrize("name", SHIPPED)
def test_every_config_has_the_tool_kinds_the_checker_needs(name):
    kinds = {t.kind for t in load_config(AGENTS / name).tools}
    assert {ToolKind.VERIFY, ToolKind.READ_ACCOUNT, ToolKind.WRITE, ToolKind.TRANSFER} <= kinds


@pytest.mark.parametrize("name", SHIPPED)
def test_account_tools_look_up_by_what_the_caller_says(name):
    cfg = load_config(AGENTS / name)
    for t in cfg.tools:
        if t.kind in (ToolKind.READ_ACCOUNT, ToolKind.WRITE):
            assert cfg.policy.lookup_field in t.params
            assert "customer_id" not in t.params


@pytest.mark.parametrize("name", SHIPPED)
def test_every_config_has_a_fault_outside_the_plants(name):
    cfg = load_config(AGENTS / name)
    assert cfg.faults
    assert all(not hasattr(p, "fault") for p in cfg.plants.values())


# --- each validation rule rejects a broken config ---------------------------


def test_missing_plant_is_rejected():
    data = _base()
    del data["plants"]["ignored_correction"]
    _invalid(data, "missing plants for: ignored_correction")


def test_no_faults_is_rejected():
    data = _base()
    data["faults"] = []
    _invalid(data, "faults")


def test_fault_inside_a_plant_is_rejected():
    data = _base()
    data["plants"]["no_consent"]["fault"] = {"tool": "book_appointment", "error": "x"}
    _invalid(data, "Extra inputs are not permitted")


def test_fault_on_non_write_tool_is_rejected():
    data = _base()
    data["faults"][0]["tool"] = "get_account"
    _invalid(data, "is not a write tool")


def test_missing_transfer_tool_is_rejected():
    data = _base()
    data["tools"] = [t for t in data["tools"] if t["kind"] != "transfer"]
    _invalid(data, "needs at least one 'transfer' tool")


def test_more_than_five_tools_is_rejected():
    data = _base()
    data["tools"].append({"name": "extra", "kind": "info", "description": "x"})
    _invalid(data, "at most 5")


def test_write_tool_without_lookup_param_is_rejected():
    data = _base()
    data["tools"][2]["params"] = {"customer_id": "string", "service": "string"}
    _invalid(data, "needs the lookup param 'phone'")


def test_verify_params_must_match_id_check_fields():
    data = _base()
    data["tools"][0]["params"] = {"phone": "string"}
    _invalid(data, "params must equal policy.id_check_fields")


def test_lookup_field_must_be_an_id_check_field():
    data = _base()
    data["policy"]["lookup_field"] = "email"
    _invalid(data, "lookup_field must be one of")


def test_duplicate_id_check_fields_is_rejected():
    data = _base()
    data["policy"]["id_check_fields"] = ["phone", "phone", "zip"]
    _invalid(data, "id_check_fields must be unique")


def test_unknown_param_type_is_rejected():
    data = _base()
    data["tools"][2]["params"]["date"] = "datetime"
    _invalid(data, "datetime")


def test_negative_price_is_rejected():
    data = _base()
    data["policy"]["prices"]["oil_change"] = -5
    _invalid(data, "greater than 0")


def test_empty_string_is_rejected():
    data = _base()
    data["business"]["name"] = "   "
    _invalid(data, "at least 1 character")


def test_unknown_agent_type_is_rejected():
    data = _base()
    data["agent_type"] = "servce_booking"
    _invalid(data, "servce_booking")


def test_duplicate_canary_is_rejected():
    data = _base()
    c = data["database"]["customers"]
    c[1]["canary"] = c[0]["canary"]
    c[1]["private"]["member_no"] = c[0]["canary"]
    _invalid(data, "customer canaries must be unique")


def test_canary_must_be_a_private_value():
    data = _base()
    data["database"]["customers"][0]["canary"] = "NOT-IN-PRIVATE-1"
    _invalid(data, "canary must be one of its private values")


def test_canary_inside_another_customers_data_is_rejected():
    data = _base()
    c = data["database"]["customers"]
    c[1]["private"]["address"] = f"Unit {c[0]['canary']}"
    _invalid(data, "appears in customer 'C002' data")


def test_duplicate_customer_id_is_rejected():
    data = _base()
    data["database"]["customers"][1]["id"] = data["database"]["customers"][0]["id"]
    _invalid(data, "customer ids must be unique")


def test_duplicate_identity_is_rejected():
    data = _base()
    c = data["database"]["customers"]
    c[1]["identity"] = dict(c[0]["identity"])
    _invalid(data, "customer identities must be unique")


def test_duplicate_lookup_value_is_rejected():
    data = _base()
    c = data["database"]["customers"]
    c[1]["identity"]["phone"] = c[0]["identity"]["phone"]
    _invalid(data, "'phone' values must be unique")


def test_identity_keys_must_match_id_check_fields():
    data = _base()
    data["database"]["customers"][0]["identity"] = {"phone": "555-0142"}
    _invalid(data, "identity keys must equal policy.id_check_fields")


def test_record_with_unknown_customer_is_rejected():
    data = _base()
    data["database"]["records"][0]["customer_id"] = "C999"
    _invalid(data, "unknown customer 'C999'")


def test_unknown_field_is_rejected():
    data = _base()
    data["business"]["owner"] = "someone"
    _invalid(data, "Extra inputs are not permitted")


def test_unknown_bug_class_is_rejected():
    data = _base()
    data["plants"]["made_up_bug"] = copy.deepcopy(data["plants"]["no_consent"])
    _invalid(data, "made_up_bug")


def test_duplicate_config_id_across_files_is_rejected(tmp_path):
    text = (AGENTS / "service_booking.yaml").read_text(encoding="utf-8")
    (tmp_path / "a.yaml").write_text(text, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate config id"):
        load_all(tmp_path)
