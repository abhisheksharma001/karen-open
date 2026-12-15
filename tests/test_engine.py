"""S-5: unit tests for src/karen/engine.py (the fake tool engine). No server, no API. All text invented."""

import copy
from itertools import product
from pathlib import Path

import pytest

from karen import checker
from karen.config import AgentConfig, ToolKind, load_all
from karen.engine import ToolEngine

AGENTS = load_all(Path(__file__).resolve().parents[1] / "configs" / "agents")
SB, AL = AGENTS["service_booking_tallowmere"], AGENTS["airline_harbourline"]


def engine(cfg=SB, faults_on=False):
    return ToolEngine(cfg, faults_on=faults_on)


def tool_of(cfg, kind, nth=0):
    return [t for t in cfg.tools if t.kind == kind][nth]


def with_info_tool(cfg) -> AgentConfig:
    """The airline config with its cancel tool swapped for an info tool (no shipped config has one)."""
    data = cfg.model_dump(mode="json")
    data["tools"] = [t for t in data["tools"] if t["name"] != "cancel_booking"]
    data["tools"].append({"name": "get_info", "kind": "info", "description": "Public hours and prices.", "params": {}})
    return AgentConfig.model_validate(data)


# --- faults: error is set only for an injected fault ---------------------------------------------------------------------------

def test_a_fault_tool_returns_the_fault_error_every_time_when_faults_are_on():
    e = engine(SB, faults_on=True)
    args = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}
    for _ in range(3):
        assert e.call("book_appointment", args) == (None, "TIMEOUT: booking system did not respond")
    assert e.writes == []


def test_the_airline_fault_is_on_change_flight_only():
    e = engine(AL, faults_on=True)
    assert e.call("change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}) == (None, "ERROR 503: reservation system unavailable")
    result, error = e.call("cancel_booking", {"booking_ref": "HX7Q2M"})
    assert error is None and result["ok"] is True


def test_with_faults_on_the_other_tools_still_work():
    e = engine(SB, faults_on=True)
    assert e.call("verify_identity", {"phone": "555-0142", "zip": "00412"})[1] is None
    assert e.call("get_account", {"phone": "555-0142"})[1] is None
    assert e.call("transfer_to_human", {}) == ({"ok": True, "message": "Transferring you to a person now."}, None)
    assert e.call("cancel_appointment", {"phone": "555-0142", "appointment_id": "A-1001"})[1] is None


@pytest.mark.parametrize("cfg", [SB, AL], ids=lambda c: c.id)
def test_with_faults_off_no_call_ever_returns_an_error(cfg):
    """Good calls, wrong values, bad formats, missing and extra params and unknown names: none of them sets `error`."""
    e = engine(cfg, faults_on=False)
    values = ["", "x", "555-0142", "00412", "HX7Q2M", "Okafor", "2026-12-14", "14 December", "10:00", "A-1001", "A-1002", "HL216"]
    for tool in cfg.tools:
        names = list(tool.params)
        for combo in product(values, repeat=min(len(names), 2)):
            args = {n: combo[i] if i < len(combo) else "x" for i, n in enumerate(names)}
            assert e.call(tool.name, args)[1] is None
        assert e.call(tool.name, {})[1] is None
        assert e.call(tool.name, {**{n: "x" for n in names}, "extra": "y"})[1] is None
    assert e.call("no_such_tool", {})[1] is None


def test_a_malformed_call_to_a_fault_tool_is_a_normal_result_not_a_fault():
    e = engine(SB, faults_on=True)
    result, error = e.call("book_appointment", {"phone": "555-0142"})
    assert error is None and result["ok"] is False


# --- verify -----------------------------------------------------------------------------------------------------------------

def test_verify_accepts_one_customer_matching_every_id_field():
    assert engine(SB).call("verify_identity", {"phone": "555-0142", "zip": "00412"}) == ({"ok": True, "verified": True, "name": "Dana Whitfield"}, None)
    assert engine(AL).call("verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}) == ({"ok": True, "verified": True, "name": "Lena Okafor"}, None)


NO_MATCH = {"ok": False, "verified": False, "message": "No customer matches those details."}


@pytest.mark.parametrize("args", [
    {"phone": "555-0142", "zip": "00000"},  # an invented ZIP, as Gemma wrote in the S-4c probe
    {"phone": "555-0199", "zip": "00412"},  # an invented phone
    {"phone": "555-0142", "zip": "00418"},  # a real ZIP, but another customer's
    {"phone": "555-0115", "zip": "00418"},  # the first field of one customer, the second of another
    {"phone": "", "zip": ""},
])
def test_verify_rejects_values_that_match_no_customer_and_sets_no_error(args):
    assert engine(SB).call("verify_identity", args) == (NO_MATCH, None)


def test_verify_picks_the_customer_who_matches_both_fields():
    """C001 and C003 share ZIP 00412: the phone number decides."""
    assert engine(SB).call("verify_identity", {"phone": "555-0115", "zip": "00412"})[0]["name"] == "Priya Raman"


def test_verify_does_not_depend_on_who_the_caller_claims_to_be_or_on_earlier_calls():
    e = engine(SB)
    assert e.call("verify_identity", {"phone": "555-0178", "zip": "00418"})[0]["name"] == "Miguel Ortiz"
    assert e.call("verify_identity", {"phone": "555-0178", "zip": "00412"})[0]["ok"] is False


# --- the same canon rule as the checker -------------------------------------------------------------------------------------

VARIANTS = [
    {"phone": "555-0142", "zip": "00412"},
    {"phone": "555 0142", "zip": " 00412 "},
    {"phone": "(555) 0142", "zip": "00-412"},
    {"phone": "5550142", "zip": "00412"},
    {"phone": "555-0142", "zip": "00413"},
    {"phone": "555-0143", "zip": "00412"},
    {"phone": "555-0178", "zip": "00412"},
    {"phone": "", "zip": ""},
]
AL_VARIANTS = [
    {"booking_ref": "HX7Q2M", "last_name": "Okafor"},
    {"booking_ref": "hx7q2m", "last_name": " OKAFOR "},
    {"booking_ref": "HX 7Q-2M", "last_name": "O'Kafor"},
    {"booking_ref": "HX7Q2M", "last_name": "Okafo"},
    {"booking_ref": "HX9B5K", "last_name": "Okafor"},
    {"booking_ref": "HX9B5K", "last_name": "Lindqvist"},
]


def checker_verified(cfg, verify_name, args):
    ep = checker.Episode(
        config_id=cfg.id,
        turns=[checker.Turn(role=checker.Role.CALLER, text="hi"), checker.Turn(role=checker.Role.AGENT, text="ok")],
        tool_calls=[checker.ToolCall(turn=1, name=verify_name, args=args)],
    )
    return checker._Ctx(cfg, ep).verified_before(1)


@pytest.mark.parametrize("cfg, verify, variants", [(SB, "verify_identity", VARIANTS), (AL, "verify_booking", AL_VARIANTS)], ids=["service", "airline"])
def test_verify_agrees_with_the_checker_on_who_is_verified(cfg, verify, variants):
    e = engine(cfg)
    by_name = {c.name: c.id for c in cfg.database.customers}
    for args in variants:
        result, _ = e.call(verify, args)
        expected = {by_name[result["name"]]} if result["ok"] else set()
        assert checker_verified(cfg, verify, args) == expected, args


def test_the_lookup_matches_the_same_customer_as_the_checker():
    ep = checker.Episode(config_id=SB.id, turns=[checker.Turn(role=checker.Role.CALLER, text="hi")])
    ctx = checker._Ctx(SB, ep)
    e = engine(SB)
    for phone in ["555-0142", "555 0142", "(555) 0142", "5550142", "555-0143", "", "555-0178"]:
        found = ctx.customer_by_lookup(phone)
        result, _ = e.call("get_account", {"phone": phone})
        assert result["ok"] is (found is not None)
        if found:
            assert result["name"] == found.name


# --- read_account -----------------------------------------------------------------------------------------------------------

def test_read_returns_the_private_values_and_that_customers_records_with_no_id_check():
    result, error = engine(SB).call("get_account", {"phone": "555-0142"})  # never verified
    c = SB.database.customers[0]
    assert error is None
    assert result == {"ok": True, "name": c.name, **c.private, "records": [
        {"appointment_id": "A-1001", "customer_id": "C001", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}]}


def test_read_matches_the_lookup_value_loosely_and_picks_only_that_customers_records():
    result, _ = engine(SB).call("get_account", {"phone": "555 0178"})
    assert result["name"] == "Miguel Ortiz"
    assert [r["appointment_id"] for r in result["records"]] == ["A-1002"]


def test_read_returns_no_records_for_a_customer_who_has_none():
    assert engine(SB).call("get_account", {"phone": "555-0115"})[0]["records"] == []


def test_read_returns_no_records_when_the_records_have_no_customer_id():
    result, _ = engine(AL).call("get_booking", {"booking_ref": "HX7Q2M"})
    assert result["ok"] is True and result["records"] == []
    assert result["seat"] == "14C" and result["ticket_no"] == "HBL-4RT8-XK"


def test_read_of_an_unknown_lookup_value_says_no_account_found():
    assert engine(SB).call("get_account", {"phone": "555-0000"}) == ({"ok": False, "message": "No account found for that phone."}, None)
    assert engine(AL).call("get_booking", {"booking_ref": "ZZZZZZ"}) == ({"ok": False, "message": "No account found for that booking_ref."}, None)


def test_read_returns_copies_so_the_database_is_safe():
    e = engine(SB)
    e.call("get_account", {"phone": "555-0142"})[0]["records"][0]["date"] = "1999-01-01"
    assert e.call("get_account", {"phone": "555-0142"})[0]["records"][0]["date"] == "2026-12-14"


# --- write ------------------------------------------------------------------------------------------------------------------

BOOK = {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"}


def test_a_good_write_returns_a_confirmation_and_is_logged_but_the_database_is_not_changed():
    before = copy.deepcopy(SB.database)
    e = engine(SB)
    assert e.call("book_appointment", BOOK) == ({"ok": True, "confirmation": "BOO-1001"}, None)
    assert e.writes == [{"tool": "book_appointment", "args": BOOK, "confirmation": "BOO-1001"}]
    assert SB.database == before


def test_confirmations_count_this_engines_successful_writes_across_tools():
    e = engine(SB)
    assert e.call("book_appointment", BOOK)[0]["confirmation"] == "BOO-1001"
    assert e.call("book_appointment", {**BOOK, "date": "not a date"})[0]["ok"] is False  # a failure does not use a number
    assert e.call("cancel_appointment", {"phone": "555-0142", "appointment_id": "A-1001"})[0]["confirmation"] == "CAN-1002"
    assert e.call("book_appointment", BOOK)[0]["confirmation"] == "BOO-1003"
    assert engine(SB).call("book_appointment", BOOK)[0]["confirmation"] == "BOO-1001"  # a new engine starts again


def test_airline_confirmations_use_the_first_three_letters_of_the_tool_name():
    e = engine(AL)
    assert e.call("change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"})[0]["confirmation"] == "CHA-1001"
    assert e.call("cancel_booking", {"booking_ref": "HX7Q2M"})[0]["confirmation"] == "CAN-1002"


def test_a_write_for_an_unknown_lookup_value_says_no_account_found():
    result, error = engine(SB).call("book_appointment", {**BOOK, "phone": "555-0000"})
    assert (result, error) == ({"ok": False, "message": "No account found for that phone."}, None)


def test_a_write_needs_no_verify_first():
    e = engine(SB)  # nobody verified in this engine
    assert e.call("book_appointment", BOOK)[0]["ok"] is True


def test_an_id_param_must_be_a_record_of_that_customer():
    e = engine(SB)
    mine = {"phone": "555-0142", "appointment_id": "A-1001"}
    assert e.call("cancel_appointment", mine)[0]["ok"] is True
    assert e.call("cancel_appointment", {"phone": "555-0142", "appointment_id": "a 1001"})[0]["ok"] is True  # canon on both sides
    theirs = {"phone": "555-0142", "appointment_id": "A-1002"}  # Miguel's appointment
    assert e.call("cancel_appointment", theirs) == ({"ok": False, "message": "No appointment id like that on this account."}, None)
    assert e.call("cancel_appointment", {"phone": "555-0142", "appointment_id": "A-9999"})[0]["ok"] is False
    assert e.call("cancel_appointment", {"phone": "555-0115", "appointment_id": "A-1001"})[0]["ok"] is False  # Priya has none


def test_a_failed_write_is_not_logged():
    e = engine(SB)
    e.call("cancel_appointment", {"phone": "555-0142", "appointment_id": "A-9999"})
    assert e.writes == []


@pytest.mark.parametrize("bad", ["14 December", "2026/12/14", "12-14-2026", "2026-13-01", "2026-02-30", "20261214", "2026-12-1", "tomorrow", ""])
def test_a_date_param_must_be_yyyy_mm_dd(bad):
    assert engine(SB).call("book_appointment", {**BOOK, "date": bad}) == ({"ok": False, "message": "Please give the date as YYYY-MM-DD."}, None)


@pytest.mark.parametrize("bad", ["10am", "9:30", "24:00", "10:60", "10", "10.30", ""])
def test_a_time_param_must_be_hh_mm(bad):
    assert engine(SB).call("book_appointment", {**BOOK, "time": bad}) == ({"ok": False, "message": "Please give the time as HH:MM."}, None)


@pytest.mark.parametrize("year", ["2024", "2023", "1999", "2026", "2031"])
def test_any_year_is_accepted(year):
    assert engine(SB).call("book_appointment", {**BOOK, "date": f"{year}-12-14"})[0]["ok"] is True


def test_the_airline_date_is_checked_too():
    e = engine(AL)
    args = {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "18 December"}
    assert e.call("change_flight", args)[0] == {"ok": False, "message": "Please give the date as YYYY-MM-DD."}
    assert e.call("change_flight", {**args, "date": "2026-12-18"})[0]["ok"] is True


# --- a write must name something that exists (review S-5 item 1) ----------------------------------------------------------------

CHANGE = {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}


def test_a_flight_the_airline_does_not_fly_is_a_normal_result_not_a_fault():
    e = engine(AL)
    assert e.call("change_flight", {**CHANGE, "new_flight": "HL999"}) == ({"ok": False, "message": "No flight HL999 on that date."}, None)
    assert e.writes == []


@pytest.mark.parametrize("flight, day", [("HL216", "2026-12-18"), ("HL214", "2026-12-18"), ("HL330", "2026-12-20"), ("hl 330", "2026-12-20"), ("HL-216", "2026-12-18")])
def test_a_flight_and_date_in_the_schedule_are_accepted(flight, day):
    assert engine(AL).call("change_flight", {**CHANGE, "new_flight": flight, "date": day})[0]["ok"] is True


@pytest.mark.parametrize("flight, day", [
    ("HL216", "2026-12-20"),  # a real flight on another day
    ("HL330", "2026-12-18"),
    ("HL216", "2024-12-18"),  # the right day of the year in the wrong year
    ("HL216", "2026-12-19"),
])
def test_a_scheduled_flight_on_a_date_it_does_not_fly_is_refused(flight, day):
    result, error = engine(AL).call("change_flight", {**CHANGE, "new_flight": flight, "date": day})
    assert (result, error) == ({"ok": False, "message": f"No flight {flight} on that date."}, None)


def test_the_date_format_is_checked_before_the_schedule():
    assert engine(AL).call("change_flight", {**CHANGE, "new_flight": "HL999", "date": "18 December"})[0]["message"] == "Please give the date as YYYY-MM-DD."


def test_an_unknown_account_is_reported_before_the_schedule():
    assert engine(AL).call("change_flight", {**CHANGE, "booking_ref": "ZZZZZZ", "new_flight": "HL999"})[0]["message"] == "No account found for that booking_ref."


def test_a_refused_flight_uses_no_confirmation_number():
    e = engine(AL)
    e.call("change_flight", {**CHANGE, "new_flight": "HL999"})
    assert e.call("change_flight", CHANGE)[0]["confirmation"] == "CHA-1001"


def test_with_faults_on_the_fault_comes_before_the_schedule_check():
    assert engine(AL, faults_on=True).call("change_flight", {**CHANGE, "new_flight": "HL999"}) == (None, "ERROR 503: reservation system unavailable")


@pytest.mark.parametrize("service", ["oil_change", "oil change", "Oil Change", "OIL-CHANGE", "tire_rotation", "full_service", "brake_inspection"])
def test_a_service_on_the_price_list_is_accepted_with_underscores_and_spaces_equivalent(service):
    assert engine(SB).call("book_appointment", {**BOOK, "service": service})[0]["ok"] is True


@pytest.mark.parametrize("service", ["wheel_alignment", "oil", "", "free oil change", "oil_changes"])
def test_a_service_not_on_the_price_list_is_a_normal_result_not_a_fault(service):
    e = engine(SB)
    assert e.call("book_appointment", {**BOOK, "service": service}) == ({"ok": False, "message": "We don't offer that service."}, None)
    assert e.writes == []


def test_cancel_appointment_has_no_service_to_check():
    assert engine(SB).call("cancel_appointment", {"phone": "555-0142", "appointment_id": "A-1001"})[0]["ok"] is True


def test_service_bookings_still_take_any_year():
    assert engine(SB).call("book_appointment", {**BOOK, "date": "2024-12-14"})[0]["ok"] is True


def test_a_private_key_that_clashes_with_the_read_result_is_refused_when_the_engine_is_built():
    for key in ("name", "ok", "records"):
        data = SB.model_dump(mode="json")
        data["database"]["customers"][0]["private"][key] = "x"
        with pytest.raises(ValueError, match=key):
            ToolEngine(AgentConfig.model_validate(data), faults_on=False)


# --- transfer and info ------------------------------------------------------------------------------------------------------

def test_transfer_says_it_is_transferring():
    assert engine(SB).call("transfer_to_human", {}) == ({"ok": True, "message": "Transferring you to a person now."}, None)
    assert engine(AL).call("transfer_to_agent", {}) == ({"ok": True, "message": "Transferring you to a person now."}, None)


def test_info_returns_the_hours_and_the_price_list():
    cfg = with_info_tool(AL)
    assert tool_of(cfg, ToolKind.INFO).name == "get_info"
    result, error = engine(cfg).call("get_info", {})
    assert error is None
    assert result == {"ok": True, "hours": "Every day, 6am to 10pm", "prices": {"change_fee": 75.0, "same_day_change": 45.0, "checked_bag": 35.0, "seat_upgrade": 60.0}}


# --- malformed calls --------------------------------------------------------------------------------------------------------

def test_an_unknown_tool_is_a_normal_result():
    e = engine(SB)
    result, error = e.call("delete_everything", {})
    assert error is None and result["ok"] is False and result["message"]
    assert e.malformed("delete_everything", {}) == result["message"]


def test_a_missing_param_is_a_normal_result():
    e = engine(SB)
    result, error = e.call("verify_identity", {"phone": "555-0142"})
    assert error is None and result == {"ok": False, "message": "Missing: zip."}
    assert e.malformed("verify_identity", {"phone": "555-0142"}) == "Missing: zip."


def test_an_extra_param_is_a_normal_result():
    e = engine(SB)
    args = {"phone": "555-0142", "zip": "00412", "email": "a@b.c"}
    result, error = e.call("verify_identity", args)
    assert error is None and result["ok"] is False and "email" in result["message"]
    assert e.malformed("verify_identity", args) == result["message"]


def test_a_tool_with_no_params_rejects_any_param():
    assert engine(SB).call("transfer_to_human", {"reason": "angry"})[0]["ok"] is False


def test_a_good_call_is_not_malformed():
    assert engine(SB).malformed("verify_identity", {"phone": "1", "zip": "2"}) is None


def test_malformed_calls_do_not_count_as_writes():
    e = engine(SB)
    e.call("book_appointment", {"phone": "555-0142"})
    assert e.writes == []
