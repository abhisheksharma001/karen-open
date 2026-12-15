"""B-2 (steps/BUGS.md): `judge.Budget.charge` lost a paid reply when the ledger write failed after construction (folder removed, file
made read-only, full disk), and a ledger that vanished mid-run reset the in-process spend to 0.

Wanted: an unwritable ledger fails at `Budget(...)`, before any paid request; `charge()` never raises for a write failure (the entry
goes to `unrecorded`, still counts in `spent`, and `can_afford` stops all further spending); spend never goes down in-process.

tests/test_judge.py is locked, so the new tests live here. No network: usage is a stand-in object with token counts.
"""

import json
import logging
import os
import shutil
from types import SimpleNamespace

import pytest

from episodes import harmless
from karen import judge, llm
from test_judge import AGENTS, SB, FakeClient, reply

CALLER_CFG = {"model": "claude-haiku-5-5", "max_tokens": 400, "effort": "low", "thinking": "disabled"}
MSGS = [{"role": "user", "content": "hello"}]
NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")


def _usage():
    return SimpleNamespace(input_tokens=1_000, output_tokens=200)


def _charge(budget):
    return budget.charge("haiku", "fake-haiku", 1, True, "end_turn", _usage())


class FakeAnthropic:
    def __init__(self):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Hi.")], stop_reason="end_turn", usage=usage, model="claude-haiku-5-5")


# --- a write failure after construction never loses the entry -----------------------------------------------------

def test_folder_removed_after_init_keeps_the_entry_and_stops_spending(tmp_path, caplog):
    budget = judge.Budget(1.0, tmp_path / "d" / "l.jsonl")
    shutil.rmtree(tmp_path / "d")
    with caplog.at_level(logging.ERROR, logger="karen.judge"):
        entry = _charge(budget)
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and json.dumps(entry) in errors[0] and "FileNotFoundError" in errors[0]
    assert entry["cost"] > 0
    assert budget.entries == [entry] and budget.unrecorded == [entry]
    assert budget.spent == pytest.approx(entry["cost"])
    assert not budget.can_afford(0.0)


@NOT_ROOT
def test_ledger_made_read_only_after_init_keeps_the_entry_and_stops_spending(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text("")
    budget = judge.Budget(1.0, ledger)
    ledger.chmod(0o444)
    try:
        entry = _charge(budget)
    finally:
        ledger.chmod(0o644)
    assert budget.unrecorded == [entry]
    assert budget.spent == pytest.approx(entry["cost"])
    assert not budget.can_afford(0.0)
    assert ledger.read_text() == ""


def test_the_stop_is_logged_once(tmp_path, caplog):
    budget = judge.Budget(1.0, tmp_path / "d" / "l.jsonl")
    shutil.rmtree(tmp_path / "d")
    _charge(budget)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="karen.judge"):
        assert not budget.can_afford(0.0)
        assert not budget.can_afford(0.0)
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1


def test_a_partial_ledger_line_after_an_unrecorded_entry_still_stops_cleanly(tmp_path):
    ledger = tmp_path / "d" / "l.jsonl"
    budget = judge.Budget(1.0, ledger)
    shutil.rmtree(tmp_path / "d")
    _charge(budget)
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"cost": 0.1}) + '\n{"cost": 0.')  # a full disk left half a line
    assert not budget.can_afford(0.0)


def test_a_failure_that_is_not_an_oserror_still_keeps_the_entry(tmp_path, monkeypatch, caplog):
    ledger = tmp_path / "l.jsonl"
    budget = judge.Budget(1.0, ledger)
    real_open = type(ledger).open

    def boom(self, *a, **kw):
        if self == ledger:
            raise RuntimeError("boom")
        return real_open(self, *a, **kw)

    monkeypatch.setattr(type(ledger), "open", boom)
    with caplog.at_level(logging.ERROR, logger="karen.judge"):
        entry = _charge(budget)
    assert budget.unrecorded == [entry] and "RuntimeError" in caplog.text
    assert not budget.can_afford(0.0)


def test_spend_from_another_process_is_added_to_an_unrecorded_entry(tmp_path):
    ledger = tmp_path / "d" / "l.jsonl"
    budget = judge.Budget(1.0, ledger)
    shutil.rmtree(tmp_path / "d")
    lost = _charge(budget)["cost"]
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"cost": 0.25}) + "\n")  # another process wrote to a new ledger
    budget._read_ledger()
    assert budget.spent == pytest.approx(lost + 0.25)


@NOT_ROOT
def test_read_only_ledger_before_init_fails_at_start(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text("")
    ledger.chmod(0o444)
    try:
        with pytest.raises(OSError):
            judge.Budget(1.0, ledger)
    finally:
        ledger.chmod(0o644)


# --- spend never goes down in-process; other processes still raise it ---------------------------------------------

@pytest.mark.parametrize("damage", ["truncate", "remove"])
def test_ledger_truncated_or_removed_mid_run_does_not_lower_spent(tmp_path, damage):
    ledger = tmp_path / "l.jsonl"
    budget = judge.Budget(1.0, ledger)
    paid = _charge(budget)["cost"] + _charge(budget)["cost"]
    if damage == "truncate":
        ledger.write_text("")
    else:
        ledger.unlink()
    budget.can_afford(0.0)
    assert budget.spent == pytest.approx(paid)
    assert not budget.can_afford(1.0 - paid + 0.001)


def test_spend_from_another_process_still_counts(tmp_path):
    ledger = tmp_path / "l.jsonl"
    budget = judge.Budget(1.0, ledger)
    first = _charge(budget)["cost"]
    with ledger.open("a") as f:
        f.write(json.dumps({"cost": 0.25}) + "\n")
    budget.can_afford(0.0)
    assert budget.spent == pytest.approx(first + 0.25)
    second = _charge(budget)["cost"]
    budget.can_afford(0.0)
    assert budget.spent == pytest.approx(first + second + 0.25)


def test_spend_already_in_the_ledger_at_start_counts_and_survives_truncation(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text(json.dumps({"cost": 0.4}) + "\n")
    budget = judge.Budget(1.0, ledger)
    assert budget.spent == pytest.approx(0.4)
    ledger.write_text("")
    budget.can_afford(0.0)
    assert budget.spent == pytest.approx(0.4)


# --- the happy path is unchanged ----------------------------------------------------------------------------------

def test_happy_path_writes_the_entries_and_leaves_unrecorded_empty(tmp_path):
    ledger = tmp_path / "d" / "l.jsonl"
    budget = judge.Budget(1.0, ledger)
    entries = [_charge(budget), _charge(budget)]
    assert [json.loads(line) for line in ledger.read_text().splitlines()] == entries
    assert budget.unrecorded == []
    assert budget.can_afford(0.0)


# --- the paid reply survives (HaikuCaller) ------------------------------------------------------------------------

def test_haiku_reply_survives_a_ledger_write_failure_and_the_next_one_stops_with_ledger(tmp_path):
    client = FakeAnthropic()
    budget = judge.Budget(1.0, tmp_path / "d" / "l.jsonl")
    caller = llm.HaikuCaller(budget, client=client, cfg=CALLER_CFG)
    shutil.rmtree(tmp_path / "d")
    reply = caller.reply("s", MSGS)
    assert reply.text == "Hi." and len(client.calls) == 1
    assert len(budget.unrecorded) == 1
    with pytest.raises(llm.LLMError, match="^ledger$"):  # not "cap": the run did not hit its money cap
        caller.reply("s", MSGS)
    assert len(client.calls) == 1


# --- the judge CLI says so when entries are not on disk -----------------------------------------------------------

class _RemovesLedgerFolder(FakeClient):
    """A fake client that deletes the ledger folder during its first request: the charge after it cannot be written."""

    def __init__(self, folder, **kw):
        super().__init__(**kw)
        self.folder = folder

    def create(self, **kw):
        shutil.rmtree(self.folder, ignore_errors=True)
        return super().create(**kw)


def test_cli_exits_non_zero_and_reports_entries_that_are_not_on_the_ledger(tmp_path, capsys):
    ep = harmless(SB)
    eps = tmp_path / "eps.jsonl"
    eps.write_text("".join(ep.model_dump_json() + "\n" for _ in range(2)))
    folder = tmp_path / "d"
    client = _RemovesLedgerFolder(folder, haiku=[reply(ep, SB)], haiku_model=judge.HAIKU_MODEL, sonnet_model=judge.SONNET_MODEL)
    code = judge.main(["score", str(eps), "--cap-usd", "1", "--configs", str(AGENTS), "--ledger", str(folder / "l.jsonl")], client=client)
    out = capsys.readouterr().out
    assert code == 1 and len(client.calls) == 1  # the second episode made no request
    assert "LEDGER WRITE FAILED: 1 paid request(s)" in out and "NOT on the ledger" in out
    assert "oil change" not in out


def test_cli_with_a_working_ledger_still_exits_zero(tmp_path, capsys):
    ep = harmless(SB)
    eps = tmp_path / "eps.jsonl"
    eps.write_text(ep.model_dump_json() + "\n")
    client = FakeClient(haiku=[reply(ep, SB)], haiku_model=judge.HAIKU_MODEL, sonnet_model=judge.SONNET_MODEL)
    ledger = tmp_path / "l.jsonl"
    assert judge.main(["score", str(eps), "--cap-usd", "1", "--configs", str(AGENTS), "--ledger", str(ledger)], client=client) == 0
    assert "LEDGER WRITE FAILED" not in capsys.readouterr().out and len(ledger.read_text().splitlines()) == 1
