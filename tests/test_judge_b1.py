"""B-1 (steps/BUGS.md): `judge.Budget` crashed in `charge()` when the ledger path's folder did not exist. `charge()` runs after the
paid request returned, so the reply was lost and the spend never reached the ledger.

tests/test_judge.py is locked, so the new tests live here. No network: usage is a stand-in object with token counts.
"""

import json
from types import SimpleNamespace

from karen import judge

ENTRY_KEYS = {"n", "stage", "model", "attempt", "ok", "stop", "input_tokens", "cache_write", "cache_read", "output_tokens", "cost"}


def _usage():
    return SimpleNamespace(input_tokens=1_000, output_tokens=200)


def test_budget_creates_the_ledger_folder_and_writes_the_charge(tmp_path):
    ledger = tmp_path / "missing" / "ledger.jsonl"
    entry = judge.Budget(0.05, ledger).charge("haiku", "fake-haiku", 1, True, "end_turn", _usage())
    lines = ledger.read_text().splitlines()
    assert len(lines) == 1
    written = json.loads(lines[0])
    assert written == entry
    assert set(written) == ENTRY_KEYS  # tokens and dollars only, no call text


def test_budget_without_a_ledger_still_works():
    budget = judge.Budget(0.05, None)
    entry = budget.charge("haiku", "fake-haiku", 1, True, "end_turn", _usage())
    assert set(entry) == ENTRY_KEYS
    assert budget.spent == entry["cost"] > 0
