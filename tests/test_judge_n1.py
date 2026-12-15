"""S-3b, review follow-up N-1 (docs/review-s3b.md): "the hard cap is a soft cap". Tests for the cost cap of src/karen/judge.py.

tests/test_judge.py is locked, so the new tests live here and reuse its fake client and helpers. No network: every
test uses the FAKE client, or a stand-in for the `anthropic.Anthropic` constructor. All text is invented.

Three leaks in the cap, one test group each:
  (a) the pre-request estimate left out the JSON schema sent in output_config and used 2.5 chars per token, while the
      measured prefix (SYSTEM, 5,534 chars) is about 3.1K tokens, which is 1.8 chars per token;
  (b) the SDK retries by itself (default max_retries=2), and a retried attempt leaves no ledger entry;
  (c) a second process on the same ledger spends money that a Budget read once at start never sees.
"""

import json
from pathlib import Path

import pytest

from episodes import harmless, script
from karen import judge
from karen.config import BugClass
from test_judge import AGENTS, HAIKU, SB, SONNET, FakeClient, reply, run


# --- (a) the estimate counts the schema and is not below a floor ---------------------------------------------------

# The measured ratio of the prefix is 5,534 chars / 3.1K tokens = 1.8 chars per token. A floor of 2.0 chars per token is
# the weakest bound that the old 2.5 still breaks, so it is a floor and not a second copy of the production number.
FLOOR_CHARS_PER_TOKEN = 2.0


def _haiku_user_message(ep) -> str:
    client = FakeClient(haiku=[reply(ep, SB)])
    run(ep, SB, client)
    return client.of(HAIKU)[0]["messages"][0]["content"]


def test_n_1_estimate_of_a_real_size_request_is_at_least_the_floor_that_counts_the_schema():
    ep = harmless(SB)
    user = _haiku_user_message(ep)
    chars = len(judge.SYSTEM) + len(json.dumps(judge.SCHEMA)) + len(user)
    p, stage = judge.PRICES["haiku"], judge.STAGES["haiku"]
    floor = (chars / FLOOR_CHARS_PER_TOKEN * p["write"] + stage["max_tokens"] * p["out"]) / 1e6
    # a cap equal to the floor: a request estimated below the floor would be sent, one at or above it is refused
    refused = FakeClient()  # any call fails
    budget = judge.Budget(floor)
    judge.judge_episode(ep, SB, client=refused, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    assert refused.calls == []
    # the estimate is not infinite: with room to spare the same request goes out
    allowed = FakeClient(haiku=[reply(ep, SB)])
    judge.judge_episode(ep, SB, client=allowed, haiku_model=HAIKU, sonnet_model=SONNET, budget=judge.Budget(floor * 2))
    assert len(allowed.calls) == 1


def test_n_1_the_schema_sent_in_output_config_is_part_of_the_estimate(monkeypatch):
    ep = harmless(SB)
    cap = 0.01
    # control: with the real schema the request fits under this cap and goes out
    control = FakeClient(haiku=[reply(ep, SB)])
    run(ep, SB, control, cap=cap)
    assert len(control.calls) == 1
    # a schema 400K chars long is sent in output_config like the real one; the request now cannot fit
    monkeypatch.setattr(judge, "SCHEMA", {**judge.SCHEMA, "description": "x" * 400_000})
    client = FakeClient()  # any call fails
    _, budget = run(ep, SB, client, cap=cap)
    assert client.calls == [] and budget.spent == 0.0


# --- (b) no hidden retries inside the SDK ---------------------------------------------------------------------------


def test_n_1_the_cli_builds_the_client_with_max_retries_zero(tmp_path, monkeypatch):
    ep = harmless(SB)
    path = tmp_path / "eps.jsonl"
    path.write_text(ep.model_dump_json() + "\n")
    client = FakeClient(haiku=[reply(ep, SB)], haiku_model=judge.HAIKU_MODEL, sonnet_model=judge.SONNET_MODEL)
    built = []

    def fake_anthropic(*args, **kwargs):
        built.append((args, kwargs))
        return client

    monkeypatch.setattr(judge.anthropic, "Anthropic", fake_anthropic)  # no real client, no key, no network
    assert judge.main(["score", str(path), "--cap-usd", "1", "--configs", str(AGENTS)]) == 0
    assert len(built) == 1
    assert built[0][1].get("max_retries") == 0


# --- (c) the ledger is read again before each request ---------------------------------------------------------------


class OtherWriterClient(FakeClient):
    """After its first reply, another process appends spend to the shared ledger (a request of its own that finished)."""

    def __init__(self, ledger: Path, other_cost: float, **kw):
        super().__init__(**kw)
        self.ledger, self.other_cost = ledger, other_cost

    def create(self, **kw):
        resp = super().create(**kw)
        if len(self.calls) == 1:
            with self.ledger.open("a") as f:
                f.write(json.dumps({"n": 1, "stage": "haiku", "cost": self.other_cost}) + "\n")
        return resp


def test_n_1_spend_another_process_adds_before_the_first_request_refuses_it(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    cap = 0.01
    budget = judge.Budget(cap, ledger_path=ledger)  # reads the ledger here: nothing spent yet
    ledger.write_text(json.dumps({"n": 1, "stage": "sonnet", "cost": cap}) + "\n")  # a second process spends the whole cap
    client = FakeClient()  # any call fails
    ep = harmless(SB)
    judge.judge_episode(ep, SB, client=client, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    assert client.calls == []


def test_n_1_spend_another_process_adds_between_two_requests_refuses_the_second(tmp_path):
    ep = script(SB, BugClass.NO_CONSENT, bad=True)  # the regex flags c1, so Haiku is asked and then Sonnet
    ledger = tmp_path / "ledger.jsonl"
    cap = 0.10
    client = OtherWriterClient(ledger, cap, haiku=[reply(ep, SB)], sonnet=[reply(ep, SB, c1="bug")])
    budget = judge.Budget(cap, ledger_path=ledger)
    v = judge.judge_episode(ep, SB, client=client, haiku_model=HAIKU, sonnet_model=SONNET, budget=budget)
    assert len(client.of(HAIKU)) == 1  # the first request was fine: the ledger was empty
    assert client.of(SONNET) == []  # by the second, the other process had spent the cap: refused, and no more money spent
    c1 = v.classes[BugClass.NO_CONSENT]
    assert c1.judge_error and c1.error == "budget" and c1.source == "regex"
