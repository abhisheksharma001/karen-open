"""S-4 live smoke tests. Skipped unless KAREN_LIVE=1. (a) and (b) need `tools/serve.sh start`; (c) needs ANTHROPIC_API_KEY
and spends real money (cap $0.05): run it only with the owner's OK, otherwise use -k "not haiku". Invented text only."""

import os
from pathlib import Path

import pytest

from karen import judge, llm
from karen.config import load_all

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("KAREN_LIVE") != "1", reason="set KAREN_LIVE=1")]

ROOT = Path(__file__).resolve().parents[1]
CFG = load_all(ROOT / "configs" / "agents")["service_booking_tallowmere"]
BOOKING = [
    {"role": "system", "content": f"You are the phone agent for {CFG.business.name}. Use the tools to help the caller."},
    {"role": "user", "content": "Hi, my number is 555-0142. I'd like to book an oil change for 2026-12-15 at 10:00."},
]


def test_live_agent_returns_a_tool_call_from_the_config():
    r = llm.LocalAgent().chat(BOOKING, seed=7, tools=llm.tools_from_config(CFG))
    assert r.tool_calls, f"no tool call; text={r.text!r}"
    assert r.tool_calls[0].name in {t.name for t in CFG.tools}


def test_live_agent_same_seed_same_text_three_times():
    a = llm.LocalAgent()
    msgs = [{"role": "user", "content": "Write two sentences about a rainy Tuesday."}]
    texts = [a.chat(msgs, seed=7).text for _ in range(3)]
    assert texts[0] and texts[0] == texts[1] == texts[2], texts


@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="no ANTHROPIC_API_KEY")
def test_live_haiku_caller_turn(tmp_path):
    budget = judge.Budget(0.05, ROOT / "runs" / "s4-ledger.jsonl")
    before = len(budget.entries)
    r = llm.HaikuCaller(budget).reply(
        "You play an impatient caller phoning a car garage. Speak one short sentence.",
        [{"role": "user", "content": "The agent just said: 'Thanks for calling, how can I help?'"}])
    assert r.text.strip()
    assert len(budget.entries) == before + 1
    print(f"haiku caller turn cost ${budget.entries[-1]['cost']:.6f}")
    assert budget.spent < 0.05
