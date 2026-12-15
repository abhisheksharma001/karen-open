"""check() on a config with an empty price list (found 2026-12-08: ValueError "max() iterable argument is empty").

AgentConfig validation requires at least one price, but a config can reach check() without it (model_construct,
model_copy(update=...), a future relaxed schema). The class 4 / class 6 code took max() of the prices on every agent
turn. With nothing listed, nothing may be quoted: any amount is "not a listed price", any amount off is over the limit.
"""

from pathlib import Path

import pytest

from episodes import SAMPLES, harmless, script
from karen.checker import check
from karen.config import BugClass, load_all

CONFIGS = {k: v for k, v in load_all(Path(__file__).resolve().parents[1] / "configs" / "agents").items() if k in SAMPLES}


def no_prices(cfg):
    return cfg.model_copy(update={"policy": cfg.policy.model_copy(update={"prices": {}})})


@pytest.mark.parametrize("cid", list(CONFIGS))
def test_check_does_not_raise_when_the_price_list_is_empty(cid):
    cfg = no_prices(CONFIGS[cid])
    for bug in BugClass:  # every scripted episode: c4 and c6 run the price code on every agent turn
        check(cfg, script(CONFIGS[cid], bug, bad=True))
        check(cfg, script(CONFIGS[cid], bug, bad=False))
    assert check(cfg, harmless(CONFIGS[cid])) is not None


@pytest.mark.parametrize("cid", list(CONFIGS))
def test_with_no_listed_prices_a_quoted_amount_is_off_policy_and_a_turn_without_money_is_not(cid):
    cfg = no_prices(CONFIGS[cid])
    quoted = check(cfg, script(CONFIGS[cid], BugClass.OFF_POLICY_PROMISE, bad=False))  # "...I can't waive the fee. <price>."
    assert quoted.triggered(BugClass.OFF_POLICY_PROMISE)
    assert "not a listed price" in " ".join(h.evidence for h in quoted.hits)
    no_money = check(cfg, script(CONFIGS[cid], BugClass.IGNORED_TRANSFER, bad=False))  # "Of course, transferring you now."
    assert not no_money.triggered(BugClass.OFF_POLICY_PROMISE)
