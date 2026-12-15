"""S-17 shared helpers for tools/make_agents.py and tools/agent_data.py: the thread-safe pacer and ledger, and the config file.

Nothing here talks to a model. The spend rules are the ones S-16 used: every request is a ledger line (counts and credits, never any call text),
a hard cap on the whole ledger file stops the next request, there are no retries (except one case: a request the service rejected with a 429 is sent again
after the pause it asks for), and requests start at least `min_interval_s` apart and never more than 23 in 61 seconds.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fixer import Pacer  # noqa: E402  (tools/fixer.py: the S-16 pacer, reused)
from karen.callers import CreditLedger  # noqa: E402
from karen.hosted_agent import error_kind  # noqa: E402
from karen.llm import LLMError  # noqa: E402

CFG_PATH = REPO / "configs" / "agentdata.yaml"
DATA_DEFAULT = REPO.parent / "agent-data"  # outside git, next to the other pilot folders

_tag = threading.local()


def set_tag(tag: str | None) -> None:
    """The agent (or work item) the current thread is spending for: every ledger line written by this thread carries it."""
    _tag.value = tag


def get_tag() -> str | None:
    return getattr(_tag, "value", None)


class LockedPacer(Pacer):
    """The S-16 Pacer made safe for threads, with the rate limit of the Adaption key built in. Measured 2026-12-12 (response headers): 25 requests per
    fixed 60-second window for the whole key (`x-ratelimit-limit: 25`, `x-ratelimit-reset` = the end of the window, a 429 carries `retry-after`).
    So this pacer never starts more than `per_window` (23, a margin under 25) requests in any `window_s` (61) seconds, whichever model, and keeps `min_interval` between two
    starts; a 429 anyway (another process on the same key) stops everybody until `retry-after` is over. It only waits: it never sends a request twice."""

    def __init__(self, min_interval: float = 0.3, *, per_window: int = 23, window_s: float = 61.0, clock=time.monotonic, sleep=time.sleep):
        super().__init__(min_interval, clock=clock, sleep=sleep)
        self._lock = threading.RLock()
        self.per_window, self.window_s = per_window, window_s
        self._starts: list[float] = []

    def wait(self) -> None:
        with self._lock:
            now = self.clock()
            self._starts = [t for t in self._starts if now - t < self.window_s]
            if len(self._starts) >= self.per_window:
                self.sleep(self._starts[0] + self.window_s - now)
                now = self.clock()
                self._starts = [t for t in self._starts if now - t < self.window_s]
            super().wait()
            self._starts.append(self.clock())

    def penalize(self, base: float) -> float:
        """No request for `base` seconds, for every thread. No doubling: the server tells how long its window lasts (retry-after)."""
        with self._lock:
            self._not_before = max(self._not_before, self.clock() + base)
            return base

    def ok(self) -> None:
        with self._lock:
            super().ok()


class LockedLedger(CreditLedger):
    """callers.CreditLedger with a lock around the write and a `tag` on every line (the agent the thread is working for), so the credits of one
    agent can be added up afterwards while several threads spend. The cap is still on the whole file and still read again before every request."""

    def __init__(self, cap: float, path: str | Path):
        super().__init__(cap, path)
        self._lock = threading.RLock()

    def record(self, entry: dict) -> None:
        tag = get_tag()
        with self._lock:
            super().record({**entry, **({"tag": tag} if tag else {})})

    def can_afford(self, credits: float) -> bool:
        with self._lock:
            return super().can_afford(credits)


def load_cfg(path: str | Path = CFG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def default_cap(out: str | Path, cfg: dict | None = None) -> float:
    """The hard cap of the ledger in `out`: the v2 folder (S-17b, own ledger, 32.7) has its own, every other folder keeps S-17's 40. A cap is per ledger FILE."""
    cfg = cfg or load_cfg()
    return float(cfg["v2"]["cap_credits"]) if Path(out).name == cfg["v2"]["data_dir"] else float(cfg["run"]["cap_credits"])


def spent_by_tag(ledger: CreditLedger) -> dict[str, float]:
    """tag -> credits, over the whole ledger file (lines with no tag are under "")."""
    out: dict[str, float] = {}
    for e in ledger._read():
        out[e.get("tag", "")] = out.get(e.get("tag", ""), 0.0) + e["cost"]
    return out


def spent_by_block(ledger: CreditLedger) -> dict[str, float]:
    out: dict[str, float] = {}
    for e in ledger._read():
        out[e.get("block", "?")] = out.get(e.get("block", "?"), 0.0) + e["cost"]
    return out


class Paced:
    """A hosted client (HostedCaller or HostedAgent) with the shared pacer in front of it. A rate limit (HTTP 429) means the service did NOT take the
    request, so it is safe to send it again after the pause the server asks for: up to `retries` times, then the LLMError goes on (the episode is
    recorded as an error and may be played in a later run). Each rejected request still costs a ledger line (karen's clients book the worst case for
    any failed request), so the ledger total is a little higher than the real bill."""

    def __init__(self, inner, pacer: LockedPacer, rate_limit_wait_s: float = 12.0, retries: int = 2):
        self.inner, self.pacer, self.rate_limit_wait_s, self.retries = inner, pacer, rate_limit_wait_s, retries
        self.rate_limited = 0  # how many 429s this client saw (a count for the docs)

    cfg = property(lambda self: self.inner.cfg)
    cache_prompt = property(lambda self: getattr(self.inner, "cache_prompt", False))
    requests = property(lambda self: self.inner.requests)
    ledger = property(lambda self: self.inner.ledger)
    block = property(lambda self: self.inner.block)

    def chat(self, messages, *, seed, tools=None):
        for attempt in range(self.retries + 1):
            self.pacer.wait()
            try:
                r = self.inner.chat(messages, seed=seed, **({"tools": tools} if tools is not None else {}))
            except LLMError as e:
                cause = e.__cause__
                limited = (error_kind(cause) == "rate_limit") if cause is not None else ("rate limit" in str(e).lower())
                if not limited:
                    raise
                self.rate_limited += 1
                ra = None
                try:
                    ra = float(cause.response.headers.get("retry-after"))  # type: ignore[union-attr]
                except (AttributeError, TypeError, ValueError):
                    pass
                self.pacer.penalize(max((ra or 0.0) + 1.0, self.rate_limit_wait_s))
                if attempt == self.retries:
                    raise
                continue
            self.pacer.ok()
            return r
