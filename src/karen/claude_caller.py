"""S-9: Claude as the teacher caller. One client class with the contract ModelCaller wants: chat(messages, *, seed) -> karen.llm.Reply.

messages[0] is the system message (callers.build_caller_prompt), the rest alternate user / assistant and end with a user turn. The client
sends the system text in `system`, the rest as `messages`, and turns the answer into a Reply (finish `stop` for end_turn, `length` for
max_tokens). The seed is ignored: Claude 5.5 takes no temperature or seed, so a teacher episode is NOT repeatable and the episode JSON
(which keeps every request and reply) is the record.

Settings per model are the models.yaml blocks `teacher_sonnet` / `teacher_haiku` (docs read 2026-12-11, see the comment there).
Every response is one line on the judge.Budget ledger (counts and dollars, never any call text); a hard cap stops the next request
before it would be passed (LLMError("cap")). A refusal (stop_reason "refusal") is LLMError("refusal"): the runner side records it as an
error episode. The SDK client is made with max_retries=0 (judge.make_client); this class retries 429 and 5xx itself, each attempt a ledger
line (those cost nothing: an API error is not billed). A timeout, or a connection that dropped after it was made, is booked at the worst case,
as it may have been billed. A connection that never got made (DNS failure, refused, no route: an httpx.ConnectError) cannot have been billed:
one ledger line with no usage, cost 0, so an outage cannot eat the spend cap (2026-12-11: 1,272 such requests were booked at $8.80 and none were paid).
"""
from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

import anthropic
import httpx

from karen import judge
from karen.llm import LLMError, Reply, load_models

log = logging.getLogger(__name__)

TEACHERS = ("sonnet", "haiku")  # keys of the models.yaml blocks teacher_<key>
RETRIES = 3  # extra attempts after a 429 / 5xx / timeout
BACKOFF_S = (2.0, 6.0, 15.0)
_STOP = {"end_turn": "stop", "max_tokens": "length"}


class LockedBudget(judge.Budget):
    """judge.Budget shared by worker threads: the cap check and the charge each hold one lock (the ledger file is append-only)."""

    def __init__(self, cap_usd: float, ledger_path):
        super().__init__(cap_usd, ledger_path)
        self._lock = threading.Lock()
        self._mine = threading.local()  # dollars this thread charged since reset_thread(): one worker = one episode, so it is the episode's cost

    def reset_thread(self) -> None:
        self._mine.total = 0.0

    def thread_total(self) -> float:
        return getattr(self._mine, "total", 0.0)

    def can_afford(self, usd: float) -> bool:
        with self._lock:
            return super().can_afford(usd)

    def charge(self, *a, **kw) -> dict:
        with self._lock:
            entry = super().charge(*a, **kw)
        self._mine.total = self.thread_total() + entry["cost"]
        return entry


def worst_case(stage: str, chars: int, max_tokens: int) -> float:
    """Dollars one request could cost at most: the whole input as a cache write at judge.CHARS_PER_TOKEN, plus max output."""
    p = judge.PRICES[stage]
    return (chars / judge.CHARS_PER_TOKEN * p["write"] + max_tokens * p["out"]) / 1e6


def never_reached(e: Exception) -> bool:
    """True when the request cannot have reached the server: the connection itself failed to be made. A timeout, or a connection that broke
    after it was made (read or write errors), is not this: the server may have seen the request."""
    return (isinstance(e, anthropic.APIConnectionError) and not isinstance(e, anthropic.APITimeoutError)
            and isinstance(e.__cause__, httpx.ConnectError))


class ClaudeCaller:
    """`kind` is the teacher key (sonnet / haiku). `requests` counts every request sent, `retries` the 429 / 5xx / timeout attempts that were
    sent again, `refusals` the refused replies. `sleep` is injectable so tests do not wait."""

    def __init__(self, teacher: str, budget: judge.Budget, *, client=None, sleep=time.sleep):
        if teacher not in TEACHERS:
            raise ValueError(f"unknown teacher '{teacher}' (one of {', '.join(TEACHERS)})")
        self.teacher = teacher
        self.cfg = load_models()[f"teacher_{teacher}"]
        self.model, self.stage = self.cfg["model"], self.cfg["stage"]
        self.budget = budget
        self.client = client if client is not None else judge.make_client()
        self.sleep = sleep
        self.requests = self.retries = self.refusals = 0
        self._lock = threading.Lock()

    def _count(self, name: str) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + 1)

    def _create(self, system: str, messages: list[dict]):
        cfg = self.cfg
        return self.client.messages.create(
            model=self.model, max_tokens=cfg["max_tokens"], system=system, messages=messages,
            thinking={"type": cfg["thinking"]}, output_config={"effort": cfg["effort"]},
            cache_control={"type": "ephemeral"}, timeout=60.0)

    def chat(self, messages: list[dict], *, seed: int) -> Reply:  # seed: Claude 5.5 takes none
        if not messages or messages[0].get("role") != "system":
            raise ValueError("messages[0] must be the system message")
        system, rest = messages[0]["content"], [{"role": m["role"], "content": m["content"]} for m in messages[1:]]
        if not rest or rest[-1]["role"] != "user":
            raise ValueError("messages must end with a user turn (Claude 5.5 rejects assistant prefill)")
        if any(not isinstance(m["content"], str) or not m["content"].strip() for m in rest):
            raise ValueError("every message content must be a non-empty str")
        chars = len(system) + sum(len(m["content"]) for m in rest)
        worst = worst_case(self.stage, chars, self.cfg["max_tokens"])
        for attempt in range(RETRIES + 1):
            if self.budget.unrecorded:  # a paid request is not on the ledger: not a normal cap stop
                raise LLMError("ledger")
            if not self.budget.can_afford(worst):
                raise LLMError("cap")
            self._count("requests")
            try:
                resp = self._create(system, rest)
            except (anthropic.RateLimitError, anthropic.InternalServerError) as e:
                # an API error answer is not billed: a ledger line with no usage and no cost, so the request count matches the lines
                self._charge(False, type(e).__name__, SimpleNamespace(input_tokens=0, output_tokens=0), attempt)
                if attempt == RETRIES:
                    raise LLMError(f"claude caller request failed: {type(e).__name__}") from e
                self._retry(attempt, e)
                continue
            except (anthropic.APITimeoutError, anthropic.APIConnectionError) as e:
                # it may have been billed: the worst case goes on the ledger so the cap holds. Unless the connection was never made: cost 0.
                if never_reached(e):
                    self._charge(False, type(e).__name__, SimpleNamespace(input_tokens=0, output_tokens=0), attempt)
                else:
                    self._charge(False, type(e).__name__, SimpleNamespace(input_tokens=0, cache_creation_input_tokens=chars / judge.CHARS_PER_TOKEN,
                                                                          cache_read_input_tokens=0, output_tokens=self.cfg["max_tokens"]), attempt)
                if attempt == RETRIES:
                    raise LLMError(f"claude caller request failed: {type(e).__name__}") from e
                self._retry(attempt, e)
                continue
            except Exception as e:  # a 400 and the like: no retry, booked at the worst case
                self._charge(False, type(e).__name__, SimpleNamespace(input_tokens=0, cache_creation_input_tokens=chars / judge.CHARS_PER_TOKEN,
                                                                      cache_read_input_tokens=0, output_tokens=self.cfg["max_tokens"]), attempt)
                raise LLMError(f"claude caller request failed: {type(e).__name__}") from e
            break
        refused = resp.stop_reason == "refusal"
        self._charge(not refused, resp.stop_reason, resp.usage, attempt)
        if refused:
            self._count("refusals")
            raise LLMError("refusal")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        u = resp.usage
        tokens_in = sum((getattr(u, k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return Reply(text, (), _STOP.get(resp.stop_reason, "incomplete"), tokens_in, getattr(u, "output_tokens", 0) or 0,
                     getattr(resp, "model", self.model) or self.model)

    def _charge(self, ok: bool, stop: str | None, usage, attempt: int) -> None:
        self.budget.charge(self.stage, self.model, attempt, ok, stop, usage)

    def _retry(self, attempt: int, e: Exception) -> None:
        self._count("retries")
        wait = BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]
        log.warning("claude caller %s: %s, again in %.0f s (attempt %d)", self.teacher, type(e).__name__, wait, attempt + 1)
        self.sleep(wait)
