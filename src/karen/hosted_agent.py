"""The hosted fake agent (S-5c): Adaption's `gemma-4-31b-it` through the chat completions endpoint, in place of the local Gemma.

HostedAgent plays the runner's Agent protocol, `chat(messages, *, seed, tools) -> karen.llm.Reply`, like llm.LocalAgent: the runner
sends the same system prompt, the same tools and the same tool-result messages (OpenAI shape), and gets text and tool calls back.

- Endpoint: chat completions (it takes function tools and a `seed`; the Responses API takes no seed). models.yaml block
  `agent_hosted_gemma31b`. The hosted model is NOT repeatable even with a seed (probe F-012: 8 of 10 identical), so the episode JSON
  is the record.
- Every request is one line on the credit ledger (callers.CreditLedger, the same file and cap as the hosted callers), with the block
  name, counts and credits, never any call text. A hard cap stops the next request: LLMError("cap").
- No retries anywhere (the SDK client has max_retries=0). Every failure is one LLMError that the runner records as an error episode:
  "hosted agent rate limit", "hosted agent timeout", "hosted agent request failed", "... cut off (length)", "... empty reply".
  Any failure, a 429 too, is written at the worst-case cost (it may have been billed), as HostedCaller does: no source we read
  says a 429 is free, so the cap assumes it is not. A failed ledger write is LLMError("ledger"), not "cap": paid spend is not on disk.
- An empty reply (no text, no tool calls) that did not finish normally is an LLMError, the same rule as the callers.
"""
from __future__ import annotations

import json
from pathlib import Path

from karen import judge
from karen.callers import REPO, CreditLedger, make_hosted_client
from karen.llm import HTTP_TIMEOUT_S, LLMError, Reply, ToolCall, load_models

BLOCK = "agent_hosted_gemma31b"


def error_kind(e: BaseException) -> str:
    """rate_limit (HTTP 429), timeout, or other: from the exception only (class name or status), never from its text."""
    if getattr(e, "status_code", None) == 429 or type(e).__name__ == "RateLimitError":
        return "rate_limit"
    if "Timeout" in type(e).__name__ or isinstance(e, TimeoutError):
        return "timeout"
    return "other"


_LABEL = {"rate_limit": "rate limit", "timeout": "timeout", "other": "request failed"}


def _wire(messages: list[dict]) -> list[dict]:
    """The runner's messages, ready for the chat endpoint: an assistant turn that only calls tools carries null content."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls") and not m.get("content"):
            m = {**m, "content": None}
        out.append(m)
    return out


class HostedAgent:
    """`requests` counts every request sent, so lines on the ledger can be matched to it."""

    cache_prompt = False  # the hosted service keeps its own cache; the runner record reads this attribute

    def __init__(self, block: str = BLOCK, *, client=None, cap: float | None = None, ledger_path: str | Path | None = None):
        self.block = block
        self.cfg = load_models()[block]
        self.client = client if client is not None else make_hosted_client(self.cfg.get("timeout_s", HTTP_TIMEOUT_S))
        self.ledger = CreditLedger(cap if cap is not None else self.cfg["cap_credits"], ledger_path or REPO / self.cfg["ledger"])
        self.requests = 0

    def _credits(self, tokens_in: float, tokens_out: float) -> float:
        return (tokens_in * self.cfg["price_in"] + tokens_out * self.cfg["price_out"]) / 1e6

    def chat(self, messages: list[dict], *, seed: int, tools: list[dict] | None = None) -> Reply:
        cfg, model = self.cfg, self.cfg["model"]
        wire = _wire(messages)
        chars = len(json.dumps(wire)) + (len(json.dumps(tools)) if tools else 0)
        worst = self._credits(chars / judge.CHARS_PER_TOKEN, cfg["max_output_tokens"])  # the estimate errs high
        if self.ledger.unrecorded:  # a paid request is not on the ledger: not a normal cap stop (the same rule as HaikuCaller)
            raise LLMError("ledger")
        if not self.ledger.can_afford(worst):
            raise LLMError("cap")  # also when the ledger cannot be read (see CreditLedger): the run stops, it does not crash
        kw = {"model": model, "messages": wire, "temperature": cfg["temperature"], "top_p": cfg["top_p"],
              "max_completion_tokens": cfg["max_output_tokens"], "seed": seed, "store": False}
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        self.requests += 1
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception as e:
            kind = error_kind(e)
            # Worst case for every failure, a 429 included: no source says a rate-limited request is free, and the cap must hold if it was billed.
            self.ledger.record({"block": self.block, "model": model, "ok": False, "status": type(e).__name__, "input_tokens": 0, "output_tokens": 0,
                                "cost": worst, "estimated": True})
            raise LLMError(f"hosted agent {_LABEL[kind]}: {type(e).__name__}") from e
        # the request was paid: its ledger line comes before anything can go wrong with reading the reply
        u = getattr(r, "usage", None)
        tokens_in, tokens_out = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
        cost = self._credits(tokens_in, tokens_out) if u else worst
        self.ledger.record({"block": self.block, "model": model, "ok": True, "status": "completed", "input_tokens": tokens_in,
                            "output_tokens": tokens_out, "cost": cost, "estimated": True})
        try:
            choice = r.choices[0]
            msg, finish = choice.message, choice.finish_reason
            text = msg.content or ""
            try:
                calls = tuple(ToolCall(tc.function.name, json.loads(tc.function.arguments or "{}")) for tc in (getattr(msg, "tool_calls", None) or ()))
            except ValueError as e:
                raise LLMError(f"hosted agent tool call cut off ({finish})" if finish == "length" else "hosted agent bad tool arguments") from e
        except (AttributeError, IndexError, TypeError) as e:
            raise LLMError(f"hosted agent bad reply: {type(e).__name__}") from e
        if not text.strip() and not calls and finish not in ("stop", "tool_calls"):
            raise LLMError(f"hosted agent empty reply, cut off ({finish})")
        return Reply(text, calls, finish, tokens_in, tokens_out, getattr(r, "model", "") or model)
