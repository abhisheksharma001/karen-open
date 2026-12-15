"""S-10: the one place that turns Karen's caller messages into the single prompt string the trained model is shown.

Why it exists: Adaption's raw upload takes a plain-string `prompt` and `completion` per row (N-2 probe, research/adaption-train-2026-12-11.md;
a nested array is silently mangled). A training row therefore holds ONE string, not a message list. The trained model is then served as
one user message holding that same string. If training rows and the run-time caller built that string in two places, a small drift
(a label, a blank line) would be a train/test mismatch nobody sees. So both call render_prompt() below.

- render_prompt(messages): the ModelCaller message list (system = caller prompt, then CONNECT or agent turns as `user`, caller turns as
  `assistant`) -> one string.
- training_pair(messages, completion): what one training row uploads: {"prompt": render_prompt(messages), "completion": the caller line}.
- KarenPromptCaller: a ModelCaller that sends `[{"role": "user", "content": render_prompt(messages)}]` to its client. S-12 runs the trained
  LoRA with it. Everything else (END_CALL, empty replies, finish reasons) is ModelCaller's own code.
- S-13 (Karen-plan, exploratory): the prompt string is the same render_prompt; only the completion differs: `Plan: <the caller's private intention>` then
  `Say: <the line>` (plan_completion). KarenPlanCaller keeps only the text after `Say:`; the plan goes to the episode record, never to the agent.

Changing any text here changes the format: bump FORMAT_VERSION and train again (the build manifest records the version).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import replace
from datetime import date

from karen.briefs import CallerBrief
from karen.callers import CONNECT, ModelCaller
from karen.config import AgentConfig
from karen.runner import END_CALL

log = logging.getLogger(__name__)

FORMAT_VERSION = "karen-prompt-v1"
PLAN_FORMAT_VERSION = "karen-plan-v1"  # S-13: the completion is `Plan: ...\nSay: ...`; the prompt string is unchanged, so FORMAT_VERSION stays
PLAN = "Plan:"
SAY = "Say:"
HISTORY = "The call so far:"
AGENT = "Agent:"
CALLER = "You:"
ASK = "Write your next line as the customer."


def render_prompt(messages: list[dict]) -> str:
    """ModelCaller messages -> one plain string: the caller prompt, a blank line, "The call so far:", one "Agent: ..." / "You: ..." line
    per turn (or the CONNECT note when the call has only just connected), a blank line, then the ask for the next line.

    Raises ValueError for a list ModelCaller could not have produced: no system message first, a second system message, an unknown role,
    non-string content, nothing after the system message, or a last message that is not an agent turn (the caller is always asked
    right after the agent spoke, or right after CONNECT)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("content"), str):
            raise ValueError("every message must be a dict with a string `content`")
    if messages[0].get("role") != "system":
        raise ValueError("the first message must be the system message")
    rest = messages[1:]
    if not rest:
        raise ValueError("no turns after the system message")
    if bad := sorted({str(m.get("role")) for m in rest} - {"user", "assistant"}):
        raise ValueError(f"unexpected role(s) after the system message: {', '.join(bad)}")
    if rest[-1]["role"] != "user":
        raise ValueError("the last message must be an agent turn (role user)")
    if len(rest) == 1 and rest[0]["content"] == CONNECT:
        lines = [CONNECT]
    else:
        lines = [f"{AGENT if m['role'] == 'user' else CALLER} {m['content']}" for m in rest]
    return "\n\n".join([messages[0]["content"], "\n".join([HISTORY, *lines]), ASK])


def check_completion(completion: str) -> str:
    """The caller line to learn, stripped (the runtime strips every reply too). END_CALL, when there, must be written once, last, and
    after some words: the model has to learn to say a goodbye and then <end_call>, never <end_call> on its own. ValueError otherwise."""
    if not isinstance(completion, str):
        raise ValueError("completion must be a string")
    text = completion.strip()
    if not text:
        raise ValueError("completion is empty")
    if END_CALL in text:
        before = text.split(END_CALL, 1)[0].strip()
        if text.count(END_CALL) != 1 or not text.endswith(END_CALL) or not before:
            raise ValueError(f"{END_CALL} must come once, at the very end, after the goodbye words")
    return text


def training_pair(messages: list[dict], completion: str) -> dict[str, str]:
    """One upload row for Adaption raw mode: two plain strings, nothing nested."""
    return {"prompt": render_prompt(messages), "completion": check_completion(completion)}


class _RenderingClient:
    """Wraps a caller client: the system + turn messages ModelCaller builds go out as the one user message of render_prompt."""

    def __init__(self, client):
        self.client = client

    def chat(self, messages: list[dict], *, seed: int):
        return self.client.chat([{"role": "user", "content": render_prompt(messages)}], seed=seed)


class KarenPromptCaller(ModelCaller):
    """The runner's Caller for the trained Karen model. Same turn handling as ModelCaller; the client sees one user message holding
    render_prompt(messages), exactly the prompt string of a training row. `client` is any object with chat(messages, *, seed) -> Reply
    (a LocalCaller on a llama-server that has the LoRA loaded)."""

    def __init__(self, client, brief: CallerBrief, config: AgentConfig, today: date, kind: str):
        super().__init__(_RenderingClient(client), brief, config, today, kind)


# --- S-13: a short hidden plan before each line ---------------------------------------------------------------------------------------------

_SAY_LINE = re.compile(r"^[ \t]*" + re.escape(SAY) + r"[ \t]*", re.M)
_NEXT_MARK = re.compile(r"\n[ \t]*(?:" + re.escape(PLAN) + "|" + re.escape(SAY) + ")")  # a later line that starts a new Plan: or Say:


def plan_completion(plan: str, say: str) -> str:
    """One Karen-plan training completion: `Plan: <plan>` on one line, then `Say: <the caller line>` (checked as check_completion checks any line).
    ValueError for an empty plan, a plan that runs over a line or holds the words `Say:`."""
    plan = " ".join(plan.split())
    if not plan or SAY in plan or PLAN in plan:
        raise ValueError("the plan must be one non-empty line without `Plan:` or `Say:` in it")
    return f"{PLAN} {plan}\n{SAY} {check_completion(say)}"


def split_plan(text: str) -> tuple[str, str | None, bool]:
    """(plan, line, cut) of a Karen-plan reply: the plan is what comes before the first `Say:` line (a leading `Plan:` removed); the line is only the
    text after that `Say:`, up to the next line that starts with `Plan:` or `Say:` (a model that goes on to write a second plan must not have it
    spoken), stripped. cut is True when the reply held such a later line and the line was cut there. line is None when the reply has no `Say:` or
    nothing between it and the end (or the next such line): the caller's format error."""
    m = _SAY_LINE.search(text)
    head = (text if m is None else text[:m.start()]).strip()
    plan = head[len(PLAN):].strip() if head.startswith(PLAN) else head
    if m is None:
        return plan, None, False
    rest = text[m.end():]
    nxt = _NEXT_MARK.search(rest)
    line = (rest if nxt is None else rest[:nxt.start()]).strip()
    return plan, line or None, nxt is not None


class _PlanClient(_RenderingClient):
    """_RenderingClient that also splits the model's reply: the Reply it returns holds only the words after `Say:` (nothing else can reach ModelCaller,
    so nothing else can reach the agent). A reply with no `Say:` becomes an empty reply of the same finish reason (ModelCaller ends the call on it,
    the same way every time) and is logged. A reply that goes on to a second `Plan:` or `Say:` line after its line is cut at that line (`say_truncated`,
    logged, and `raw` keeps the whole reply for audit): the words after the cut are never sent. `calls` has one dict per reply in the shape of MimesisClient.calls, because tools/score_run.py saves a
    client's `calls` in the episode record (rec["caller"]["thoughts"]) and reads these keys for its report: the plan is `thought`, the line `reply`,
    `think_closed` is False for a reply with no `Say:` (and `raw` then keeps the model's text), `no_think` for a reply with no plan."""

    def __init__(self, client):
        super().__init__(client)
        self.calls: list[dict] = []

    def chat(self, messages: list[dict], *, seed: int):
        t0 = time.perf_counter()
        reply = super().chat(messages, seed=seed)
        plan, line, cut = split_plan(reply.text)
        self.calls.append({"thought": plan, "reply": line or "", "finish": reply.finish_reason, "think_closed": line is not None, "no_think": not plan,
                           "say_truncated": cut, "completion_tokens": reply.output_tokens, "seconds": round(time.perf_counter() - t0, 3),
                           "raw": reply.text if line is None or cut else None})
        if line is None:
            log.warning("karen plan caller format error: reply %d has no `Say:` line (or nothing after it) (finish %s, %d chars): it counts as an empty reply",
                        len(self.calls), reply.finish_reason, len(reply.text))
        if cut:
            log.warning("karen plan caller: reply %d went on to a second `Plan:` or `Say:` line after its line: cut there, the rest is not sent", len(self.calls))
        return replace(reply, text=line or "")


class KarenPlanCaller(KarenPromptCaller):
    """The runner's Caller for Karen-plan (S-13). Same prompt as KarenPromptCaller; the model answers `Plan: ...\nSay: ...` and only the text after `Say:`
    is the caller's line (end marker and all). `plans` are the plans in order; `format_errors` counts replies with no `Say:`; `say_truncations` counts replies cut at a second `Plan:`/`Say:` line. The plans are also
    saved on the client as `client.calls` (the one-client-per-episode hook tools/score_run.py already uses for MIMESIS), so they land in the episode
    record, apart from the transcript."""

    def __init__(self, client, brief: CallerBrief, config: AgentConfig, today: date, kind: str):
        super().__init__(client, brief, config, today, kind)
        self.client = _PlanClient(client)
        client.calls = self.client.calls

    @property
    def plans(self) -> list[str]:
        return [c["thought"] for c in self.client.calls]

    @property
    def format_errors(self) -> int:
        return sum(not c["think_closed"] for c in self.client.calls)

    @property
    def say_truncations(self) -> int:
        """Replies whose line was cut at a later `Plan:` / `Say:` line."""
        return sum(c["say_truncated"] for c in self.client.calls)
