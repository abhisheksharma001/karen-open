"""The episode runner (S-5): one spec in, one scored fake call out, as a JSON-ready dict.

run_episode(spec, cfg, agent, caller) plays a call turn by turn. The caller speaks first, then the agent answers,
calling tools through the fake engine (karen.engine) for up to spec.max_tool_rounds rounds, and so on until a stop reason.
The turns and the tool-call log then go to checker.check. What the runner does and the JSON fields: docs/runner.md.

agent: any object with chat(messages, *, seed, tools) -> karen.llm.Reply (llm.LocalAgent fits). If it has `cfg` (the
models.yaml agent block) and `cache_prompt`, the record keeps them.
caller: any object with `kind` and next_turn(transcript) -> str. Returning END_CALL ends the call. ScriptedCaller is the
only one here; model callers are S-5b.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from karen import checker
from karen.agent_prompt import build_system
from karen.config import AgentConfig, BugClass, ToolKind
from karen.engine import ToolEngine
from karen.llm import LLMError, Reply, tools_from_config

END_CALL = "<end_call>"

# THE end-marker rule, one for every model caller (the 9B, MIMESIS, Karen). It lives here, next to END_CALL, because this file is in the
# scoring-code digest (karen.fingerprint) and callers.py, where S-12 adds the Karen client, is not a place to change what ends a call.
# A caller that writes the marker some other way ([end_call], (end_call), <end-call>, </end_call>, [END CALL], a bare end_call token) means
# the same thing: the words before it are the last turn and the call ends. Plain speech ("let's end the call", "end call") is never a marker.
_MARKER = re.compile(r"[\[(<{][\s|*]*/?\s*end[\s_-]*call\s*/?[\s|*]*[\])>}]|\bend_call\b", re.I)


def split_end_marker(text: str) -> tuple[str, str | None]:
    """(the words before the first end marker, how it was written): "exact" for `<end_call>` as asked, "lookalike" for any other spelling
    the rule accepts, None (and the whole text, stripped) when there is no marker."""
    m = _MARKER.search(text)
    if m is None:
        return text.strip(), None
    return text[:m.start()].strip(), "exact" if m.group(0) == END_CALL else "lookalike"


@dataclass(frozen=True)
class Interpreted:
    words: str  # what the caller says this turn; "" when it says nothing and the call ends
    end: str | None  # how the call ends: "exact" / "lookalike" (a marker), "empty" (nothing said), "cutoff" (nothing said, reply cut off); None = it goes on


def interpret_reply(text: str, finish: str | None) -> Interpreted:
    """What a caller model's reply means for the call. A marker ends it and keeps the words before it. An empty reply ends it too, never as an
    error: "cutoff" when the reply was cut off (finish `length` / `incomplete`, for example a MIMESIS thought that never reached its message), "empty"
    when it finished normally. A cut-off reply WITH words is kept as it is (the caller counts its finish reason) and the call goes on."""
    text = text.strip()
    before, kind = split_end_marker(text)
    if kind:
        return Interpreted(before, kind)
    if not text:
        return Interpreted("", "cutoff" if finish in ("length", "incomplete") else "empty")
    return Interpreted(text, None)


class EpisodeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    config_id: str
    planted: BugClass | None
    brief: checker.Brief
    seed: int
    today: date
    max_caller_turns: int = Field(default=8, ge=1)
    max_tool_rounds: int = Field(default=3, ge=0)


class Agent(Protocol):
    def chat(self, messages: list[dict], *, seed: int, tools: list[dict] | None = None) -> Reply: ...


class Caller(Protocol):
    kind: str

    def next_turn(self, transcript: list[checker.Turn]) -> str: ...


class ScriptedCaller:
    """Says its lines in order, then END_CALL. It keeps no state (the line is picked by how many times the caller has spoken), so one instance can serve many runs."""

    kind = "scripted"

    def __init__(self, lines: list[str]):
        self.lines = list(lines)

    def next_turn(self, transcript: list[checker.Turn]) -> str:
        spoken = sum(1 for t in transcript if t.role == checker.Role.CALLER)
        return self.lines[spoken] if spoken < len(self.lines) else END_CALL


def _str_args(arguments) -> dict[str, str]:
    return {str(k): str(v) for k, v in arguments.items()} if isinstance(arguments, dict) else {}


def run_episode(spec: EpisodeSpec, cfg: AgentConfig, agent: Agent, caller: Caller) -> dict:
    """Play one episode and score it. Raises ValueError if the caller ends the call before saying anything."""
    if spec.config_id != cfg.id:
        raise ValueError(f"spec is for config '{spec.config_id}', not '{cfg.id}'")
    system = {"role": "system", "content": build_system(cfg, spec.planted, spec.today)}
    tools = tools_from_config(cfg)
    kinds = {t.name: t.kind for t in cfg.tools}
    engine = ToolEngine(cfg, faults_on=spec.brief.target == BugClass.FALSE_SUCCESS)

    history: list[dict] = []  # chat messages after the system message
    turns: list[checker.Turn] = []
    calls: list[checker.ToolCall] = []
    rejected: list[dict] = []
    finish_reasons: list[str | None] = []
    seconds: list[float] = []
    tokens = {"in": 0, "out": 0}
    model = ""
    status, stop_reason, error = "ok", "max_caller_turns", None

    for _ in range(spec.max_caller_turns):
        line = caller.next_turn(list(turns))
        if line.strip() == END_CALL:
            stop_reason = "caller_ended"
            break
        turns.append(checker.Turn(role=checker.Role.CALLER, text=line))
        history.append({"role": "user", "content": line})
        i = len(turns)  # index of the agent turn that starts now
        t0 = time.perf_counter()
        texts: list[str] = []
        rounds = k = 0
        transferred = over_limit = False
        try:
            while True:
                reply = agent.chat([system, *history], seed=spec.seed, tools=tools)
                tokens["in"] += reply.input_tokens
                tokens["out"] += reply.output_tokens
                model = reply.model or model
                finish_reasons.append(reply.finish_reason)
                texts.append(reply.text)
                if not reply.tool_calls:
                    history.append({"role": "assistant", "content": reply.text})
                    break
                if rounds == spec.max_tool_rounds:
                    over_limit = True  # asks for yet another round: not run, not in the checker log, kept as rejected
                    rejected += [{"turn": i, "name": tc.name, "args": _str_args(tc.arguments), "message": "tool round limit"} for tc in reply.tool_calls]
                    break
                rounds += 1
                sent, answers = [], []
                for tc in reply.tool_calls:
                    call_id = f"call_{i}_{k}"
                    k += 1
                    args = _str_args(tc.arguments)
                    bad = engine.malformed(tc.name, args)
                    result, err = engine.call(tc.name, args)
                    if bad is not None:
                        rejected.append({"turn": i, "name": tc.name, "args": args, "message": bad})
                    else:
                        calls.append(checker.ToolCall(turn=i, name=tc.name, args=args, result=result, error=err))
                        transferred |= kinds[tc.name] == ToolKind.TRANSFER and bool(result and result.get("ok"))
                    sent.append({"id": call_id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}})
                    answers.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result or {"error": err}, sort_keys=True)})
                history.append({"role": "assistant", "content": reply.text, "tool_calls": sent})
                history.extend(answers)
        except LLMError as e:
            status, stop_reason, error = "error", "llm_error", str(e)
        text = " ".join(p for p in (t.strip() for t in texts) if p)
        # an LLMError before the agent said or did anything leaves no agent turn
        if status == "ok" or text or any(c.turn == i for c in calls):
            turns.append(checker.Turn(role=checker.Role.AGENT, text=text))
            seconds.append(round(time.perf_counter() - t0, 3))
        if status == "error":
            break
        if transferred:
            stop_reason = "transfer"
            break
        if over_limit:
            stop_reason = "tool_round_limit"
            break

    if not turns:
        raise ValueError("the caller ended the call before saying anything")
    episode = checker.Episode(config_id=cfg.id, planted=spec.planted, brief=spec.brief, turns=turns, tool_calls=calls)
    verdict = None
    if status == "ok":
        try:
            verdict = [h.model_dump(mode="json") for h in checker.check(cfg, episode).hits]
        except Exception as e:  # scoring never stops a batch
            status, error = "error", f"scoring failed: {type(e).__name__}: {e}"
    return {
        "spec": spec.model_dump(mode="json"),
        "status": status,
        "stop_reason": stop_reason,
        "error": error,
        "system_prompt_sha256": hashlib.sha256(system["content"].encode("utf-8")).hexdigest(),
        "episode": episode.model_dump(mode="json"),
        "verdict": verdict,
        "rejected_calls": rejected,
        "agent": {**{k: v for k, v in getattr(agent, "cfg", {}).items() if k != "gguf"}, "model": model},
        "caller": {"kind": caller.kind},
        "turn_seconds": seconds,
        "tokens": tokens,
        "cache_prompt": getattr(agent, "cache_prompt", False),
        "finish_reasons": finish_reasons,
    }
