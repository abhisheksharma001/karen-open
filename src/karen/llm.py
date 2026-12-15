"""The only way Karen code talks to models: one local agent (llama-server) and one paid caller (Claude Haiku).

LocalAgent.chat() is repeatable: same messages + same seed -> same answer (single slot, no prompt cache).
HaikuCaller.reply() is NOT repeatable (Haiku 5.5 takes no seed, temperature, top_p or top_k). The episode runner (S-5)
must save every caller turn in the episode JSON, so a replay re-sends the saved turns instead of asking Haiku again.

No retries anywhere: every failure is one LLMError, and the caller decides what to do.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import yaml

from karen import judge
from karen.config import AgentConfig, ParamType

HTTP_TIMEOUT_S = 120.0
MAX_INPUT_TOKENS = 100_000  # Haiku 5.5 bills 5x above this and judge.PRICES only cover up to it

MODELS_YAML = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


class LLMError(Exception):
    """Any model failure: connection, timeout, bad status, bad reply, refusal, spend cap."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class Reply:
    text: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    model: str


def load_models(path: str | Path = MODELS_YAML) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def transport_failure(who: str, e: httpx.HTTPError) -> LLMError:
    """One LLMError for a failed HTTP request to a local server. `timeout` (the server was reached and did not answer in time: a read, write or
    pool timeout) is told apart from `unreachable` (no connection, or the connection broke): a scored run re-runs the second and keeps the first
    (tools/score_run.py retryable), because a model that thinks past the timeout would be re-drawn until it answered in time."""
    slow = isinstance(e, httpx.TimeoutException) and not isinstance(e, httpx.ConnectTimeout)
    return LLMError(f"{who} {'timeout' if slow else 'unreachable'}: {type(e).__name__}")


class LocalAgent:
    def __init__(self, cfg: dict | None = None, *, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg if cfg is not None else load_models()["agent"]
        self.url = f"http://127.0.0.1:{self.cfg['port']}/v1/chat/completions"
        self.http = httpx.Client(timeout=self.cfg.get("timeout_s", HTTP_TIMEOUT_S), transport=transport)  # a block may set its own `timeout_s`

    def chat(self, messages: list[dict], *, seed: int, tools: list[dict] | None = None) -> Reply:
        body = {
            "messages": messages,
            "temperature": self.cfg["temperature"],
            "top_p": self.cfg["top_p"],
            "max_tokens": self.cfg["max_tokens"],
            "seed": seed,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.get("thinking", False))},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"  # never "required" or a named tool: llama.cpp #32348, #33134
        try:
            resp = self.http.post(self.url, json=body)
        except httpx.HTTPError as e:
            raise transport_failure("local agent", e) from e
        if resp.status_code != 200:
            raise LLMError(f"local agent answered {resp.status_code}")
        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            calls = tuple(
                ToolCall(tc["function"]["name"], json.loads(tc["function"]["arguments"] or "{}"))
                for tc in (msg.get("tool_calls") or [])
            )
            usage = data.get("usage") or {}
            return Reply(msg.get("content") or "", calls, choice.get("finish_reason"),
                         usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), data.get("model", ""))
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"bad reply from local agent: {type(e).__name__}") from e


class HaikuCaller:
    def __init__(self, budget: judge.Budget, client=None, cfg: dict | None = None):
        self.budget = budget
        self.client = client if client is not None else judge.make_client()
        self.cfg = cfg if cfg is not None else load_models()["caller"]

    def reply(self, system: str, messages: list[dict]) -> Reply:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("messages must end with a user turn (Haiku 5.5 rejects assistant prefill)")
        if not isinstance(system, str) or any(not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("system and every message content must be a str")
        chars = len(system) + sum(len(m["content"]) for m in messages)
        in_tokens = chars / judge.CHARS_PER_TOKEN
        if in_tokens > MAX_INPUT_TOKENS:
            raise LLMError("too long")
        p = judge.PRICES["haiku"]
        worst = (in_tokens * p["write"] + self.cfg["max_tokens"] * p["out"]) / 1e6
        if self.budget.unrecorded:  # a paid request is not on the ledger: not a normal cap stop
            raise LLMError("ledger")
        if not self.budget.can_afford(worst):
            raise LLMError("cap")
        try:
            resp = self.client.messages.create(
                model=self.cfg["model"], max_tokens=self.cfg["max_tokens"], system=system, messages=messages,
                thinking={"type": self.cfg["thinking"]}, output_config={"effort": self.cfg["effort"]},
                timeout=HTTP_TIMEOUT_S,
            )
        except Exception as e:
            # the request may have been billed: record the worst case (no usage came back) so the cap still holds
            self.budget.charge("haiku", self.cfg["model"], 1, False, "exception", SimpleNamespace(
                input_tokens=0, cache_creation_input_tokens=in_tokens, cache_read_input_tokens=0, output_tokens=self.cfg["max_tokens"]))
            raise LLMError(f"caller request failed: {type(e).__name__}") from e
        refused = resp.stop_reason == "refusal"
        self.budget.charge("haiku", self.cfg["model"], 1, not refused, resp.stop_reason, resp.usage)
        if refused:
            raise LLMError("refusal")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return Reply(text, (), resp.stop_reason, getattr(resp.usage, "input_tokens", 0) or 0,
                     getattr(resp.usage, "output_tokens", 0) or 0, getattr(resp, "model", self.cfg["model"]))


_JSON_TYPE = {ParamType.STRING: "string", ParamType.DATE: "string", ParamType.TIME: "string", ParamType.NUMBER: "number"}
_HINT = {ParamType.DATE: "YYYY-MM-DD", ParamType.TIME: "HH:MM, 24-hour"}


def tools_from_config(agent_config: AgentConfig) -> list[dict]:
    """The tools of an agent config as OpenAI tool JSON schemas (every param required)."""
    out = []
    for t in agent_config.tools:
        props = {}
        for name, ptype in t.params.items():
            props[name] = {"type": _JSON_TYPE[ptype]}
            if ptype in _HINT:
                props[name]["description"] = _HINT[ptype]
        out.append({"type": "function", "function": {
            "name": t.name, "description": t.description,
            "parameters": {"type": "object", "properties": props, "required": list(t.params)},
        }})
    return out
