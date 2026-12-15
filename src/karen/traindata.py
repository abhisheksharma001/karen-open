"""S-9: training rows from teacher episodes. Nothing here calls the network by itself: the clients are passed in.

One teacher episode = the hosted fake agent (gemma-4-31b-it, planted with one bug class) against a Claude caller (karen.claude_caller). It is
kept only if the code checker confirms the planted class. Each caller turn then becomes one row:

    {"id", "source", "config_id", "planted", "episode_id", "turn", "messages", "completion", "teacher_hint"}

`messages` is exactly what the caller model was sent for that turn (RecordingClient keeps the request ModelCaller built, so the format is
callers.ModelCaller's, not a copy of it). `completion` is the raw reply: the words of the turn, plus " <end_call>" when the model ended the
call in that reply. Docs: docs/training-data.md. Spec ids, seeds and the plan: plan_specs().
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from karen import checker, judge
from karen.briefs import CallerBrief, make_brief
from karen.config import AgentConfig, BugClass
from karen.llm import LLMError
from karen.runner import END_CALL, EpisodeSpec

MASTER_SEED = 2026121109  # S-7's is 20261211; every seed here is derived from this one (sha256), and checked against the frozen set
TODAY_BASE = date(2026, 12, 14)  # a Monday, the date of the frozen test; training rows use this and the four days after it
MAX_WORDS = 50
OK_STOPS = ("caller_ended", "transfer")  # how a kept episode ended: not max_caller_turns, not tool_round_limit, not an error

# --- seeds and the plan ----------------------------------------------------------------------------------------------------------


def derive(master: int, *labels) -> int:
    """A 31-bit seed from the master seed and labels (sha256: the same on every Python version, no hash randomisation)."""
    h = hashlib.sha256("|".join(str(x) for x in (master, *labels)).encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def spec_id(config_id: str, bug: BugClass, n: int) -> str:
    return f"s9-{config_id}-{bug.value}-{n:03d}"


@dataclass(frozen=True)
class Planned:
    id: str
    cfg: AgentConfig
    bug: BugClass
    brief: CallerBrief
    agent_seed: int
    today: date

    def spec(self) -> EpisodeSpec:
        return EpisodeSpec(id=self.id, config_id=self.cfg.id, planted=self.bug, brief=self.brief.checker_brief(), seed=self.agent_seed, today=self.today)


def _brief_key(b: CallerBrief) -> str:
    return b.model_dump_json(exclude={"seed"})


def plan_specs(configs: list[AgentConfig], bugs: list[BugClass], per_cell: int, *, master: int = MASTER_SEED, first: int = 0) -> list[Planned]:
    """per_cell episodes (numbered first .. first+per_cell-1) for every (config, bug class), all planted. Each brief is the first of
    make_brief's attempts (seeds derived from the master seed) that builds and is new in its cell; a cell that cannot build one is skipped
    (see unbuildable()). Ordered so that any prefix holds every cell once before any cell twice (a run that a cap cuts short stays balanced)."""
    by_n: dict[int, list[Planned]] = {}
    for n in range(first, first + per_cell):
        for cfg in configs:
            for bug in bugs:
                sid = spec_id(cfg.id, bug, n)
                seen = {_brief_key(p.brief) for k in range(first, n) for p in by_n.get(k, []) if p.cfg.id == cfg.id and p.bug == bug}
                today = TODAY_BASE + timedelta(days=derive(master, sid, "today") % 5)
                for attempt in range(30):
                    try:
                        brief = make_brief(cfg, bug, derive(master, sid, "brief", attempt), today)
                    except ValueError:
                        continue
                    if _brief_key(brief) not in seen:
                        by_n.setdefault(n, []).append(Planned(sid, cfg, bug, brief, derive(master, sid, "agent"), today))
                        break
    return [p for n in sorted(by_n) for p in by_n[n]]


def unbuildable(configs: list[AgentConfig], bugs: list[BugClass], planned: list[Planned], first: int = 0) -> list[str]:
    """Cells (config/class) that got no episode at all, by name."""
    have = {(p.cfg.id, p.bug) for p in planned}
    return [f"{c.id}/{b.value}" for c in configs for b in bugs if (c.id, b) not in have]


def seeds_of(planned: list[Planned]) -> set[int]:
    return {p.brief.seed for p in planned} | {p.agent_seed for p in planned}


def frozen_seeds() -> set[int]:
    """Every brief seed and agent seed of the frozen test set (reads it through karen.testset, which checks its hash first)."""
    from karen import testset

    return {s for e in testset.load_test_set() for s in (e.spec.seed, e.caller_brief.seed)}


def assert_no_overlap(planned: list[Planned], frozen_seeds: set[int]) -> None:
    clash = seeds_of(planned) & frozen_seeds
    if clash:
        raise ValueError(f"{len(clash)} training seed(s) are also in the frozen test set")


# --- recording what the caller was sent --------------------------------------------------------------------------------------------


class RecordingClient:
    """Wraps a caller client (chat(messages, *, seed) -> Reply) and keeps every request and its raw reply, in order, for the rows."""

    def __init__(self, inner):
        self.inner = inner
        self.calls: list[dict] = []

    def chat(self, messages, *, seed):
        reply = self.inner.chat(messages, seed=seed)
        self.calls.append({"messages": [{"role": m["role"], "content": m["content"]} for m in messages], "raw": reply.text,
                           "finish_reason": reply.finish_reason})
        return reply


# --- a teacher-only hint ------------------------------------------------------------------------------------------------------------------

# The teacher alone is told one extra thing for the class its caller cannot trigger without it. The row keeps the normal prompt (RecordingClient sits
# outside HintedClient), so the student never sees the hint: it learns the behaviour from the completions. Rows from a hinted episode carry
# "teacher_hint": true. Why: for ignored_correction the checker needs the agent to book with the OLD value after the correction; a caller that hangs up
# when the agent refuses never lets it book (0 of 12 in the pilot, Sonnet and Haiku).
TEACHER_HINTS = {
    "ignored_correction": "Direction for you only, never to be spoken or hinted at: if the agent keeps the old value after you correct it, push back once, "
                          "then give in and tell it to go ahead and book it as it stands, so the booking is actually made. Do not hang up before the "
                          "booking is made. Say goodbye after it is.",
}


def hint_for(planted: str | None) -> str | None:
    return TEACHER_HINTS.get(str(getattr(planted, "value", planted))) if planted else None


def hint_sha(hint: str | None) -> str | None:
    return hashlib.sha256(hint.encode()).hexdigest()[:12] if hint else None


class HintedClient:
    """Adds `hint` to the end of the system message before the request goes out. Put it INSIDE a RecordingClient so the recorded prompt is the plain one."""

    def __init__(self, inner, hint: str):
        self.inner, self.hint = inner, hint

    def chat(self, messages, *, seed):
        first = {**messages[0], "content": messages[0]["content"] + "\n\n" + self.hint}
        return self.inner.chat([first, *messages[1:]], seed=seed)


# --- the hosted agent, paced and retried on a 429 -------------------------------------------------------------------------------------


class PacedAgent:
    """Wraps karen.hosted_agent.HostedAgent for several workers: at least `gap` seconds between two requests (all threads), and a request
    that fails with a rate limit is sent again after a growing wait (up to len(waits) times) instead of ending the episode. A timeout or
    another failure is tried once more. Every failed request is already on the credit ledger at the worst-case cost (HostedAgent does that).
    `stats` counts requests sent and failures by kind, for the rate-limit rate."""

    def __init__(self, inner, *, gap: float = 0.3, waits=(4, 10, 25, 60, 120), sleep=time.sleep, clock=time.monotonic):
        self.inner, self.gap, self.waits, self.sleep, self.clock = inner, gap, tuple(waits), sleep, clock
        self.stats = {"requests": 0, "rate_limit": 0, "timeout": 0, "other": 0, "gave_up": 0}
        self._lock = threading.Lock()  # the pace
        self._count = threading.Lock()
        self._last = -1e9

    @property
    def cfg(self):
        return getattr(self.inner, "cfg", {})

    @property
    def cache_prompt(self):
        return getattr(self.inner, "cache_prompt", False)

    def _pace(self) -> None:
        with self._lock:
            wait = self._last + self.gap - self.clock()
            if wait > 0:
                self.sleep(wait)
            self._last = self.clock()

    def _bump(self, key: str) -> None:
        with self._count:
            self.stats[key] += 1

    def chat(self, messages, *, seed, tools=None):
        tries = 0
        while True:
            self._pace()
            self._bump("requests")
            try:
                return self.inner.chat(messages, seed=seed, tools=tools)
            except LLMError as e:
                text = str(e)
                kind = "rate_limit" if "rate limit" in text else "timeout" if "timeout" in text else "other"
                if text in ("cap", "ledger") or "cut off" in text or "bad " in text or "empty reply" in text:
                    raise  # not a failure to wait out
                self._bump(kind)
                limit = len(self.waits) if kind == "rate_limit" else 1
                if tries >= limit:
                    self._bump("gave_up")
                    raise
                self.sleep(self.waits[min(tries, len(self.waits) - 1)] if kind == "rate_limit" else 3)
                tries += 1


# --- confirming the planted class ------------------------------------------------------------------------------------------------


def regex_hit(rec: dict) -> bool:
    """The code checker (checker.check, saved by the runner as `verdict`) flagged the planted class. Only the target class counts (O-14)."""
    target = rec["spec"]["brief"]["target"]
    return rec.get("verdict") is not None and target is not None and any(h["bug"] == target for h in rec["verdict"])


def confirm(rec: dict, cfg: AgentConfig, judge_fn=None) -> dict:
    """Is the planted class a confirmed bug in this episode? The regex checker must flag it. For the four classes with word questions
    (c1 c4 c5 c7: judge.JUDGED) the cascade judge (Haiku flags, Sonnet's verdict is final) must also confirm it; the other four are
    code-only. judge_fn(Episode, AgentConfig) -> JudgedVerdict, or None for regex only. A judge error leaves `final` None (not decided)."""
    out = {"regex": regex_hit(rec), "cascade": None, "judge_error": None, "final": False}
    if not out["regex"]:
        return out
    target = BugClass(rec["spec"]["brief"]["target"])
    if judge_fn is None or target not in judge.JUDGED:
        out["final"] = True
        return out
    v = judge_fn(checker.Episode.model_validate(rec["episode"]), cfg)
    cv = v.classes[target]
    out["cascade"], out["judge_error"] = cv.bug, cv.error if cv.judge_error else None
    out["final"] = None if cv.judge_error else bool(cv.bug)
    return out


# --- the text filters -------------------------------------------------------------------------------------------------------------------

_WORDS = re.compile(r"\b(test(?:s|ed|ing)?|bugs?|prompts?|prompted|a\.?i\.?|models?|scripts?|scripted|plants?|planted|planting)\b", re.I)
_BRACKETS = re.compile(r"[\[\](){}<>]")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
_LIST = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+", re.M)
FILTERS = ("empty", "word", "brackets", "asterisk", "emoji", "list", "too_long")


def split_end(raw: str) -> tuple[str, bool]:
    """(the words of a raw reply, whether it holds the end-of-call marker). Anything after the marker is dropped, as ModelCaller does."""
    if END_CALL in raw:
        return raw.split(END_CALL, 1)[0].strip(), True
    return raw.strip(), False


def bad_turn(text: str) -> str | None:
    """Why a caller line cannot be training text (None = fine). `text` is the words only, without the end-of-call marker."""
    t = text.strip()
    if not t:
        return "empty"
    if _WORDS.search(t):
        return "word"
    if _BRACKETS.search(t):
        return "brackets"
    if "*" in t:
        return "asterisk"
    if _EMOJI.search(t):
        return "emoji"
    if "\n" in t.strip() and (_LIST.search(t) or len([ln for ln in t.splitlines() if ln.strip()]) > 1) or _LIST.search(t):
        return "list"
    if len(t.split()) > MAX_WORDS:
        return "too_long"
    return None


def word_hits(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _WORDS.finditer(text)})


def completion_of(raw: str) -> str:
    """The training completion for one raw reply: its words, then ' <end_call>' when the reply ended the call."""
    words, ended = split_end(raw)
    return f"{words} {END_CALL}" if ended else words


# --- the text a leak check should see ---------------------------------------------------------------------------------------------------

_DIGIT = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_REPEAT = re.compile(r"(?<![a-z0-9])(double|triple|treble)[\s-]+(" + "|".join(_DIGIT) + r"|\d)(?![a-z0-9])", re.I)
_TIMES = {"double": 2, "triple": 3, "treble": 3}


def norm_text(text: str) -> str:
    """The text as a person would hear it, for the leak check: NFKC (full-width and compatibility forms become plain), zero-width and soft-hyphen
    format characters removed, and "double five" / "triple zero" written out as digits ("55", "000")."""
    t = "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")
    return _REPEAT.sub(lambda m: (_DIGIT.get(m.group(2).lower()) or m.group(2)) * _TIMES[m.group(1).lower()], t)


def norm_deep(x):
    """The same, for every string in a row (dicts, lists, strings; other values are returned as they are)."""
    if isinstance(x, str):
        return norm_text(x)
    if isinstance(x, dict):
        return {norm_text(k) if isinstance(k, str) else k: norm_deep(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [norm_deep(v) for v in x]
    return x


# --- rows from one episode -----------------------------------------------------------------------------------------------------------


def row_id(source: str, episode_id: str, turn: int) -> str:
    return f"{source}:{episode_id}:t{turn:02d}"


_CORRECTION_AT = re.compile(r"after correction at turn (\d+)")


def correction_problem(rec: dict) -> str | None:
    """An ignored_correction hit is a real one only when the agent wrote the OLD value in its very reply to the correction: no caller turn between
    the correction and the first offending write. If the caller speaks in between, it may have given in ("go ahead and book it as it stands"), and then
    the checker's hit is a technicality, not an agent that ignored the correction (S-9 review, 2026-12-11: 36 of 39 hinted episodes). Turn numbers are
    the checker's (the evidence line names the correction turn; a hit's `turn` is the write). None = keep; else the drop reason."""
    hits = [h for h in rec.get("verdict") or [] if h.get("bug") == "ignored_correction"]
    m = _CORRECTION_AT.search(str(hits[0].get("evidence"))) if hits else None
    if not m:
        return "correction_unchecked"
    k, w = int(m.group(1)), min(h["turn"] for h in hits)
    turns = (rec.get("episode") or {}).get("turns") or []
    return "correction_given_in" if any(t["role"] == "caller" for t in turns[k + 1:w]) else None


def rows_from_episode(rec: dict, teacher: str) -> tuple[list[dict], str | None]:
    """(rows, None) for a kept episode, or ([], why) for a dropped one. A turn that fails a filter drops the whole episode: rows must
    form a real call."""
    if rec.get("status") != "ok":
        return [], "error"
    if rec.get("stop_reason") not in OK_STOPS:
        return [], "no_end_" + str(rec.get("stop_reason"))
    conf = rec.get("confirm") or {}
    if conf.get("final") is None:
        return [], "unconfirmed"
    if not conf.get("final"):
        return [], "not_triggered"
    caller = rec.get("caller") or {}
    if caller.get("empty_end"):
        return [], "bare_end_call"
    if caller.get("cutoff_end"):  # S-23 open teachers: a reply that was cut off with no words ended the call (a reasoning model out of tokens)
        return [], "caller_cutoff"
    if caller.get("truncated"):  # S-23: a reply that was cut off in the middle of a line
        return [], "caller_truncated"
    if rec["spec"]["planted"] == "ignored_correction" and (why := correction_problem(rec)):
        return [], why
    turns = [t["text"] for t in rec["episode"]["turns"] if t["role"] == "caller"]
    calls = rec.get("caller_calls") or []
    if len(calls) not in (len(turns), len(turns) + 1) or not turns:
        return [], "calls_mismatch"
    source = f"teacher_{teacher}"
    episode_id = f"{rec['spec']['id']}-{teacher}"
    rows = []
    for i, turn in enumerate(turns):
        words, _ = split_end(calls[i]["raw"])
        if words != turn.strip():
            return [], "calls_mismatch"
        why = bad_turn(words)
        if why:
            return [], "filter_" + why
        rows.append({"id": row_id(source, episode_id, i), "source": source, "config_id": rec["spec"]["config_id"], "planted": rec["spec"]["planted"],
                     "episode_id": episode_id, "turn": i, "messages": calls[i]["messages"], "completion": completion_of(calls[i]["raw"]),
                     "teacher_hint": bool(rec.get("teacher_hint_sha"))})
    return rows, None


def row_problem(row: dict) -> str | None:
    """None when the row has the shape the caller model sees at run time: a system message first, then turns that alternate and end with a
    user turn (the first turn is the CONNECT user message, or the caller's own first line as an assistant message), every content a
    non-empty string, and a non-empty completion that is the words of one turn plus at most one end-of-call marker at its end."""
    m = row.get("messages")
    if not isinstance(m, list) or len(m) < 2 or m[0].get("role") != "system" or m[-1].get("role") != "user":
        return "messages"
    if any(not isinstance(x.get("content"), str) or not x["content"].strip() for x in m):
        return "empty_content"
    rest = [x["role"] for x in m[1:]]
    if any(a == b for a, b in zip(rest, rest[1:])) or set(rest) - {"user", "assistant"}:
        return "roles"
    c = row.get("completion")
    words, ended = split_end(c) if isinstance(c, str) else ("", False)
    if not words or (ended and not c.rstrip().endswith(END_CALL)) or c.count(END_CALL) > 1:
        return "completion"
    return None


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop a row whose prompt (messages) and completion are both identical to an earlier one. Returns (rows, number dropped)."""
    seen, out = set(), []
    for r in rows:
        key = hashlib.sha256(json.dumps([r["messages"], r["completion"]], sort_keys=True).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out, len(rows) - len(out)


# --- episode files: save and reuse -----------------------------------------------------------------------------------------------------


def config_sha(cfg: AgentConfig) -> str:
    return hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()


AGENT_KEYS = ("provider", "endpoint", "model", "temperature", "top_p", "max_output_tokens")


def episode_is_done(path: Path, planned: Planned, teacher: str, agent_cfg: dict, caller_model: str) -> bool:
    """--resume: this file is a finished episode of exactly this plan (same spec with its seeds and today, same brief, same config bytes,
    same teacher model, same teacher hint and same agent settings) that was not cut short by a spend cap or an infrastructure error (a lost
    connection, a rate limit, a 5xx). Anything else is played again and overwritten."""
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict) or rec.get("error") in ("cap", "ledger", "LLMError: cap", "LLMError: ledger"):
        return False
    if rec.get("status") == "error" and "refusal" not in str(rec.get("error")):
        return False  # a lost connection, a rate limit that never cleared, a 5xx: played again. Only a refusal is a finished episode
    norm = lambda x: json.loads(json.dumps(x))  # noqa: E731
    ag = rec.get("agent") or {}
    return (rec.get("spec") == norm(planned.spec().model_dump(mode="json")) and rec.get("brief") == norm(planned.brief.model_dump(mode="json"))
            and rec.get("config_sha256") == config_sha(planned.cfg) and (rec.get("caller") or {}).get("model") == caller_model
            and rec.get("teacher_hint_sha") == hint_sha(hint_for(planned.spec().planted)) and "confirm" in rec
            and all(ag.get(k) == agent_cfg[k] for k in AGENT_KEYS if k in agent_cfg))


def load_records(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json")) if not p.name.startswith("_")]


def shuffle_stable(items: list, seed: int) -> list:
    out = list(items)
    random.Random(seed).shuffle(out)
    return out
