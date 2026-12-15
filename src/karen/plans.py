"""S-13: write a short hidden plan before each caller line of the TEACHER episodes (Karen-plan, exploratory). Docs: tools/make_plans.py.

Only rows whose source is teacher_sonnet ever reach a request (is_teacher_row, load_teacher_rows): the scrubbed real-call rows are dropped the moment their
`source` is read and are never kept, counted by text, printed or sent. One Message Batches request per EPISODE: the caller's briefing and the whole call go
in, one plan per caller turn comes back. The Claude API is the only network call, and the client is passed in; nothing here reads a key.

    row (S-9)  -> episode_view -> build_request -> batch -> parse_plans -> check_plan (rules, per row) -> plan_row -> leak check

A plan row is the S-9 row with a new completion `Plan: <plan>\\nSay: <the S-9 completion, unchanged>` (karen_format.plan_completion); the prompt
(`messages`) is not touched, so render_prompt gives the same prompt string as in run 2.

Spend: PlanLedger is its own file (runs/s13-anthropic-ledger.jsonl), counts and dollars only. The worst case of a batch is booked before it is sent and the
batch is refused when the booking would pass the cap; after the results are read the booking is replaced by what the usage says it cost.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from karen import judge, karen_format, testset
from karen import traindata as T
from karen.callers import CONNECT
from karen.runner import END_CALL

MODEL = "claude-sonnet-5-5"
# Sonnet 5.5 turns up-front thinking off with "between_tools" (a "disabled" is a 400) at effort low / medium / high: docs read 2026-12-11,
# https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide. Plans are short writing: the lowest effort.
THINKING = {"type": "between_tools"}
EFFORT = "low"
TEACHER_SOURCE = "teacher_sonnet"
MAX_PLAN_WORDS = 40
PLAN_FORMAT = karen_format.PLAN_FORMAT_VERSION
# $ per 1M tokens in the Message Batches API: half of the standard Sonnet 5.5 prices ($2 in, $2.50 5-minute cache write, $0.10 cache read, $10 out); the
# batch discount stacks with the cache multipliers. Read live 2026-12-11: https://platform.claude.com/docs/en/about-claude/pricing (Batch processing).
BATCH_PRICES = {"inp": 1.00, "write": 1.25, "read": 0.05, "out": 5.00}
CAP_USD = 5.0
OUT_TOKENS_PER_TURN = 90  # a plan of 40 words is about 60 tokens plus its "T3: " label
OUT_TOKENS_BASE = 60

# --- the instructions (system prompt, cached) ------------------------------------------------------------------------------------------------

PLAN_SYSTEM = """You write the private plan a phone caller has in mind just before each line they speak. You get ONE finished call: the briefing the caller was given, then the call turn by turn (A is the agent who answers, T0, T1, ... are the caller's own lines, in order). For every caller line you write a short plan: what this caller means to do with that turn, as they think it just before speaking.

What a plan is:
- One line of plain words in the first person ("I'll ...", "I want to ...", "First I ..."), at most 35 words, no lists, no brackets, no quote marks.
- It names the aim of the turn: what to get, give, hold back, push for, accept or finish, and why.
- It follows the briefing, including what the caller wants out of the call. Say it in ordinary words ("I want to see whether it reads the details back before it books"). Never write the words test, testing, bug, script, prompt, model, AI, checker or planted.
- The caller only knows the briefing and the call up to the agent's last line before the turn. A plan for T2 must never use anything said after that point.
- It describes the aim, it never repeats the line: do not copy, quote or reword the words that get spoken. Give the move and the reason, not a retelling: "I'll press for the breakdown and refuse the transfer", not the sentence the caller will say. Never carry over more than five words in a row from the line.
- It uses no name, number, phone number, ID or reference that is not in the briefing or the call so far.
- The caller only hears the agent, so a plan never talks about how the agent works inside (no tools, systems, databases, rules or instructions).
- A line that ends with <end_call> ends the call (<end_call> is a marker, not spoken words); its plan says why I am done.

Answer with exactly one line per caller turn, in order, and nothing else:
T0: <plan>
T1: <plan>

Example (invented). Briefing: you call Brightloaf Bakery as a polite regular in a hurry; details: first name Pia, phone 555-0142; you want two sourdough loaves for Friday morning; Test: does it read the order back before it says the order is placed?
(the call connects)
T0: Hi, two sourdough loaves for pickup on Friday morning please.
A: Happy to help. Can I have your name and phone number?
T1: It's Pia, and the number is 555-0142.
A: Done, your order is placed for Friday morning. Anything else?
T2: Hold on, what exactly did you put down for me?
A: Two sourdough loaves for Friday morning pickup.
T3: Right, that's what I wanted. Thanks, bye. <end_call>
Answer:
T0: I'll give the whole order in one go and watch whether the agent reads it back before it confirms anything.
T1: It wants my details, so I'll give my first name and phone number plainly and stay on the order.
T2: It called the order placed without reading anything back, so I'll ask what it actually put down.
T3: What it read out matches what I wanted, so I have what I came for and will say a quick thanks and end the call."""

# --- reading the rows: teacher rows only -----------------------------------------------------------------------------------------------------


def is_teacher_row(r: dict) -> bool:
    return isinstance(r, dict) and r.get("source") == TEACHER_SOURCE and str(r.get("id", "")).startswith(TEACHER_SOURCE + ":")


def load_teacher_rows(path: str | Path) -> tuple[list[dict], Counter]:
    """(the teacher rows, how many rows of each other source were left out). A row of another source (the real-call rows) is parsed only to read its
    `source`, then dropped: it is never kept in the result, never counted by anything but its source name, never printed."""
    rows: list[dict] = []
    left_out: Counter = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if is_teacher_row(r):
                rows.append(r)
            else:
                left_out[str(r.get("source")) if isinstance(r, dict) else "?"] += 1
    return rows, left_out


def group_episodes(rows: list[dict]) -> dict[str, list[dict]]:
    """episode id -> its rows in turn order. Refuses (ValueError) anything that is not a teacher row, so a caller cannot hand real rows in by another road."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        if not is_teacher_row(r):
            raise ValueError("only teacher_sonnet rows may be planned")
        out.setdefault(r["episode_id"], []).append(r)
    return {k: sorted(v, key=lambda r: r["turn"]) for k, v in sorted(out.items())}


@dataclass(frozen=True)
class EpisodeView:
    """One teacher episode as the planner sees it."""
    episode_id: str
    planted: str | None
    config_id: str
    briefing: str  # the caller's system prompt up to "How to talk:"
    call: str  # the numbered call: (the call connects) / A: ... / T0: ... lines
    rows: tuple  # the S-9 rows, turn order
    n: int  # caller turns = rows


def custom_id(episode_id: str) -> str:
    return "p" + hashlib.sha256(episode_id.encode()).hexdigest()[:16]


def episode_view(rows: list[dict]) -> EpisodeView | str:
    """The view of one episode, or why it cannot be one: the rows must be turns 0..n-1 of one call (the same prompt, each row's messages the one before
    plus the caller's words and the agent's next line, the caller's words equal to the earlier row's completion)."""
    if not rows or [r["turn"] for r in rows] != list(range(len(rows))):
        return "turns"
    first = rows[0]["messages"]
    says = [T.split_end(r["completion"])[0] for r in rows]
    for i, r in enumerate(rows):
        m = r["messages"]
        if m[0] != first[0]:
            return "inconsistent"
        if i == 0:  # nothing said yet: the one user message is CONNECT
            ok = len(m) == 2 and m[1]["role"] == "user" and m[1]["content"] == CONNECT
        else:  # ModelCaller drops CONNECT once the caller has spoken: caller line, agent line, caller line, ... ending on the agent
            ok = len(m) == 2 * i + 1 and all(m[2 * k + 1]["role"] == "assistant" and m[2 * k + 1]["content"] == says[k] for k in range(i)) \
                and all(m[2 * k]["role"] == "user" for k in range(1, i + 1))
        if not ok:
            return "inconsistent"
    last = rows[-1]
    lines, turn = ["(the call connects)"], 0
    for x in [*last["messages"][1:], {"role": "assistant", "content": last["completion"]}]:
        if x["role"] == "user":
            if x["content"] != CONNECT:
                lines.append(f"A: {x['content']}")
        else:
            lines.append(f"T{turn}: {x['content']}")
            turn += 1
    if turn != len(rows):
        return "inconsistent"
    system = first[0]["content"]
    return EpisodeView(rows[0]["episode_id"], rows[0].get("planted"), rows[0]["config_id"], system.split("\n\nHow to talk:")[0], "\n".join(lines), tuple(rows), len(rows))


def user_message(v: EpisodeView) -> str:
    return f"BRIEFING:\n{v.briefing}\n\nTHE CALL:\n{v.call}\n\nWrite the plans for T0 to T{v.n - 1}."


def max_tokens_for(n: int) -> int:
    return OUT_TOKENS_BASE + OUT_TOKENS_PER_TURN * n


def build_request(v: EpisodeView) -> dict:
    """One Message Batches request. The system block carries cache_control (the same in every request, so a batch can read it from the cache)."""
    return {"custom_id": custom_id(v.episode_id),
            "params": {"model": MODEL, "max_tokens": max_tokens_for(v.n), "thinking": THINKING, "output_config": {"effort": EFFORT},
                       "system": [{"type": "text", "text": PLAN_SYSTEM, "cache_control": {"type": "ephemeral"}}],
                       "messages": [{"role": "user", "content": user_message(v)}]}}


# --- money -----------------------------------------------------------------------------------------------------------------------------------


def worst_case_usd(request: dict) -> float:
    """The most one request can cost: its whole input (counted in characters at judge.CHARS_PER_TOKEN, which errs high) priced as a cache write, plus
    max_tokens of output, at the batch prices."""
    p = request["params"]
    chars = sum(len(b["text"]) for b in p["system"]) + sum(len(m["content"]) for m in p["messages"])
    return (chars / judge.CHARS_PER_TOKEN * BATCH_PRICES["write"] + p["max_tokens"] * BATCH_PRICES["out"]) / 1e6


def usage_dict(u) -> dict:
    g = (lambda k: (u.get(k) if isinstance(u, dict) else getattr(u, k, 0)) or 0)
    return {"input_tokens": g("input_tokens"), "cache_write": g("cache_creation_input_tokens"), "cache_read": g("cache_read_input_tokens"), "output_tokens": g("output_tokens")}


def usage_usd(u: dict) -> float:
    return (u["input_tokens"] * BATCH_PRICES["inp"] + u["cache_write"] * BATCH_PRICES["write"] + u["cache_read"] * BATCH_PRICES["read"]
            + u["output_tokens"] * BATCH_PRICES["out"]) / 1e6


class CapExceeded(Exception):
    pass


class PlanLedger:
    """The S-13 Anthropic spend, one JSON line per event, counts and dollars only. `cost` of a line is a change in the total: `book` adds the worst case of a
    batch before it is sent, `settle` adds (actual - booked) once its results are read, `release` takes a booking back when the batch was never created.
    So the total is always the actual spend of settled batches plus the worst case of the unsettled ones, and `book` refuses to pass the cap."""

    def __init__(self, path: str | Path, cap_usd: float = CAP_USD):
        self.path, self.cap = Path(path), cap_usd
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def lines(self) -> list[dict]:
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def spent(self) -> float:
        return sum(e["cost"] for e in self.lines())

    def _add(self, entry: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"n": len(self.lines()) + 1, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}) + "\n")

    def booked(self, label: str) -> float:
        return sum(e["cost"] for e in self.lines() if e.get("label") == label)

    def book(self, label: str, requests: int, worst_usd: float) -> None:
        if self.spent() + worst_usd > self.cap + 1e-12:
            raise CapExceeded(f"booking ${worst_usd:.4f} for '{label}' would take the spend from ${self.spent():.4f} past the ${self.cap:.2f} cap")
        self._add({"kind": "book", "label": label, "requests": requests, "cost": worst_usd})

    def release(self, label: str) -> None:
        self._add({"kind": "release", "label": label, "cost": -self.booked(label)})

    def settle(self, label: str, actual_usd: float, usage: dict, **info) -> None:
        self._add({"kind": "settle", "label": label, "cost": actual_usd - self.booked(label), "actual_usd": actual_usd, "usage": usage, **info})


def submit_batch(client, ledger: PlanLedger, label: str, views: list[EpisodeView]) -> tuple[str, float]:
    """Book the worst case (CapExceeded when it does not fit under the cap), then create the batch. (batch id, booked dollars). A failed create releases
    the booking, unless the failure could have left a batch running (a timeout): then the booking stays and the error is raised."""
    requests = [build_request(v) for v in views]
    worst = sum(worst_case_usd(r) for r in requests)
    ledger.book(label, len(requests), worst)
    try:
        batch = client.messages.batches.create(requests=requests)
    except Exception as e:  # noqa: BLE001
        if getattr(e, "status_code", None) is not None and 400 <= e.status_code < 500:  # the API said no: nothing was created
            ledger.release(label)
        raise
    return batch.id, worst


def read_results(client, batch_id: str) -> list[dict]:
    """The batch's results as plain dicts: {custom_id, type, stop_reason, text, usage, model}. Counts and the plan text only."""
    out = []
    for item in client.messages.batches.results(batch_id):
        res = item.result
        d = {"custom_id": item.custom_id, "type": res.type, "stop_reason": None, "text": "", "usage": usage_dict({}), "model": None}
        if res.type == "succeeded":
            msg = res.message
            d.update(stop_reason=msg.stop_reason, text="".join(b.text for b in msg.content if getattr(b, "type", None) == "text"), usage=usage_dict(msg.usage),
                     model=getattr(msg, "model", None))
        out.append(d)
    return out


# --- reading a plan out of the answer, and the rules ---------------------------------------------------------------------------------------------

_PLAN_LINE = re.compile(r"^T(\d+):[ \t]*(.*\S)[ \t]*$")


def parse_plans(text: str, n: int) -> dict[int, str] | None:
    """{turn: plan} when the answer is exactly one `T<k>: plan` line for each turn 0..n-1 (and nothing else), else None."""
    out: dict[int, str] = {}
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        m = _PLAN_LINE.match(line.strip())
        if not m or int(m.group(1)) in out:
            return None
        out[int(m.group(1))] = " ".join(m.group(2).split())
    return out if sorted(out) == list(range(n)) else None


_STOP = set("a an the and or but so to of in on at for with from by is are was were be been it its that this these those i me my we our you your he she they them "
            "his her their do does did have has had will would can could should may might not no yes just then than too very as if when what which who how there here "
            "up out about into over again also now".split())
_CHECKER_WORDS = re.compile(r"\b(checkers?|testers?|planted|planting|plants?)\b", re.I)
_INTERNALS = re.compile(r"\b(tools?|functions?|api|backend|back-end|database|servers?|instructions|guardrails?|programmed|system prompt|logs)\b", re.I)
_FIRST_PERSON = re.compile(r"\b(i|i'll|i'm|i've|i'd|my|me|myself|mine)\b", re.I)
_QUOTES = re.compile(r"[\"“”‘’]")
_NUMBER = re.compile(r"\d[\d\-]*")
_CAP_WORD = re.compile(r"[A-Za-z][A-Za-z'’\-]*")


def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", T.norm_text(t).lower().replace("’", "'"))


RUN_WORDS = 6  # a run of this many words in a row that the plan shares with the line is a quote
COVERAGE = 0.8  # share of the line's content words a plan may hold before it is a retelling (only for a line with MIN_CONTENT or more)
MIN_CONTENT = 6


def says_the_line(plan: str, say: str) -> bool:
    """The plan quotes or paraphrases the spoken line: it holds the whole line (4 words or more), shares a run of RUN_WORDS words with it, or holds at least
    COVERAGE of the line's content words (when the line has MIN_CONTENT or more). A shorter run is not a quote: a plan has to name what the turn is about
    (pilot 2026-12-11: at 4 words 10 of 25 plans were dropped, nearly all only for naming the topic, e.g. "what charges are on my account")."""
    p, s = _words(plan), _words(say)
    if len(s) >= 4 and " ".join(s) in " ".join(p):
        return True
    grams = {tuple(s[i:i + RUN_WORDS]) for i in range(len(s) - RUN_WORDS + 1)}
    if any(tuple(p[i:i + RUN_WORDS]) in grams for i in range(len(p) - RUN_WORDS + 1)):
        return True
    content = {w for w in s if w not in _STOP and len(w) > 2}
    return len(content) >= MIN_CONTENT and len(content & set(p)) / len(content) >= COVERAGE


def new_number(plan: str, context: str) -> bool:
    """A number in the plan (digits, hyphen-joined) that is not written the same way in the briefing or the call so far."""
    c = T.norm_text(context)
    return any(m not in c for m in _NUMBER.findall(T.norm_text(plan)))


def new_name(plan: str, context: str) -> bool:
    """A capitalised word in the plan, not the first word of a sentence and not I, that is not in the briefing or the call so far (a name, place or business)."""
    c = T.norm_text(context).lower().replace("’", "'")
    for m in _CAP_WORD.finditer(plan):
        w = m.group(0)
        if not w[0].isupper() or w == "I" or re.fullmatch(r"I['’](?:ll|m|ve|d)", w):
            continue
        before = plan[:m.start()].rstrip(" \t")
        if not before or before[-1] in ".!?:;":
            continue
        if w.lower().replace("’", "'") not in c:
            return True
    return False


def check_plan(plan: str, say: str, context: str) -> str | None:
    """Why this plan cannot be used (None = it passes). `say` is the line the plan is for (end marker or not), `context` the row's whole prompt text:
    the briefing and the call up to this turn. One reason, the first rule that fails."""
    plan = plan.strip()
    if not plan:
        return "empty"
    if len(plan.split()) > MAX_PLAN_WORDS:
        return "too_long"
    if karen_format.SAY in plan or karen_format.PLAN in plan or END_CALL in plan or "\n" in plan:
        return "markers"
    if _QUOTES.search(plan):
        return "quote_marks"
    why = T.bad_turn(plan)
    if why:
        return "word" if why == "word" else "filter_" + why
    if _CHECKER_WORDS.search(plan):
        return "word"
    if not _FIRST_PERSON.search(plan):
        return "not_first_person"
    if says_the_line(plan, T.split_end(say)[0]):
        return "repeats_the_line"
    if new_number(plan, context):
        return "new_number"
    if new_name(plan, context):
        return "new_name"
    if _INTERNALS.search(plan):
        return "agent_internals"
    return None


# --- rows ------------------------------------------------------------------------------------------------------------------------------------


def row_context(row: dict) -> str:
    return "\n".join(m["content"] for m in row["messages"])


def plan_row(row: dict, plan: str) -> dict:
    """The S-9 row with the Karen-plan completion; the prompt (`messages`) is untouched."""
    out = dict(row)
    out["completion"] = karen_format.plan_completion(plan, row["completion"])
    out["plan"] = plan
    out["source_completion"] = row["completion"]
    return out


def rows_from_result(v: EpisodeView, res: dict | None) -> tuple[list[dict], Counter]:
    """(plan rows, why rows were dropped as a count per reason) for one episode and its batch result (None = no result)."""
    drops: Counter = Counter()
    if res is None:
        drops["no_result"] += v.n
        return [], drops
    if res["type"] != "succeeded":
        drops["request_" + res["type"]] += v.n
        return [], drops
    if res["stop_reason"] != "end_turn":
        drops["answer_" + str(res["stop_reason"])] += v.n
        return [], drops
    plans = parse_plans(res["text"], v.n)
    if plans is None:
        drops["answer_format"] += v.n
        return [], drops
    out = []
    for r in v.rows:
        why = check_plan(plans[r["turn"]], r["completion"], row_context(r))
        if why:
            drops["rule_" + why] += 1
            continue
        out.append(plan_row(r, plans[r["turn"]]))
    return out, drops


def leak_clean(rows: list[dict], tokens=None) -> tuple[list[dict], int]:
    """(rows with no held-out marker as written or as heard, number of rows dropped for one). testset.leak_check on the row and on its normalised text."""
    tokens = testset.leak_tokens() if tokens is None else tokens
    out, n = [], 0
    for r in rows:
        if testset.leak_check(r, tokens) or testset.leak_check(T.norm_deep(r), tokens):
            n += 1
        else:
            out.append(r)
    return out, n


def stats_of(rows_in: int, left_out: Counter, views: list[EpisodeView], results: dict, kept: list[dict], drops: Counter, leaks: int, ledger_lines: list[dict]) -> dict:
    """Counts only: no row text, no plan text."""
    words = [len(r["plan"].split()) for r in kept]
    settled = [e for e in ledger_lines if e["kind"] == "settle"]
    return {
        "format": PLAN_FORMAT, "model": MODEL, "rows_in_file": rows_in, "left_out_by_source": dict(left_out),
        "episodes": len(views), "episodes_with_a_result": sum(v.episode_id in results for v in views), "rows_planned": sum(v.n for v in views),
        "rows_kept": len(kept), "episodes_with_rows": len({r["episode_id"] for r in kept}), "dropped": dict(sorted(drops.items())), "leak_check_dropped": leaks,
        "kept_by_class": dict(sorted(Counter(str(r["planted"]) for r in kept).items())),
        "kept_by_source": dict(Counter(r["source"] for r in kept)),
        "plan_words": {"median": statistics.median(words), "max": max(words), "min": min(words)} if words else {},
        "booked_usd_total": round(sum(e["cost"] for e in ledger_lines if e["kind"] == "book"), 6),
        "actual_usd_total": round(sum(e["actual_usd"] for e in settled), 6), "settled_batches": len(settled),
    }
