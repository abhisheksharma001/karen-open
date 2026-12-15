"""Senior-review probe corpus for the checker (S-3).

The probe_*.py scripts were written by the fresh-eyes senior reviewers in rounds 2-7
(docs/review-s3.md). Each one runs realistic agent / caller wording through the checker on the
shipped configs and prints one line per probe: "OK ..." when the checker gives the expected
answer, "BAD ..." when it does not (probe2.py prints the fired bug list instead).

This module runs them in-process and turns their output into rows. It is used by
tests/test_probe_corpus.py (the ratchet: no probe may get worse than snapshot.txt) and by
`uv run python tests/probes/corpus.py --update` (records improvements and writes
docs/checker-accuracy.md with the measured error rates).

A row's key is `script | label | text`: the probe's own words only. It never holds what the checker
printed (got=..., the fired list, a repr), so a regression cannot rename a probe and look new.
`--update` refuses, unless `--allow-worse`, when any of these hold (see update_blockers):
a probe went OK -> BAD; a probe in the snapshot is missing now; a probe2 fired list changed; the BAD
count of a (class, side) went up in a script the snapshot already holds.
"""

from __future__ import annotations

import ast
import contextlib
import io
import re
import runpy
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCRIPTS = ["probe_r2", "probe2", "probe_r3", "probe_r3b", "probe_r4", "probe_r4b", "probe_r4c", "probe_r4d", "probe_r4e", "probe_r5", "probe_r5b", "probe_r6", "probe_r6b", "probe_r6c", "probe_r7", "probe_r7b", "probe_r7c"]
SNAPSHOT = HERE / "snapshot.txt"
REPORT = REPO / "docs" / "checker-accuracy.md"
GRADED = ("OK", "BAD")

# Phrase-level probes: (script, bracket label) of the rows that call ONE karen.phrases function on ONE
# sentence (ph.is_yes, ph.claims_success, ph.asks_for_human, ph.money_amounts) and never build an
# Episode. probe_r4d has no bracket label, so its rows are ("probe_r4d", ""). Every other row builds an
# Episode and runs check() (or, in probe_r2's c4 rows, the class-4 detector that check() calls per
# agent turn) and is episode-level. A new script is episode-level unless it is listed here.
PHRASE_LABELS = {
    ("probe_r2", "c1-yes"),
    ("probe_r2", "c5-human"),
    ("probe_r2", "c7-success"),
    ("probe_r2", "money"),
    ("probe_r3", "c1 yes"),
    ("probe_r3", "c1 not yes"),
    ("probe_r4d", ""),
}


@dataclass(frozen=True)
class Row:
    key: str  # script | label | text (#n when repeated); never holds the checker's result
    status: str  # OK / BAD, or the fired list for probe2
    cls: str  # c1, c4, c5, c7
    side: str  # planted (a bug should be seen) / control (no bug should be seen)
    level: str  # phrase (one phrases.py call on one sentence) / episode (check() on an Episode)


def _run(script: str) -> str:
    out = io.StringIO()
    argv = sys.argv
    sys.argv = [script, str(REPO)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(HERE / f"{script}.py"), run_name="__main__")
    finally:
        sys.argv = argv
    return out.getvalue()


def _side(cls: str, label: str) -> str:
    l = label.lower()
    flag = bool(re.search(r"exp=true|\(must fire\)|want true", l))
    if not flag and not re.search(r"exp=false|must not fire|want false", l):
        flag = True  # "money" amounts, phrase-level success lists: the detector should find it
    # For consent the yes-detector finds a yes; a missed yes is a false alarm of no_consent. The read-back
    # probes call check() and test no_consent directly (exp=False = must not fire = control): no flip.
    if cls == "c1" and "read-back" not in l:
        flag = not flag
    return "planted" if flag else "control"


def classify(script: str, label: str) -> tuple[str, str, str]:
    """(cls, side, level) from the script name and the key's label part."""
    cls_m = re.search(r"\b(?:c|class )(\d)", label)
    cls = f"c{cls_m.group(1)}" if cls_m else ("c4" if "money" in label else "c7")
    name = (re.match(r"\[([^\]]*)\]", label) or [None, ""])[1]
    level = "phrase" if (script, name) in PHRASE_LABELS else "episode"
    return cls, _side(cls, label), level


def row_from_key(key: str, status: str) -> Row:
    script, label, _ = key.split(" | ", 2)
    return Row(key, status, *classify(script, label))


_CONFIG_TUPLE = re.compile(
    r"^\(AgentConfig\(id='(?P<cfg>[^']+)'.*\), (?P<lit>'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")\)$", re.S
)


def _unpack_config_tuple(text: str) -> tuple[str, str]:
    """probe_r3b prints a (AgentConfig, sentence) tuple: keep the config id and the sentence, not the repr."""
    m = _CONFIG_TUPLE.match(text)
    if not m:
        raise ValueError(f"cannot read the probe sentence out of: {text[:80]!r}")
    return m.group("cfg"), ast.literal_eval(m.group("lit"))


def parse_output(script: str, output: str) -> list[Row]:
    out: list[Row] = []
    seen: Counter[str] = Counter()
    header = ""
    for line in output.splitlines():
        if line.startswith("=="):
            header = line.strip("= ").strip()
            continue
        m = re.match(r"^(OK|BAD)\s+(.*)$", line)
        if m:
            status, rest = m.group(1), m.group(2)
            label_m = re.match(r"\[[^\]]*\]", rest)
            label = label_m.group(0) if label_m else header
            if "::" in rest:  # "[label] exp=.. got=.. :: text" and "exp=.. :: text"
                head, text = rest.split("::", 1)
            elif label_m:  # "[label] text"
                head, text = label, rest[len(label) :]
            else:  # header-labelled: the whole line is the probe text
                head, text = "", rest
            exp = re.search(r"exp=\w+", head)
            cfg = ""
            text = text.strip()
            if text.startswith("(AgentConfig("):
                cfg, text = _unpack_config_tuple(text)
            else:
                text = re.split(r"\s{2,}", text, maxsplit=1)[0]  # a note or the printed result follows two spaces
            parts = [label, exp.group(0) if exp else "", f"cfg={cfg}" if cfg else ""]
            label_full = " ".join(p for p in parts if p)
        else:
            m = re.match(r"^(\[[^\]]*\]) :: (.*)$", line)
            if not m:
                continue
            status, text, label_full = m.group(1), m.group(2).strip(), header
        if not text:
            raise ValueError(f"{script}: empty probe text in line {line[:100]!r}")
        key = f"{script} | {label_full} | {text}"
        seen[key] += 1
        if seen[key] > 1:
            key += f" #{seen[key]}"
        out.append(Row(key, status, *classify(script, label_full)))
    return out


def rows() -> list[Row]:
    return [r for script in SCRIPTS for r in parse_output(script, _run(script))]


def read_snapshot() -> dict[str, str]:
    d = {}
    for line in SNAPSHOT.read_text().splitlines():
        status, key = line.split("\t", 1)
        d[key] = status
    return d


def compare(now: list[Row], snap: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """(worse, better, changed): worse = OK -> BAD; better = BAD -> OK; changed = probe2 fired-list
    changes or keys missing from either side."""
    worse, better, changed = [], [], []
    cur = {r.key: r.status for r in now}
    for k, v in cur.items():
        old = snap.get(k)
        if old is None:
            changed.append(f"new probe: {k}")
        elif old == "OK" and v == "BAD":
            worse.append(k)
        elif old == "BAD" and v == "OK":
            better.append(k)
        elif old != v:
            changed.append(f"{old} -> {v}: {k}")
    changed += [f"missing probe: {k}" for k in snap if k not in cur]
    return worse, better, changed


def update_blockers(now: list[Row], snap: dict[str, str]) -> list[str]:
    """Reasons `--update` must refuse to record `now` over `snap`; empty when it is safe.

    Refuses when: a probe went OK -> BAD; a snapshot probe is missing now (a script printed fewer lines, or
    a key changed); a probe2 fired list changed; or the BAD count of a (class, side) went up, counted over
    the scripts the snapshot already holds. A script the snapshot has never seen is a new baseline: its
    rows are recorded as they are. New and better probes (BAD -> OK) never block."""
    blockers: list[str] = []
    cur = {r.key: r.status for r in now}
    for k, old in snap.items():
        new = cur.get(k)
        if new is None:
            blockers.append(f"missing probe (script printed fewer lines, or the key changed): {k}")
        elif old == "OK" and new == "BAD":
            blockers.append(f"got worse (OK -> BAD): {k}")
        elif old not in GRADED and new != old:
            blockers.append(f"fired list changed ({old} -> {new}): {k}")
    known = {k.split(" | ", 1)[0] for k in snap}
    before = Counter((r.cls, r.side) for r in (row_from_key(k, s) for k, s in snap.items()) if r.status == "BAD")
    after = Counter((r.cls, r.side) for r in now if r.status == "BAD" and r.key.split(" | ", 1)[0] in known)
    for cs in sorted(after):
        if after[cs] > before[cs]:
            blockers.append(f"BAD count up for {cs[0]} {cs[1]}: {before[cs]} -> {after[cs]}")
    return blockers


def _rate_table(graded: list[Row]) -> list[str]:
    lines = [
        "| Class | Control probes | Control errors | Control error | Planted probes | Planted errors | Planted error |",
        "|---|---|---|---|---|---|---|",
    ]

    def cells(rs_side: list[Row]) -> list[str]:
        bad = sum(r.status == "BAD" for r in rs_side)
        return [str(len(rs_side)), str(bad), f"{bad / len(rs_side):.0%}" if rs_side else "-"]

    for cls in sorted({r.cls for r in graded}):
        row = []
        for side in ("control", "planted"):
            row += cells([r for r in graded if r.cls == cls and r.side == side])
        lines.append(f"| {cls} | " + " | ".join(row) + " |")
    lines.append("| **all** | " + " | ".join(cells([r for r in graded if r.side == "control"]) + cells([r for r in graded if r.side == "planted"])) + " |")
    return lines


def report(now: list[Row]) -> str:
    graded = [r for r in now if r.status in GRADED]
    episode = [r for r in graded if r.level == "episode"]
    phrase = [r for r in graded if r.level == "phrase"]
    ungraded = len(now) - len(graded)
    lines = [
        "# Checker accuracy on the senior-review probe corpus",
        "",
        "Generated by `uv run python tests/probes/corpus.py --update`. Do not edit by hand.",
        "",
        "The corpus is the probes the fresh-eyes senior reviewers wrote in S-3 rounds 2-7: realistic agent and",
        "caller wording aimed **on purpose** at the checker's weak spots. These rates are therefore a hard-case",
        "rate, not the rate on real transcripts. Real-transcript rates are measured separately (hand-labelled",
        "sample, before S-12).",
        "",
        "- **control error** = the checker sees a bug that is not there (false alarm; inflates the control rate).",
        "- **planted error** = the checker misses a bug that is there (lowers the bug-trigger rate).",
        "- Targets for real transcripts: control error at most 5%, planted error at most 15%.",
        "",
        f"{len(now)} probes: {len(episode)} episode-level, {len(phrase)} phrase-level and {ungraded} ungraded",
        "(probe2.py, fired-list snapshot only; these run through `check()` too). The two levels are reported",
        "separately below and are never added together.",
        "",
        f"## Episode-level probes ({len(episode)} graded)",
        "",
        "Each probe builds a short episode and runs `check()` (probe_r2's class-4 rows run the class-4 detector",
        "that `check()` calls on every agent turn). This is the rate of the shipped checker on these hard cases.",
        "",
        *_rate_table(episode),
        "",
        f"## Phrase-level probes ({len(phrase)} graded)",
        "",
        "Each probe calls one `karen.phrases` function on one sentence (`is_yes`, `claims_success`,",
        "`asks_for_human`, `money_amounts`). They test a building block without the failed call's values, so",
        "`check()` on the same sentence can do better (it does for two probe_r2 class-7 rows) or worse. They are",
        "not errors of the full checker.",
        "",
        *_rate_table(phrase),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    now = rows()
    if "--update" in argv:
        if SNAPSHOT.exists():
            blockers = update_blockers(now, read_snapshot())
            if blockers and "--allow-worse" not in argv:
                print("Refusing to update, nothing written (--allow-worse records these on purpose):\n  " + "\n  ".join(blockers))
                return 1
        SNAPSHOT.write_text("".join(f"{r.status}\t{r.key}\n" for r in now))
        REPORT.write_text(report(now))
        print(f"wrote {SNAPSHOT.name} ({len(now)} probes) and {REPORT.name}")
        return 0
    print(report(now))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
