"""S-23 part 1: the gate that no Sonnet text is in the open-teacher rows and no Claude model touched an episode. Counts only: no row or episode text is ever printed.

  uv run python tools/s23_clean_check.py            (rows: train-data/s23, episodes: runs/episodes/s23, Sonnet episodes: runs-keep/s9/sonnet)

Exit 0 = PASS, 1 = FAIL, 2 = nothing to check (no Sonnet episodes, no rows or no episodes: an empty check is never a pass).

(a) Every episode that gave a row has a caller model id in the open set (glm-5.2, qwen3.5-397b, qwen3.8-27b), the one of its own teacher folder; no model name the
    service answered with looks like a Claude model; no judge looked at it (no cascade verdict, no judge cost); and every row has an open `source`.
(b) Amendment 1 of the S-23 pre-registration (the 8-word-shingle rule failed on Sonnet's OWN independent episodes, 43.5% of whose caller turns share an 8-word run with
    another Sonnet episode, so it measured ordinary phrase convergence):
    (b1) no string of a built row (each message of the prompt: system, agent turns, caller turns; and the completion) of at least 40 characters equals a Sonnet caller
         line (words compared lower-cased, without punctuation, NFKC first; the end-of-call marker is not a word). Shorter equal strings ("Thanks, goodbye.") are
         counted and printed; --strict-equal makes them fail.
    (b2) at every shared-run length 8, 10, 12, 16 and 20 words, the share of open-teacher caller strings (the distinct completions and caller turns of the rows,
         per teacher) that share a run of that many words with a Sonnet caller line is no higher than the share of Sonnet caller turns that share a run of that many
         words with the Sonnet lines of OTHER Sonnet episodes, measured here, by the same code, in the same run. LIKE FOR LIKE (Amendment 2): for each open string the
         Sonnet reference leaves out the Sonnet episode of the string's own spec (same persona and facts), exactly as the control never compares an episode with
         itself. (b1) keeps the full reference; the full-reference rates of (b2) are printed as information. The pooled share decides; each teacher's own shares
         are printed and marked when above the control, but a teacher with a handful of strings does not fail the gate alone. A run is the longest stretch of words
         covered by overlapping shared 8-word shingles.
    --min-run N (off by default) adds the stricter rule that no string of any field has a shared run of N or more words.
    The Sonnet files are read here and nowhere else; nothing is sent anywhere. Only counts and rates are printed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
SHINGLE = 8
LENGTHS = (8, 10, 12, 16, 20)  # the shared-run lengths of check (b2)
MIN_EQUAL_CHARS = 40
END_CALL = "<end_call>"
# the three models of models.yaml teacher_open_*, written out here on purpose (a second copy the tests compare with models.yaml)
OPEN_MODELS = {"glm-5.2", "qwen3.5-397b", "qwen3.8-27b"}
TEACHER_MODEL = {"glm52": "glm-5.2", "qwen397b": "qwen3.5-397b", "qwen27b": "qwen3.8-27b"}
CLAUDE_LIKE = re.compile(r"claude|anthropic|sonnet|haiku|opus|fable", re.I)
FIELDS = ("system", "agent_turn", "caller_turn", "completion")
_WORD = re.compile(r"[a-z0-9']+")


def words_of(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).replace("’", "'").replace(END_CALL, " ").lower()
    return _WORD.findall(t)


def shingles(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def longest_run(words: list[str], known: set[tuple[str, ...]]) -> int:
    """The longest stretch of words (0 = none) that is covered by overlapping shingles found in `known`: one shared shingle is a run of 8 words, a copied
    12-word line is a run of 12. Consecutive shingles may come from different Sonnet lines; for a copy of one line they come from that line."""
    best = cur = 0
    for i in range(len(words) - SHINGLE + 1):
        cur = cur + 1 if tuple(words[i:i + SHINGLE]) in known else 0
        best = max(best, cur)
    return best + SHINGLE - 1 if best else 0


def sonnet_episodes(folder: Path) -> list[tuple[str, list[str], list[str]]]:
    """Per Sonnet episode file: (its spec id, its caller turns, all its caller lines = the turns plus every raw caller reply). Read locally, never printed."""
    files = sorted(Path(folder).glob("*.json")) if Path(folder).is_dir() else []
    out = []
    for p in files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        turns = [t["text"] for t in ((rec.get("episode") or {}).get("turns") or []) if t.get("role") == "caller" and t.get("text")]
        out.append((str((rec.get("spec") or {}).get("id") or p.stem), turns, turns + [c["raw"] for c in rec.get("caller_calls") or [] if isinstance(c.get("raw"), str) and c["raw"].strip()]))
    return out


def reference(eps: list[tuple[str, list[str], list[str]]]) -> tuple[list[set], Counter]:
    """(the shingles of each Sonnet episode, shingle -> how many Sonnet episodes hold it)."""
    own = [set().union(*(shingles(words_of(x)) for x in lines)) if lines else set() for _, _, lines in eps]
    return own, Counter(sh for s in own for sh in s)


def run_without(text: str, held: Counter, own: list[set], leave_out: list[int]) -> int:
    """The longest run of `text` with the shingles held by at least one Sonnet episode other than those at the indexes `leave_out`."""
    w = words_of(text)
    return longest_run(w, {sh for sh in shingles(w) if held[sh] - sum(sh in own[i] for i in leave_out) > 0})


def episode_failures(rec: dict, teacher: str) -> list[str]:
    """Why an episode may not have given rows (empty list = fine)."""
    out, caller, conf = [], rec.get("caller") or {}, rec.get("confirm") or {}
    model = caller.get("model")
    if model not in OPEN_MODELS or model != TEACHER_MODEL.get(teacher):
        out.append("caller model not the open model of its teacher folder")
    if any(CLAUDE_LIKE.search(str(m)) for m in (caller.get("reply_models") or []) + [caller.get("kind", ""), caller.get("block", "")]):
        out.append("a closed-model name in the record")
    if conf.get("cascade") is not None or conf.get("judge_error") or (rec.get("cost_usd") or {}).get("judge"):
        out.append("a judge looked at the episode")
    return out


def row_files(folder: Path) -> list[Path]:
    return sorted(Path(folder).glob("rows_*.jsonl")) if Path(folder).is_dir() else []


def check(rows_dir: Path, episodes_dir: Path, sonnet_dir: Path, *, strict_equal: bool = False, min_run: int | None = None) -> dict:
    eps = sonnet_episodes(sonnet_dir)
    lines = [x for _, _, ls in eps for x in ls]
    sets, whole = set(), set()
    for line in lines:
        w = words_of(line)
        sets |= shingles(w)
        whole.add(" ".join(w))
    own, held = reference(eps)
    index = {}
    for i, (sid, _, _) in enumerate(eps):
        index.setdefault(sid, []).append(i)
    control = [run_without(t, held, own, [i]) for i, (_, turns, _) in enumerate(eps) for t in turns]  # each Sonnet caller turn vs the OTHER Sonnet episodes
    files = row_files(rows_dir)
    rows = [json.loads(x) for x in dict.fromkeys(x.strip() for f in files for x in f.read_text(encoding="utf-8").splitlines() if x.strip())]  # the mix repeats the rows of the per-teacher files: each distinct row once
    res = {"min_run": min_run, "sonnet_episodes": len(eps), "sonnet_lines": len(lines), "sonnet_shingles": len(sets), "files": len(files), "rows": len(rows),
           "bad_source": 0, "episodes": 0, "episode_missing": 0, "episode_failures": Counter(), "equal_rows": 0, "short_equal_strings": 0,
           "strings": 0, "min_run_rows": 0, "info_runs": Counter(), "control_n": len(control),
           "control": {n: sum(r >= n for r in control) for n in LENGTHS}}
    seen_eps: dict[tuple[str, str], str | None] = {}
    cache: dict[str, tuple[int, bool, bool]] = {}  # string -> (longest shared run, long equal, short equal)
    caller_strings: dict[str, dict[str, set[str]]] = {}  # teacher -> its distinct caller strings (completions and caller turns of its rows) -> the spec ids they were said on

    def look(text: str) -> tuple[int, bool, bool]:
        if text not in cache:
            w = words_of(text)
            equal = bool(w) and " ".join(w) in whole
            cache[text] = (longest_run(w, sets), equal and len(text.strip()) >= MIN_EQUAL_CHARS, equal and len(text.strip()) < MIN_EQUAL_CHARS)
        return cache[text]

    for r in rows:
        source = str(r.get("source", ""))
        teacher = source.removeprefix("teacher_")
        if not source.startswith("teacher_") or teacher not in TEACHER_MODEL:
            res["bad_source"] += 1
            continue
        spec_id = str(r.get("episode_id", "")).removesuffix(f"-{teacher}")
        key = (teacher, spec_id)
        if key not in seen_eps:
            path = Path(episodes_dir) / teacher / f"{spec_id}.json"
            if not path.is_file():
                res["episode_missing"] += 1
                seen_eps[key] = "missing"
            else:
                bad = episode_failures(json.loads(path.read_text(encoding="utf-8")), teacher)
                seen_eps[key] = bad[0] if bad else None
                res["episodes"] += 1
                res["episode_failures"].update(bad)
        equal, short, long_run = False, 0, False
        msgs = r.get("messages") or []
        strings = [(("system" if m.get("role") == "system" else "caller_turn" if m.get("role") == "assistant" else "agent_turn"), m.get("content") or "") for m in msgs]
        strings.append(("completion", r.get("completion") or ""))
        for field, text in strings:
            res["strings"] += 1
            run, eq, sq = look(text)
            equal |= eq
            short += sq
            long_run |= min_run is not None and run >= min_run
            if field in ("caller_turn", "completion"):
                caller_strings.setdefault(teacher, {}).setdefault(text, set()).add(spec_id)
            elif run >= SHINGLE:
                res["info_runs"][field] += 1  # the code-written brief and the hosted agent's lines: counted, they are not the open teacher's words
        res["equal_rows"] += equal
        res["short_equal_strings"] += short
        res["min_run_rows"] += long_run
    pooled, pooled_full = Counter(), Counter()
    per_teacher = {}
    for t in sorted(caller_strings):
        full = [look(x)[0] for x in caller_strings[t]]
        # like for like: the Sonnet episodes of the string's own spec are left out of its reference (the control never sees its own episode either)
        lfl = [run_without(x, held, own, [i for sid in specs for i in index.get(sid, [])]) for x, specs in caller_strings[t].items()]
        per_teacher[t] = {"n": len(lfl), **{n: sum(x >= n for x in lfl) for n in LENGTHS}, "full": {n: sum(x >= n for x in full) for n in LENGTHS}}
        pooled.update({k: v for k, v in per_teacher[t].items() if k != "full"})
        pooled_full.update(per_teacher[t]["full"])
    res["open_n"] = pooled["n"]
    res["open"] = {n: pooled[n] for n in LENGTHS}  # like for like: this decides (b2)
    res["open_full"] = {n: pooled_full[n] for n in LENGTHS}  # the full Sonnet reference: information
    res["per_teacher"] = per_teacher
    # share open > share control  <=>  open_k * control_n > control_k * open_n (no floats)
    above = lambda k, n, ck: n > 0 and res["control_n"] > 0 and k * res["control_n"] > ck * n
    res["b2_failed_at"] = [n for n in LENGTHS if above(res["open"][n], res["open_n"], res["control"][n])]
    for t, d in per_teacher.items():
        d["above_control_at"] = [n for n in LENGTHS if above(d[n], d["n"], res["control"][n])]
    res["episode_failures"] = dict(res["episode_failures"])
    res["info_runs"] = dict(res["info_runs"])
    res["strict_equal"] = strict_equal
    res["pass"] = bool(res["sonnet_lines"] and res["control_n"] and rows and res["episodes"] and not (
        res["bad_source"] or res["episode_missing"] or res["episode_failures"] or res["equal_rows"] or (strict_equal and res["short_equal_strings"])
        or res["b2_failed_at"] or res["min_run_rows"]))
    return res


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", default=str(ROOT / "train-data" / "s23"), help="the folder with rows_<teacher>.jsonl and rows_mix.jsonl")
    p.add_argument("--episodes", default=str(REPO / "runs" / "episodes" / "s23"), help="the folder with one subfolder of episode files per teacher")
    p.add_argument("--sonnet", default=str(ROOT / "runs-keep" / "s9" / "sonnet"), help="the S-9 Sonnet episodes (read locally, never printed)")
    p.add_argument("--strict-equal", action="store_true", help="a short string (under 40 characters) equal to a Sonnet line fails too")
    p.add_argument("--min-run", type=int, default=None, help="opt-in extra rule: any string of any field with a shared run of at least this many words fails")
    args = p.parse_args(argv)
    r = check(Path(args.rows), Path(args.episodes), Path(args.sonnet), strict_equal=args.strict_equal, min_run=args.min_run)
    print(f"Sonnet episodes read: {r['sonnet_episodes']}, caller lines {r['sonnet_lines']}, {SHINGLE}-word shingles {r['sonnet_shingles']}, caller turns for the control {r['control_n']}")
    print(f"rows files {r['files']}, rows checked {r['rows']}, strings checked {r['strings']}")
    print(f"(a) episodes used {r['episodes']}: missing episode files {r['episode_missing']}, rows with a source that is not an open teacher {r['bad_source']}, "
          f"episode failures {r['episode_failures'] or 0}")
    print(f"(b1) rows with a string equal to a Sonnet line (from {MIN_EQUAL_CHARS} characters): {r['equal_rows']}; "
          f"short equal strings (under {MIN_EQUAL_CHARS} characters, {'failing' if r['strict_equal'] else 'counted, not failing'}): {r['short_equal_strings']}")
    print(f"(b2) like for like (the Sonnet episode of each string's own spec left out of the reference): open caller strings (distinct, per teacher; n {r['open_n']}) with a "
          f"shared run of N+ words vs a Sonnet line, against the Sonnet-vs-other-Sonnet-episodes control (caller turns, n {r['control_n']}):")
    for n in LENGTHS:
        bad = n in r["b2_failed_at"]
        print(f"    run {n:>2}+: open {r['open'][n]} of {r['open_n']} = {pct(r['open'][n], r['open_n'])}   control {r['control'][n]} of {r['control_n']} = "
              f"{pct(r['control'][n], r['control_n'])}   {'FAIL (open above control)' if bad else 'ok'}")
    for t, d in r["per_teacher"].items():
        print(f"    {t} (n {d['n']}): " + ", ".join(f"{n}+ {d[n]} = {pct(d[n], d['n'])}" for n in LENGTHS)
              + f"; above control at: {', '.join(map(str, d['above_control_at'])) or 'none'} (reported, not part of the fail rule); full reference " + ", ".join(f"{n}+ {d['full'][n]}" for n in LENGTHS))
    print("    full reference (every Sonnet episode, own spec included; information, not part of the fail rule), pooled: "
          + ", ".join(f"{n}+ {r['open_full'][n]} of {r['open_n']} = {pct(r['open_full'][n], r['open_n'])}" for n in LENGTHS))
    print(f"    system and agent_turn strings with a shared {SHINGLE}+ word run (information, not failing): system {r['info_runs'].get('system', 0)}, agent_turn {r['info_runs'].get('agent_turn', 0)}")
    if r["min_run"] is not None:
        print(f"    --min-run {r['min_run']}: rows with a string of any field sharing a run of {r['min_run']}+ words: {r['min_run_rows']}")
    if not (r["sonnet_lines"] and r["control_n"] and r["rows"]):
        print("RESULT: NOTHING TO CHECK (no Sonnet caller turns or no rows): not a pass")
        return 2
    print("RESULT: " + ("PASS" if r["pass"] else "FAIL"))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
