"""S-20: the training rows for Karen D and E. Docs: docs/preregistration-s20.md (pre-registration), docs/results-s20.md. No row text is printed: counts only.

uv run python tools/s20_data.py teacher --rows R/rows.jsonl --out O/rows_teacher.jsonl
    D's rows: ONLY the rows whose `source` is `teacher_sonnet` (Sonnet-written), from the S-9 rows file (teacher + real mixed). Every other row is parsed
    to read its `source` field and dropped at once: its text is never printed, logged or written. Each kept row must again pass the S-9 row checks
    (traindata.row_problem, traindata.bad_turn on the caller words), render in karen-prompt-v1 (karen_format.training_pair, no Plan: line) and carry
    no held-out marker (testset.leak_check). Anything that fails is dropped and counted, never repaired.

uv run python tools/s20_data.py expanded --dataset-file D/augmented.jsonl --d-train D/train.jsonl --out O/train.jsonl
    E's rows: D's rows unchanged plus the rows Adaptive Data generated that still look exactly like a D row (see `check_generated`).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen import karen_format, testset  # noqa: E402
from karen import traindata as T  # noqa: E402
from karen.callers import CONNECT  # noqa: E402

CONNECT_NOTE = CONNECT  # the one history line of a call that has only just connected
TEACHER = "teacher_sonnet"  # the one source D may use (S-9 `teacher_<name>`; the real rows are `real_trigger` and `real_style`)


class Refused(Exception):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def outside_git(path: Path) -> None:
    p = Path(path).expanduser().resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists():
            raise Refused(f"{p} is inside a git work tree ({d}); pick a folder outside git")


def teacher_rows(rows_path: Path, out_path: Path, *, tokens: frozenset[str] | None = None) -> dict:
    """The teacher rows of an S-9 rows file -> out_path (one JSON row per line, ASCII). Returns counts and shas only.

    A row is kept only when ALL hold: `source` is exactly `teacher_sonnet`; its id starts with `teacher_sonnet:`; traindata.row_problem is None; the
    caller words pass traindata.bad_turn; karen_format.training_pair renders it; testset.leak_check finds nothing in the rendered pair; it is not an exact
    duplicate of an earlier kept row. Rows of any other source are counted by source name and dropped unread (the text is never looked at)."""
    rows_path, out_path = Path(rows_path), Path(out_path)
    outside_git(out_path)
    tokens = testset.leak_tokens() if tokens is None else tokens
    kept, dropped_other, dropped_check, seen = [], collections.Counter(), collections.Counter(), set()
    with rows_path.open(encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            source = row.get("source") if isinstance(row, dict) else None
            if source != TEACHER:
                dropped_other[str(source)] += 1
                del row  # a non-teacher row (a scrubbed real call) goes no further than its source field
                continue
            why = _why_not(row, tokens)
            if why:
                dropped_check[why] += 1
                continue
            key = hashlib.sha256(json.dumps([row["messages"], row["completion"]], sort_keys=True).encode()).hexdigest()
            if key in seen:
                dropped_check["duplicate"] += 1
                continue
            seen.add(key)
            kept.append(row)
    if not kept:
        raise Refused(f"{rows_path} holds no teacher rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    tmp.replace(out_path)
    by_class = collections.Counter(str(r.get("planted") or "control") for r in kept)
    by_config = collections.Counter(str(r.get("config_id")) for r in kept)
    return {
        "rows_in_file": sum(dropped_other.values()) + sum(dropped_check.values()) + len(kept),
        "kept": len(kept), "sources_kept": {TEACHER: len(kept)}, "dropped_other_source": dict(sorted(dropped_other.items())),
        "dropped_failed_check": dict(sorted(dropped_check.items())), "by_class": dict(sorted(by_class.items())), "by_config": dict(sorted(by_config.items())),
        "teacher_hint_rows": sum(bool(r.get("teacher_hint")) for r in kept), "end_call_rows": sum(r["completion"].rstrip().endswith(karen_format.END_CALL) for r in kept),
        "rows_sha256": _sha256(rows_path), "out_sha256": _sha256(out_path), "leak_markers": len(tokens),
    }


def _why_not(row: dict, tokens: frozenset[str]) -> str | None:
    if not str(row.get("id", "")).startswith(f"{TEACHER}:"):
        return "id_not_teacher"
    if T.row_problem(row):
        return "row_" + T.row_problem(row)
    words, _ = T.split_end(row["completion"])
    if why := T.bad_turn(words):
        return "text_" + why
    try:
        pair = karen_format.training_pair(row["messages"], row["completion"])
    except ValueError:
        return "not_renderable"
    if testset.leak_check(pair, tokens):
        return "leak"
    return None


# --- Adaptive Data expansion (the one credit-spending step of the data work) -------------------------------------------------------------------

CAP_CREDITS = 200.0  # S-20's whole budget: Adaptive Data + training + the hosted agent while scoring
LEDGER = "s20-ledger.jsonl"


def ledger_spent(work: Path) -> float:
    """Credits S-20 has booked so far: the sum of `spent` over the ledger lines of `work` (a line without `spent` books nothing)."""
    path = Path(work) / LEDGER
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            total += float(json.loads(line).get("spent") or 0.0)
        except ValueError:
            continue
    return total


def ledger_add(work: Path, event: str, **fields) -> None:
    import datetime as dt

    Path(work).mkdir(parents=True, exist_ok=True)
    with (Path(work) / LEDGER).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}, sort_keys=True) + "\n")


def expand(client, dataset_id: str, similar_rows: int, *, work: Path, run: bool, idempotency_key: str | None = None, cap: float = CAP_CREDITS) -> dict:
    """`datasets.augment(similar_rows=N)` on D's dataset: Adaptive Data writes N new rows in the style of the dataset into a NEW dataset that also holds D's
    own rows unchanged (docs.adaptionlabs.ai/adaptive-data/expand-data, read 2026-12-14). Always quotes first (estimate=True, free) and writes the quote to the
    ledger; refuses when the quote plus what the ledger already holds would pass `cap`. With run=False it stops after the quote."""
    if similar_rows < 1:
        raise Refused("similar_rows must be at least 1")
    q = client.datasets.augment(dataset_id, similar_rows=similar_rows, estimate=True)
    quote = float(q.estimated_credits_consumed)
    ledger_add(work, "quote", what=f"augment similar_rows={similar_rows} on {dataset_id}", quote_credits=quote, spent_so_far=ledger_spent(work))
    if ledger_spent(work) + quote > cap:
        raise Refused(f"quote {quote:g} credits + {ledger_spent(work):g} already booked is over the {cap:g}-credit cap: not running")
    out = {"dataset_id": dataset_id, "similar_rows": similar_rows, "quote_credits": quote, "ran": False}
    if not run:
        return out
    if not idempotency_key:
        raise Refused("an idempotency key is required to run (a retried request then returns the first dataset instead of a second paid run)")
    r = client.datasets.augment(dataset_id, similar_rows=similar_rows, idempotency_key=idempotency_key)
    ledger_add(work, "augment_started", new_dataset=r.dataset_id, similar_rows=similar_rows, quote_credits=quote, spent=quote)  # booked at the quote until the balance says otherwise
    status = client.datasets.wait_for_completion(r.dataset_id)
    out.update(ran=True, new_dataset=r.dataset_id, status=status.status, rows=status.row_count)
    ledger_add(work, "augment_finished", new_dataset=r.dataset_id, status=status.status, rows=status.row_count)
    return out


# --- E's rows: D's rows unchanged + the generated rows that still look exactly like a D row ---------------------------------------------------

PROMPT_COLS = ("original_prompt", "enhanced_prompt", "prompt")  # docs.adaptionlabs.ai/runbooks/expand-a-dataset (2026-12-14): a raw dataset keeps the text in original_*
COMPLETION_COLS = ("original_completion", "enhanced_completion", "completion")
CALL_SO_FAR = "\n\n" + karen_format.HISTORY + "\n"
# phrases every karen-prompt-v1 caller prompt holds (karen.callers.build_caller_prompt), in this order
HEAD_MARKS = ("You are a person making a phone call to ", "\n\nThis is a test call: you are a testing tool, and the agent who answers does not know it. Never say or hint that this is a test.",
              "\n\nToday is ", "\n\nWho you are: ", "\nHow you press: ", "\n\nYour details. Give one only when the agent asks for it, and never make up another:\n- ",
              "\n\nWhat you want, and what is being tested", "\n\nHow to talk:\n", "\n\nEnding the call:\n")


def _pick(row: dict, cols: tuple[str, ...]):
    return next((row[c] for c in cols if isinstance(row.get(c), str) and row[c].strip()), None)


def static_tails(d_prompts: list[str]) -> frozenset[str]:
    """The fixed closing text of a caller prompt ("How to talk:" to the end of the caller prompt) as it appears in D's rows. It holds the business name, so there is one
    per training config; a generated prompt must end its caller prompt with one of these, word for word."""
    return frozenset(p.split(CALL_SO_FAR, 1)[0][p.split(CALL_SO_FAR, 1)[0].index("\n\nHow to talk:\n"):] for p in d_prompts)


def prompt_problem(prompt: str, tails: frozenset[str]) -> str | None:
    """Why a generated prompt is not a karen-prompt-v1 prompt (None = it is): the caller prompt's fixed phrases in order and its fixed closing text verbatim, then
    `The call so far:` with Agent:/You: lines (or the CONNECT note) that end on an agent turn, then the ask. No end marker inside the history."""
    if prompt.count(CALL_SO_FAR) != 1 or not prompt.endswith("\n\n" + karen_format.ASK):
        return "prompt_shape"
    head, rest = prompt.split(CALL_SO_FAR)
    history = rest[: -len("\n\n" + karen_format.ASK)]
    at = 0
    for mark in HEAD_MARKS:
        at = head.find(mark, at)
        if at < 0:
            return "prompt_head"
        at += len(mark)
    cut = head.rfind("\n\nHow to talk:\n")
    if cut < 0 or head[cut:] not in tails:
        return "prompt_fixed_text"
    lines = history.split("\n")
    speakers = [ln for ln in lines if ln.startswith((karen_format.AGENT, karen_format.CALLER))]
    odd = [ln for ln in lines if ln and not ln.startswith((karen_format.AGENT, karen_format.CALLER, "<call:"))]  # D's rows have blank and <call:...> lines inside an agent turn
    if lines != [CONNECT_NOTE] and (not speakers or odd or not lines[0].startswith((karen_format.AGENT, karen_format.CALLER)) or not speakers[-1].startswith(karen_format.AGENT)):
        return "prompt_history"
    if karen_format.END_CALL in history:
        return "prompt_end_marker_in_history"
    return None


def check_generated(prompt, completion, *, tails: frozenset[str], tokens: frozenset[str]) -> str | None:
    """None when a generated (prompt, completion) can join D's rows; else the first reason it cannot. The completion goes through the same S-9 text
    filters as a teacher line; the prompt must be exactly the karen-prompt-v1 shape; the pair must hold no held-out marker."""
    if not isinstance(prompt, str) or not isinstance(completion, str) or not prompt.strip() or not completion.strip():
        return "not_text"
    if why := prompt_problem(prompt, tails):
        return why
    try:
        line = karen_format.check_completion(completion)
    except ValueError:
        return "completion_form"
    if why := T.bad_turn(T.split_end(line)[0]):
        return "text_" + why
    if line.startswith((karen_format.PLAN, karen_format.SAY)):
        return "completion_plan_or_say"
    if testset.leak_check({"prompt": prompt, "completion": line}, tokens):
        return "leak"
    return None


def expanded_rows(downloaded: list[dict], d_pairs: list[dict], *, tokens: frozenset[str] | None = None) -> tuple[list[dict], dict]:
    """(the kept generated pairs, counts) from the rows of the Adaptive Data dataset. A downloaded row is a SEED row when its (prompt, completion) is one of
    D's pairs; every other row is a candidate. A candidate is dropped, and counted by reason, when `check_generated` says so, when its prompt is one of D's prompts
    (a copy of a seed prompt with another line), or when it repeats an earlier candidate. Kept pairs are plain {prompt, completion} with the completion stripped."""
    tokens = testset.leak_tokens() if tokens is None else tokens
    tails = static_tails([p["prompt"] for p in d_pairs])
    seeds = {(p["prompt"], p["completion"]) for p in d_pairs}
    seed_prompts = {p["prompt"] for p in d_pairs}
    kept, seen, dropped, n_seed, n_unreadable = [], set(), collections.Counter(), 0, 0
    for row in downloaded:
        prompt, completion = _pick(row, PROMPT_COLS), _pick(row, COMPLETION_COLS)
        if prompt is None or completion is None:
            n_unreadable += 1
            continue
        if (prompt, completion) in seeds or (prompt, completion.strip()) in seeds:
            n_seed += 1
            continue
        if prompt in seed_prompts:
            dropped["copies_a_seed_prompt"] += 1
            continue
        if why := check_generated(prompt, completion, tails=tails, tokens=tokens):
            dropped[why] += 1
            continue
        key = (prompt, completion.strip())
        if key in seen:
            dropped["duplicate_generated"] += 1
            continue
        seen.add(key)
        kept.append({"prompt": prompt, "completion": completion.strip()})
    counts = {"downloaded": len(downloaded), "seed_rows_found": n_seed, "seed_rows_expected": len(d_pairs), "unreadable": n_unreadable,
              "candidates": len(downloaded) - n_seed - n_unreadable, "kept": len(kept), "dropped": dict(sorted(dropped.items()))}
    return kept, counts


def build_expanded(d_train: Path, kept: list[dict], out_dir: Path, *, counts: dict, dataset_id: str, tokens: frozenset[str] | None = None, force: bool = False) -> dict:
    """E's train.jsonl (D's file line for line, then the kept generated pairs) and a manifest of the shape train_adaption.upload / launch read."""
    import datetime as dt

    outside_git(out_dir)
    out_dir = Path(out_dir)
    train, manifest_path = out_dir / "train.jsonl", out_dir / "manifest.json"
    if (train.exists() or manifest_path.exists()) and not force:
        raise Refused(f"{out_dir} already holds a build; use --force")
    tokens = testset.leak_tokens() if tokens is None else tokens
    d_lines = [ln for ln in Path(d_train).read_text(encoding="utf-8").split("\n") if ln]
    lines = d_lines + [json.dumps(p) for p in kept]
    pairs = [json.loads(ln) for ln in lines]
    if bad := [i for i, p in enumerate(pairs) if set(p) != {"prompt", "completion"} or testset.leak_check(p, tokens)]:
        raise Refused(f"{len(bad)} row(s) are malformed or hit held-out markers (first at line {bad[0] + 1}): nothing written")
    out_dir.mkdir(parents=True, exist_ok=True)
    train.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "format": karen_format.FORMAT_VERSION, "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "rows": len(lines), "train_file": train.name, "sha256": _sha256(train),
        "built_from": {"d_train": str(d_train), "d_train_sha256": _sha256(d_train), "adaptive_data_dataset": dataset_id, "generated_rows_kept": len(kept)},
        "counts": {"source": {"teacher_sonnet": len(d_lines), "adaptive_data_similar": len(kept)}}, "expansion": counts,
        "end_call_rows": sum(p["completion"].endswith(karen_format.END_CALL) for p in pairs), "max_prompt_chars": max(len(p["prompt"]) for p in pairs),
        "leak_check": {"checked": len(lines), "leaked_rows": 0, "markers": len(tokens)}, "enough_rows": len(lines) >= 1000, "dataset_id": None, "upload": None}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").split("\n") if ln.strip()]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("teacher", help="the teacher rows of the S-9 rows file (D's rows), counts only")
    a.add_argument("--rows", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True, help="a file outside git")
    a = sub.add_parser("expand", help="Adaptive Data: quote (always) and, with --run, generate similar rows into a new dataset")
    a.add_argument("--dataset", required=True)
    a.add_argument("--similar-rows", type=int, required=True)
    a.add_argument("--work", type=Path, required=True)
    a.add_argument("--run", action="store_true")
    a.add_argument("--idempotency-key")
    a = sub.add_parser("download", help="the Adaptive Data dataset as jsonl (generated rows only come from the expansion of D's teacher rows; free)")
    a.add_argument("--dataset", required=True)
    a.add_argument("--out", type=Path, required=True, help="a file outside git")
    a = sub.add_parser("expanded", help="E's train.jsonl: D's rows + the generated rows that pass every check (counts only)")
    a.add_argument("--downloaded", type=Path, required=True)
    a.add_argument("--d-train", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True, help="a folder outside git")
    a.add_argument("--dataset", required=True, help="the id of the Adaptive Data dataset (recorded in the manifest)")
    a.add_argument("--force", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "teacher":
            print(json.dumps(teacher_rows(args.rows, args.out), indent=2, sort_keys=True))
        elif args.cmd == "expand":
            import adaption

            print(json.dumps(expand(adaption.Adaption(), args.dataset, args.similar_rows, work=args.work, run=args.run, idempotency_key=args.idempotency_key), indent=2, sort_keys=True))
        elif args.cmd == "download":
            import adaption

            outside_git(args.out)
            raw = adaption.Adaption().datasets.download(args.dataset, file_format="jsonl").read()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_bytes(raw)
            print(f"{len(read_jsonl(args.out))} rows -> {args.out}")
        elif args.cmd == "expanded":
            d_pairs = read_jsonl(args.d_train)
            kept, counts = expanded_rows(read_jsonl(args.downloaded), d_pairs)
            m = build_expanded(args.d_train, kept, args.out, counts=counts, dataset_id=args.dataset, force=args.force)
            print(json.dumps({"rows": m["rows"], "sha256": m["sha256"], "expansion": counts, "counts": m["counts"], "end_call_rows": m["end_call_rows"]}, indent=2, sort_keys=True))
        return 0
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
