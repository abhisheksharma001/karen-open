"""S-10/S-11: train Karen on Adaption AutoScientist. Six steps, one subcommand each; nothing runs on its own.

  build      S-9 rows.jsonl -> train.jsonl (prompt + completion, plain strings) + manifest.json. No network. Refuses on any leak into the frozen test.
  upload     train.jsonl -> an Adaption RAW dataset (free), then downloads it back and checks every row came back unchanged.
  recommend  autoscientist.recommend_hyperparams for the dataset (free). Saved, not applied (create gets no hyperparams).
  launch     the ONE credit-spending call: autoscientist.create, Qwen/Qwen3.5-9B, LoRA SFT, 1 iteration. Needs the manifest of a clean upload; refuses a
             second run on the same dataset (--force); reads the balance first; cancels at once a run that resolved to other settings.
  watch      polls the run; reads the balance at most every 10 minutes; cancels the run if the balance is over 400 credits down since launch AND still falling (C-7).
  download   the best adapter -> karen-adapter/<run_id>/ (adapter_config.json, adapter_model.safetensors, and tokenizer_config.json when the archive has it; sha256 in the log).
  balance    prints the credits left (one free estimate call).

uv run python tools/train_adaption.py build --rows R/rows.jsonl --out D
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py launch --dataset ID --manifest D/manifest.json --idempotency-key K

Only `launch` spends credits. The key is read from ADAPTION_API_KEY by the SDK; this file never prints or stores it. Work files (run log, hyperparameter
recommendations) go to --work (default ~/hackathons/adaption-challenge/karen-train-s10); ids and counts only are appended to docs/training-run.md.
Train data holds real scrubbed lines, so build refuses to write anywhere inside a git work tree. Docs: docs/training-run.md.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen import karen_format, testset  # noqa: E402

MODEL = "Qwen/Qwen3.5-9B"  # always pinned: omitting `model` lets Adaption auto-pick (project rule)
MIN_ROWS = 1000  # the documented SFT minimum for Qwen3.5-9B (docs autoscientist/supported-models); whether create enforces it is untested
MIN_LAUNCH_BALANCE = 600.0  # credits: launch refuses below this
MAX_DROP = 400.0  # credits: watch cancels the run if the balance falls by more than this since launch (C-7)
BALANCE_EVERY_S = 600.0  # N-2: a 429 "launch requests" limit hit after ~15 estimate calls in 10 minutes, so read the balance at most this often
POLL_S = 180.0
WATCH_TIMEOUT_S = 6 * 3600.0
MAX_GET_ERRORS = 5  # polls in a row that may fail before watch gives up (the run keeps going server side)
TERMINAL = ("succeeded", "failed", "cancelled")
WORK = Path.home() / "hackathons" / "adaption-challenge" / "karen-train-s10"
ADAPTERS = Path.home() / "hackathons" / "adaption-challenge" / "karen-adapter"
DOC = REPO / "docs" / "training-run.md"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
EXTRA_FILES = ("tokenizer_config.json", "chat_template.jinja", "trainer_state.json")  # taken from the archive when it has them (S-12 template check, training record)
COLUMN_MAPPING = {"prompt": "original_prompt", "completion": "original_completion"}  # raw uploads keep the training text in original_*


class Refused(Exception):
    """A rule stopped the step. Nothing was spent or written past the point the message names."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dump(x) -> dict:
    return x.model_dump(mode="json") if hasattr(x, "model_dump") else dict(vars(x))


def _outside_git(path: Path) -> None:
    """Train data holds real scrubbed lines: never inside a git work tree (a `.git` folder or file in the path or any parent)."""
    p = path.expanduser().resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists():
            raise Refused(f"{p} is inside a git work tree ({d}); pick a folder outside git")


# --- the run log and the doc (ids and counts only) --------------------------------------------------------------------------

def _log(work: Path, event: str, **fields) -> dict:
    entry = {"at": _now(), "event": event, **fields}
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run-log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def _note(work: Path, doc: Path | None, event: str, text: str, **fields) -> None:
    _log(work, event, **fields)
    if doc is None:
        return
    doc.parent.mkdir(parents=True, exist_ok=True)
    if not doc.exists():
        doc.write_text("# Training run log\n")
    with doc.open("a", encoding="utf-8") as f:
        f.write(f"- {_now()} {event}: {text}\n")


def _launches(work: Path) -> list[dict]:
    """Every `launch` event in the run log (a torn line is skipped)."""
    path = work / "run-log.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "launch":
            out.append(e)
    return out


def _launch_balance(work: Path, run_id: str) -> float | None:
    return next((e.get("balance_before") for e in _launches(work) if e.get("run_id") == run_id), None)


# --- build ------------------------------------------------------------------------------------------------------------------

def read_pairs(path: Path) -> list[dict[str, str]]:
    """The rows of a train.jsonl, checked: each line a JSON object with exactly `prompt` and `completion`, both non-empty strings."""
    pairs = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"prompt", "completion"}:
            raise Refused(f"{path} line {n}: a row must hold exactly `prompt` and `completion`")
        if not all(isinstance(v, str) and v.strip() for v in row.values()):
            raise Refused(f"{path} line {n}: `prompt` and `completion` must be non-empty plain strings (nothing nested)")
        pairs.append(row)
    return pairs


def build(rows_path: Path, out_dir: Path, *, tokens: frozenset[str] | None = None, force: bool = False) -> dict:
    """S-9 rows (one per caller turn: messages + completion + meta) -> out_dir/train.jsonl and manifest.json. Refuses, writing nothing, when a
    row cannot be rendered (nested or wrong-typed values, a bad END_CALL) or any row hits a held-out marker (karen.testset.leak_check)."""
    rows_path, out_dir = Path(rows_path), Path(out_dir)
    _outside_git(out_dir)
    train, manifest_path = out_dir / "train.jsonl", out_dir / "manifest.json"
    if (train.exists() or manifest_path.exists()) and not force:
        raise Refused(f"{out_dir} already holds a build; use --force to replace it (a dataset made from the old file is not touched)")
    tokens = testset.leak_tokens() if tokens is None else tokens
    lines, counts, leaked, ends, longest = [], {k: collections.Counter() for k in ("source", "class", "config")}, [], 0, 0
    with rows_path.open(encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError as e:
                raise Refused(f"{rows_path} line {n}: not JSON ({e.__class__.__name__})") from e
            if not isinstance(row, dict) or "messages" not in row or "completion" not in row:
                raise Refused(f"{rows_path} line {n}: a row needs `messages` and `completion`")
            try:
                pair = karen_format.training_pair(row["messages"], row["completion"])
            except ValueError as e:
                raise Refused(f"{rows_path} line {n} (id {row.get('id')!r}): {e}") from e
            if hits := testset.leak_check(pair, tokens):
                leaked.append((row.get("id", f"line {n}"), len(hits)))
            counts["source"][str(row.get("source", "unknown"))] += 1
            counts["class"][str(row.get("planted") or "control")] += 1
            counts["config"][str(row.get("config_id", "unknown"))] += 1
            ends += pair["completion"].endswith(karen_format.END_CALL)
            longest = max(longest, len(pair["prompt"]))
            lines.append(json.dumps(pair))  # ASCII escapes: a raw U+2028 or U+0085 in call text must not split a row over two lines
    if not lines:
        raise Refused(f"{rows_path} holds no rows")
    if leaked:
        shown = ", ".join(f"{i} ({k} marker{'s' if k != 1 else ''})" for i, k in leaked[:10])
        raise Refused(f"leak check: {len(leaked)} of {len(lines)} row(s) hit held-out markers, nothing written. Rows: {shown}{' ...' if len(leaked) > 10 else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = train.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(train)
    read_pairs(train)  # the file on disk, not the list in memory, must be flat plain strings
    manifest = {
        "format": karen_format.FORMAT_VERSION,
        "built_at": _now(),
        "rows": len(lines),
        "train_file": train.name,
        "sha256": _sha256(train),
        "built_from": {"file": str(rows_path), "sha256": _sha256(rows_path)},
        "counts": {k: dict(sorted(v.items())) for k, v in counts.items()},
        "end_call_rows": ends,
        "max_prompt_chars": longest,
        "leak_check": {"checked": len(lines), "leaked_rows": 0, "markers": len(tokens)},
        "enough_rows": len(lines) >= MIN_ROWS,
        "dataset_id": None,
        "upload": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# --- upload -----------------------------------------------------------------------------------------------------------------

def _downloaded_rows(client, dataset_id: str) -> list[dict]:
    raw = client.datasets.download(dataset_id, file_format="jsonl").read()
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]  # not splitlines(): a raw U+2028 inside a string is not a row break


def upload(client, file: Path, *, name: str | None = None, force: bool = False) -> dict:
    """Upload train.jsonl raw, wait, download it back and compare. The platform shuffles row order and stores raw text in `original_prompt` /
    `original_completion`, so rows are compared as a multiset. A nested value would come back mangled (N-2), which this catches."""
    file = Path(file)
    manifest_path = file.parent / "manifest.json"
    if not manifest_path.exists():
        raise Refused(f"{manifest_path} is missing: run build first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if _sha256(file) != manifest["sha256"]:
        raise Refused(f"{file} changed after build (sha256 differs from the manifest): build again")
    if manifest["leak_check"]["leaked_rows"] != 0:
        raise Refused("the manifest records a leak: no upload")
    if manifest.get("dataset_id") and not force:
        raise Refused(f"already uploaded as dataset {manifest['dataset_id']} (use --force to upload a second copy)")
    pairs = read_pairs(file)
    if len(pairs) != manifest["rows"]:
        raise Refused("row count differs from the manifest")
    ds = client.datasets.upload_file(
        file, name=name or f"karen-caller-{manifest['sha256'][:8]}", processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"}
    )
    manifest["dataset_id"] = ds.dataset_id  # saved before waiting: a crash must not lose the id
    manifest["upload"] = {"at": _now(), "status": "uploaded", "roundtrip": None}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    status = client.datasets.wait_for_completion(ds.dataset_id)
    problems = []
    if status.status != "succeeded":
        problems.append(f"dataset status is {status.status}")
    if status.row_count != len(pairs):
        problems.append(f"platform row_count {status.row_count} != {len(pairs)} sent")
    sent = collections.Counter((p["prompt"], p["completion"]) for p in pairs)
    got_rows = _downloaded_rows(client, ds.dataset_id) if not problems else []
    got = collections.Counter(
        (r["original_prompt"], r["original_completion"]) for r in got_rows if isinstance(r.get("original_prompt"), str) and isinstance(r.get("original_completion"), str)
    )
    if not problems:
        missing, extra = sum((sent - got).values()), sum((got - sent).values())
        non_string = len(got_rows) - sum(got.values())
        if missing or extra or non_string or len(got_rows) != len(pairs):
            problems.append(f"round trip differs: {len(got_rows)} rows back, {missing} sent row(s) missing or changed, {extra} unexpected, {non_string} not plain strings")
    manifest["upload"].update(status=status.status, roundtrip={"ok": not problems, "rows_sent": len(pairs), "rows_back": len(got_rows), "problems": problems})
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if problems:
        raise Refused(f"dataset {ds.dataset_id} uploaded but NOT usable: {'; '.join(problems)}. Do not launch on it.")
    return manifest


# --- balance, recommend, launch ---------------------------------------------------------------------------------------------

def read_balance(client) -> float:
    """Credits left, from a free price estimate for one invented row (the only balance read the SDK has; N-2).
    `domains` is passed so the quote does not need Adaption's domain inference, which returned 400 "temporarily
    unavailable" on 2026-12-15 20:32 IST. The domain does not change the balance."""
    return float(client.datasets.invent(rows=1, dataset_prompt="test", domains=["academic_education"],
                                        estimate=True).available_credits)


def recommend(client, dataset_id: str, work: Path) -> dict:
    data = _dump(client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=MODEL))
    work.mkdir(parents=True, exist_ok=True)
    (work / f"recommend-{dataset_id}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def _mapping_complaint(e: Exception) -> bool:
    text = f"{getattr(e, 'message', '')} {json.dumps(getattr(e, 'body', None), default=str)}".lower()
    return "column" in text or "mapping" in text


def _checked_manifest(path: Path, dataset_id: str) -> dict:
    """The build manifest of the dataset being launched: it must name this dataset and say the upload round trip was clean."""
    path = Path(path)
    if not path.exists():
        raise Refused(f"{path} is missing: launch needs the manifest.json that build and upload wrote")
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("dataset_id") != dataset_id:
        raise Refused(f"{path} is for dataset {m.get('dataset_id')!r}, not {dataset_id!r}")
    if ((m.get("upload") or {}).get("roundtrip") or {}).get("ok") is not True:
        raise Refused(f"{path} does not record a clean upload round trip: run upload (it checks every row back) before launching")
    if (m.get("leak_check") or {}).get("leaked_rows") != 0:
        raise Refused(f"{path} does not record a clean leak check")
    return m


def launch(client, dataset_id: str, *, manifest: Path, idempotency_key: str, work: Path, doc: Path | None = DOC, max_iterations: int = 1,
           allow_small: bool = False, force: bool = False, min_balance: float = MIN_LAUNCH_BALANCE, hyperparams: dict | None = None) -> dict:
    """The one call that spends credits. Refuses first: no clean manifest for this dataset; a run already launched on it (the run log, or the free
    autoscientist.list) unless `force` (the idempotency key only dedupes while a run is IN PROGRESS: once a run has ended, the same key starts a
    second paid run); under `min_balance` credits; dataset not ready or not the rows the manifest holds; under 1,000 rows (unless allow_small).
    Augmentation rows are left unset (the training data stays ours). No hyperparams are passed unless `hyperparams` is given (docs: not advised;
    run 2 passes them because run 1's defaults made only 24 optimizer steps)."""
    import adaption

    if not idempotency_key:
        raise Refused("an idempotency key is required (it makes a retry of an in-progress launch return the same run; it does not stop a second launch later)")
    if not 1 <= max_iterations <= 5:
        raise Refused("max_iterations must be 1 to 5")
    built = _checked_manifest(manifest, dataset_id)
    if not force:
        if earlier := [e["run_id"] for e in _launches(work) if e.get("dataset_id") == dataset_id]:
            raise Refused(f"the run log already has a launch on dataset {dataset_id} (run {earlier[-1]}): not launching a second paid run (--force to)")
        if (listed := next(iter(client.autoscientist.list(dataset_id=dataset_id, limit=1)), None)) is not None:
            raise Refused(f"Adaption already has run {listed.id} ({listed.status}) on dataset {dataset_id}: not launching a second paid run (--force to)")
    balance = read_balance(client)
    if balance < min_balance:
        raise Refused(f"balance {balance:g} credits is under {min_balance:g}: not launching")
    ds = client.datasets.get(dataset_id)
    if ds.status != "succeeded":
        raise Refused(f"dataset {dataset_id} is {ds.status}, not succeeded")
    rows = ds.row_count or 0
    if rows != built["rows"]:
        raise Refused(f"dataset has {rows} rows, the manifest says {built['rows']} were uploaded")
    if rows < MIN_ROWS and not allow_small:
        raise Refused(f"dataset has {rows} rows, under the {MIN_ROWS} AutoScientist SFT minimum (--allow-small to try anyway)")
    kwargs = dict(
        dataset_id=dataset_id,
        model=MODEL,
        training_method="instruction",  # SFT; the other value is "alignment" (preference pairs)
        data_format="chat",  # the default, stated; raw datasets only
        column_mapping=dict(COLUMN_MAPPING),
        max_iterations=max_iterations,
        idempotency_key=idempotency_key,
    )
    if hyperparams:
        kwargs["hyperparams"] = dict(hyperparams)
    dropped = False
    try:
        run = client.autoscientist.create(**kwargs)
    except adaption.BadRequestError as e:
        if not _mapping_complaint(e):
            raise
        _log(work, "launch_retry", dataset_id=dataset_id, why="400 about the column mapping, retrying once without column_mapping", message=str(e)[:300])
        del kwargs["column_mapping"]
        dropped = True
        run = client.autoscientist.create(**kwargs)
    echoed = getattr(run, "column_mapping", None)
    echoed = {"prompt": getattr(echoed, "prompt", None), "completion": getattr(echoed, "completion", None)} if echoed is not None else None
    rec = {
        "run_id": run.id, "dataset_id": dataset_id, "dataset_rows": rows, "model": run.model, "training_method": run.training_method, "status": run.status,
        "max_iterations": run.max_iterations, "target_win_rate": run.target_win_rate, "balance_before": balance, "idempotency_key": idempotency_key,
        "column_mapping_dropped": dropped, "column_mapping_echoed": echoed, "hyperparams": hyperparams or None,
    }
    _note(work, doc, "launch", f"run {run.id} on dataset {dataset_id} ({rows} rows), model {run.model}, method {run.training_method}, max_iterations "
          f"{run.max_iterations}, column mapping {echoed}, balance before {balance:g}" + (", column_mapping dropped after a 400" if dropped else ""), **rec)
    wrong = []
    if run.model != MODEL:
        wrong.append(f"model {run.model} (asked {MODEL})")
    if run.training_method != "instruction":
        wrong.append(f"method {run.training_method} (asked instruction)")
    if run.max_iterations != max_iterations:
        wrong.append(f"max_iterations {run.max_iterations:g} (asked {max_iterations})")
    if echoed is None and not dropped:
        wrong.append("no column mapping echoed (one was sent)")
    elif echoed is not None and echoed != COLUMN_MAPPING:  # also after a dropped mapping: the platform's own pick must still be the raw columns, not enhanced_* (null for raw data)
        wrong.append(f"column mapping {echoed} (asked {COLUMN_MAPPING})")
    if wrong:
        client.autoscientist.cancel(run.id)
        _note(work, doc, "cancel", f"run {run.id} cancelled at once: it resolved to {'; '.join(wrong)}", run_id=run.id, reason="resolved_settings_differ", wrong=wrong)
        raise Refused(f"run {run.id} resolved to {'; '.join(wrong)}: cancelled")
    return rec


# --- watch ------------------------------------------------------------------------------------------------------------------

def watch(client, run_id: str, *, work: Path, doc: Path | None = DOC, poll_s: float = POLL_S, balance_every_s: float = BALANCE_EVERY_S, max_drop: float = MAX_DROP,
          start_balance: float | None = None, timeout_s: float = WATCH_TIMEOUT_S, sleep=time.sleep, clock=time.monotonic, out=print) -> dict:
    """Poll the run until it ends. The balance is read at most once per `balance_every_s` (one free estimate call each; N-2's 429), the first read
    at once. The run is cancelled (C-7) only when BOTH hold: the balance is more than `max_drop` below the balance at launch (from the run log, or
    --start-balance, or the first read here) AND it fell again since the read before (still burning). One big step down with no further fall is
    probably an up-front charge: it is logged and flagged (`step_down` in the result), not cancelled. When the run ends, the final balance is read
    once, after waiting out the 10 minutes if the last read was sooner."""
    import adaption

    start = start_balance if start_balance is not None else _launch_balance(work, run_id)
    balance, last_read, errors, t0 = start, None, 0, clock()
    result = {"run_id": run_id, "balance_start": start, "cancelled_by_guard": False, "timed_out": False, "step_down": False}
    latest: float | None = None  # the last balance read in this watch (not the launch balance) and the one before it
    previous: float | None = None
    history: list[dict] = []  # S-20: every change of (iterations completed, best win rate so far); the API holds no per-iteration win rate, only the best one

    def read(now: float) -> float | None:
        nonlocal start, balance, last_read, latest, previous
        last_read = now  # also after a failed read: a 429 must not be hammered
        try:
            got = read_balance(client)
        except adaption.APIError as e:
            _log(work, "balance_read_failed", run_id=run_id, error=type(e).__name__)
            return None
        previous, latest, balance = latest, got, got
        if start is None:
            start = result["balance_start"] = balance
            _log(work, "watch_baseline", run_id=run_id, balance=balance, note="no launch balance on record: the drop is counted from here")
        return balance

    while True:
        try:
            run = client.autoscientist.get(run_id)
            errors = 0
        except adaption.APIError as e:
            errors += 1
            _log(work, "poll_failed", run_id=run_id, error=type(e).__name__, in_a_row=errors)
            if errors >= MAX_GET_ERRORS:
                raise
            sleep(poll_s)
            continue
        now = clock()
        ended = run.status in TERMINAL
        point = (run.iterations_completed, run.best_win_rate)
        if (run.iterations_completed or run.best_win_rate is not None) and (not history or point != (history[-1]["iterations_completed"], history[-1]["best_win_rate"])):
            history.append({"at": _now(), "iterations_completed": run.iterations_completed, "best_win_rate": run.best_win_rate})
            _log(work, "win_rate", run_id=run_id, **history[-1])
        if not ended and (last_read is None or now - last_read >= balance_every_s):
            if read(now) is not None and start is not None and start - balance > max_drop:
                if previous is not None and balance < previous:  # past the limit and still falling: stop the run
                    run = client.autoscientist.cancel(run_id)
                    result.update(cancelled_by_guard=True, status=run.status, balance_end=balance)
                    _note(work, doc, "cancel", f"run {run_id} cancelled by the guard: balance fell from {start:g} to {balance:g} (more than {max_drop:g}) and was "
                          f"still falling ({previous:g} -> {balance:g})", run_id=run_id, reason="balance_drop", balance_start=start, balance_now=balance, balance_before_read=previous)
                    return result
                first = not result["step_down"]
                result["step_down"] = True
                _note(work, doc if first else None, "step_down", f"run {run_id}: balance {start:g} -> {balance:g}, more than {max_drop:g} below launch but not falling since "
                      f"the last read ({'none' if previous is None else format(previous, 'g')}): treated as an up-front charge, not cancelled", run_id=run_id,
                      balance_start=start, balance_now=balance, balance_before_read=previous)
        out(f"{_now()} {run.status} iterations {run.iterations_completed:g}/{run.max_iterations:g} best_win_rate {run.best_win_rate} balance {balance}")
        if ended:
            if last_read is not None and clock() - last_read < balance_every_s:
                sleep(balance_every_s - (clock() - last_read))
            read(clock())
            spent = round(start - balance, 6) if start is not None and balance is not None else None
            result.update(status=run.status, iterations_completed=run.iterations_completed, best_win_rate=run.best_win_rate, target_win_rate=run.target_win_rate,
                          download_available=run.download_available, balance_end=balance, credits_spent=spent, error=run.error, win_rate_history=history)
            seen = ", ".join(f"after {h['iterations_completed']:g}: {h['best_win_rate']}" for h in history) or "none seen"
            _note(work, doc, "finished", f"run {run_id} {run.status}, iterations {run.iterations_completed:g}/{run.max_iterations:g}, best win rate {run.best_win_rate}, "
                  f"target {run.target_win_rate}, best win rate as polled ({seen}), balance {start} -> {balance} (spent {spent}), download_available {run.download_available}", **result)
            return result
        if clock() - t0 > timeout_s:
            result.update(timed_out=True, status=run.status, balance_end=balance)
            _note(work, doc, "watch_timeout", f"stopped watching run {run_id} after {timeout_s / 3600:g} h; it is still {run.status} server side", run_id=run_id)
            return result
        sleep(poll_s)


# --- download ---------------------------------------------------------------------------------------------------------------

def _open_artifact(path: Path) -> tarfile.TarFile:
    """The artifact as a tar: gzip/bz2/xz/plain via tarfile, or zstd (what AutoScientist served on 2026-12-11) via the `zstd` command."""
    with path.open("rb") as f:
        magic = f.read(4)
    if magic != b"\x28\xb5\x2f\xfd":
        return tarfile.open(path, "r:*")
    import io
    import subprocess

    data = subprocess.run(["zstd", "-dc", "--", str(path)], check=True, capture_output=True).stdout
    return tarfile.open(fileobj=io.BytesIO(data), mode="r:")


def download(client, run_id: str, out_root: Path, *, work: Path, doc: Path | None = DOC, force: bool = False) -> dict:
    """The best adapter of a run -> out_root/<run_id>/. Keeps the .tgz, writes adapter_config.json and adapter_model.safetensors from it, plus
    tokenizer_config.json, chat_template.jinja and trainer_state.json when it has them (each read out of the archive by name, so no path in the
    archive can write elsewhere), and a manifest with the sha256 of every file written."""
    run = client.autoscientist.get(run_id)
    if not run.download_available:
        raise Refused(f"run {run_id} is {run.status} and has no artifact to download")
    dest = Path(out_root) / run_id
    _outside_git(dest)
    if (dest / ADAPTER_FILES[1]).exists() and not force:
        raise Refused(f"{dest} already holds an adapter (use --force)")
    dest.mkdir(parents=True, exist_ok=True)
    tgz = dest / "artifact.tgz"
    with client.autoscientist.with_streaming_response.download(run_id) as r:
        r.stream_to_file(tgz)
    hashes, members = {}, []
    with _open_artifact(tgz) as tf:
        files: dict[str, tarfile.TarInfo] = {}
        for m in sorted((m for m in tf.getmembers() if m.isfile()), key=lambda m: len(Path(m.name).parts)):
            files.setdefault(Path(m.name).name, m)  # a name twice (a checkpoint folder inside): the shortest path wins
        members = sorted(files)
        if missing := [n for n in ADAPTER_FILES if n not in files]:
            raise Refused(f"the archive has no {', '.join(missing)} (it holds: {', '.join(members) or 'nothing'})")
        for name in (*ADAPTER_FILES, *(n for n in EXTRA_FILES if n in files)):
            h = hashlib.sha256()
            src = tf.extractfile(files[name])
            with (dest / name).open("wb") as f:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
            hashes[name] = h.hexdigest()
    cfg = json.loads((dest / "adapter_config.json").read_text(encoding="utf-8"))
    summary = {k: cfg.get(k) for k in ("peft_type", "base_model_name_or_path", "r", "lora_alpha", "target_modules")}
    rec = {"run_id": run_id, "dir": str(dest), "status": run.status, "best_win_rate": run.best_win_rate, "archive_sha256": _sha256(tgz), "files": hashes,
           "archive_members": members, "adapter_config": summary, "downloaded_at": _now()}
    (dest / "adapter-manifest.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _note(work, doc, "download", f"run {run_id} adapter in {dest}; safetensors sha256 {hashes[ADAPTER_FILES[1]][:16]}, base {summary['base_model_name_or_path']}, "
          f"r {summary['r']}", run_id=run_id, dir=str(dest), files=hashes, archive_sha256=rec["archive_sha256"])
    return rec


# --- command line -----------------------------------------------------------------------------------------------------------

def make_client():
    import adaption

    if not os.environ.get("ADAPTION_API_KEY"):
        raise Refused("ADAPTION_API_KEY is not set (run under keyprompt)")
    return adaption.Adaption()


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work", type=Path, default=WORK, help=f"folder for the run log and recommendations (default {WORK})")
    common.add_argument("--doc", type=Path, default=DOC, help="the doc that gets one line per event, ids and counts only (default docs/training-run.md)")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build", parents=[common], help="S-9 rows -> train.jsonl + manifest.json (no network)")
    a.add_argument("--rows", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True, help="a folder outside git")
    a.add_argument("--force", action="store_true")
    a = sub.add_parser("upload", parents=[common], help="raw upload (free) + round-trip check")
    a.add_argument("--file", type=Path, required=True, help="train.jsonl made by build (manifest.json beside it)")
    a.add_argument("--name")
    a.add_argument("--force", action="store_true")
    a = sub.add_parser("recommend", parents=[common], help="recommended hyperparameters (free), saved")
    a.add_argument("--dataset", required=True)
    a = sub.add_parser("launch", parents=[common], help="SPENDS CREDITS: one AutoScientist run")
    a.add_argument("--dataset", required=True)
    a.add_argument("--manifest", type=Path, required=True, help="the manifest.json beside train.jsonl: it must name this dataset and record a clean round trip")
    a.add_argument("--idempotency-key", required=True, help="dedupes a retry of a run still in progress only; it does not stop a second launch later")
    a.add_argument("--max-iterations", type=int, default=1)
    a.add_argument("--hyperparams", type=Path, help="JSON file of AutoScientist hyperparams to pass to create (default: none, the platform picks)")
    a.add_argument("--allow-small", action="store_true", help=f"launch with under {MIN_ROWS} rows")
    a.add_argument("--force", action="store_true", help="launch although this dataset already has a run (a second paid run)")
    a = sub.add_parser("watch", parents=[common], help="poll a run, guard the balance")
    a.add_argument("--run", required=True)
    a.add_argument("--poll-seconds", type=float, default=POLL_S)
    a.add_argument("--start-balance", type=float, help="override the balance at launch (default: from the run log)")
    a.add_argument("--max-drop", type=float, default=MAX_DROP, help=f"cancel the run when the balance is more than this many credits below launch and still falling (default {MAX_DROP:g}; S-20 uses 150 under its 200-credit cap)")
    a.add_argument("--timeout-hours", type=float, default=WATCH_TIMEOUT_S / 3600)
    a = sub.add_parser("download", parents=[common], help="the best adapter of a run")
    a.add_argument("--run", required=True)
    a.add_argument("--out", type=Path, default=ADAPTERS)
    a.add_argument("--force", action="store_true")
    sub.add_parser("balance", parents=[common], help="credits left (one free estimate call)")
    return p


def main(argv: list[str] | None = None, client=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "build":
            m = build(args.rows, args.out, force=args.force)
            print(f"built {m['rows']} rows -> {args.out / 'train.jsonl'}\nsha256 {m['sha256']}\ncounts {json.dumps(m['counts'])}\n"
                  f"leak check: {m['leak_check']['leaked_rows']} of {m['leak_check']['checked']} rows hit {m['leak_check']['markers']} markers; "
                  f"{m['end_call_rows']} rows end with {karen_format.END_CALL}; enough rows for AutoScientist ({MIN_ROWS}): {m['enough_rows']}")
            return 0
        client = client if client is not None else make_client()
        if args.cmd == "upload":
            m = upload(client, args.file, name=args.name, force=args.force)
            print(f"dataset {m['dataset_id']}: {m['upload']['roundtrip']['rows_back']} rows back, all equal to the {m['rows']} sent")
        elif args.cmd == "recommend":
            data = recommend(client, args.dataset, args.work)
            print(json.dumps(data, indent=2, sort_keys=True))
            if (data.get("hyperparams") or {}).get("train_on_inputs") is True:
                print("WARNING: train_on_inputs is true: the loss would include the agent's lines, not only the caller line")
        elif args.cmd == "launch":
            rec = launch(client, args.dataset, manifest=args.manifest, idempotency_key=args.idempotency_key, work=args.work, doc=args.doc,
                         max_iterations=args.max_iterations, allow_small=args.allow_small, force=args.force,
                         hyperparams=json.loads(args.hyperparams.read_text()) if args.hyperparams else None)
            print(f"launched run {rec['run_id']} ({rec['status']}), balance before {rec['balance_before']:g}")
        elif args.cmd == "watch":
            res = watch(client, args.run, work=args.work, doc=args.doc, poll_s=args.poll_seconds, start_balance=args.start_balance, max_drop=args.max_drop,
                         timeout_s=args.timeout_hours * 3600)
            print(json.dumps(res, sort_keys=True, default=str))
            return 0 if res.get("status") == "succeeded" else 1
        elif args.cmd == "download":
            rec = download(client, args.run, args.out, work=args.work, doc=args.doc, force=args.force)
            print(f"adapter in {rec['dir']}\n{json.dumps(rec['files'], indent=2)}")
        elif args.cmd == "balance":
            print(f"{read_balance(client):g} credits")
        return 0
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    except Exception as e:  # an SDK or code error: print only the class and HTTP status (a message can echo request text); the whole message goes to the run log
        status = getattr(e, "status_code", None)
        try:
            _log(args.work, "command_failed", cmd=args.cmd, error=type(e).__name__, status=status, message=str(e)[:2000])
            where = f"details in {args.work / 'run-log.jsonl'}"
        except OSError:
            where = "the run log could not be written"
        print(f"FAILED: {type(e).__name__}{f' {status}' if status else ''} ({where})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
