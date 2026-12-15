#!/usr/bin/env bash
# S-13: smoke test of Karen-plan on the real server. Usage: tools/smoke_plan.sh [scratch folder]
# NEEDS the caller_lora_plan llama-server up on port 8417 (tools/serve.sh start caller_lora_plan; this script starts nothing). It plays the first 3
# episodes of the run order as kind karen_plan: `tools/score_run.py --caller karen_plan --limit 3 --out <scratch folder>` (both flags exist; no scoring
# file is touched). The scratch folder is a new folder outside runs/scored (default: a fresh `mktemp -d`); a folder that already holds anything, or that
# sits inside runs/scored, is refused, so no scored episode can be replaced. The agent side is the hosted agent, so 3 episodes spend a few hosted-agent
# credits on the shared ledger runs/adaption-ledger.jsonl (--cap-credits 5, the whole-ledger cap, as in tools/supervise_score.sh); the key comes from keyprompt.
# Exit 0 only when ALL hold: score_run ran, exactly 3 episode files were saved, every caller thought (client.calls, saved as caller.thoughts) has
# think_closed True (the reply had a `Say:` line), at least one thought exists, and no caller line that was sent to the agent contains `Plan:`.
# Prints counts only (no episode text). Exit 1: a check failed. 2: a guard refused (server not up, adapter check failed, bad folder). 3: score_run failed.
# SMOKE_TEST_SCORE_CMD / SMOKE_TEST_CHECK_CMD replace the score_run command (it gets the scratch folder as $OUT) and the server + adapter check (tests only).
OUT_ARG="${1:-}"
CALLER_PWD="$(pwd -P)"
REPO="$(cd "$(dirname "$0")/.." && pwd -P)"
PORT=8417
cd "$REPO" || exit 1
if [ -n "${SMOKE_TEST_CHECK_CMD:-}" ]; then
  CHECK="$(bash -c "$SMOKE_TEST_CHECK_CMD" 2>&1)" || { echo "server/adapter check failed: $(printf '%s' "$CHECK" | tail -2 | tr '\n' ' ')" >&2; exit 2; }
else
  curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "nothing healthy on port $PORT: start it with tools/serve.sh start caller_lora_plan (this script starts no server)" >&2; exit 2; }
  CHECK="$(uv run python -I tools/karen_pairs.py --adapter-check karen_plan 2>&1)" || { echo "adapter check failed: $(printf '%s' "$CHECK" | tail -2 | tr '\n' ' ')" >&2; exit 2; }
fi
if [ -z "$OUT_ARG" ]; then OUT_ARG="$(mktemp -d "${TMPDIR:-/tmp}/smoke-plan.XXXXXX")" || exit 2; fi
case "$OUT_ARG" in /*) ABS="$OUT_ARG";; *) ABS="$CALLER_PWD/$OUT_ARG";; esac
case "$ABS/" in
  "$REPO/runs/scored/"*) echo "refusing $ABS: it is inside runs/scored (scored episodes are run once)" >&2; exit 2;;
esac
mkdir -p "$ABS" || exit 2
OUT="$(cd "$ABS" && pwd -P)"
case "$OUT/" in
  "$REPO/runs/scored/"*) rmdir "$OUT" 2>/dev/null; echo "refusing $OUT: it is inside runs/scored (scored episodes are run once)" >&2; exit 2;;
esac
[ -z "$(ls -A "$OUT")" ] || { echo "refusing $OUT: the folder is not empty" >&2; exit 2; }
echo "smoke test of karen_plan: 3 episodes into $OUT"
if [ -n "${SMOKE_TEST_SCORE_CMD:-}" ]; then OUT="$OUT" bash -c "$SMOKE_TEST_SCORE_CMD"
else keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python -u tools/score_run.py --caller karen_plan --limit 3 --out "$OUT" --min-interval 2 --cap-credits 5; fi
RC=$?
[ "$RC" = 0 ] || { echo "score_run ended with rc=$RC: no check" >&2; exit 3; }
uv run python -I - "$OUT" 3 <<'PY'
import json
import sys
from pathlib import Path

out, want = Path(sys.argv[1]), int(sys.argv[2])
files = sorted(p for p in out.glob("*.json") if not p.name.startswith("_"))
bad, thoughts, sent, cut, status = [], 0, 0, 0, {}
for n, path in enumerate(files, 1):
    rec = json.loads(path.read_text(encoding="utf-8"))
    status[rec.get("status")] = status.get(rec.get("status"), 0) + 1
    calls = (rec.get("caller") or {}).get("thoughts") or []
    thoughts += len(calls)
    cut += sum(c.get("say_truncated") is True for c in calls)
    for i, c in enumerate(calls, 1):
        if c.get("think_closed") is not True:
            bad.append(f"episode {n}: caller reply {i} has no `Say:` line (think_closed is not True)")
    for t in ((rec.get("episode") or {}).get("turns")) or []:
        if t.get("role") == "caller":
            sent += 1
            if "Plan:" in str(t.get("text", "")):
                bad.append(f"episode {n}: a caller line sent to the agent contains `Plan:`")
if len(files) != want:
    bad.append(f"{len(files)} episode file(s) saved, expected {want}")
if thoughts == 0:
    bad.append("no caller thought was saved: nothing was checked")
print(f"episodes {len(files)} {status}; caller replies {thoughts}; lines sent {sent}; replies cut at a second Plan:/Say: line {cut}; problems {len(bad)}")
for b in bad:
    print("PROBLEM: " + b)
print("SMOKE OK" if not bad else "SMOKE FAILED")
sys.exit(1 if bad else 0)
PY
