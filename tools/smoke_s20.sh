#!/usr/bin/env bash
# S-20: smoke test of Karen D or E on the real server. Usage: tools/smoke_s20.sh <karen_s20d|karen_s20e> [scratch folder]
# NEEDS that kind's llama-server up (tools/serve.sh start caller_lora_s20d | caller_lora_s20e; this script starts nothing). It plays the first 3 episodes of the
# run order: `tools/score_run.py --caller <kind> --limit 3 --out <scratch folder>` (no scoring file is touched). The scratch folder must be new and empty and outside
# runs/scored, so no scored episode can be replaced. The agent side is the hosted agent: 3 episodes cost a few hundredths of a credit on the shared ledger
# runs/adaption-ledger.jsonl (--cap-credits 5, as in tools/supervise_score.sh); the key comes from keyprompt.
# Exit 0 only when ALL hold: the adapter check passed, exactly 3 episode files were saved, every one has status ok, every caller line is non-empty, no caller line
# holds `<end_call>` or `Plan:` / `Say:`. Prints counts only (no episode text). Exit 1: a check failed. 2: a guard refused. 3: score_run failed.
KIND="${1:-}"
OUT_ARG="${2:-}"
case "$KIND" in karen_s20d|karen_s20e) ;; *) echo "usage: $0 <karen_s20d|karen_s20e> [scratch folder]" >&2; exit 2;; esac
CALLER_PWD="$(pwd -P)"
REPO="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$REPO" || exit 1
PORT="$(uv run python -I -c 'import sys; sys.path.insert(0, "src"); from karen.llm import load_models; print(next(str(b["port"]) for b in load_models().values() if isinstance(b, dict) and b.get("score_kind") == sys.argv[1]))' "$KIND" 2>/dev/null)"
[ -n "$PORT" ] || { echo "no models.yaml block has score_kind $KIND" >&2; exit 2; }
curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "nothing healthy on port $PORT: start it with tools/serve.sh (this script starts no server)" >&2; exit 2; }
CHECK="$(uv run python -I tools/karen_pairs.py --adapter-check "$KIND" 2>&1)" || { echo "adapter check failed: $(printf '%s' "$CHECK" | tail -2 | tr '\n' ' ')" >&2; exit 2; }
if [ -z "$OUT_ARG" ]; then OUT_ARG="$(mktemp -d "${TMPDIR:-/tmp}/smoke-$KIND.XXXXXX")" || exit 2; fi
case "$OUT_ARG" in /*) ABS="$OUT_ARG";; *) ABS="$CALLER_PWD/$OUT_ARG";; esac
case "$ABS/" in "$REPO/runs/scored/"*) echo "refusing $ABS: it is inside runs/scored (scored episodes are run once)" >&2; exit 2;; esac
mkdir -p "$ABS" || exit 2
OUT="$(cd "$ABS" && pwd -P)"
[ -z "$(ls -A "$OUT")" ] || { echo "refusing $OUT: the folder is not empty" >&2; exit 2; }
echo "smoke test of $KIND: 3 episodes into $OUT ($(printf '%s' "$CHECK" | tail -1))"
keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python -u tools/score_run.py --caller "$KIND" --limit 3 --out "$OUT" --min-interval 2 --cap-credits 5
RC=$?
[ "$RC" = 0 ] || { echo "score_run ended with rc=$RC: no check" >&2; exit 3; }
uv run python -I - "$OUT" 3 <<'PY'
import json
import sys
from pathlib import Path

out, want = Path(sys.argv[1]), int(sys.argv[2])
files = sorted(p for p in out.glob("*.json") if not p.name.startswith("_"))
bad, lines, status = [], 0, {}
for n, path in enumerate(files, 1):
    rec = json.loads(path.read_text(encoding="utf-8"))
    status[rec.get("status")] = status.get(rec.get("status"), 0) + 1
    if rec.get("status") != "ok":
        bad.append(f"episode {n}: status {rec.get('status')} ({rec.get('error')})")
    for t in ((rec.get("episode") or {}).get("turns")) or []:
        if t.get("role") == "caller":
            lines += 1
            text = str(t.get("text", ""))
            if not text.strip():
                bad.append(f"episode {n}: an empty caller line")
            if "<end_call>" in text or "Plan:" in text or "Say:" in text:
                bad.append(f"episode {n}: a caller line sent to the agent holds a marker (<end_call>, Plan: or Say:)")
if len(files) != want:
    bad.append(f"{len(files)} episode file(s) saved, expected {want}")
if lines == 0:
    bad.append("no caller line was played: nothing was checked")
print(f"episodes {len(files)} {status}; caller lines {lines}; problems {len(bad)}")
for b in bad:
    print("PROBLEM: " + b)
print("SMOKE OK" if not bad else "SMOKE FAILED")
sys.exit(1 if bad else 0)
PY
