#!/usr/bin/env bash
# S-12: supervise one scoring run, the way S-8 Phase 2 did. Usage: tools/supervise_score.sh <caller kind>   (e.g. karen_run2)
# Runs tools/score_run.py --resume (--min-interval 2, cap 5 credits) over and over: after an early stop (5 infrastructure errors in a row, a 429 streak,
# a dead network) it pauses 5 minutes (then longer) and resumes; ok and final-error episodes are never played again. It stops by itself on the spend
# cap (exit 3), after MAXRUNS runs (exit 4), or when a run plays nothing because every spec is saved (exit 0). The key comes from keyprompt per run.
# Guards: an empty kind is refused (exit 2); one supervisor per kind (a lock folder runs/scored/<kind>.lock with its pid; a second one exits 4, a stale lock
# of a dead supervisor is replaced); before EVERY pass, tools/karen_pairs.py --adapter-check <kind> must say that the llama-server of that kind has exactly
# its LoRA loaded at scale 1.0 (a kind with no adapter passes), else the supervisor stops (exit 5) and a person looks.
# Output: runs/scored/<kind>.log (score_run's own lines) and runs/scored/<kind>.supervisor.log (one line per run). Start it detached:
#   nohup tools/supervise_score.sh karen_run2 >/dev/null 2>&1 &
# SUPERVISE_TEST_SCORE_CMD / SUPERVISE_TEST_CHECK_CMD / SUPERVISE_TEST_PAUSE replace the score_run command, the adapter check and the first pause (tests only).
KIND="${1:-}"
[ -n "$KIND" ] || { echo "usage: $0 <caller kind>   (a models.yaml score_kind, e.g. karen_run2)" >&2; exit 2; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$REPO/runs/scored/$KIND.log"
SUP="$REPO/runs/scored/$KIND.supervisor.log"
LOCK="$REPO/runs/scored/$KIND.lock"
MAXRUNS=60
PAUSE="${SUPERVISE_TEST_PAUSE:-300}"
cd "$REPO" || exit 1
mkdir -p runs/scored
if ! mkdir "$LOCK" 2>/dev/null; then
  HOLDER="$(cat "$LOCK/pid" 2>/dev/null)"
  if [ -n "$HOLDER" ] && kill -0 "$HOLDER" 2>/dev/null && ps -p "$HOLDER" -o command= | grep -q "supervise_score"; then
    echo "a supervisor for $KIND is already running (pid $HOLDER, lock $LOCK): refusing to start a second one" >&2
    exit 4
  fi
  rm -rf "$LOCK"   # the holder is gone (a killed supervisor leaves its lock): take it over
  mkdir "$LOCK" 2>/dev/null || { echo "could not take the lock $LOCK" >&2; exit 4; }
fi
echo "$$" >"$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT
for i in $(seq 1 $MAXRUNS); do
  if [ -n "${SUPERVISE_TEST_CHECK_CMD:-}" ]; then CHECK="$(bash -c "$SUPERVISE_TEST_CHECK_CMD" 2>&1)"; CRC=$?
  else CHECK="$(uv run python -I tools/karen_pairs.py --adapter-check "$KIND" 2>&1)"; CRC=$?; fi
  if [ "$CRC" != 0 ]; then
    echo "$(date '+%F %T %Z') ADAPTER CHECK FAILED before run $i of $KIND (rc=$CRC): $(printf '%s' "$CHECK" | tail -3 | tr '\n' ' '): stopping, a person looks" >>"$SUP"
    exit 5
  fi
  echo "$(date '+%F %T %Z') run $i of $KIND starting ($(printf '%s' "$CHECK" | tail -1))" >>"$SUP"
  START=$(wc -l <"$LOG" 2>/dev/null || echo 0)
  if [ -n "${SUPERVISE_TEST_SCORE_CMD:-}" ]; then bash -c "$SUPERVISE_TEST_SCORE_CMD" >>"$LOG" 2>&1
  else keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python -u tools/score_run.py --caller "$KIND" --resume --min-interval 2 --cap-credits 5 >>"$LOG" 2>&1; fi
  RC=$?
  NEW="$(tail -n +"$((START+1))" "$LOG")"
  SUMMARY="$(printf '%s\n' "$NEW" | grep -E '^played [0-9]+, skipped' | tail -1)"
  echo "$(date '+%F %T %Z') run $i of $KIND ended rc=$RC: $SUMMARY" >>"$SUP"
  if printf '%s\n' "$NEW" | grep -q "hosted spend cap reached"; then echo "CAP REACHED: stopping, coordinator decides" >>"$SUP"; exit 3; fi
  if [ "$RC" = 0 ] && printf '%s\n' "$SUMMARY" | grep -q '^played 0,'; then echo "NOTHING LEFT TO PLAY: done" >>"$SUP"; exit 0; fi
  if [ "$RC" != 0 ] && [ -z "$SUMMARY" ]; then echo "run crashed before it summarised (rc=$RC): pausing" >>"$SUP"; fi
  sleep "$PAUSE"
  PAUSE=$(( PAUSE < 900 ? PAUSE + 150 : 900 ))
done
echo "MAXRUNS reached: stopping" >>"$SUP"
exit 4
