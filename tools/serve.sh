#!/usr/bin/env bash
# One local llama-server per role. Usage: tools/serve.sh start|stop|status [agent|caller|mimesis|lora|lora2|<models.yaml block>]   (default: agent)
# agent reads the `agent:` block of configs/models.yaml, caller reads `caller_local:`, mimesis reads `caller_local_mimesis:` (S-8), lora reads
# `caller_lora:` (S-12: the caller's flags plus --lora), lora2 reads `caller_lora2:` (run 2); any other argument is the name of a block of its own (a new caller needs a block, not an
# edit of this script). A block with a `lora_gguf` key gets `--lora <that file>` on top of its `gguf` (adapter scale 1.0, the default). The path may
# come from the env var KAREN_LORA_GGUF instead; either way the file must exist and its sha256 must be the block's `lora_sha256` (a block with a `lora_gguf` and no `lora_sha256` is refused too), or start refuses.
# Each role has its own port and PID file, so all can run at once. Bound to 127.0.0.1 only (no auth).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1   # models.yaml paths are relative to the repository root
STATE="$ROOT/.serve"
ROLE="${2:-agent}"
CFG="$ROOT/configs/models.yaml"
case "$ROLE" in
  agent) BLOCK="agent" ;;
  caller) BLOCK="caller_local" ;;
  mimesis) BLOCK="caller_local_mimesis" ;;
  lora) BLOCK="caller_lora" ;;
  lora2) BLOCK="caller_lora2" ;;   # S-12 run 2: the second adapter, its own block and port
  # any other name is a block of models.yaml that has a gguf and a port (S-12: caller_local_karen), served on that block's port
  *) if [[ "$ROLE" =~ ^[a-z][a-z0-9_]*$ ]] && grep -q "^$ROLE:" "$CFG"; then BLOCK="$ROLE"; else echo "usage: $0 start|stop|status [agent|caller|mimesis|lora|lora2|<models.yaml block>]"; exit 2; fi ;;
esac
PIDFILE="$STATE/$ROLE.pid"
# value of a key inside the role's block of models.yaml (plain awk: no Python needed)
cfg() { awk -v b="$BLOCK:" -v k="$1" '/^[a-z]/ {in_block = ($1 == b)} in_block && $1 == k":" {print $2; exit}' "$CFG"; }
PORT="$(cfg port)"
GGUF="$(cfg gguf)"
CTX="$(cfg ctx)"
RFMT="$(cfg reasoning_format)"   # optional key: how llama-server reports <think> text (none = leave it in `content`)
LORA="$(cfg lora_gguf)"   # optional key (S-12): a LoRA adapter gguf to load on top of the block's gguf
[ -n "$LORA" ] && LORA="${KAREN_LORA_GGUF:-$LORA}"   # the env var moves the file, and only for a block that has an adapter (never adds --lora to the other roles)
LORA_SHA="$(cfg lora_sha256)"

# true only if the PID file names a live llama-server; a stale file (dead pid, or pid reused by another program) is deleted
alive() {
  [ -f "$PIDFILE" ] || return 1
  local pid; pid="$(cat "$PIDFILE")"
  if kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o comm= | grep -q llama-server; then return 0; fi
  rm -f "$PIDFILE"; return 1
}
health() { curl -s --max-time 3 "http://127.0.0.1:$PORT/health"; }

case "${1:-}" in
  start)
    if [ -n "$LORA" ]; then   # checked first, before anything is started
      [ -f "$LORA" ] || { echo "LoRA file not found: $LORA"; exit 1; }
      [ -n "$LORA_SHA" ] || { echo "block $BLOCK has lora_gguf but no lora_sha256: refusing (an adapter must be pinned by its sha256)"; exit 1; }
      GOT="$(shasum -a 256 "$LORA" | awk '{print $1}')"
      [ "$GOT" = "$LORA_SHA" ] || { echo "LoRA sha256 differs: file $GOT, models.yaml $LORA_SHA; refusing (a different adapter is a new block)"; exit 1; }
    fi
    if alive; then echo "already running (pid $(cat "$PIDFILE")); refusing to start a second server"; exit 1; fi
    if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then echo "port $PORT is in use; refusing"; exit 1; fi
    [ -f "$GGUF" ] || { echo "model file not found: $GGUF"; exit 1; }
    mkdir -p "$STATE"
    EXTRA=(); [ -n "$RFMT" ] && EXTRA=(--reasoning-format "$RFMT")
    [ -n "$LORA" ] && EXTRA+=(--lora "$LORA")
    nohup llama-server --host 127.0.0.1 --port "$PORT" -m "$GGUF" --jinja -c "$CTX" -ngl 999 -fa on -np 1 --log-disable ${EXTRA[@]+"${EXTRA[@]}"} \
      >"$STATE/$ROLE.out" 2>&1 &
    SPID=$!
    echo "$SPID" >"$PIDFILE"
    for _ in $(seq 1 120); do
      if ! kill -0 "$SPID" 2>/dev/null; then echo "server exited early; see $STATE/$ROLE.out"; rm -f "$PIDFILE"; exit 1; fi
      if health | grep -q '"ok"'; then
        echo "up on 127.0.0.1:$PORT (pid $(cat "$PIDFILE"))"
        [ -n "$LORA" ] && echo "lora-adapters: $(curl -s --max-time 3 "http://127.0.0.1:$PORT/lora-adapters" | cut -c1-200)"
        exit 0
      fi
      sleep 1
    done
    echo "no health answer within 120 s; stopping the server it started"
    kill "$SPID" 2>/dev/null; sleep 1; kill -9 "$SPID" 2>/dev/null
    rm -f "$PIDFILE"; exit 1
    ;;
  stop)
    if alive; then
      kill "$(cat "$PIDFILE")"
      for _ in $(seq 1 20); do alive || break; sleep 0.5; done
      alive && kill -9 "$(cat "$PIDFILE")"
    fi
    rm -f "$PIDFILE"; echo "stopped"
    ;;
  status)
    echo "port: $PORT"
    if alive; then echo "pid: $(cat "$PIDFILE")"; else echo "pid: none (not running)"; fi
    echo "health: $(health || true)"
    ;;
  *) echo "usage: $0 start|stop|status [agent|caller|mimesis|lora|lora2|<models.yaml block>]"; exit 2 ;;
esac
