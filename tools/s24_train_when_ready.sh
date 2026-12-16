#!/usr/bin/env bash
# S-24 Karen H, after the S-24 generator has exited: build the S-24 rows, exclude (b1) episodes (Amendment 2), run the gates, mix with S-23's rows, train on Adaption
# (AutoScientist, Qwen/Qwen3.5-9B, max_iterations 3), download, convert to a GGUF LoRA and pin it in configs/models.yaml (block caller_lora_s24h). Counts and ids only.
# Copy of tools/s23_train_when_ready.sh with S-24's paths. Owner go 2026-12-16 06:33 IST: training spend up to 30 credits (watch --max-drop 30). Never pushes or publishes.
#   bash tools/s24_train_when_ready.sh --check     (no network, starts nothing)
#   bash tools/s24_train_when_ready.sh             (refuses to start while a `s24_open_data.py play` process is alive)
set -euo pipefail
BASE="$HOME/hackathons/adaption-challenge"
ROOT="$BASE/karen-s24"
DATA="$BASE/train-data/s24"
WORK="$BASE/karen-train-s24"
ADAPTERS="$BASE/karen-adapter"
DOC="$ROOT/docs/training-s24.md"
NAME="karen-h-open-random-agents"
KEY="s24-h-open-random-2026-12-16"
F_CONFIG="$ADAPTERS/6523c8c6-a49c-45b8-8101-eec1408523b4/config.json"
CONVERT="$HOME/src/karen-lora/convert_and_check.sh"
EXCL="$ROOT/docs/s24-excluded-episodes.txt"
cd "$ROOT"

pin_ok() { grep -q '^MODEL = "Qwen/Qwen3.5-9B"' tools/train_adaption.py && grep -q 'model=MODEL,' tools/train_adaption.py; }

if [ "${1:-}" = "--check" ]; then
  pin_ok && echo "MODEL_PINNED Qwen/Qwen3.5-9B" || { echo "STOP: pin missing"; exit 1; }
  for f in tools/s24_open_data.py tools/s24_clean_check.py tools/s24_b1_exclude.py tools/train_adaption.py tools/s23_pin_adapter.py "$CONVERT" "$F_CONFIG"; do
    [ -f "$f" ] || { echo "STOP: missing $f"; exit 1; }
  done
  grep -q '^caller_lora_s24h:' configs/models.yaml || { echo "STOP: no caller_lora_s24h block"; exit 1; }
  [ -f "$BASE/train-data/s23/rows_mix.jsonl" ] || { echo "STOP: S-23 rows missing"; exit 1; }
  [ -f "$HOME/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf" ] || { echo "STOP: base gguf missing"; exit 1; }
  echo "CHECK_OK"
  exit 0
fi

if pgrep -f "s24_open_data.py play" >/dev/null; then echo "STOP: the S-24 generator is still running"; exit 1; fi
mkdir -p "$DATA" "$WORK"
[ -f "$DOC" ] || printf '# S-24 training log (Karen H)\n\nAppended by tools/train_adaption.py and tools/s24_train_when_ready.sh.\n\n' > "$DOC"

uv run python tools/s24_open_data.py build --out "$DATA" > /dev/null || { echo "STOP: first build failed or leaked"; exit 1; }
uv run python tools/s24_b1_exclude.py --rows "$DATA" > "$EXCL"
echo "B1_EXCLUDED $(grep -vc '^#' "$EXCL" || true) episodes"
uv run python tools/s24_open_data.py build --out "$DATA" --exclude "$EXCL" || { echo "STOP: build with exclusions failed or leaked (no training)"; exit 1; }
echo "BUILD_OK"
uv run python tools/s24_clean_check.py --rows "$DATA" || { echo "STOP: Sonnet-free gate failed (no training)"; exit 1; }
echo "GATE_OK"
uv run python tools/s24_open_data.py hintcheck --rows "$DATA" || { echo "STOP: a caller line repeats a strategy note (no training)"; exit 1; }
echo "HINTCHECK_OK"
uv run python tools/s24_open_data.py mix --rows "$DATA"
python3 - "$DATA/rows_h.jsonl" <<'PY'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = {"teacher_glm52", "teacher_qwen397b", "teacher_qwen27b", "teacher_glm52h", "teacher_dsv41"}
c = collections.Counter(r["source"] for r in rows)
if set(c) - ok or len(rows) < 1000:
    raise SystemExit(f"STOP: sources {dict(c)} rows {len(rows)}")
print(f"READY_OK rows {len(rows)} {dict(c)}")
PY
pin_ok || { echo "STOP: pin missing (no training)"; exit 1; }

ROWS_SHA=$(shasum -a 256 "$DATA/rows_h.jsonl" | awk '{print $1}')
if [ -f "$DATA/build/manifest.json" ]; then
  BUILT_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["built_from"]["sha256"])' "$DATA/build/manifest.json")
  [ "$BUILT_SHA" = "$ROWS_SHA" ] || { echo "STOP: $DATA/build was made from other rows (move it away to rebuild)"; exit 1; }
  echo "TRAIN_BUILD_REUSED"
else
  uv run python tools/train_adaption.py build --work "$WORK" --doc "$DOC" --rows "$DATA/rows_h.jsonl" --out "$DATA/build"
  echo "BUILT"
fi

DS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("dataset_id") or "")' "$DATA/build/manifest.json")
if [ -z "$DS" ]; then
  keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py upload --work "$WORK" --doc "$DOC" --file "$DATA/build/train.jsonl" --name "$NAME"
  DS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_id"])' "$DATA/build/manifest.json")
fi
echo "DATASET $DS"

last_run() { python3 - "$WORK/run-log.jsonl" "$DS" <<'PY'
import json, sys
from pathlib import Path
p, ds = Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
runs = [r for r in rows if r.get("event") == "launch" and r.get("dataset_id") == ds]
if runs and (runs[-1].get("model") != "Qwen/Qwen3.5-9B" or runs[-1].get("max_iterations") != 3):
    raise SystemExit("STOP: launched run is not Qwen/Qwen3.5-9B / 3 iterations")
print(runs[-1]["run_id"] if runs else "")
PY
}
RUN=$(last_run)
if [ -z "$RUN" ]; then
  keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py balance --work "$WORK" --doc "$DOC"
  keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py launch --work "$WORK" --doc "$DOC" \
    --dataset "$DS" --manifest "$DATA/build/manifest.json" --idempotency-key "$KEY" --max-iterations 3
  echo "LAUNCHED"
  RUN=$(last_run)
else
  echo "LAUNCH_REUSED"
fi
echo "RUN $RUN"

keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py watch --work "$WORK" --doc "$DOC" --run "$RUN" --max-drop 30
echo "TRAIN_DONE"

AD="$ADAPTERS/$RUN"
[ -f "$AD/adapter_model.safetensors" ] || keyprompt run ADAPTION_API_KEY -- env -u ANTHROPIC_API_KEY uv run python tools/train_adaption.py download --work "$WORK" --doc "$DOC" --run "$RUN"
echo "DOWNLOADED $AD"
python3 - "$AD/adapter_config.json" "$ADAPTERS/6523c8c6-a49c-45b8-8101-eec1408523b4/adapter_config.json" <<'PY'
import json, sys
g, f = (json.load(open(p)).get("base_model_name_or_path") for p in sys.argv[1:3])
if g != f:
    raise SystemExit(f"STOP: base model {g!r} is not Karen F's {f!r}")
print(f"BASE_MODEL_SAME {g}")
PY
[ -f "$AD/config.json" ] || cp "$F_CONFIG" "$AD/config.json"
bash "$CONVERT" "$AD" "$AD/karen-lora-f16.gguf" --no-serve
echo "GGUF_OK"
echo "- $(date -u +%Y-%m-%dT%H:%M:%S+00:00) gguf: karen-lora-f16.gguf sha256 $(shasum -a 256 "$AD/karen-lora-f16.gguf" | awk '{print $1}'), $(stat -f %z "$AD/karen-lora-f16.gguf") bytes" >> "$DOC"
uv run python -c "import sys; sys.path.insert(0,'tools'); import s23_pin_adapter as p; from pathlib import Path; print('PINNED caller_lora_s24h', p.pin(p.MODELS, '$RUN', Path('$AD/karen-lora-f16.gguf'), block='caller_lora_s24h'))"
echo "DONE: next tools/serve.sh start caller_lora_s24h, then tools/supervise_score.sh karen_s24h"
