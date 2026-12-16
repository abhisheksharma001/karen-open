"""S-24: S-23's Sonnet-free gate (tools/s23_clean_check.py, unchanged code) pointed at S-24's two open teachers, rows and episodes. Counts only, no text printed.

  uv run python tools/s24_clean_check.py        (rows: train-data/s24, episodes: runs/episodes/s24, Sonnet episodes: runs-keep/s9/sonnet)

Also widens the closed-model name check to OpenAI / Codex / Gemini names (S-24: no closed model of any vendor writes a training line).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import s23_clean_check as base  # noqa: E402

base.OPEN_MODELS = {"glm-5.2", "deepseek-v4.1-flash-1017"}
base.TEACHER_MODEL = {"glm52h": "glm-5.2", "dsv41": "deepseek-v4.1-flash-1017"}
base.CLAUDE_LIKE = re.compile(r"claude|anthropic|sonnet|haiku|opus|fable|gpt|openai|codex|gemini", re.I)

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--rows" not in argv:
        argv += ["--rows", str(base.ROOT / "train-data" / "s24")]
    if "--episodes" not in argv:
        argv += ["--episodes", str(REPO / "runs" / "episodes" / "s24")]
    sys.argv = [sys.argv[0], *argv]
    sys.exit(base.main())
