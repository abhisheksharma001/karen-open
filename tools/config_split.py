"""S-6 helpers for the held-out split, now living in src/karen/testset.py (S-7). This file only re-exports them so older callers keep working.

from config_split import heldout_ids, training_configs   (with tools/ on sys.path)
The list is configs/heldout_proposal.txt (confirmed in S-7, decision C-1). Docs: docs/test-set.md, docs/real-configs.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from karen.testset import PROPOSAL, heldout_ids, training_configs  # noqa: E402,F401
