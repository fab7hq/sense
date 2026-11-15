"""Where this machine's local assets live: the data, checkpoints and exports, kept out of the repository."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
CHECKPOINTS = ROOT / "checkpoints"
DIST = ROOT / "dist"

# Screens and transcript entries labelled for the decision model.
DECISION_DATASET = DATASET
DECISION_BASE = CHECKPOINTS / "decision_base"
ASK_TOKENIZER = CHECKPOINTS / "ask_tokenizer.json"
