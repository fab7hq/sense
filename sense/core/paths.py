"""Where Sense's data lives: `.trained-data/` beside the code, git-ignored and owner-only (spec/data.md §4).
`SENSE_DATA` points elsewhere, as the tests and the pod do."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SENSE_DATA", ROOT.parent / ".trained-data"))

BASE = DATA / "base"
DECISION_BASE = BASE / "decision_base"
ASK_TOKENIZER = BASE / "ask_tokenizer.json"

STATE = DATA / "state"
DATASET = STATE / "dataset"            # screens and transcript entries, labelled
DECISION_DATASET = DATASET
STATE_LABELS = STATE / "labels"        # turn ends and the screens' review decisions
STATE_GOLD = STATE / "gold"            # screen texts, readers' answers, triage
STATE_SPLITS = STATE / "splits"

ASK = DATA / "ask"
ASK_LABELS = ASK / "labels"
ASK_TEACH = ASK / "teach"              # the teachers' calls, readings and judgements
ASK_SPLITS = ASK / "splits"

SNAPSHOTS = DATA / "snapshots"
RUNS = DATA / "runs"
BUNDLES = DATA / "bundles"
