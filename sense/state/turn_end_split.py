"""The turn-end rows' splits: a transcript stays in one split, and each harness's test split holds at least `need`
replies that ask and `need` that report, so S3 can be shown on every harness (sense/AGENTS.md, coverage).

    python -m sense.state.turn_end_split <turn_end.jsonl>

A transcript holding a named case's row (S3.a) goes to test. The rest are taken in the order of their digest: test
first until it holds what it needs, then calibration until it holds 15 % of the harness's replies, then train.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from sense.core import splits
from sense.state.coverage import MIN
from sense.core.jsonl import read_jsonl
from sense.core.paths import DATASET, STATE_SPLITS
from sense.model.build import quick_tier_runs, transcript_unit
from sense.model.state_cases import approve_reply

CALIBRATION_SHARE = 0.15


def assign_splits(rows: list[dict[str, Any]], need: int = MIN["turn_ends_per_harness_and_answer"], record: Path | None = None,
                  dropped: Callable[[str], bool] = lambda source: False, entries: dict[str, set[str]] | None = None,
                  need_entries: int = MIN["entries_per_harness"]) -> list[dict[str, Any]]:
    """Each row with its transcript's split: the recorded one, or for a new transcript, test while that harness's
    test split is short of replies that ask or that report, then calibration, then train (core/splits.py). Rows
    the build leaves out (`dropped`, by their transcript) never count toward what test holds. A transcript's entries
    (`entries`, their texts by transcript unit) follow its split, so test also takes transcripts while it holds too
    few distinct entries of that harness."""
    entries = entries or {}
    entry_texts = lambda units: {t for u in units if not dropped(u) for t in entries.get(transcript_unit(u), ())}
    split_of: dict[str, str] = {}
    for harness in sorted({r["harness"] for r in rows}):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if r["harness"] == harness:
                groups[r["from"]].append(r)
        asks = lambda units: sum(r["asks"] for u in units if not dropped(u) for r in groups[u])
        reports = lambda units: sum(not r["asks"] for u in units if not dropped(u) for r in groups[u])
        wanted = lambda test, u: ((asks(test) < need and asks([u]) > 0) or (reports(test) < need and reports([u]) > 0)
                                  or (len(entry_texts(test)) < need_entries and bool(entry_texts([u]) - entry_texts(test))))
        named = {t for t, g in groups.items() if any(approve_reply(r) for r in g)}
        split_of |= splits.keep_or_assign(record, {t: len(g) for t, g in groups.items()}, wanted, CALIBRATION_SHARE,
                                          reason=f"turn_end {harness}: coverage first", first=named)
    return [{**r, "split": split_of[r["from"]]} for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    quick = quick_tier_runs()
    run = lambda source: (m := re.search(r"observe-(\d{8}T\d{6}Z)", source)) is not None and m.group(1) in quick
    entries: dict[str, set[str]] = defaultdict(set)
    for e in read_jsonl(DATASET / "labeled_conversation.jsonl"):
        if e["label_source"] != "contrastive_synthetic":
            entries[transcript_unit(e["scenario_id"])].add(e["entry_snippet"])
    out = assign_splits(rows, record=STATE_SPLITS / "turn_end.jsonl", dropped=run, entries=entries)
    args.labels.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    os.chmod(args.labels, 0o600)
    counts: dict[str, int] = defaultdict(int)
    for r in out:
        counts[f"{r['harness']} {r['split']} {'asks' if r['asks'] else 'reports'}"] += 1
    print(json.dumps(dict(sorted(counts.items())), indent=1))


if __name__ == "__main__":
    main()
