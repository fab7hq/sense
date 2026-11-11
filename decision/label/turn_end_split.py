"""The turn-end rows' splits: a transcript stays in one split, and each harness's test split holds at least `need`
replies that ask and `need` that report, so S3 can be shown on every harness (sense/AGENTS.md, coverage).

    python -m decision.label.turn_end_split <turn_end.jsonl>

A transcript holding a named case's row (S3.a) goes to test. The rest are taken in the order of their digest: test
first until it holds what it needs, then calibration until it holds 15 % of the harness's replies, then train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from decision.eval.coverage import MIN
from decision.eval.report import approve_reply

CALIBRATION_SHARE = 0.15


def assign_splits(rows: list[dict[str, Any]], need: int = MIN["turn_ends_per_harness_and_answer"]) -> list[dict[str, Any]]:
    split_of: dict[str, str] = {}
    for harness in sorted({r["harness"] for r in rows}):
        mine = [r for r in rows if r["harness"] == harness]
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in mine:
            groups[r["from"]].append(r)
        asks = reports = calibration = 0
        named_first = lambda t: (not any(approve_reply(r) for r in groups[t]), hashlib.sha256(t.encode()).hexdigest())
        for transcript in sorted(groups, key=named_first):
            group = groups[transcript]
            g_asks = sum(r["asks"] for r in group)
            if any(approve_reply(r) for r in group) or (asks < need and g_asks) or (reports < need and len(group) > g_asks):
                split_of[transcript], asks, reports = "test", asks + g_asks, reports + len(group) - g_asks
            elif calibration < CALIBRATION_SHARE * len(mine):
                split_of[transcript], calibration = "calibration", calibration + len(group)
            else:
                split_of[transcript] = "train"
    return [{**r, "split": split_of[r["from"]]} for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = assign_splits(rows)
    args.labels.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    os.chmod(args.labels, 0o600)
    counts: dict[str, int] = defaultdict(int)
    for r in out:
        counts[f"{r['harness']} {r['split']} {'asks' if r['asks'] else 'reports'}"] += 1
    print(json.dumps(dict(sorted(counts.items())), indent=1))


if __name__ == "__main__":
    main()
