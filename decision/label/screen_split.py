"""The screens' test split, filled first with what the coverage check needs (sense/AGENTS.md, coverage).

    python -m decision.label.screen_split [<labels-dir>]

A scenario cell (`harness:scenario:run:geometry`) stays whole. Each cell takes its hash split, as before; then, per
harness, cells move to test in the order of their digest while its test split is short of: screens on the newest
version, frames of each state its harness file names a gap for on that version, or a fresh launch. A held-out
screen counts only when training has no screen with the same text, as the report reads it.

The cells moved are written to `<labels-dir>/screen_split.jsonl`, which training reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from decision.eval.coverage import MIN
from decision.eval.report import FRESH_SCENARIOS, harness_gaps, newest_version
from decision.label.screen_gold import hostlab_screens
from decision.train.asks import read_jsonl
from decision.train.multitask import DECISION_DATASET, scenario_split_bucket
from decision.train.normalize import decision_screen_text

NEED = {"screens": MIN["screens_per_harness"], "gap": MIN["gap_frames"], "fresh": MIN["fresh_launch_frames"]}


def screen_text(r: dict[str, Any]) -> str:
    return decision_screen_text(r["frame"])


def held_out_cells(rows: list[dict[str, Any]], gaps: dict[str, list[str]], need: dict[str, int] = NEED,
                   text: Callable[[dict[str, Any]], str] = screen_text) -> set[str]:
    """The scenario cells moved to test."""
    texts = {id(r): text(r) for r in rows}
    moved: set[str] = set()
    for harness in sorted({r["frame"]["harness"] for r in rows}):
        mine = [r for r in rows if r["frame"]["harness"] == harness]
        newest = newest_version(harness, [r["frame"]["host_version"] for r in mine])
        states = gaps.get(harness, [])
        split = lambda r: "test" if r["scenario_id"] in moved else scenario_split_bucket(r["scenario_id"])

        def short() -> set[str]:
            seen = {texts[id(r)] for r in mine if split(r) == "train"}
            held = [r for r in mine if split(r) == "test" and texts[id(r)] not in seen]
            latest = [r for r in held if r["frame"]["host_version"] == newest]
            out = {"screens"} if len(latest) < need["screens"] else set()
            out |= {s for s in states if sum(r["class_name"] == s for r in latest) < need["gap"]}
            return out | ({"fresh"} if sum(r["frame"]["scenario"] in FRESH_SCENARIOS for r in held) < need["fresh"] else set())

        cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in mine:
            cells[r["scenario_id"]].append(r)
        for sid in sorted(cells, key=lambda s: hashlib.sha256(s.encode()).hexdigest()):
            wanted = short()
            if not wanted:
                break
            if scenario_split_bucket(sid) == "test":
                continue
            group = cells[sid]
            on_newest = [r for r in group if r["frame"]["host_version"] == newest]
            helps = ("screens" in wanted and on_newest) or any(r["class_name"] in wanted for r in on_newest) or (
                "fresh" in wanted and any(r["frame"]["scenario"] in FRESH_SCENARIOS for r in group))
            if helps:
                moved.add(sid)
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path, nargs="?", default=Path.home() / ".fab7/sense-private/labels")
    args = parser.parse_args()
    rows = hostlab_screens(read_jsonl(DECISION_DATASET / "labeled_surface.jsonl"))
    moved = sorted(held_out_cells(rows, harness_gaps()))
    out = args.labels / "screen_split.jsonl"
    out.write_text("".join(json.dumps({"scenario_id": s, "split": "test"}) + "\n" for s in moved), encoding="utf-8")
    os.chmod(out, 0o600)
    print(json.dumps({"moved_to_test": len(moved), "by_harness": {h: sum(s.startswith(f"{h}:") for s in moved) for h in sorted({s.split(":")[0] for s in moved})}}))


if __name__ == "__main__":
    main()
