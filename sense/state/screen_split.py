"""The screens' test split, filled first with what the coverage check needs (sense/AGENTS.md, coverage).

    python -m sense.state.screen_split [<labels-dir>]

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

from sense.state.coverage import MIN
from sense.model.state_cases import FRESH_SCENARIOS, harness_gaps, newest_version
from sense.state.screen_gold import hostlab_screens
from sense.core.jsonl import read_jsonl
from sense.core import splits
from sense.core.paths import STATE_LABELS, STATE_SPLITS
from sense.core.store import dataset_dir
from sense.model.multitask import scenario_split_bucket
from sense.core.normalize import decision_screen_text

NEED = {"screens": MIN["screens_per_harness"], "gap": MIN["gap_frames"], "fresh": MIN["fresh_launch_frames"]}


def screen_text(r: dict[str, Any]) -> str:
    return decision_screen_text(r["frame"])


def held_out_cells(rows: list[dict[str, Any]], gaps: dict[str, list[str]], need: dict[str, int] = NEED,
                   text: Callable[[dict[str, Any]], str] = screen_text, known: dict[str, str] | None = None) -> set[str]:
    """The new scenario cells moved to test. A cell in `known` (the store's record) keeps its split."""
    known = known or {}
    texts = {id(r): text(r) for r in rows}
    moved: set[str] = set()
    for harness in sorted({r["frame"]["harness"] for r in rows}):
        mine = [r for r in rows if r["frame"]["harness"] == harness]
        newest = newest_version(harness, [r["frame"]["host_version"] for r in mine])
        states = gaps.get(harness, [])
        split = lambda r: known.get(r["scenario_id"]) or ("test" if r["scenario_id"] in moved else scenario_split_bucket(r["scenario_id"]))

        def short() -> set[str]:
            seen = {texts[id(r)] for r in mine if split(r) == "train"}
            held = [r for r in mine if split(r) == "test" and texts[id(r)] not in seen]
            latest = [r for r in held if r["frame"]["host_version"] == newest]
            # Counted as coverage counts them: each text once.
            out = {"screens"} if len({texts[id(r)] for r in latest}) < need["screens"] else set()
            out |= {s for s in states if len({texts[id(r)] for r in latest if r["class_name"] == s}) < need["gap"]}
            fresh = {texts[id(r)] for r in held if r["frame"]["scenario"] in FRESH_SCENARIOS}
            return out | ({"fresh"} if len(fresh) < need["fresh"] else set())

        cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in mine:
            cells[r["scenario_id"]].append(r)
        for sid in sorted(cells, key=lambda s: hashlib.sha256(s.encode()).hexdigest()):
            wanted = short()
            if not wanted:
                break
            if sid in known or scenario_split_bucket(sid) == "test":
                continue
            group = cells[sid]
            on_newest = [r for r in group if r["frame"]["host_version"] == newest]
            seen = {texts[id(r)] for r in mine if split(r) in ("train", "test")}
            new = [r for r in group if texts[id(r)] not in seen]
            new_newest = [r for r in new if r["frame"]["host_version"] == newest]
            helps = ("screens" in wanted and new_newest) or any(r["class_name"] in wanted for r in new_newest) or (
                "fresh" in wanted and any(r["frame"]["scenario"] in FRESH_SCENARIOS for r in new))
            if helps:
                moved.add(sid)
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path, nargs="?", default=STATE_LABELS)
    args = parser.parse_args()
    rows = hostlab_screens(read_jsonl(dataset_dir(args.labels) / "labeled_surface.jsonl"))
    record = STATE_SPLITS / "screen.jsonl"
    known = splits.read(record)
    moved = held_out_cells(rows, harness_gaps(), known=known)
    new = {sid: "test" if sid in moved else scenario_split_bucket(sid) for sid in {r["scenario_id"] for r in rows} - set(known)}
    splits.append(record, new, reason="screen cells: hash bucket, or test while coverage is short")
    final = known | new
    overrides = {sid: s for sid, s in sorted(final.items()) if s != scenario_split_bucket(sid)}
    out = args.labels / "screen_split.jsonl"
    out.write_text("".join(json.dumps({"scenario_id": s, "split": split}) + "\n" for s, split in overrides.items()), encoding="utf-8")
    os.chmod(out, 0o600)
    print(json.dumps({"new_cells": len(new), "moved_to_test": len(moved), "overrides": len(overrides)}))

if __name__ == "__main__":
    main()
