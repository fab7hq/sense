"""Coverage before training (sense/AGENTS.md, Training step 0): the held-out rows every named behaviour of
plans/sense-harden/spec/cases.md needs, on every harness, and the training frames of every state a harness was
observed showing, counted without a model. It passes only when no count falls short of its minimum; a shortfall
is fixed with data, never with a lower minimum.

    python -m sense.d.coverage ~/.fab7/sense-private/labels
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sense.d.report import (FRESH_SCENARIOS, approve_reply, HARNESS_FILES, NONE_CASES, harness_gaps, held_out, lists_items, newest_version,
                            observed, plan_pick_rows)
from sense.core.encoder import ask_tokenizer
from sense.core.jsonl import read_jsonl
from sense.d.jobs import SURFACE_CLASSES
from sense.core.store import dataset_dir
from sense.d.multitask import FAMILIES, load_jobs, scenario_buckets, unseen_in_training
from sense.e.rules import CONVENTION_RULE_IDS, convention_rules

# Each minimum is the held-out rows one check needs; a new named behaviour or harness gets its minimum here.
MIN = {
    "train_frames_per_state": 10,      # observed training frames of each state a harness shows: a floor, not a guarantee;
                                       # a dialog was read from 7, a one-line change to a busy screen failed at 30
    "screens_per_harness": 50,         # S1: frames on each harness's newest observed version
    "gap_frames": 20,                  # S1.a: each state a harness file names a gap for, on the newest version
    "fresh_launch_frames": 1,          # S2: a fresh launch on each harness
    "entries_per_harness": 20,         # transcript entries on each harness
    "turn_ends_per_harness_and_answer": 5,  # S3: replies that ask, and replies that report, on each harness
    "approve_replies": 1,              # S3.a: Antigravity's plan reply ending "approve to proceed"
    "asks_per_route": 20,              # S4: Asks labelled with each route
    "listed_goal_asks": 10,            # S4.a: goal Asks that list items
    "convention_asks": 10,             # S5.a: Asks whose labels tick each convention rule
    "plan_asks_per_case": 10,          # S6: Asks of each case kind
    "big_workspace_none_asks": 10,     # S6.a: Asks of the "none" kinds in a workspace of 20+ plans
}
ROUTES = ("direct", "plan", "goal", "review")
PLAN_CASES = ("names_plan", "continues", "new_plan", "shares_words", "unrelated")


def check(name: str, have: int, need: int) -> dict[str, Any]:
    return {"name": name, "have": have, "need": need}


def checks(screens: list[dict[str, Any]], train_screens: list[dict[str, Any]], entries: list[dict[str, Any]], asks: list[dict[str, Any]],
           turn_ends: list[dict[str, Any]], plan_asks: list[dict[str, Any]], harnesses: list[str], gaps: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Every count the named behaviours and the per-harness jobs need, with its minimum."""
    out = []
    for h in harnesses:
        trained = Counter(s["truth"] for s in train_screens if s["harness"] == h and observed(h, s["version"]))
        shown = {s["truth"] for s in screens + train_screens if s["harness"] == h and observed(h, s["version"])}
        out += [check(f"training frames: {h} {t}", trained[t], MIN["train_frames_per_state"]) for t in sorted(shown)]
        mine = [s for s in screens if s["harness"] == h]
        newest = newest_version(h, [s["version"] for s in mine])
        latest = [s for s in mine if s["version"] == newest]
        out.append(check(f"S1 screens: {h} {newest}", len(latest), MIN["screens_per_harness"]))
        for state in gaps.get(h, []):
            out.append(check(f"S1.a {h} {newest} {state}", sum(s["truth"] == state for s in latest), MIN["gap_frames"]))
        out.append(check(f"S2 fresh launch: {h}", sum(s["scenario"] in FRESH_SCENARIOS for s in mine), MIN["fresh_launch_frames"]))
        out.append(check(f"entries: {h}", sum(e["harness"] == h for e in entries), MIN["entries_per_harness"]))
        for answer, said in ((True, "asks"), (False, "reports")):
            have = sum(t["harness"] == h and t["asks"] is answer for t in turn_ends)
            out.append(check(f"S3 turn ends: {h} {said}", have, MIN["turn_ends_per_harness_and_answer"]))
    approve = sum(approve_reply(t) for t in turn_ends)
    out.append(check("S3.a antigravity approve to proceed", approve, MIN["approve_replies"]))
    routes = Counter(a["route"] for a in asks)
    out += [check(f"S4 route: {r}", routes[r], MIN["asks_per_route"]) for r in ROUTES]
    out.append(check("S4.a goal Asks listing items", sum(a["route"] == "goal" and lists_items(a["text"]) for a in asks), MIN["listed_goal_asks"]))
    ticked = Counter(r for a in asks for r in convention_rules(a["task"], a["effects"]))
    out += [check(f"S5.a {r}", ticked[r], MIN["convention_asks"]) for r in sorted(CONVENTION_RULE_IDS)]
    cases = Counter(a["case"] for a in plan_asks)
    out += [check(f"S6 case: {c}", cases[c], MIN["plan_asks_per_case"]) for c in PLAN_CASES]
    big = sum(a["case"] in NONE_CASES and len(a["plans"]) >= 20 for a in plan_asks)
    out.append(check("S6.a none kinds in a 20+ plan workspace", big, MIN["big_workspace_none_asks"]))
    return out


def shortfalls(counted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c for c in counted if c["have"] < c["need"]]


def held_out_rows(labels: Path) -> dict[str, Any]:
    """The test split as the report scores it: the same loaders, less the texts training also has; no model."""
    tokenizer = ask_tokenizer()
    train = load_jobs(labels, FAMILIES["all"], "train", tokenizer)
    test, _ = unseen_in_training(load_jobs(labels, FAMILIES["all"], "test", tokenizer), train)
    entries = read_jsonl(dataset_dir(labels) / "labeled_conversation.jsonl")
    bucket_of = scenario_buckets(labels)
    return {
        "screens": [{**e["meta"], "truth": SURFACE_CLASSES[e["answer"]]} for e in test["surface"]],
        "train_screens": [{**e["meta"], "truth": SURFACE_CLASSES[e["answer"]]} for e in train["surface"]],
        "entries": [e for e in entries if bucket_of(e["scenario_id"]) == "test"],
        "asks": test["ask"],
        "turn_ends": held_out(labels, "turn_end"),
        "plan_asks": plan_pick_rows(held_out(labels, "plan")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    harnesses = sorted(p.stem for p in HARNESS_FILES.glob("*.toml"))
    counted = checks(**held_out_rows(args.labels), harnesses=harnesses, gaps=harness_gaps())
    short = shortfalls(counted)
    print(json.dumps({"checks": len(counted), "short": short}, indent=2))
    sys.exit(1 if short else 0)


if __name__ == "__main__":
    main()
