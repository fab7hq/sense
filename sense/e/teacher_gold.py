"""sense-e's gold set from the teachers' readings (the owner, 2026-11-13): models differ, so where every reading
agrees the label stands, and the harness judges each item they split on, picking what fits the labelling
convention (`inputs/e/label.md`). Judgements are an append-only log with reasons.

    python -m sense.e.teacher_gold packets written|chosen <out.jsonl>   the Asks with split items not judged yet
    python -m sense.e.teacher_gold build written|chosen                 gold Asks and rule rows, split, into the labels folder
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sense.core import splits
from sense.core.jsonl import read_jsonl
from sense.e.asks import derive_result
from sense.e.teach import INPUTS, PRIVATE, TEACHERS, readings_path, teacher_rules

JUDGED = PRIVATE / "judged.jsonl"
LABELS = Path.home() / ".fab7" / "sense-private" / "labels"
SPLITS = Path.home() / ".fab7" / "sense-private" / "splits" / "e" / "teacher_asks.jsonl"
ROUNDS = (1, 2, 3)
# Each source of Asks: where its words are, where its gold goes, and its rows' `source`. A written Ask gets its split
# here; the owner's chosen-route Asks keep the split they already have.
SOURCES = {
    "written": {"asks": INPUTS / "asks.jsonl", "out": ("teacher_ask.jsonl", "teacher_rule.jsonl"), "source": "teachers"},
    "chosen": {"asks": LABELS / "chosen_ask.jsonl", "out": ("teacher_chosen_ask.jsonl", "teacher_chosen_rule.jsonl"), "source": "owner"},
}
TEST_SHARE, CALIBRATION_SHARE = 0.25, 0.15


def packet(readings: list[dict[str, Any]], rule_ids: list[str]) -> dict[str, Any]:
    """What every reading agrees on, and each item they split on with what each said (rules: how many ticked it)."""
    agreed: dict[str, Any] = {"rules": {}}
    split: dict[str, Any] = {}
    for field in ("route", "task", "effects"):
        values = [r[field] if field == "route" else sorted(r[field]) for r in readings]
        if all(v == values[0] for v in values):
            agreed[field] = values[0]
        else:
            split[field] = values
    for rule in rule_ids:
        ticks = sum(rule in r["rules"] for r in readings)
        if ticks in (0, len(readings)):
            agreed["rules"][rule] = ticks > 0
        else:
            split.setdefault("rules", {})[rule] = ticks
    return {"agreed": agreed, "split": split}


def gold_rows(ask: dict[str, Any], readings: list[dict[str, Any]], judged: dict[str, Any], rule_ids: list[str],
              split: str, source: str = "teachers") -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """The Ask's gold row and its rule rows, or None while an item it split on is not judged yet. A judgement wins
    over what the readings agree on, so the judge can hold agreed labels to a later ruling."""
    p = packet(readings, rule_ids)
    labels = dict(p["agreed"])
    for field in ("route", "task", "effects"):
        if field in judged:
            labels[field] = judged[field]
        elif field in p["split"]:
            return None
    rules = dict(labels.pop("rules"))
    for rule in rule_ids:
        if f"rule:{rule}" in judged:
            rules[rule] = bool(judged[f"rule:{rule}"])
        elif rule in p["split"].get("rules", {}):
            return None
    ambiguous = judged.get("route_ambiguous", sum(r["route_ambiguous"] for r in readings) * 2 > len(readings))
    row = {"kind": "ask", "id": ask["id"], "text": ask["text"], "task": sorted(labels["task"]),
           "result": derive_result(labels["route"], set(labels["task"]), set(labels["effects"])), "effects": sorted(labels["effects"]),
           "route": labels["route"], "route_ambiguous": bool(ambiguous), "source": source, "labelled_by": "teachers", "split": split}
    return row, [{"kind": "rule", "id": f"r_{ask['id']}_{rule}", "ask": ask["id"], "rule": rule, "relevant": rules[rule],
                  "source": source, "labelled_by": "teachers", "split": split} for rule in rule_ids]


def all_readings(ask_ids: set[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Each Ask's readings, for the Asks every teacher has read."""
    by_ask: dict[str, list[dict[str, Any]]] = {}
    for teacher in TEACHERS:
        for n in ROUNDS:
            if readings_path(teacher, n).exists():
                for r in read_jsonl(readings_path(teacher, n)):
                    if ask_ids is None or r["ask"] in ask_ids:
                        by_ask.setdefault(r["ask"], []).append(r)
    return {a: rs for a, rs in by_ask.items() if {r["teacher"].split(":")[0] for r in rs} == set(TEACHERS)}


def judged_items() -> dict[str, dict[str, Any]]:
    """Each Ask's latest judgement per item."""
    out: dict[str, dict[str, Any]] = {}
    for d in read_jsonl(JUDGED) if JUDGED.exists() else []:
        out.setdefault(d["ask"], {})[d["item"]] = d["value"]
    return out


def write_packets(source: str, out: Path) -> int:
    """The Asks with an item the readings split on that is not judged yet."""
    asks = {a["id"]: a for a in read_jsonl(SOURCES[source]["asks"])}
    judged = judged_items()
    rows = []
    for ask_id, readings in sorted(all_readings(set(asks)).items()):
        rules = teacher_rules(domain=asks[ask_id].get("domain"))
        if gold_rows(asks[ask_id], readings, judged.get(ask_id, {}), sorted(rules), "train") is not None:
            continue
        p = packet(readings, sorted(rules))
        if p["split"]:
            if "rules" in p["split"]:
                p["split"]["rules"] = {r: {"ticked_by": n, "of": len(readings), "label": rules[r]["label"], "when": rules[r]["when"],
                                           "rule": rules[r]["text"]} for r, n in p["split"]["rules"].items()}
            rows.append({"ask": ask_id, "text": asks[ask_id]["text"], "agreed": p["agreed"] | {"rules": sorted(k for k, v in p["agreed"]["rules"].items() if v)},
                         "split": p["split"]})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def build(source: str) -> dict[str, int]:
    spec = SOURCES[source]
    asks = {a["id"]: a for a in read_jsonl(spec["asks"])}
    rule_ids = {a: sorted(teacher_rules(domain=asks[a].get("domain"))) for a in asks}
    readings, judged = all_readings(set(asks)), judged_items()
    ready = {a: rs for a, rs in readings.items() if gold_rows(asks[a], rs, judged.get(a, {}), rule_ids[a], "train") is not None}
    if source == "written":
        n = len(ready)
        assigned = splits.keep_or_assign(SPLITS, {a: 1 for a in ready}, lambda test, _: len(test) < TEST_SHARE * n, CALIBRATION_SHARE,
                                         "teacher Asks: test first to its share, then calibration, then train")
    else:
        assigned = {a: asks[a]["split"] for a in ready}
    ask_rows, rule_rows = [], []
    for a, rs in sorted(ready.items()):
        row, rules = gold_rows(asks[a], rs, judged.get(a, {}), rule_ids[a], assigned[a], spec["source"])
        ask_rows.append(row)
        rule_rows += rules
    for name, rows in zip(spec["out"], (ask_rows, rule_rows)):
        (LABELS / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (LABELS / name).chmod(0o600)
    return {"asks": len(ask_rows), "rules": len(rule_rows), "read_by_every_teacher": len(readings), "waiting_for_the_judge": len(readings) - len(ready),
            **{s: sum(r["split"] == s for r in ask_rows) for s in ("train", "calibration", "test")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("packets")
    pk.add_argument("source", choices=SOURCES)
    pk.add_argument("out", type=Path)
    sub.add_parser("build").add_argument("source", choices=SOURCES)
    args = parser.parse_args()
    print(json.dumps({"packets": write_packets(args.source, args.out)} if args.cmd == "packets" else build(args.source)))


if __name__ == "__main__":
    main()

