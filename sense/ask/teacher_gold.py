"""The Ask's gold set from the teachers' readings (the owner, 2026-11-13): models differ, so where every reading
agrees the label stands, and the harness judges each item they split on, picking what fits the labelling
convention (`data/ask/label.md`). Judgements are an append-only log with reasons.

    python -m sense.ask.teacher_gold packets written|cases|chosen <out.jsonl>  the Asks with split items not judged yet
    python -m sense.ask.teacher_gold build written|cases|chosen           gold Asks and rule rows, split, into the labels folder
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Collection

from sense.core import splits
from sense.core.jsonl import read_jsonl
from sense.core.paths import ASK_LABELS, ASK_SPLITS
from sense.ask.asks import derive_result
from sense.ask.teach import CASES, INPUTS, PRIVATE, TEACHERS, teacher_rules

JUDGED = PRIVATE / "judged.jsonl"
LABELS = ASK_LABELS
SPLITS = ASK_SPLITS / "teacher_asks.jsonl"
# Each source of Asks: where its words are, where its gold goes, and its rows' `source`. A written Ask gets its split
# here; the owner's chosen-route Asks keep the split they already have.
SOURCES = {
    "written": {"asks": INPUTS / "asks.jsonl", "out": ("teacher_ask.jsonl", "teacher_rule.jsonl"), "source": "teachers"},
    "cases": {"asks": CASES, "out": ("case_ask.jsonl", "case_rule.jsonl"), "source": "teachers"},
    "chosen": {"asks": LABELS / "chosen_ask.jsonl", "out": ("teacher_chosen_ask.jsonl", "teacher_chosen_rule.jsonl"), "source": "owner"},
    # The owner's Asks as typed, with no chosen route: their route is read, not given.
    "owner": {"asks": LABELS / "ask.jsonl", "out": ("owner_ask.jsonl", "owner_rule.jsonl"), "source": "owner"},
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
    over what the readings agree on, so the judge can hold agreed labels to a later ruling. A rule judged `None` was
    left out (its parts never held to calibration): that rule has no row on this Ask."""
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
            rules[rule] = None if judged[f"rule:{rule}"] is None else bool(judged[f"rule:{rule}"])
        elif rule in p["split"].get("rules", {}):
            return None
    ambiguous = judged.get("route_ambiguous", sum(r["route_ambiguous"] for r in readings) * 2 > len(readings))
    row = {"kind": "ask", "id": ask["id"], "text": ask["text"], "task": sorted(labels["task"]),
           "result": derive_result(labels["route"], set(labels["task"]), set(labels["effects"])), "effects": sorted(labels["effects"]),
           "route": labels["route"], "route_ambiguous": bool(ambiguous), "source": source, "labelled_by": "teachers", "split": split}
    return row, [{"kind": "rule", "id": f"r_{ask['id']}_{rule}", "ask": ask["id"], "rule": rule, "relevant": rules[rule],
                  "source": source, "labelled_by": "teachers", "split": split} for rule in rule_ids if rules[rule] is not None]


def rule_sets() -> dict[str, dict[str, dict[str, str]]]:
    """The rules each reading was given, by its rule set's digest."""
    folder = PRIVATE / "rule-sets"
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")} if folder.exists() else {}


def same_rule(a: dict[str, str] | None, b: dict[str, str] | None) -> bool:
    return bool(a and b) and (a.get("when"), a.get("text")) == (b.get("when"), b.get("text"))


def all_readings(ask_ids: set[str], rules_of_ask: dict[str, dict[str, dict[str, str]]],
                 carry: bool | Collection[str] = False) -> dict[str, list[dict[str, Any]]]:
    """Each Ask's reading per teacher, made of its latest readings: task, effects and route from the latest one, and each
    rule's answer from the latest reading that was given that rule as it reads now. Only Asks every teacher has read
    are kept. A rule some teacher has no answer for as it reads now is `unread` on the Ask: it has no label until it is
    read. `carry` (every rule, or the rules named) keeps a reworded rule's old agreed negatives: a rule every teacher
    left out before it was reworded stays out, for the rules whose audit of those negatives held."""
    carried = None if carry is True else set(carry or ())
    given = rule_sets()
    by: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for teacher in TEACHERS:
        for path in sorted((PRIVATE / "readings").glob(f"{teacher}*.jsonl")):
            for r in read_jsonl(path):
                if r["ask"] in ask_ids:
                    by.setdefault(r["ask"], {}).setdefault(teacher, []).append(r)
    out: dict[str, list[dict[str, Any]]] = {}
    for ask, per in by.items():
        if set(per) != set(TEACHERS):
            continue
        now = rules_of_ask[ask]
        merged, complete = [], True
        for teacher in TEACHERS:
            reads = sorted(per[teacher], key=lambda r: r["at"])
            latest = reads[-1]
            ticked, answered = set(), set()
            for r in reads:
                for rule in given.get(r.get("rule_set", ""), {}):
                    if rule in now and same_rule(given[r["rule_set"]][rule], now[rule]):
                        answered.add(rule)
                        ticked.discard(rule)
                        if rule in r["rules"]:
                            ticked.add(rule)
            merged.append({**latest, "rules": sorted(ticked), "answered": answered})
        missing = set(now) - set.intersection(*(m["answered"] for m in merged))
        if missing and carry:
            old = [{rule for r in per[t] for rule in r["rules"]} for t in TEACHERS]
            missing = {rule for rule in missing if any(rule in o for o in old) or (carried is not None and rule not in carried)}
        out[ask] = [{**{k: v for k, v in m.items() if k != "answered"}, "unread": sorted(missing)} for m in merged]
    return out


def read_rules(readings: list[dict[str, Any]], rule_ids: list[str]) -> list[str]:
    """The Ask's rules that have an answer from every teacher as they read now."""
    unread = set(readings[0].get("unread", ())) if readings else set()
    return [r for r in rule_ids if r not in unread]


def case_splits(cases: list[dict[str, Any]]) -> dict[str, str]:
    """A written case's split follows the call that wrote it, in the order each rule's calls were made: of every six
    calls, the first is test, the second calibration, the rest train. Each rule has its share, and requests one call
    wrote alike never straddle two splits. The writers take turns, and the first writer alternates from rule to rule
    of a domain, so every writer has its share of each split."""
    calls: dict[tuple[str, str], dict[str, list[str]]] = {}
    for c in cases:
        mine = calls.setdefault((c.get("domain", ""), c["rule"]), {}).setdefault(c.get("written_by", ""), [])
        if c["call"] not in mine:
            mine.append(c["call"])
    split_of = {}
    for (domain, rule), by_writer in calls.items():
        k = sorted(r for d, r in calls if d == domain).index(rule)
        writers = sorted(by_writer)
        writers = writers[k % len(writers):] + writers[:k % len(writers)]
        turns = [w[i] for i in range(max(map(len, by_writer.values()))) for w in (by_writer[x] for x in writers) if i < len(w)]
        split_of |= {call: ("test", "calibration", "train", "train", "train", "train")[i % 6] for i, call in enumerate(turns)}
    return {c["id"]: split_of[c["call"]] for c in cases}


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
    rules_of = {d: teacher_rules(domain=d) for d in {a.get("domain") for a in asks.values()}}
    rows = []
    for ask_id, readings in sorted(all_readings(set(asks), {a: rules_of[x.get("domain")] for a, x in asks.items()}).items()):
        rules = read_rules(readings, sorted(rules_of[asks[ask_id].get("domain")]))
        if gold_rows(asks[ask_id], readings, judged.get(ask_id, {}), rules, "train") is not None:
            continue
        p = packet(readings, rules)
        if p["split"]:
            if "rules" in p["split"]:
                p["split"]["rules"] = {r: {"ticked_by": n, "of": len(readings), "label": rules[r]["label"], "when": rules[r]["when"],
                                           "rule": rules[r]["text"]} for r, n in p["split"]["rules"].items()}
            rows.append({"ask": ask_id, "text": asks[ask_id]["text"], "agreed": p["agreed"] | {"rules": sorted(k for k, v in p["agreed"]["rules"].items() if v)},
                         "split": p["split"]})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def build(source: str, carry: bool | Collection[str] = False) -> dict[str, int]:
    spec = SOURCES[source]
    asks = {a["id"]: a for a in read_jsonl(spec["asks"])}
    rules_of = {d: teacher_rules(domain=d) for d in {a.get("domain") for a in asks.values()}}
    readings, judged = all_readings(set(asks), {a: rules_of[x.get("domain")] for a, x in asks.items()}, carry), judged_items()
    rule_ids = {a: read_rules(rs, sorted(rules_of[asks[a].get("domain")])) for a, rs in readings.items()}
    ready = {a: rs for a, rs in readings.items() if gold_rows(asks[a], rs, judged.get(a, {}), rule_ids[a], "train") is not None}
    if source == "written":
        n = len(ready)
        assigned = splits.keep_or_assign(SPLITS, {a: 1 for a in ready}, lambda test, _: len(test) < TEST_SHARE * n, CALIBRATION_SHARE,
                                         "teacher Asks: test first to its share, then calibration, then train")
    elif source == "cases":
        assigned = case_splits(list(asks.values()))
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
    bd = sub.add_parser("build")
    bd.add_argument("source", choices=SOURCES)
    bd.add_argument("--carry", nargs="?", const="all", default="",
                    help="Keep reworded rules' agreed negatives, of every rule or the rules named (comma-separated), once their audit holds")
    args = parser.parse_args()
    print(json.dumps({"packets": write_packets(args.source, args.out)} if args.cmd == "packets" else build(args.source, True if args.carry == "all" else [r for r in args.carry.split(",") if r])))


if __name__ == "__main__":
    main()

