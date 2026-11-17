"""The judge's work on what the teachers split on (data/ask/judge.md, rejudge.md, rules/rubrics.md): parts to judge, and
a check that holds each part to calibration before its judgements enter the log.

    python -m sense.ask.judge parts <source> <workdir>      rule parts (one rule, at most 600 Asks, 40 hidden agreed
                                                            Asks mixed in) and heads parts (task, effects, route)
    python -m sense.ask.judge check <workdir> <part>... [--append]

A rule part is judged blind: the judge sees the request's words, never what it was written for. Its hidden calibration
Asks are ones both teachers agreed on (20 that the rule applies to, 10 of its own near misses and 10 of its pack where
it does not); a part enters the log only when the judge agrees with them at 0.9 or more, keeping at least 0.85 of
each side. Heads parts are judged by the convention in `data/ask/label.md`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sense.ask.teach import CASES, teacher_rules
from sense.ask.teacher_gold import JUDGED, SOURCES, all_readings, packet, read_rules
from sense.core.jsonl import read_jsonl

PART, HEADS_PART = 600, 100
CALIBRATION = {"applies": 20, "own_near_misses": 10, "pack_negatives": 10}
AGREEMENT, KEPT = 0.9, 0.85
ROUTES = {"direct", "plan", "goal", "review"}
TASKS = {"question", "research", "clarify", "plan", "implement", "diagnose", "review", "operate", "document"}
EFFECTS = {"read", "write", "execute", "external_effect"}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def agreed_rules(source: str) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[str, bool]], dict[str, list[str]]]:
    """A source's Asks, their readings, what the readings agree on per rule, and the rules each Ask is judged on."""
    asks = {a["id"]: a for a in read_jsonl(SOURCES[source]["asks"])}
    rules_of = {d: teacher_rules(domain=d) for d in {a.get("domain") for a in asks.values()}}
    readings = all_readings(set(asks), {a: rules_of[x.get("domain")] for a, x in asks.items()})
    rules_on = {a: read_rules(rs, sorted(rules_of[asks[a].get("domain")])) for a, rs in readings.items()}
    agreed = {a: packet(rs, rules_on[a])["agreed"]["rules"] for a, rs in readings.items()}
    return asks, readings, agreed, rules_on


def parts(source: str, workdir: Path, draw: int = 0) -> dict[str, Any]:
    """`draw` picks another set of calibration Asks, for parts judged again after their rubric changed: a rubric
    tightened on one set's misses is checked on Asks it was not tightened on."""
    asks, readings, agreed, rules_on = agreed_rules(source)
    judged = {}
    for d in read_jsonl(JUDGED) if JUDGED.exists() else []:
        judged.setdefault(d["ask"], set()).add(d["item"])
    rule_items: dict[str, list[dict[str, Any]]] = {}
    heads: list[dict[str, Any]] = []
    for ask, rs in readings.items():
        p = packet(rs, rules_on[ask])
        done = judged.get(ask, set())
        for rule in p["split"].get("rules", {}):
            if f"rule:{rule}" not in done:
                rule_items.setdefault(rule, []).append({"ask": ask, "text": asks[ask]["text"]})
        open_heads = {f: v for f, v in p["split"].items() if f != "rules" and f not in done}
        if open_heads:
            heads.append({"ask": ask, "text": asks[ask]["text"], "agreed": {k: v for k, v in p["agreed"].items() if k != "rules"},
                          "split": open_heads})
    # Calibration Asks come from the written cases as well: every rule has agreed Asks there, of both sides, while a
    # source such as the owner's own Asks may hold none that a rule applies to.
    cases = {c["id"]: c for c in read_jsonl(CASES)}
    if source != "cases":
        case_asks, _, case_agreed, _ = agreed_rules("cases")
        asks, agreed = {**case_asks, **asks}, {**case_agreed, **agreed}
    pack = {r: v["pack"] for r, v in teacher_rules().items()}
    calib: dict[str, dict[str, bool]] = {}
    made = []
    for rule, rows in sorted(rule_items.items()):
        rng = random.Random(f"{rule}:{draw}" if draw else rule)
        applies = sorted(a for a, g in agreed.items() if g.get(rule) and cases.get(a, {}).get("rule") != rule)
        own = sorted(a for a, g in agreed.items() if g.get(rule) is False and cases.get(a, {}).get("rule") == rule and cases[a].get("intent") == "near_miss")
        negatives = sorted(a for a, g in agreed.items() if g.get(rule) is False and (cases.get(a, {}).get("domain") or asks[a].get("domain")) == pack.get(rule))
        others = [x for x in negatives if x not in own]
        k = -(-len(rows) // PART)
        for i in range(k):
            cal = ({a: True for a in rng.sample(applies, min(CALIBRATION["applies"], len(applies)))}
                   | {a: False for a in rng.sample(own, min(CALIBRATION["own_near_misses"], len(own)))}
                   | {a: False for a in rng.sample(others, min(CALIBRATION["pack_negatives"], len(others)))})
            part = rows[i::k] + [{"ask": a, "text": asks[a]["text"]} for a in cal]
            rng.shuffle(part)
            name = f"rule-{rule}-{i}.jsonl"
            write_jsonl(workdir / "parts" / name, part)
            calib[name] = cal
            made.append((name, len(rows[i::k]), len(cal)))
    for i in range(0, len(heads), HEADS_PART):
        name = f"heads-{i // HEADS_PART:02d}.jsonl"
        write_jsonl(workdir / "parts" / name, heads[i : i + HEADS_PART])
        made.append((name, len(heads[i : i + HEADS_PART]), 0))
    (workdir / "calibration.json").write_text(json.dumps(calib), encoding="utf-8")
    for p in [workdir, *workdir.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    return {"rule_items": sum(len(v) for v in rule_items.values()), "heads_asks": len(heads), "parts": len(made),
            "rules": {r: len(v) for r, v in sorted(rule_items.items(), key=lambda x: -len(x[1]))}}


def valid(item: str, value: Any) -> bool:
    return ((item == "route" and value in ROUTES) or (item == "route_ambiguous" and isinstance(value, bool))
            or (item == "task" and isinstance(value, list) and bool(value) and set(value) <= TASKS)
            or (item == "effects" and isinstance(value, list) and bool(value) and set(value) <= EFFECTS)
            or (item.startswith("rule:") and isinstance(value, bool)))


def check(workdir: Path, name: str, append: bool) -> dict[str, Any]:
    """A judged part: every item once, valid, with a reason; a rule part also held to its hidden calibration."""
    part = read_jsonl(workdir / "parts" / name)
    out_path = workdir / "out" / name
    got, errors = {}, []
    for d in read_jsonl(out_path) if out_path.exists() else []:
        key = (d["ask"], d["item"])
        if key in got or not valid(d["item"], d["value"]) or not d.get("reason"):
            errors.append(d)
            continue
        got[key] = d
    if name.startswith("rule-"):
        rule = "rule:" + name.split("-", 1)[1].rsplit("-", 1)[0]
        need = {(r["ask"], rule) for r in part}
        cal = json.loads((workdir / "calibration.json").read_text())[name]
        hit = [got[(a, rule)]["value"] == y for a, y in cal.items() if (a, rule) in got]
        true_kept = [got[(a, rule)]["value"] for a, y in cal.items() if y and (a, rule) in got]
        false_kept = [not got[(a, rule)]["value"] for a, y in cal.items() if not y and (a, rule) in got]
        score = {"agreement": sum(hit) / max(1, len(hit)), "true_kept": sum(true_kept) / max(1, len(true_kept)),
                 "false_kept": sum(false_kept) / max(1, len(false_kept))}
        passed = score["agreement"] >= AGREEMENT and score["true_kept"] >= KEPT and score["false_kept"] >= KEPT
        keep = {k: d for k, d in got.items() if k[0] not in cal}
        need = {k for k in need if k[0] not in cal}
    else:
        need = {(r["ask"], f) for r in part for f in r["split"]} | {(r["ask"], "route_ambiguous") for r in part if "route" in r["split"]}
        score, passed, keep = {}, True, got
    missing, extra = need - set(keep), set(keep) - need
    ok = passed and not errors and not missing and not extra
    if append and ok:
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with JUDGED.open("a", encoding="utf-8") as f:
            f.write("".join(json.dumps({"ask": d["ask"], "item": d["item"], "value": d["value"], "reason": d["reason"], "by": "harness", "at": at},
                                       ensure_ascii=False) + "\n" for d in keep.values()))
    return {"part": name, **{k: round(v, 3) for k, v in score.items()}, "judged": len(keep), "missing": len(missing), "extra": len(extra),
            "errors": len(errors), "passed": ok, "appended": append and ok}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parts")
    p.add_argument("source", choices=SOURCES)
    p.add_argument("workdir", type=Path)
    p.add_argument("--draw", type=int, default=0, help="Another set of calibration Asks, for parts judged again")
    c = sub.add_parser("check")
    c.add_argument("workdir", type=Path)
    c.add_argument("parts", nargs="+")
    c.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if args.cmd == "parts":
        print(json.dumps(parts(args.source, args.workdir, args.draw), indent=1))
    else:
        results = [check(args.workdir, name, args.append) for name in args.parts]
        print("\n".join(json.dumps(r) for r in results))
        sys.exit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
