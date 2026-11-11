"""The generated plan pairs' gold (pipeline §4): each pair as one text for the readers, a blind audit of the readers,
then the triage of the counted readers against what the pair's Ask was written to be.

  python -m decision.label.plan_gold texts <plan_generated.jsonl> <texts.jsonl>
  python -m decision.label.plan_gold audit <plan_generated.jsonl> <audit.jsonl> [--per-writer 30]
  python -m decision.label.plan_gold score <audit_labels.jsonl> <readings-dir>
  python -m decision.label.plan_gold triage <private-dir> <readings-dir> --counted teacher_codex,teacher_llm

The harness labels the audit file blind into `audit_labels.jsonl` (`id`, `writer`, `belongs`). Its review decisions
go to `<private-dir>/labels/checked_plan.jsonl` (`id`, `belongs`, `reason`); the triage treats a checked pair as
decided. Gold goes to `<private-dir>/labels/generated_plan.jsonl`, and the rest to `queue/plan_review_*.jsonl`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from decision.label.screen_gold import UNSURE_BELOW, write_jsonl
from decision.train.asks import read_jsonl

COUNTS_AT = 0.90
READERS = ("teacher_codex", "teacher_llm", "teacher_jev")


def text_of(row: dict[str, Any]) -> str:
    return f"Request: {row['text']}\n\nPlan: {row['candidate']}"


def audit_sample(rows: list[dict[str, Any]], per_writer: int = 30) -> list[dict[str, Any]]:
    """`per_writer` pairs per harness that wrote the Ask, spread evenly over the case kinds, drawn by a fixed hash."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()):
        groups[(r["writer"], r["case"])].append(r)
    out = []
    for writer in sorted({w for w, _ in groups}):
        cases = sorted(c for w, c in groups if w == writer)
        for i, case in enumerate(cases):
            take = per_writer // len(cases) + (1 if i < per_writer % len(cases) else 0)
            out += [{"id": r["id"], "writer": writer, "case": case, "text": text_of(r)} for r in groups[(writer, case)][:take]]
    return out


def score(labels: list[dict[str, Any]], readings: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Each reader's exact agreement with the harness's blind labels, overall and per writer."""
    out = {}
    for source, answers in readings.items():
        hits: dict[str, list[bool]] = defaultdict(list)
        for label in labels:
            got = answers.get(label["id"], {}).get("choice")
            hits[label["writer"]].append(got == ("yes" if label["belongs"] else "no"))
        every = [h for hs in hits.values() for h in hs]
        exact = round(sum(every) / len(every), 3) if every else 0.0
        out[source] = {"exact": exact, "by_writer": {w: round(sum(h) / len(h), 3) for w, h in sorted(hits.items())},
                       "counts": exact >= COUNTS_AT}
    return out


def sure(reading: dict[str, Any] | None) -> bool:
    return bool(reading) and reading.get("choice") in ("yes", "no") and float(reading.get("confidence", 0)) >= UNSURE_BELOW


def triage(rows: list[dict[str, Any]], readings: dict[str, dict[str, dict[str, Any]]], counted: tuple[str, ...],
           checked: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Gold when every counted reader is sure and reads what the Ask was written to be; a checked pair is decided."""
    out: dict[str, list[dict[str, Any]]] = {"gold": [], "review_readers_vs_ask": [], "review_split": []}
    decided = []
    for r in rows:
        if r["id"] in checked:
            c = checked[r["id"]]
            decided.append({**r, "belongs": c["belongs"], "source": "checked", "reason": c["reason"]})
            continue
        answers = [readings.get(s, {}).get(r["id"]) for s in counted]
        if not all(sure(a) for a in answers) or len({a["choice"] for a in answers}) != 1:
            bucket = "review_split"
        else:
            bucket = "gold" if answers[0]["choice"] == ("yes" if r["belongs"] else "no") else "review_readers_vs_ask"
        row = {**r, "source": "harness"} if bucket == "gold" else {**r, "readings": {s: readings.get(s, {}).get(r["id"]) for s in counted}}
        out[bucket].append(row)
    out["gold"] += decided
    return out


def read_readings(readings: Path) -> dict[str, dict[str, dict[str, Any]]]:
    out = {}
    for source in READERS:
        path = readings / f"{source}.jsonl"
        if path.exists():
            out[source] = {r["text_sha256"]: r for r in read_jsonl(path)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("texts")
    t.add_argument("rows", type=Path)
    t.add_argument("out", type=Path)
    a = sub.add_parser("audit")
    a.add_argument("rows", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--per-writer", type=int, default=30)
    s = sub.add_parser("score")
    s.add_argument("labels", type=Path)
    s.add_argument("readings", type=Path)
    g = sub.add_parser("triage")
    g.add_argument("private", type=Path)
    g.add_argument("readings", type=Path)
    g.add_argument("--counted", required=True)
    args = parser.parse_args()

    if args.command == "texts":
        write_jsonl(args.out, [{"text_sha256": r["id"], "text": text_of(r)} for r in read_jsonl(args.rows)])
    elif args.command == "audit":
        write_jsonl(args.out, audit_sample(read_jsonl(args.rows), args.per_writer))
    elif args.command == "score":
        print(json.dumps(score(read_jsonl(args.labels), read_readings(args.readings)), indent=2))
    else:
        rows = read_jsonl(args.private / "queue" / "plan_generated.jsonl")
        checked_path = args.private / "labels" / "checked_plan.jsonl"
        checked = {c["id"]: c for c in read_jsonl(checked_path)} if checked_path.exists() else {}
        out = triage(rows, read_readings(args.readings), tuple(args.counted.split(",")), checked)
        write_jsonl(args.private / "labels" / "generated_plan.jsonl", out["gold"])
        for name in ("review_readers_vs_ask", "review_split"):
            write_jsonl(args.private / "queue" / f"plan_{name}.jsonl", out[name])
        counts = {name: Counter((r["writer"], r["case"], r["belongs"]) for r in rs) for name, rs in out.items()}
        print(json.dumps({name: {f"{w} {c} {b}": n for (w, c, b), n in sorted(cs.items())} for name, cs in counts.items()}, indent=2))


if __name__ == "__main__":
    main()
