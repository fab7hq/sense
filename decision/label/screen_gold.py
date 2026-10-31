"""The screens' gold set: each unique screen text, as the model reads it, is read by two models from the screen alone
(`review.mjs`), and their readings are triaged against the rows' own labels for the person who checks them.

    python -m decision.label.screen_gold texts <dataset-dir> <screen_texts.jsonl>
    node decision/label/review.mjs <screen_texts.jsonl> <readings-dir> --reader jev|luna|local-jev|local-luna
    python -m decision.label.screen_gold triage <dataset-dir> <readings-dir> <out-dir>

Triage, per screen text:
- `gold.jsonl`: the rule label and both readings agree; `audit.jsonl` is a 5 % sample of it per harness and class.
- `review_models_vs_rule.jsonl`: both readings agree, against the rule label.
- `review_split.jsonl`: the readings differ, or either is unsure or missing.
- `review_same_screen.jsonl`: rows label the same text differently.
The readings also go beside each row in the dataset (`teachers`), never in place of its label.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from decision.train.asks import read_jsonl
from decision.train.jobs import screen_digest
from decision.train.normalize import decision_screen_text

READERS = ("teacher_jev", "teacher_luna")
# Below this confidence a reading is unsure, as the screen head's own `unsure_below`.
UNSURE_BELOW = 0.6
AUDIT_SHARE = 0.05
CANONICAL = re.compile(r":split\d+$")


def hostlab_screens(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows that are HostLab screens: neither the made-up canonical corpus nor the contrastive negatives."""
    return [r for r in rows if r["label_source"] != "contrastive_synthetic" and not CANONICAL.search(r["scenario_id"])]


def unique_texts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for r in hostlab_screens(rows):
        text = decision_screen_text(r["frame"])
        item = seen.setdefault(screen_digest(text), {"text_sha256": screen_digest(text), "text": text, "harness": r["frame"]["harness"], "rows": 0})
        item["rows"] += 1
    return list(seen.values())


def read_readings(readings: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Each reader's latest answer per text digest."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for source in READERS:
        path = readings / f"{source}.jsonl"
        out[source] = {r["text_sha256"]: r for r in read_jsonl(path)} if path.exists() else {}
    return out


def sure(reading: dict[str, Any] | None) -> bool:
    return bool(reading) and reading.get("choice") is not None and float(reading.get("confidence", 0)) >= UNSURE_BELOW


def bucket(rule_labels: set[str], jev: dict[str, Any] | None, luna: dict[str, Any] | None) -> str:
    if len(rule_labels) > 1:
        return "review_same_screen"
    if not (sure(jev) and sure(luna)) or jev["choice"] != luna["choice"]:
        return "review_split"
    return "gold" if jev["choice"] in rule_labels else "review_models_vs_rule"


def row_facts(r: dict[str, Any]) -> dict[str, Any]:
    f, hook = r["frame"], r["frame"].get("hook") or {}
    return {"run_id": f.get("run_id"), "scenario": f.get("scenario"), "step_index": f.get("step_index"), "trigger": f.get("trigger"),
            "label": r["class_name"], "label_source": r["label_source"], "hook_state": hook.get("hook_state"), "last_hook": hook.get("last_hook")}


def triage(rows: list[dict[str, Any]], readings: dict[str, dict[str, dict[str, Any]]], seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    by_text: dict[str, list[dict[str, Any]]] = {}
    for r in hostlab_screens(rows):
        by_text.setdefault(decision_screen_text(r["frame"]), []).append(r)
    files: dict[str, list[dict[str, Any]]] = {"gold": [], "review_models_vs_rule": [], "review_split": [], "review_same_screen": []}
    for text, group in by_text.items():
        digest = screen_digest(text)
        jev, luna = readings["teacher_jev"].get(digest), readings["teacher_luna"].get(digest)
        labels = sorted({r["class_name"] for r in group})
        files[bucket(set(labels), jev, luna)].append({
            "text_sha256": digest, "harness": group[0]["frame"]["harness"], "text": text,
            "rule": labels[0] if len(labels) == 1 else labels,
            "jev": {k: jev[k] for k in ("choice", "confidence")} if jev else None,
            "luna": {k: luna[k] for k in ("choice", "confidence")} if luna else None,
            "rows": [row_facts(r) for r in group],
        })
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in files["gold"]:
        cells.setdefault((item["harness"], item["rule"]), []).append(item)
    files["audit"] = [x for cell in cells.values() for x in rng.sample(cell, max(1, round(AUDIT_SHARE * len(cell))))]
    return files


def counts(files: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, int]]]:
    """Texts and rows per file, harness and rule label."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for name, items in files.items():
        cell = out.setdefault(name, {})
        for x in items:
            key = f"{x['harness']} {x['rule'] if isinstance(x['rule'], str) else '+'.join(x['rule'])}"
            c = cell.setdefault(key, {"texts": 0, "rows": 0})
            c["texts"] += 1
            c["rows"] += len(x["rows"])
    return out


def agreement(files: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per harness and per rule label, over the texts with one rule label: how often each pair of readers agrees."""
    out: dict[str, dict[str, dict[str, Any]]] = {"harness": {}, "class": {}}
    for name in ("gold", "review_models_vs_rule", "review_split"):
        for x in files[name]:
            jev, luna = (x["jev"] or {}).get("choice"), (x["luna"] or {}).get("choice")
            for group, key in (("harness", x["harness"]), ("class", x["rule"])):
                c = out[group].setdefault(key, {"texts": 0, "rule_jev": 0, "rule_luna": 0, "jev_luna": 0, "all_three": 0})
                c["texts"] += 1
                c["rule_jev"] += jev == x["rule"]
                c["rule_luna"] += luna == x["rule"]
                c["jev_luna"] += jev is not None and jev == luna
                c["all_three"] += jev == luna == x["rule"]
    for group in out.values():
        for c in group.values():
            for k in ("rule_jev", "rule_luna", "jev_luna", "all_three"):
                c[k] = round(c[k] / c["texts"], 3)
    return out


def with_readings(rows: list[dict[str, Any]], readings: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Each HostLab row with the readers' answers for its text beside its own label."""
    hostlab = {id(r) for r in hostlab_screens(rows)}
    out = []
    for r in rows:
        digest = screen_digest(decision_screen_text(r["frame"])) if id(r) in hostlab else None
        found = {s: {k: readings[s][digest][k] for k in ("choice", "confidence")} for s in READERS if digest and digest in readings[s]}
        out.append({**r, "teachers": found} if found else r)
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="The screens' gold set: unique texts, then triage")
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("texts")
    t.add_argument("dataset", type=Path)
    t.add_argument("out", type=Path)
    g = sub.add_parser("triage")
    g.add_argument("dataset", type=Path)
    g.add_argument("readings", type=Path)
    g.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.dataset / "labeled_surface.jsonl")
    if args.cmd == "texts":
        texts = unique_texts(rows)
        write_jsonl(args.out, texts)
        print(json.dumps({"rows": len(hostlab_screens(rows)), "texts": len(texts)}))
        return
    readings = read_readings(args.readings)
    files = triage(rows, readings)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in files.items():
        write_jsonl(args.out / f"{name}.jsonl", items)
    summary = {"texts": {k: len(v) for k, v in files.items()}, "rows": {k: sum(len(x["rows"]) for x in v) for k, v in files.items()},
               "readings": {s: len(r) for s, r in readings.items()}, "counts": counts(files), "agreement": agreement(files)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_jsonl(args.dataset / "labeled_surface.jsonl", with_readings(rows, readings))
    print(json.dumps({"texts": summary["texts"], "rows": summary["rows"], "readings": summary["readings"]}))


if __name__ == "__main__":
    main()
