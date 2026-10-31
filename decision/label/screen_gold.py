"""The screens' gold set: each unique screen text, as the model reads it, is read by two models from the screen alone
(`review.mjs`), and their readings are triaged against the rows' own labels for the person who checks them.

    python -m decision.label.screen_gold texts <dataset-dir> <screen_texts.jsonl>
    node decision/label/review.mjs <screen_texts.jsonl> <readings-dir> --reader jev|llm|local-jev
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

# Every reader whose answers are kept beside a row's label (pipeline.md §2), and the ones the triage counts by
# default: those the readers' audit qualified (2026-10-31: gpt-6-luna through Codex, 0.88 exact against Jev's 0.68
# and the local Qwen's 0.46; none reached 0.90, so the best one picks the rows to review).
READERS = ("teacher_codex", "teacher_jev", "teacher_llm")
COUNTED = ("teacher_codex",)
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


# Answers given before 0.1.1 merged the two work states.
MERGED = {"working_tool": "working", "working_generating": "working"}


def read_readings(readings: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Each reader's latest answer per text digest, in today's states."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for source in READERS:
        path = readings / f"{source}.jsonl"
        rows = read_jsonl(path) if path.exists() else []
        out[source] = {r["text_sha256"]: {**r, "choice": MERGED.get(r["choice"], r["choice"])} for r in rows}
    return out


def sure(reading: dict[str, Any] | None) -> bool:
    return bool(reading) and reading.get("choice") is not None and float(reading.get("confidence", 0)) >= UNSURE_BELOW


def bucket(rule_labels: set[str], counted: list[dict[str, Any] | None]) -> str:
    """Gold when every counted reader is sure and reads the rule's label; else the file a person reviews it from."""
    if len(rule_labels) > 1:
        return "review_same_screen"
    if not all(sure(r) for r in counted) or len({r["choice"] for r in counted}) != 1:
        return "review_split"
    return "gold" if counted[0]["choice"] in rule_labels else "review_models_vs_rule"


def row_facts(r: dict[str, Any]) -> dict[str, Any]:
    f, hook = r["frame"], r["frame"].get("hook") or {}
    return {"run_id": f.get("run_id"), "scenario": f.get("scenario"), "step_index": f.get("step_index"), "trigger": f.get("trigger"),
            "label": r["class_name"], "label_source": r["label_source"], "hook_state": hook.get("hook_state"), "last_hook": hook.get("last_hook")}


def triage(rows: list[dict[str, Any]], readings: dict[str, dict[str, dict[str, Any]]], counted: tuple[str, ...] = COUNTED,
           seed: int = 0, checked: dict[str, str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Each unique text into one file. A text the harness has checked is decided (`checked`); the rest go by the
    rule's label and the counted readers."""
    by_text: dict[str, list[dict[str, Any]]] = {}
    for r in hostlab_screens(rows):
        by_text.setdefault(decision_screen_text(r["frame"]), []).append(r)
    files: dict[str, list[dict[str, Any]]] = {"gold": [], "checked": [], "review_models_vs_rule": [], "review_split": [], "review_same_screen": []}
    checked = checked or {}
    for text, group in by_text.items():
        digest = screen_digest(text)
        labels = sorted({r["class_name"] for r in group})
        name = "checked" if digest in checked else bucket(set(labels), [readings.get(s, {}).get(digest) for s in counted])
        files[name].append({
            "text_sha256": digest, "harness": group[0]["frame"]["harness"], "text": text,
            "rule": labels[0] if len(labels) == 1 else labels,
            "readings": {s: {k: r[digest][k] for k in ("choice", "confidence")} for s, r in readings.items() if digest in r},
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
    """Per harness and per rule label, over the texts with one rule label: how often each reader reads the rule's label."""
    out: dict[str, dict[str, dict[str, Any]]] = {"harness": {}, "class": {}}
    for name in ("gold", "review_models_vs_rule", "review_split"):
        for x in files[name]:
            for group, key in (("harness", x["harness"]), ("class", x["rule"])):
                c = out[group].setdefault(key, {"texts": 0, **{s: 0 for s in READERS}})
                c["texts"] += 1
                for s in READERS:
                    c[s] += (x["readings"].get(s) or {}).get("choice") == x["rule"]
    for group in out.values():
        for c in group.values():
            for s in READERS:
                c[s] = round(c[s] / c["texts"], 3)
    return out


def with_readings(rows: list[dict[str, Any]], readings: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Each HostLab row with the readers' answers for its text beside its own label."""
    hostlab = {id(r) for r in hostlab_screens(rows)}
    out = []
    for r in rows:
        digest = screen_digest(decision_screen_text(r["frame"])) if id(r) in hostlab else None
        found = {s: {k: r[digest][k] for k in ("choice", "confidence")} for s, r in readings.items() if digest and digest in r}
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
    g.add_argument("--counted", default=",".join(COUNTED), help="The readers the triage counts, as the readers' audit qualified them")
    g.add_argument("--labels", type=Path, default=Path.home() / ".fab7/sense-private/labels",
                   help="The private labels folder: checked_screen.jsonl in, screen_pending.jsonl out")
    args = parser.parse_args()
    rows = read_jsonl(args.dataset / "labeled_surface.jsonl")
    if args.cmd == "texts":
        texts = unique_texts(rows)
        write_jsonl(args.out, texts)
        print(json.dumps({"rows": len(hostlab_screens(rows)), "texts": len(texts)}))
        return
    readings = read_readings(args.readings)
    checked_path = args.labels / "checked_screen.jsonl"
    checked = {r["text_sha256"]: r["class_name"] for r in read_jsonl(checked_path)} if checked_path.exists() else {}
    files = triage(rows, readings, tuple(args.counted.split(",")), checked=checked)
    pending = [{"text_sha256": x["text_sha256"]} for k in ("review_models_vs_rule", "review_split", "review_same_screen") for x in files[k]]
    write_jsonl(args.labels / "screen_pending.jsonl", pending)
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
