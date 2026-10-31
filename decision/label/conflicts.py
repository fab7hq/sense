"""Lists the screen texts that rows label differently, for the person who checks them, in the same disagreement file
as the teacher's: one `same_screen` line per text, with each row's label, hook, scenario and teacher reading. Training
takes a text's checked label from `checked_screen.jsonl` in the private folder, and leaves the text out until then.

    python -m decision.label.conflicts <dataset-dir> <disagreements.jsonl>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from decision.train.asks import read_jsonl
from decision.train.jobs import screen_digest, screen_label_conflicts


def conflict_lines(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for text, group in screen_label_conflicts(rows).items():
        labels: dict[str, int] = {}
        for r in group:
            labels[r["class_name"]] = labels.get(r["class_name"], 0) + 1
        out.append({
            "kind": "same_screen",
            "text_sha256": screen_digest(text),
            "text": text,
            "labels": labels,
            "rows": [{
                "run_id": r["frame"].get("run_id"), "harness": r["frame"].get("harness"), "scenario": r["frame"].get("scenario"),
                "step_index": r["frame"].get("step_index"), "trigger": r["frame"].get("trigger"),
                "label": r["class_name"], "label_source": r["label_source"],
                "hook_state": (r["frame"].get("hook") or {}).get("hook_state"), "last_hook": (r["frame"].get("hook") or {}).get("last_hook"),
                "teacher": r.get("teacher"),
            } for r in group],
        })
    return out


def write_conflicts(dataset: Path, out: Path) -> dict[str, int]:
    """Replaces the file's `same_screen` lines and keeps every other line (the teacher's disagreements)."""
    lines = conflict_lines(read_jsonl(dataset / "labeled_surface.jsonl"))
    kept = [r for r in (read_jsonl(out) if out.exists() else []) if r.get("kind") != "same_screen"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept + lines), encoding="utf-8")
    return {"texts": len(lines), "rows": sum(len(r["rows"]) for r in lines), "other_lines": len(kept)}


def main() -> None:
    parser = argparse.ArgumentParser(description="List the screen texts rows label differently")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(write_conflicts(args.dataset, args.out)))


if __name__ == "__main__":
    main()
