"""Verifies a sense-d bundle (spec/bundle.md): its files, its three state heads and no other, its golden vectors,
and that each row's answer is its own whatever batch it runs in. Prints the errors and exits 1 when there are any."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from sense.d.bundle import DecisionBundle, choice_answer, turn_end_answer
from sense.core.onnx_int8 import sha256_file
from sense.d.export import NORMALIZER, SCHEMA
from sense.core.normalize import DECISION_TEXT_REPLACEMENTS, decision_entry_text, decision_reply_text, decision_screen_text

TOLERANCE = 1e-4
HEADS = {"surface": "choice", "conversation": "choice", "turn_end": "noul"}
# The calibration each head's answer reads.
CALIBRATION = {"surface": ("temperature", "unsure_below"), "conversation": ("temperature",), "turn_end": ("temperature", "sure")}


def file_errors(bundle_dir: Path, manifest: dict[str, Any]) -> list[str]:
    errors = [] if manifest.get("schema") == SCHEMA else [f"schema is {manifest.get('schema')}, not {SCHEMA}"]
    for name, f in manifest.get("files", {}).items():
        path = bundle_dir / f["path"]
        if not path.exists():
            errors.append(f"{name}: {f['path']} is missing")
        elif sha256_file(path) != f["sha256"]:
            errors.append(f"{name}: {f['path']} does not match its sha256")
    if manifest.get("normalizer") != NORMALIZER:
        errors.append(f"normalizer is {manifest.get('normalizer')}, not {NORMALIZER}")
    if manifest.get("normalize", {}).get("replacements") != DECISION_TEXT_REPLACEMENTS:
        errors.append("the normalizing table differs from the normalizer's")
    return errors


def head_errors(heads: dict[str, dict[str, Any]]) -> list[str]:
    errors = [f"{name}: missing or not {kind}" for name, kind in HEADS.items() if heads.get(name, {}).get("kind") != kind]
    errors += [f"{name}: not a state head" for name in heads if name not in HEADS]
    for name, spec in heads.items():
        if "classes" in spec and len(spec.get("questions", [])) != len(spec["classes"]):
            errors.append(f"{name}: needs one question per class")
        errors += [f"{name}: no {k}" for k in CALIBRATION.get(name, ()) if k not in spec]
    if "turn_end" in heads and len(heads["turn_end"].get("questions", [])) != 1:
        errors.append("turn_end: needs one question")
    return errors


def close(a: Any, b: Any) -> bool:
    return np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=TOLERANCE, rtol=0)


def golden_errors(bundle: DecisionBundle, rows: list[dict[str, Any]]) -> list[str]:
    errors = []
    for i, row in enumerate(rows):
        head, where = row["head"], f"golden row {i} ({row['head']})"
        if head == "normalize":
            raw = row["raw"]
            if row["kind"] == "screen":
                got = decision_screen_text(raw, bundle.manifest["normalize"]["screen_last_lines"])
            elif row["kind"] == "entry":
                got = decision_entry_text(**raw)
            elif row["kind"] == "reply":
                got = decision_reply_text(raw)
            else:
                errors.append(f"{where}: unknown kind {row['kind']}")
                continue
            if got != row["normalized"]:
                errors.append(f"{where}: normalized text differs")
            continue
        if head in ("surface", "conversation"):
            spec = bundle.heads[head]
            ids = bundle.rows(row["text"], spec["questions"])
            logits = bundle.run(ids)
            ok = ids == row["input_ids"] and close(logits, row["logits"]) and choice_answer(spec, logits)[0] == row["expected"]
        elif head == "turn_end":
            ids = bundle.rows(row["text"], bundle.heads[head]["questions"])
            logit = bundle.turn_end_logit(row["text"])
            ok = ids == row["input_ids"] and close(logit, row["logit"]) and turn_end_answer(bundle.heads[head], logit)[1] == row["expected"]["asks"]
        else:
            errors.append(f"{where}: unknown head")
            continue
        if not ok:
            errors.append(f"{where}: rows, logits or answer differ")
    return errors


def independence_errors(bundle: DecisionBundle, rows: list[dict[str, Any]]) -> list[str]:
    """Every golden row's logit run alone and inside one batch of all of them."""
    ids = [r for row in rows if "input_ids" in row for r in row["input_ids"]]
    together = bundle.run(ids)
    alone = np.array([bundle.run([r])[0] for r in ids])
    worst = float(np.abs(together - alone).max())
    return [] if worst <= TOLERANCE else [f"a row's logit moves with its batch by {worst:.2e}"]


def verify_decision_dir(bundle_dir: Path) -> list[str]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    errors = file_errors(bundle_dir, manifest) + head_errors({h["name"]: h for h in manifest.get("heads", [])})
    if errors:
        return errors
    bundle = DecisionBundle(bundle_dir)
    rows = [json.loads(line) for line in (bundle_dir / "golden_vectors.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    covered = {r["head"] for r in rows}
    missing = sorted({"normalize", *HEADS} - covered)
    return [f"no golden rows for: {', '.join(missing)}"] * bool(missing) + golden_errors(bundle, rows) + independence_errors(bundle, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a sense-d bundle")
    parser.add_argument("bundle_dir", type=Path)
    errors = verify_decision_dir(parser.parse_args().bundle_dir)
    print("\n".join(errors) if errors else "bundle verified")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
