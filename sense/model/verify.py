"""Verify a sense-xs bundle (spec/sense-xs.md §8): its files and adapters against their digests, its schema,
normalizer and heads, every golden row read again to 1e-4, each row the same alone as in one batch, and each adapter's
rows unchanged when the other adapter's file changes. Prints the errors and exits 1 when there are any.

    python -m sense.model.verify <bundle dir>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

from sense.core.normalize import DECISION_TEXT_REPLACEMENTS, decision_candidate_text, decision_chosen_text, decision_text
from sense.core.onnx_int8 import sha256_file
from sense.model.state import CALIBRATION as STATE_CALIBRATION
from sense.model.state import golden_errors as state_golden_errors
from sense.model.bundle import XsBundle
from sense.model.export import GOLDEN_FILE, NORMALIZER, SCHEMA
from sense.model.rows import ask_rows, document_rows

TOLERANCE = 1e-4
HEADS = {"state": {"surface": "choice", "conversation": "choice", "turn_end": "noul"},
         "ask": {"ask_task": "noul", "ask_effects": "noul", "ask_route": "choice", "ask_result": "derived",
                 "rule_relevance": "document", "plan": "document"}}
CALIBRATION = {**STATE_CALIBRATION, "ask_task": ("temperature", "thresholds"), "ask_effects": ("temperature", "thresholds"),
               "ask_route": ("temperature", "unsure_below"), "rule_relevance": ("temperature", "sure"), "plan": ("temperature", "sure", "margin")}


def close(a: Any, b: Any) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=TOLERANCE, rtol=0))


def manifest_errors(bundle_dir: Path, m: dict[str, Any]) -> list[str]:
    errors = [] if m.get("schema") == SCHEMA else [f"schema is {m.get('schema')}, not {SCHEMA}"]
    if m.get("normalizer") != NORMALIZER:
        errors.append(f"normalizer is {m.get('normalizer')}, not {NORMALIZER}")
    if m.get("normalize", {}).get("replacements") != DECISION_TEXT_REPLACEMENTS:
        errors.append("the normalizing table differs from the normalizer's")
    files = list(m.get("files", {}).items()) + [(f"adapter {a['name']}", {"path": a["file"], "sha256": a["sha256"]}) for a in m.get("adapters", [])]
    for name, f in files:
        path = bundle_dir / f["path"]
        if not path.exists():
            errors.append(f"{name}: {f['path']} is missing")
        elif sha256_file(path) != f["sha256"]:
            errors.append(f"{name}: {f['path']} does not match its sha256")
    adapters = {a["name"]: {h["name"]: h for h in a["heads"]} for a in m.get("adapters", [])}
    for adapter, kinds in HEADS.items():
        heads = adapters.get(adapter)
        if heads is None:
            errors.append(f"no {adapter} adapter")
            continue
        errors += [f"{adapter}.{n}: missing or not {k}" for n, k in kinds.items() if heads.get(n, {}).get("kind") != k]
        for n, spec in heads.items():
            if spec["kind"] in ("noul", "choice") and "classes" in spec and len(spec.get("questions", [])) != len(spec["classes"]):
                errors.append(f"{adapter}.{n}: needs one question per class")
            if spec["kind"] == "document" and "{document}" not in spec.get("question", ""):
                errors.append(f"{adapter}.{n}: its question does not name {{document}}")
            errors += [f"{adapter}.{n}: no {k}" for k in CALIBRATION.get(n, ()) if k not in spec]
    return errors


def ask_golden_errors(bundle: XsBundle, rows: list[dict[str, Any]]) -> list[str]:
    errors, tok, heads = [], bundle.tokenizer, bundle.heads["ask"]
    normalizers = {"ask": decision_text, "chosen": lambda raw: decision_chosen_text(**raw), "rule": decision_candidate_text, "plan": decision_candidate_text}
    for i, row in enumerate(rows):
        where = f"golden ask row {i} ({row['head']})"
        if row["head"] == "normalize":
            if normalizers[row["kind"]](row["raw"]) != row["normalized"]:
                errors.append(f"{where}: normalized text differs")
            continue
        if row["head"] == "ask_heads":
            ids = ask_rows(tok, row["text"], [q for h in ("ask_task", "ask_effects", "ask_route") for q in heads[h]["questions"]])
            ok = ids == row["input_ids"] and close(bundle.run("ask", ids), row["logits"]) and bundle.ask(row["text"]) == row["expected"]
        elif row["head"] == "rule_relevance":
            ids = document_rows(tok, row["text"], heads["rule_relevance"]["question"], row["documents"])
            counts = [tuple(c) if c else None for c in row["counts"]]
            ok = (ids == row["input_ids"] and close(bundle.run("ask", ids), row["logits"])
                  and close(bundle.rule_probabilities(row["text"], row["documents"]), row["p"])
                  and close(bundle.rule_probabilities(row["text"], row["documents"], counts), row["p_counts"]))
        elif row["head"] == "plan":
            ids = document_rows(tok, row["text"], heads["plan"]["question"], row["documents"])
            p, pick = bundle.plan_pick(row["text"], row["documents"])
            ok = ids == row["input_ids"] and close(bundle.run("ask", ids), row["logits"]) and close(p, row["p"]) and pick == row["pick"]
        else:
            errors.append(f"{where}: unknown head")
            continue
        if not ok:
            errors.append(f"{where}: rows, logits or answer differ")
    return errors


def row_ids(rows: list[dict[str, Any]]) -> list[list[int]]:
    return [r for row in rows if "input_ids" in row for r in row["input_ids"]]


def independence_errors(bundle: XsBundle, by_adapter: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Each golden row's logit run alone and inside one batch of all its adapter's rows."""
    errors = []
    for adapter, rows in by_adapter.items():
        ids = row_ids(rows)
        worst = float(np.abs(bundle.run(adapter, ids) - np.array([bundle.run(adapter, [r])[0] for r in ids])).max())
        if worst > TOLERANCE:
            errors.append(f"{adapter}: a row's logit moves with its batch by {worst:.2e}")
    return errors


def separation_errors(bundle_dir: Path, by_adapter: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Each adapter's golden logits with the other adapter's file replaced by random values: unchanged, while the
    replaced adapter's own logits move."""
    errors = []
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    graph = onnx.load(str(bundle_dir / manifest["files"]["model"]["path"]), load_external_data=False)
    inputs = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in graph.graph.input if i.name not in ("input_ids", "attention_mask")}
    original = XsBundle(bundle_dir)
    for changed in by_adapter:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "bundle"
            shutil.copytree(bundle_dir, copy)
            rng = np.random.default_rng(1)
            arrays = {n: rng.normal(0, 0.05, shape).astype(np.float32) for n, shape in inputs.items()}
            fmt = ort.AdapterFormat()
            fmt.set_parameters({n: ort.OrtValue.ortvalue_from_numpy(v) for n, v in arrays.items()})
            fmt.export_adapter(str(copy / next(a["file"] for a in manifest["adapters"] if a["name"] == changed)))
            other = XsBundle(copy)
            for adapter, rows in by_adapter.items():
                ids = row_ids(rows)
                moved = float(np.abs(other.run(adapter, ids) - original.run(adapter, ids)).max())
                if adapter == changed and moved <= TOLERANCE:
                    errors.append(f"{adapter}: replacing its file changed none of its logits")
                if adapter != changed and moved > TOLERANCE:
                    errors.append(f"{adapter}: its logits moved by {moved:.2e} when the {changed} adapter's file changed")
    return errors


def verify_bundle(bundle_dir: Path) -> list[str]:
    bundle_dir = Path(bundle_dir)
    m = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    errors = manifest_errors(bundle_dir, m)
    if errors:
        return errors
    bundle = XsBundle(bundle_dir)
    rows = [json.loads(line) for line in (bundle_dir / GOLDEN_FILE).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_adapter = {a: [r for r in rows if r.get("adapter") == a] for a in HEADS}
    for adapter, kinds in HEADS.items():
        covered = {r["head"] for r in by_adapter[adapter]}
        need = {"normalize", *kinds} - {"ask_result", "ask_task", "ask_effects", "ask_route"} | ({"ask_heads"} if adapter == "ask" else set())
        if need - covered:
            errors.append(f"{adapter}: no golden rows for {', '.join(sorted(need - covered))}")
    errors += state_golden_errors(bundle.view("state"), by_adapter["state"])
    errors += ask_golden_errors(bundle, by_adapter["ask"])
    return errors + independence_errors(bundle, by_adapter) + separation_errors(bundle_dir, by_adapter)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle_dir", type=Path)
    errors = verify_bundle(parser.parse_args().bundle_dir)
    print("\n".join(errors) if errors else "bundle verified")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
