"""Export sense-xs (spec/sense-xs.md §2, §3, §7): the frozen base as one int8 graph whose adapter tensors are inputs,
each adapter's file, the tokenizer, a manifest whose heads carry their questions and calibration, and golden vectors.

Each head is calibrated on the int8 graph with its adapter, on calibration rows training never saw. Golden vectors use
HostLab screens and entries, made-up replies, made-up Asks, fab7's rules, a made-up user rule and made-up plans, never
the owner's own rows.

    python -m sense.model.export <state.pt> <ask.pt> --state-labels <labels> --ask-labels <labels> [--out <dir>]
        [--state-run <run dir>] [--ask-run <run dir>] [--version 0.0.1]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from sense.core.calibrate import f1_threshold, fit_sigmoid_temperature, sigmoid
from sense.core.encoder import ask_tokenizer, new_ask_model
from sense.core.jsonl import read_jsonl
from sense.core.normalize import (DECISION_TEXT_REPLACEMENTS, decision_candidate_text, decision_chosen_text, decision_text)
from sense.core.onnx_int8 import export_weight_int8, sha256_file
from sense.core.paths import ASK_TOKENIZER, BUNDLES, DECISION_BASE
from sense.model.state import NORMALIZER, SCREEN_LAST_LINES, base_heads, one_per_class
from sense.model.state import calibrate as calibrate_state
from sense.model.state import golden_rows as state_golden_rows
from sense.ask.asks import ASK_HEADS, ASK_QUESTIONS, QUESTION_HEADS, calibrate_ask_heads, plans_by_ask, training_rows
from sense.ask.rules import CONVENTION_RULES, PRACTICES, rule_documents
from sense.model.adapter import ExportModel, add_adapter, base_sha256, load_adapter
from sense.model.bundle import XsBundle
from sense.model.rows import MEMORY, PLAN_QUESTION, RULE_QUESTION, ask_rows, document_rows

SCHEMA = "fab7.sense.xs/1"
BASE_MODEL = "microsoft/deberta-v3-xsmall"
MODEL_FILE, TOKENIZER_FILE, GOLDEN_FILE = "sense-xs.int8.onnx", "tokenizer.json", "golden_vectors.jsonl"
ADAPTERS = ("state", "ask")
PLAN_MARGIN = 0.15
# Calibration Asks read through the int8 graph: for the class heads, and for the rules (each Ask with its ~60 candidates).
HEAD_CALIBRATION_ASKS, RULE_CALIBRATION_ASKS = 1000, 300

GOLDEN_ASKS = ["Add a retry to the order client so a dropped connection does not lose a fill.",
               "Plan how we evaluate the new ranking model before it ships.",
               "Why does the backtest report a Sharpe of 4 on last month's data?"]
GOLDEN_CHOSEN = {"words": "Plan how we evaluate the new ranking model before it ships.", "route": "plan",
                 "plan": "ranking-eval: Ranking model evaluation: held-out queries, a frozen baseline and a ship bar."}
GOLDEN_USER_RULE = "Changelog Entry: The change is visible to the people who use the tool."
GOLDEN_PLANS = ["order-client: Order client hardening: retries, idempotent submits and a fill ledger for the exchange client.",
                "ranking-eval: Ranking model evaluation: held-out queries, a frozen baseline and a ship bar.",
                "backtest: Backtest engine: event replay, fees and slippage, walk-forward splits.",
                "docs-site: Docs site: the public guide and its search.",
                "weft-theme: Weft theme: colours and fonts for the desktop app."]
# Made-up (kept, candidate) counts for the ranking's rules; None is a rule never offered.
GOLDEN_COUNTS = [(4, 5), (0, 6), None, (2, 2), (1, 9), None, (3, 3), (0, 1), (5, 6)]


def ask_heads() -> list[dict[str, Any]]:
    """The `ask` adapter's heads with their questions, before calibration."""
    heads = [{"name": h, "kind": ASK_HEADS[h][0], "text": "ask", "classes": ASK_HEADS[h][1], "questions": ASK_QUESTIONS[h]}
             for h in QUESTION_HEADS]
    heads.append({"name": "ask_result", "kind": "derived", "classes": ASK_HEADS["ask_result"][1]})
    heads.append({"name": "rule_relevance", "kind": "document", "text": "ask", "document": "rule", "question": RULE_QUESTION,
                  "convention": CONVENTION_RULES, "memory": MEMORY})
    heads.append({"name": "plan", "kind": "document", "text": "ask", "document": "plan", "question": PLAN_QUESTION, "margin": PLAN_MARGIN})
    return heads


def uncalibrated(heads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for h in heads:
        h = dict(h)
        if h["kind"] != "derived":
            h.setdefault("temperature", 1.0)
        if h["kind"] == "noul" and "classes" in h:
            h.setdefault("thresholds", [0.5] * len(h["classes"]))
        if h["name"] in ("rule_relevance", "plan", "turn_end"):
            h.setdefault("sure", 0.5)
        out.append(h)
    return out


def export_graph(models: dict[str, torch.nn.Module], out_dir: Path) -> dict[str, list[str]]:
    """The base graph, its adapter tensors as inputs defaulting to zero and the base's head, then each adapter's file."""
    exported = {name: ExportModel(m) for name, m in models.items()}
    torch.manual_seed(0)
    traced = ExportModel(add_adapter(new_ask_model(DECISION_BASE))).eval()
    names = traced.adapter_names()
    defaults = traced.adapter_tensors()
    with torch.no_grad():
        for n, p in traced.named_parameters():
            if n.endswith((".A", ".B")):
                defaults[n] = np.zeros_like(defaults[n])
                p.normal_(0, 0.01)
    # Traced with random adapter tensors, so none is zero or equal to another and merged away; the graph's defaults are
    # zero updates and the base's head.
    export_weight_int8(traced, ["logit"], out_dir / MODEL_FILE, frozenset(names), defaults)
    (out_dir / "adapters").mkdir(exist_ok=True)
    for name, model in exported.items():
        arrays = model.adapter_tensors()  # the OrtValues view these arrays without copying: they live until written
        fmt = ort.AdapterFormat()
        fmt.set_parameters({n: ort.OrtValue.ortvalue_from_numpy(v) for n, v in arrays.items()})
        fmt.export_adapter(str(out_dir / "adapters" / f"{name}.onnx_adapter"))
        del arrays
    return {"tensors": names}


def manifest(version: str, out_dir: Path, heads: dict[str, list[dict[str, Any]]], trained_from: dict[str, dict[str, Any]],
             base: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA, "version": version, "base_model": BASE_MODEL, "base": base, "normalizer": NORMALIZER,
        "normalize": {"replacements": DECISION_TEXT_REPLACEMENTS, "screen_last_lines": SCREEN_LAST_LINES},
        "adapters": [{"name": name, "file": f"adapters/{name}.onnx_adapter", "sha256": sha256_file(out_dir / "adapters" / f"{name}.onnx_adapter"),
                      "trained_from": trained_from.get(name, {}), "heads": heads[name]} for name in ADAPTERS],
        "files": {name: {"path": path, "sha256": sha256_file(out_dir / path)} for name, path in (("model", MODEL_FILE), ("tokenizer", TOKENIZER_FILE))},
    }


def write_manifest(out_dir: Path, m: dict[str, Any]) -> None:
    (out_dir / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sample(rows: list[Any], n: int, key=lambda r: r["id"]) -> list[Any]:
    return random.Random(0).sample(sorted(rows, key=key), min(n, len(rows)))


def calibrate_ask(bundle: XsBundle, labels: Path) -> dict[str, dict[str, Any]]:
    """The class heads on calibration Asks; the rule and plan heads' temperature and the p at or above which they hold."""
    from sense.model.train import AskData
    data = AskData(labels)
    out: dict[str, dict[str, Any]] = {}
    asks = sample(data.asks["calibration"], HEAD_CALIBRATION_ASKS)
    if asks:
        per = [bundle.ask_logits(a["text"]) for a in asks]
        out.update(calibrate_ask_heads({h: np.stack([p[h] for p in per]) for h in QUESTION_HEADS}, asks))
    text = {a["id"]: a["text"] for a in data.asks["calibration"]}
    z, y = [], []
    for ask_id in sample([k for k in data.rules["calibration"] if k in text], RULE_CALIBRATION_ASKS, key=str):
        group = data.rules["calibration"][ask_id]
        z += list(bundle.document_logits("rule_relevance", text[ask_id], [data.rule_text(r) for r, _ in group]))
        y += [int(r) for _, r in group]
    out["rule_relevance"] = document_calibration(np.array(z), np.array(y))
    z, y = [], []
    for words, group in data.plans["calibration"]:
        z += list(bundle.document_logits("plan", words, [c for c, _ in group]))
        y += [int(b) for _, b in group]
    out["plan"] = document_calibration(np.array(z), np.array(y))
    return out


def document_calibration(z: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if len(z) == 0 or y.sum() == 0:
        return {"temperature": 1.0, "sure": 0.5}
    t = fit_sigmoid_temperature(z, y.astype(np.float64))
    return {"temperature": t, "sure": round(f1_threshold(sigmoid(z / t), y), 4)}


def rounded(x: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in np.asarray(x).ravel()]


def ask_golden_rows(bundle: XsBundle) -> list[dict[str, Any]]:
    tok, ch = bundle.tokenizer, next(iter(DECISION_TEXT_REPLACEMENTS))
    rows: list[dict[str, Any]] = [
        {"adapter": "ask", "head": "normalize", "kind": "ask", "raw": f"Fix the parser {ch} now", "normalized": decision_text(f"Fix the parser {ch} now")},
        {"adapter": "ask", "head": "normalize", "kind": "chosen", "raw": GOLDEN_CHOSEN, "normalized": decision_chosen_text(**GOLDEN_CHOSEN)},
        {"adapter": "ask", "head": "normalize", "kind": "rule", "raw": f"Safety Net: The change {ch} ships.",
         "normalized": decision_candidate_text(f"Safety Net: The change {ch} ships.")},
        {"adapter": "ask", "head": "normalize", "kind": "plan", "raw": f"{GOLDEN_PLANS[0]} {ch}", "normalized": decision_candidate_text(f"{GOLDEN_PLANS[0]} {ch}")}]
    questions = [q for h in QUESTION_HEADS for q in bundle.heads["ask"][h]["questions"]]
    for text in GOLDEN_ASKS + [decision_chosen_text(**GOLDEN_CHOSEN)]:
        ids = ask_rows(tok, text, questions)
        rows.append({"adapter": "ask", "head": "ask_heads", "text": text, "input_ids": ids, "logits": rounded(bundle.run("ask", ids)),
                     "expected": bundle.ask(text)})
    per_pack: dict[str, list[str]] = {}
    for doc in rule_documents(PRACTICES).values():
        per_pack.setdefault(doc["pack"], []).append(doc["text"])
    ranked = [t for pack in sorted(per_pack) for t in sorted(per_pack[pack])[:3]][:8] + [GOLDEN_USER_RULE]
    counts = GOLDEN_COUNTS[: len(ranked)]
    ids = document_rows(tok, GOLDEN_ASKS[0], bundle.heads["ask"]["rule_relevance"]["question"], ranked)
    p, pc = bundle.rule_probabilities(GOLDEN_ASKS[0], ranked), bundle.rule_probabilities(GOLDEN_ASKS[0], ranked, counts)
    sure = bundle.heads["ask"]["rule_relevance"]["sure"]
    rows.append({"adapter": "ask", "head": "rule_relevance", "text": GOLDEN_ASKS[0], "documents": ranked, "input_ids": ids,
                 "logits": rounded(bundle.run("ask", ids)), "p": rounded(p), "counts": counts, "p_counts": rounded(pc),
                 "ticked": [t for t, x in zip(ranked, pc) if x >= sure]})
    text = decision_chosen_text(GOLDEN_CHOSEN["words"])
    ids = document_rows(tok, text, bundle.heads["ask"]["plan"]["question"], GOLDEN_PLANS)
    p, pick = bundle.plan_pick(text, GOLDEN_PLANS)
    rows.append({"adapter": "ask", "head": "plan", "text": text, "documents": GOLDEN_PLANS, "input_ids": ids,
                 "logits": rounded(bundle.run("ask", ids)), "p": rounded(p), "pick": pick})
    return rows


def export_bundle(state_ckpt: Path, ask_ckpt: Path, state_labels: Path, ask_labels: Path, out_dir: Path, version: str = "0.0.1",
                  trained_from: dict[str, dict[str, Any]] | None = None, state_calibration: dict[str, list[Any]] | None = None,
                  frames: list[dict[str, Any]] | None = None, entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    from sense.core.store import dataset_dir
    from sense.model.multitask import FAMILIES, load_jobs, unseen_in_training
    out_dir.mkdir(parents=True, exist_ok=True)
    models, ckpts = {}, {}
    for name, path in (("state", state_ckpt), ("ask", ask_ckpt)):
        models[name], ckpts[name] = load_adapter(path)
        if ckpts[name]["adapter"] != name:
            raise ValueError(f"{path} is the {ckpts[name]['adapter']} adapter, not {name}")
    graph = export_graph(models, out_dir)
    shutil.copyfile(ASK_TOKENIZER, out_dir / TOKENIZER_FILE)
    base = {"sha256": base_sha256(), "trained_from": {"model": "entailment", "path": "sense/model/base.py"}}
    lineage = {n: {**(trained_from or {}).get(n, {}), "training": ckpts[n]["training"], "rank": ckpts[n]["rank"]} for n in ADAPTERS}
    heads = {"state": uncalibrated(base_heads()), "ask": uncalibrated(ask_heads())}
    write_manifest(out_dir, manifest(version, out_dir, heads, lineage, base))

    if state_calibration is None:
        tok = ask_tokenizer()
        state_calibration, _ = unseen_in_training(load_jobs(state_labels, FAMILIES["all"], "calibration", tok),
                                                  load_jobs(state_labels, FAMILIES["all"], "train", tok))
    bundle = XsBundle(out_dir)
    fitted = {"state": calibrate_state(bundle.view("state"), state_calibration), "ask": calibrate_ask(bundle, ask_labels)}
    heads = {a: [{**h, **fitted[a].get(h["name"], {})} for h in heads[a]] for a in ADAPTERS}
    write_manifest(out_dir, manifest(version, out_dir, heads, lineage, base))

    bundle = XsBundle(out_dir)
    if frames is None or entries is None:
        dataset = dataset_dir(state_labels)
        frames = [r["frame"] for r in one_per_class(read_jsonl(dataset / "labeled_surface.jsonl"))]
        entries = one_per_class(read_jsonl(dataset / "labeled_conversation.jsonl"))
    golden = [{"adapter": "state", **r} for r in state_golden_rows(bundle.view("state"), frames, entries)] + ask_golden_rows(bundle)
    (out_dir / GOLDEN_FILE).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in golden), encoding="utf-8")
    return {"out": str(out_dir), "golden_rows": len(golden), "adapter_tensors": len(graph["tensors"]), "calibration": fitted,
            "model_mb": round((out_dir / MODEL_FILE).stat().st_size / 2**20, 1),
            "adapter_mb": {n: round((out_dir / "adapters" / f"{n}.onnx_adapter").stat().st_size / 2**20, 2) for n in ADAPTERS}}


def main() -> None:
    from sense.core.store import lineage
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("state", type=Path, help="The state adapter, as sense.model.train saves it")
    parser.add_argument("ask", type=Path, help="The ask adapter")
    parser.add_argument("--state-labels", type=Path, required=True)
    parser.add_argument("--ask-labels", type=Path, required=True)
    parser.add_argument("--state-run", type=Path, default=None, help="The store's run folder of the state adapter")
    parser.add_argument("--ask-run", type=Path, default=None)
    parser.add_argument("--out", type=Path, help="Default: .trained-data/bundles/sense-xs-<version>")
    parser.add_argument("--version", default="0.0.1")
    args = parser.parse_args()
    trained_from = {n: lineage(r) for n, r in (("state", args.state_run), ("ask", args.ask_run)) if r}
    out = args.out or BUNDLES / f"sense-xs-{args.version}"
    result = export_bundle(args.state, args.ask, args.state_labels, args.ask_labels, out, args.version, trained_from)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
