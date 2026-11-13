"""Export sense-e (sense-e-bundle.md): the embedder as one int8 graph with its `embedding` and `heads` outputs, the
base's tokenizer, a manifest whose heads carry their calibration, and golden vectors.

Calibration is fitted on the shipped int8 graph, on the calibration split. Golden vectors use made-up Asks, fab7's
rules, a made-up user rule and made-up plans, never the owner's own rows.

    python -m sense.e.export <model.pt> <labels> --out <dir> [--version 0.1.0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sense.core.calibrate import f1_threshold
from sense.core.normalize import DECISION_TEXT_REPLACEMENTS
from sense.core.onnx_int8 import export_weight_int8, sha256_file
from sense.core.paths import DIST
from sense.e.asks import ASK_HEADS, calibrate_ask_heads, training_rows
from sense.e.bundle import EmbeddingBundle
from sense.e.model import HEAD_SPECS, load_model
from sense.e.rules import CONVENTION_RULES, PRACTICES, rule_documents
from sense.e.texts import MAX_TOKENS, PROMPTS, leaf_tokenizer
from sense.e.train import candidates_by_ask, plans_by_ask

SCHEMA = "fab7.sense.embedding/1"
NORMALIZER = "fab7.sense.decision.normalize/2"
BASE_MODEL = "MongoDB/mdbr-leaf-ir"
MODEL_FILE, TOKENIZER_FILE, GOLDEN_FILE = "sense-e.int8.onnx", "tokenizer.json", "golden_vectors.jsonl"
PLAN_MARGIN = 0.15
OUT_DIR = DIST / "sense-e"

GOLDEN_ASKS = ["Add a retry to the order client so a dropped connection does not lose a fill.",
               "Chosen route: plan. Plan how we evaluate the new ranking model before it ships.",
               "Why does the backtest report a Sharpe of 4 on last month's data?"]
GOLDEN_USER_RULE = "Changelog Entry: The change is visible to the people who use the tool."
GOLDEN_PLANS = ["order-client: Order client hardening: retries, idempotent submits and a fill ledger for the exchange client.",
                "ranking-eval: Ranking model evaluation: held-out queries, a frozen baseline and a ship bar.",
                "backtest: Backtest engine: event replay, fees and slippage, walk-forward splits.",
                "docs-site: Docs site: the public guide and its search.",
                "weft-theme: Weft theme: colours and fonts for the desktop app."]


class Shipped(torch.nn.Module):
    """The model as the bundle ships it: each row's embedding and heads."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, attention_mask)


def manifest(version: str, heads: list[dict[str, Any]], out_dir: Path, trained_from: dict[str, str] | None) -> dict[str, Any]:
    m = {"schema": SCHEMA, "version": version, "base_model": BASE_MODEL, "normalizer": NORMALIZER,
         "normalize": {"replacements": DECISION_TEXT_REPLACEMENTS}, "prompts": PROMPTS, "max_tokens": MAX_TOKENS, "dim": 768,
         "heads": heads,
         "files": {name: {"path": path, "sha256": sha256_file(out_dir / path)}
                   for name, path in (("model", MODEL_FILE), ("tokenizer", TOKENIZER_FILE))}}
    if trained_from:
        m["trained_from"] = trained_from
    return m


def write_manifest(out_dir: Path, m: dict[str, Any]) -> None:
    (out_dir / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def heads_of(cal: dict[str, Any], model: torch.nn.Module, rule_sure: float, plan_sure: float) -> list[dict[str, Any]]:
    heads = []
    for spec in HEAD_SPECS:
        heads.append({"name": spec["name"], "kind": spec["kind"], "classes": spec["classes"], "offset": spec["offset"],
                      **cal.get(spec["name"], {"temperature": 1.0})})
    heads.append({"name": "ask_result", "kind": "derived", "classes": ASK_HEADS["ask_result"][1]})
    heads.append({"name": "rule_relevance", "kind": "similarity", "document": "rule", "convention": CONVENTION_RULES,
                  "scale": round(model.rule_scale.item(), 4), "bias": round(model.rule_bias.item(), 4), "sure": rule_sure})
    heads.append({"name": "plan", "kind": "similarity", "document": "plan", "scale": round(model.plan_scale.item(), 4),
                  "bias": round(model.plan_bias.item(), 4), "sure": plan_sure, "margin": PLAN_MARGIN})
    for h in heads:
        if h["kind"] == "noul" and "thresholds" not in h:
            h["thresholds"] = [0.5] * len(h["classes"])
        if h["kind"] == "choice":
            h.setdefault("unsure_below", 0.0)
    return heads


def calibrate(bundle: EmbeddingBundle, labels: Path, rules: dict[str, dict[str, str]]) -> tuple[dict[str, Any], float, float]:
    asks = [r for r in training_rows(labels) if r.get("split") == "calibration"]
    cal: dict[str, Any] = {}
    if asks:
        _, logits = bundle.embed("ask", [r["text"] for r in asks])
        cal = calibrate_ask_heads({s["name"]: bundle.head_logits(logits, s["name"]) for s in HEAD_SPECS}, asks)
    text = {r["id"]: r["text"] for r in training_rows(labels)}
    p, y = [], []
    for ask_id, group in candidates_by_ask(labels, rules, "calibration").items():
        if ask_id in text:
            p += list(bundle.similarity("rule_relevance", text[ask_id], [t for t, _ in group]))
            y += [int(r) for _, r in group]
    rule_sure = round(f1_threshold(np.array(p), np.array(y)), 4) if p else 0.5
    p, y = [], []
    for words, group in plans_by_ask(labels, "calibration").values():
        p += list(bundle.similarity("plan", words, [t for t, _ in group]))
        y += [int(b) for _, b in group]
    plan_sure = round(f1_threshold(np.array(p), np.array(y)), 4) if p else 0.5
    return cal, rule_sure, plan_sure


def golden_rows(bundle: EmbeddingBundle, rules: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    ch = next(iter(DECISION_TEXT_REPLACEMENTS))
    rows: list[dict[str, Any]] = [{"kind": "normalize", "raw": raw, "normalized": bundle.normalized(raw)} for raw in (
        f"Fix the parser {ch} now", f"Chosen route: direct. Fix the parser {ch} now", f"Safety Net: The change {ch} ships.", f"{GOLDEN_PLANS[0]} {ch}")]
    per_pack: dict[str, list[str]] = {}
    for doc in rules.values():
        per_pack.setdefault(doc["pack"], []).append(doc["text"])
    ranked = [t for pack in sorted(per_pack) for t in sorted(per_pack[pack])[:3]][:8] + [GOLDEN_USER_RULE]
    texts = [("ask", t) for t in GOLDEN_ASKS] + [("document", t) for t in ranked + GOLDEN_PLANS]
    for kind, t in texts:
        emb, heads = bundle.embed(kind, [t])
        row = {"kind": kind, "text": t, "input_ids": bundle.row(kind, t), "embedding": [round(float(x), 6) for x in emb[0]]}
        if kind == "ask":
            row["heads"] = [round(float(x), 6) for x in heads[0]]
            row["answers"] = bundle.ask(t)
        rows.append(row)
    p = bundle.similarity("rule_relevance", GOLDEN_ASKS[0], ranked)
    sure = bundle.heads["rule_relevance"]["sure"]
    rows.append({"kind": "ranking", "ask": GOLDEN_ASKS[0], "rules": ranked, "p": [round(float(x), 6) for x in p],
                 "ticked": [t for t, x in zip(ranked, p) if x >= sure]})
    p, pick = bundle.plan_pick(GOLDEN_ASKS[1], GOLDEN_PLANS)
    rows.append({"kind": "plan_pick", "ask": GOLDEN_ASKS[1], "candidates": GOLDEN_PLANS, "p": [round(float(x), 6) for x in p],
                 "pick": pick})
    return rows


def export_embedding_bundle(checkpoint: Path, labels: Path, out_dir: Path, version: str = "0.1.0",
                            rules: dict[str, dict[str, str]] | None = None, trained_from: dict[str, str] | None = None) -> dict[str, Any]:
    rules = rules if rules is not None else rule_documents(PRACTICES)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint)
    export_weight_int8(Shipped(model), ["embedding", "heads"], out_dir / MODEL_FILE)
    leaf_tokenizer().save(str(out_dir / TOKENIZER_FILE))
    write_manifest(out_dir, manifest(version, heads_of({}, model, 0.5, 0.5), out_dir, trained_from))
    cal, rule_sure, plan_sure = calibrate(EmbeddingBundle(out_dir), labels, rules)
    write_manifest(out_dir, manifest(version, heads_of(cal, model, rule_sure, plan_sure), out_dir, trained_from))
    golden = golden_rows(EmbeddingBundle(out_dir), rules)
    (out_dir / GOLDEN_FILE).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in golden), encoding="utf-8")
    return {"out": str(out_dir), "golden_rows": len(golden), "rule_sure": rule_sure, "plan_sure": plan_sure,
            "model_mb": round((out_dir / MODEL_FILE).stat().st_size / 2**20, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--version", default="0.1.0")
    args = parser.parse_args()
    print(json.dumps(export_embedding_bundle(args.checkpoint, args.labels, args.out, args.version), indent=1))


if __name__ == "__main__":
    main()
