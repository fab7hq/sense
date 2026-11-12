"""Export sense-d (spec/bundle.md): the decision model as one int8 graph, its tokenizer, a manifest whose heads
carry their questions and calibration, and golden vectors.

Calibration is fitted on the shipped int8 graph, on calibration examples whose text training never saw. Golden
vectors use HostLab screens and transcript entries, template Asks and a made-up window, never the owner's Asks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnx.numpy_helper
import torch

from sense.d.bundle import (ASK_QUESTION_HEADS, DecisionBundle, ask_answer, choice_answer, convention_ids, noul_answer, plan_default, proposed_rules,
                            recall_answer, softmax, turn_end_answer)
from sense.core.encoder import ask_tokenizer, load_ask_model
from sense.core.jsonl import read_jsonl
from sense.core.paths import ASK_TOKENIZER, DIST
from sense.core.calibrate import THRESHOLDS, f1_threshold, fit_sigmoid_temperature, fit_temperature, sigmoid, unsure_below
from sense.e.asks import ASK_HEADS, ASK_QUESTIONS, calibrate_ask_heads
from sense.d.jobs import (CONVERSATION_CLASSES, CONVERSATION_QUESTIONS, ENTRY_FIRST_TOKENS, PLAN_QUESTIONS, SURFACE_CLASSES, SURFACE_QUESTIONS,
                          TURN_END_QUESTIONS, WINDOW_QUESTIONS, first_tokens)
from sense.core.normalize import DECISION_TEXT_REPLACEMENTS, decision_candidate_text, decision_chosen_text, decision_entry_text, decision_reply_text, decision_screen_text
from sense.e.rules import CONVENTION_RULES, PRACTICES, load_rules

SCHEMA = "fab7.sense.decision/2"
# A plan default must lead the runner-up by this much (sense-harden spec/plan-pick.md §3).
PLAN_MARGIN = 0.15
NORMALIZER = "fab7.sense.decision.normalize/2"
SCREEN_LAST_LINES = 15
OUT_DIR = DIST / "sense-d"
GOLDEN_REPLIES = ["Done. The tests pass and the change is committed.",
                  "Here is the plan:\n1. Add the parser.\n2. Test it.\nShould I proceed, or do you want changes first?"]
GOLDEN_PLAN = {"ask": "implement plans/sync-engine", "candidates": {
    "sync-engine": "sync-engine: Offline sync engine: Notes sync between devices when they reconnect.",
    "auth-harden": "auth-harden: Harden sign-in: Rate limits and lockouts for the login flow.",
    "release-1-2": "release-1-2: Release 1.2: Ship the sync engine and the new editor."}}
GOLDEN_CHOSEN = {"words": "add rate limiting to the login endpoint", "route": "plan", "plan": GOLDEN_PLAN["candidates"]["auth-harden"]}
GOLDEN_WINDOW = {"window": "+    for attempt in range(3):\n+        try:\n+            return upload(path)", "requirement": "Retry the upload up to three times"}


def export_fp32(model: torch.nn.Module, outputs: list[str], fp32_onnx: Path) -> None:
    dummy_ids = torch.ones((1, 24), dtype=torch.long)
    dummy_mask = torch.ones((1, 24), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(fp32_onnx),
        input_names=["input_ids", "attention_mask"],
        output_names=outputs,
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            **{name: {0: "batch"} for name in outputs},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def int8_weights(weights: np.ndarray, axis: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8: one fixed scale per slice along `axis`, or one for the whole tensor."""
    other = tuple(i for i in range(weights.ndim) if i != axis) if axis is not None else None
    scale = np.abs(weights).max(axis=other) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    shaped = np.expand_dims(scale, other) if axis is not None else scale
    return np.clip(np.round(weights / shaped), -127, 127).astype(np.int8), scale


def dequantize_node(quantized: str, scale: str, output: str, axis: int | None) -> onnx.NodeProto:
    zero_point = f"{scale}_zero"
    attrs = {"axis": axis} if axis is not None else {}
    return onnx.helper.make_node("DequantizeLinear", [quantized, scale, zero_point], [output], **attrs)


def weight_axis(node: onnx.NodeProto) -> int:
    """The output-channel axis of a MatMul's [K, N] weight, or of a Gemm's (transposed when transB is set)."""
    trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
    return 0 if node.op_type == "Gemm" and trans_b else 1


def export_weight_int8(model: torch.nn.Module, outputs: list[str], out_path: Path) -> None:
    """int8 weights with float activations: every scale is fixed at export, so no row's answer depends on another's.

    MatMul and Gemm weights are dequantized per output channel before the product; the embedding table is
    gathered as int8 and its rows dequantized with one scale.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_onnx = Path(tmpdir) / "model.fp32.onnx"
        export_fp32(model, outputs, fp32_onnx)
        graph_model = onnx.load(str(fp32_onnx))
    graph = graph_model.graph
    inits = {i.name: i for i in graph.initializer}
    matmul_axes = {n.input[1]: weight_axis(n) for n in graph.node if n.op_type in ("MatMul", "Gemm") and n.input[1] in inits}
    tables = {n.input[0] for n in graph.node if n.op_type == "Gather" and n.input[0] in inits}

    added: list[onnx.TensorProto] = []

    def quantize(name: str, axis: int | None) -> tuple[str, str]:
        q, scale = int8_weights(onnx.numpy_helper.to_array(inits[name]), axis)
        added.extend([
            onnx.numpy_helper.from_array(q, f"{name}_int8"),
            onnx.numpy_helper.from_array(scale, f"{name}_scale"),
            onnx.numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), f"{name}_scale_zero"),
        ])
        graph.initializer.remove(inits[name])
        return f"{name}_int8", f"{name}_scale"

    nodes: list[onnx.NodeProto] = []
    for name, axis in matmul_axes.items():
        nodes.append(dequantize_node(*quantize(name, axis), name, axis))
    for node in graph.node:
        nodes.append(node)
        if node.op_type == "Gather" and node.input[0] in tables:
            quantized, scale = quantize(node.input[0], None)
            gathered = f"{node.output[0]}_int8"
            node.input[0], output = quantized, node.output[0]
            node.output[0] = gathered
            nodes.append(dequantize_node(gathered, scale, output, None))
    graph.initializer.extend(added)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(graph_model)
    onnx.save(graph_model, str(out_path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LogitOnly(torch.nn.Module):
    """The decision model as the bundle ships it: a row's yes-minus-no score, and nothing else."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, attention_mask)[0]


def fit_choice(logits: np.ndarray, answers: np.ndarray, unsure: bool) -> dict[str, float]:
    """A temperature, and with `unsure` the top probability below which the answers are mostly wrong."""
    spec = {"temperature": fit_temperature(np.asarray(logits, dtype=np.float32), np.asarray(answers))}
    if unsure:
        probs = np.stack([softmax(z / spec["temperature"]) for z in np.asarray(logits, dtype=np.float64)])
        spec["unsure_below"] = round(unsure_below(probs.max(1), probs.argmax(1) != answers), 4)
    return spec


def fit_rules(convention: list[dict[str, Any]], asks: list[dict[str, Any]]) -> dict[str, float]:
    """A temperature on the asked rules' logits, then the threshold whose proposals best match each Ask's ticked rules.

    Each ask holds its `task` and `effects` answers, its asked rules' `logits` and its `relevant` rules."""
    spec = {"convention": convention}
    asked = [(z, r in a["relevant"]) for a in asks for r, z in a["logits"].items()]
    t = fit_sigmoid_temperature(np.array([z for z, _ in asked]), np.array([float(y) for _, y in asked]))

    def mean_jaccard(threshold: float) -> float:
        scores = []
        for a in asks:
            proposed = set(proposed_rules({**spec, "temperature": t, "threshold": threshold}, a["task"], a["effects"], a["logits"]))
            union = proposed | a["relevant"]
            scores.append(1.0 if not union else len(proposed & a["relevant"]) / len(union))
        return float(np.mean(scores))

    return {"temperature": t, "threshold": float(max(THRESHOLDS, key=mean_jaccard))}


def fit_recall(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """A temperature, and the probability at or below which a window is flagged, picked for the best F1 on
    the windows that do not do their requirement."""
    t = fit_sigmoid_temperature(np.asarray(logits), np.asarray(labels, dtype=np.float64))
    p = sigmoid(np.asarray(logits) / t)
    return {"temperature": t, "flag_below": round(1.0 - f1_threshold(1.0 - p, 1 - np.asarray(labels)), 4)}


def fit_turn_end(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """A temperature, and the probability at or above which a reply asks its person: the best F1 on asking replies."""
    t = fit_sigmoid_temperature(np.asarray(logits), np.asarray(labels, dtype=np.float64))
    return {"temperature": t, "sure": round(f1_threshold(sigmoid(np.asarray(logits) / t), np.asarray(labels)), 4)}


def fit_plan(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """A temperature, and the sure cut a default must reach: the best F1 on the pairs that belong."""
    return fit_turn_end(logits, labels)


def base_heads() -> list[dict[str, Any]]:
    """Every head with its questions, before calibration."""
    ask = lambda name: {"name": name, "kind": ASK_HEADS[name][0], "text": "ask", "classes": ASK_HEADS[name][1], "questions": ASK_QUESTIONS[name]}
    return [
        {"name": "surface", "kind": "choice", "text": "screen", "classes": SURFACE_CLASSES,
         "questions": [SURFACE_QUESTIONS[c][0] for c in SURFACE_CLASSES]},
        {"name": "conversation", "kind": "choice", "text": "entry", "cut": {"first": ENTRY_FIRST_TOKENS}, "classes": CONVERSATION_CLASSES,
         "questions": [CONVERSATION_QUESTIONS[c][0] for c in CONVERSATION_CLASSES]},
        ask("ask_task"),
        ask("ask_effects"),
        ask("ask_route"),
        {"name": "ask_result", "kind": "derived", "classes": ASK_HEADS["ask_result"][1]},
        {"name": "rule_relevance", "kind": "noul_per_item", "text": "ask", "question_from": "rule.when", "convention": CONVENTION_RULES},
        {"name": "recall_net", "kind": "noul_per_item", "text": "window", "question_from": "requirement", "question_template": WINDOW_QUESTIONS[0]},
        {"name": "turn_end", "kind": "noul", "text": "reply", "questions": TURN_END_QUESTIONS[:1]},
        {"name": "plan", "kind": "noul_per_item", "text": "ask", "question_from": "plan.candidate", "question_template": PLAN_QUESTIONS[0],
         "margin": PLAN_MARGIN},
    ]


def calibrate(bundle: DecisionBundle, by_job: dict[str, list[Any]]) -> dict[str, dict[str, Any]]:
    """Each head's settings, from the bundle's own int8 graph on held-out examples."""
    out: dict[str, dict[str, Any]] = {}
    for job, unsure in (("surface", True), ("conversation", False)):
        examples = by_job[job]
        logits = np.stack([bundle.head_logits(job, e["text"]) for e in examples])
        out[job] = fit_choice(logits, np.array([e["answer"] for e in examples]), unsure)

    asks = by_job["ask"]
    per_ask = [bundle.ask_logits(a["text"]) for a in asks]
    out.update(calibrate_ask_heads({h: np.stack([p[h] for p in per_ask]) for h in ASK_QUESTION_HEADS}, asks))
    heads = {h: {**bundle.heads[h], **out[h]} for h in ASK_QUESTION_HEADS}
    decided = convention_ids(bundle.heads["rule_relevance"])
    rule_asks = []
    for a, logits in zip(asks, per_ask):
        if not a.get("rules"):
            continue
        answer = ask_answer(heads, logits)
        asked = {r["rule"]: r["question"] for r in a["rules"] if r["rule"] not in decided}
        rule_asks.append({"task": answer["ask_task"], "effects": answer["ask_effects"], "logits": bundle.rule_logits(a["text"], asked),
                          "relevant": {r["rule"] for r in a["rules"] if r["relevant"]}})
    out["rule_relevance"] = {k: v for k, v in fit_rules(CONVENTION_RULES, rule_asks).items() if k != "convention"}

    windows = by_job["recall_net"]
    logits = np.array([bundle.run(bundle.rows(w["text"], [w["question"]]))[0] for w in windows])
    out["recall_net"] = fit_recall(logits, np.array([int(w["label"]) for w in windows]))
    for job, fit in (("turn_end", fit_turn_end), ("plan", fit_plan)):
        examples = by_job[job]
        logits = np.array([bundle.run(bundle.rows(e["text"], [e["question"]]))[0] for e in examples])
        out[job] = fit(logits, np.array([int(e["label"]) for e in examples]))
    return out


def one_per_class(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        seen.setdefault(r["class_name"], r)
    return list(seen.values())


def logit_list(x: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in x]


def golden_rows(bundle: DecisionBundle, frames: list[dict[str, Any]], entries: list[dict[str, Any]], templates: list[dict[str, Any]],
                whens: dict[str, str]) -> list[dict[str, Any]]:
    """Normalizing rows, then one call per head kind with its rows, logits and answer."""
    rows: list[dict[str, Any]] = []
    for frame in frames:
        rows.append({"head": "normalize", "kind": "screen", "raw": frame, "normalized": decision_screen_text(frame, SCREEN_LAST_LINES)})
    for e in entries:
        raw = {k: e[k] for k in ("harness", "entry_type", "entry_snippet")}
        rows.append({"head": "normalize", "kind": "entry", "raw": raw, "normalized": decision_entry_text(**raw)})

    for head, texts in (("surface", [decision_screen_text(f, SCREEN_LAST_LINES) for f in frames]),
                        ("conversation", [first_tokens_text(bundle, decision_entry_text(e["harness"], e["entry_type"], e["entry_snippet"])) for e in entries])):
        for text in texts:
            logits = bundle.head_logits(head, text)
            rows.append({"head": head, "text": text, "input_ids": bundle.rows(text, bundle.heads[head]["questions"]),
                         "logits": logit_list(logits), "expected": choice_answer(bundle.heads[head], logits)[0]})

    routes = ASK_HEADS["ask_route"][1]
    ask_texts = [next(t["text"] for t in templates if t["route"] == r) for r in routes]
    ask_texts.append(" ".join(t["text"] for t in templates[:60]))
    ask_texts.append(decision_chosen_text(**GOLDEN_CHOSEN))
    rows.append({"head": "normalize", "kind": "chosen", "raw": GOLDEN_CHOSEN, "normalized": ask_texts[-1]})
    for text in ask_texts:
        logits = bundle.ask_logits(text)
        questions = [q for h in ASK_QUESTION_HEADS for q in bundle.heads[h]["questions"]]
        rows.append({"head": "ask", "text": text, "input_ids": bundle.rows(text, questions),
                     "logits": {h: logit_list(z) for h, z in logits.items()}, "expected": ask_answer(bundle.heads, logits)})

    text = ask_texts[0]
    answer = ask_answer(bundle.heads, bundle.ask_logits(text))
    spec = bundle.heads["rule_relevance"]
    asked = {r: w for r, w in sorted(whens.items()) if r not in convention_ids(spec)}
    rule_logits = bundle.rule_logits(text, asked)
    rows.append({"head": "rule_relevance", "text": text, "task": answer["ask_task"], "effects": answer["ask_effects"], "rules": asked,
                 "input_ids": bundle.rows(text, list(asked.values())), "logits": {r: round(z, 6) for r, z in rule_logits.items()},
                 "expected": proposed_rules(spec, answer["ask_task"], answer["ask_effects"], rule_logits)})

    for raw in GOLDEN_REPLIES:
        text = decision_reply_text(raw)
        rows.append({"head": "normalize", "kind": "reply", "raw": raw, "normalized": text})
        logit = bundle.turn_end_logit(text)
        p, asks = turn_end_answer(bundle.heads["turn_end"], logit)
        rows.append({"head": "turn_end", "text": text, "input_ids": bundle.rows(text, bundle.heads["turn_end"]["questions"]),
                     "logit": round(logit, 6), "expected": {"probability": p, "asks": asks}})

    # By slug, as a JSON object's keys read back in Rust.
    candidates = {slug: decision_candidate_text(c) for slug, c in sorted(GOLDEN_PLAN["candidates"].items())}
    rows += [{"head": "normalize", "kind": "candidate", "raw": GOLDEN_PLAN["candidates"][s], "normalized": c} for s, c in candidates.items()]
    plan_logits = bundle.plan_logits(GOLDEN_PLAN["ask"], candidates)
    template = bundle.heads["plan"]["question_template"]
    rows.append({"head": "plan", "text": GOLDEN_PLAN["ask"], "candidates": candidates,
                 "input_ids": bundle.rows(GOLDEN_PLAN["ask"], [template.format(candidate=c) for c in candidates.values()]),
                 "logits": {s: round(z, 6) for s, z in plan_logits.items()}, "expected": plan_default(bundle.heads["plan"], plan_logits)})

    w = GOLDEN_WINDOW
    question = bundle.heads["recall_net"]["question_template"].format(requirement=w["requirement"])
    logit = bundle.recall_logit(w["window"], w["requirement"])
    p, flagged = recall_answer(bundle.heads["recall_net"], logit)
    rows.append({"head": "recall_net", **w, "input_ids": bundle.rows(w["window"], [question]), "logit": round(logit, 6),
                 "expected": {"probability": round(p, 6), "flagged": flagged}})
    return rows


def first_tokens_text(bundle: DecisionBundle, text: str) -> str:
    """The entry cut to its first tokens, as the conversation head's `cut` says."""
    return first_tokens(bundle.tokenizer, text, bundle.heads["conversation"]["cut"]["first"])


def write_manifest(out_dir: Path, version: str, base_model: str, heads: list[dict[str, Any]], trained_from: dict[str, str] | None = None) -> None:
    manifest = {
        "schema": SCHEMA,
        "version": version,
        "base_model": base_model,
        "normalizer": NORMALIZER,
        "normalize": {"replacements": DECISION_TEXT_REPLACEMENTS, "screen_last_lines": SCREEN_LAST_LINES},
        "heads": heads,
        "files": {name: {"path": path, "sha256": sha256_file(out_dir / path)} for name, path in (("model", "sense.int8.onnx"), ("tokenizer", "tokenizer.json"))},
    }
    if trained_from:
        manifest["trained_from"] = trained_from
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_decision_bundle(checkpoint: Path, out_dir: Path, calibration: dict[str, list[Any]], frames: list[dict[str, Any]],
                           entries: list[dict[str, Any]], templates: list[dict[str, Any]], whens: dict[str, str],
                           version: str = "0.2.0", base_model: str = "microsoft/deberta-v3-xsmall", tokenizer: Path = ASK_TOKENIZER,
                           trained_from: dict[str, str] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    export_weight_int8(LogitOnly(load_ask_model(checkpoint)), ["logit"], out_dir / "sense.int8.onnx")
    shutil.copyfile(tokenizer, out_dir / "tokenizer.json")
    write_manifest(out_dir, version, base_model, base_heads())

    fitted = calibrate(DecisionBundle(out_dir), calibration)
    heads = [{**h, **fitted.get(h["name"], {})} for h in base_heads()]
    write_manifest(out_dir, version, base_model, heads, trained_from)

    golden = golden_rows(DecisionBundle(out_dir), frames, entries, templates, whens)
    (out_dir / "golden_vectors.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in golden), encoding="utf-8")
    return {"bundle_dir": str(out_dir), "calibration": fitted, "golden_vectors": len(golden),
            "model_mb": round((out_dir / "sense.int8.onnx").stat().st_size / 2**20, 1)}


def main() -> None:
    from sense.core.store import dataset_dir, lineage
    from sense.d.multitask import FAMILIES, load_jobs, unseen_in_training

    parser = argparse.ArgumentParser(description="Export the decision model as sense-d")
    parser.add_argument("checkpoint", type=Path, help="The trained model, as multitask.py --save writes it")
    parser.add_argument("labels", type=Path, help="The private labels folder")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--version", default="0.2.0")
    parser.add_argument("--run", type=Path, default=None, help="The store's run folder the checkpoint came from; the manifest names it")
    args = parser.parse_args()

    tokenizer = ask_tokenizer()
    train = load_jobs(args.labels, FAMILIES["all"], "train", tokenizer)
    calibration, _ = unseen_in_training(load_jobs(args.labels, FAMILIES["all"], "calibration", tokenizer), train)
    dataset = dataset_dir(args.labels)
    frames = [r["frame"] for r in one_per_class(read_jsonl(dataset / "labeled_surface.jsonl"))]
    entries = one_per_class(read_jsonl(dataset / "labeled_conversation.jsonl"))
    templates = [t for t in read_jsonl(dataset / "templates.jsonl") if t.get("kind") == "ask"]
    result = export_decision_bundle(args.checkpoint, args.out, calibration, frames, entries, templates, load_rules(PRACTICES), args.version,
                                    trained_from=lineage(args.run) if args.run else None)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
