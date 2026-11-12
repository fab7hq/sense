"""Export sense-d (spec/bundle.md): the decision model as one int8 graph, its tokenizer, a manifest whose three
state heads (`surface`, `conversation`, `turn_end`) carry their questions and calibration, and golden vectors.

Calibration is fitted on the shipped int8 graph, on calibration examples whose text training never saw. Golden
vectors use HostLab screens and transcript entries and made-up replies, never the owner's own rows.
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

from sense.d.bundle import DecisionBundle, choice_answer, softmax, turn_end_answer
from sense.core.encoder import ask_tokenizer, load_ask_model
from sense.core.jsonl import read_jsonl
from sense.core.paths import ASK_TOKENIZER, DIST
from sense.core.calibrate import f1_threshold, fit_sigmoid_temperature, fit_temperature, sigmoid, unsure_below
from sense.d.jobs import (CONVERSATION_CLASSES, CONVERSATION_QUESTIONS, ENTRY_FIRST_TOKENS, SURFACE_CLASSES, SURFACE_QUESTIONS, TURN_END_QUESTIONS,
                          first_tokens)
from sense.core.normalize import DECISION_TEXT_REPLACEMENTS, decision_entry_text, decision_reply_text, decision_screen_text

SCHEMA = "fab7.sense.decision/3"
NORMALIZER = "fab7.sense.decision.normalize/2"
SCREEN_LAST_LINES = 15
OUT_DIR = DIST / "sense-d"
GOLDEN_REPLIES = ["Done. The tests pass and the change is committed.",
                  "Here is the plan:\n1. Add the parser.\n2. Test it.\nShould I proceed, or do you want changes first?"]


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


def fit_turn_end(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """A temperature, and the probability at or above which a reply asks its person: the best F1 on asking replies."""
    t = fit_sigmoid_temperature(np.asarray(logits), np.asarray(labels, dtype=np.float64))
    return {"temperature": t, "sure": round(f1_threshold(sigmoid(np.asarray(logits) / t), np.asarray(labels)), 4)}


def base_heads() -> list[dict[str, Any]]:
    """The three state heads with their questions, before calibration."""
    return [
        {"name": "surface", "kind": "choice", "text": "screen", "classes": SURFACE_CLASSES,
         "questions": [SURFACE_QUESTIONS[c][0] for c in SURFACE_CLASSES]},
        {"name": "conversation", "kind": "choice", "text": "entry", "cut": {"first": ENTRY_FIRST_TOKENS}, "classes": CONVERSATION_CLASSES,
         "questions": [CONVERSATION_QUESTIONS[c][0] for c in CONVERSATION_CLASSES]},
        {"name": "turn_end", "kind": "noul", "text": "reply", "questions": TURN_END_QUESTIONS[:1]},
    ]


def calibrate(bundle: DecisionBundle, by_job: dict[str, list[Any]]) -> dict[str, dict[str, Any]]:
    """Each head's settings, from the bundle's own int8 graph on held-out examples."""
    out: dict[str, dict[str, Any]] = {}
    for job, unsure in (("surface", True), ("conversation", False)):
        examples = by_job[job]
        logits = np.stack([bundle.head_logits(job, e["text"]) for e in examples])
        out[job] = fit_choice(logits, np.array([e["answer"] for e in examples]), unsure)
    replies = by_job["turn_end"]
    logits = np.array([bundle.turn_end_logit(e["text"]) for e in replies])
    out["turn_end"] = fit_turn_end(logits, np.array([int(e["label"]) for e in replies]))
    return out


def one_per_class(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        seen.setdefault(r["class_name"], r)
    return list(seen.values())


def logit_list(x: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in x]


def golden_rows(bundle: DecisionBundle, frames: list[dict[str, Any]], entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalizing rows, then one call per head with its rows, logits and answer."""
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

    for raw in GOLDEN_REPLIES:
        text = decision_reply_text(raw)
        rows.append({"head": "normalize", "kind": "reply", "raw": raw, "normalized": text})
        logit = bundle.turn_end_logit(text)
        p, asks = turn_end_answer(bundle.heads["turn_end"], logit)
        rows.append({"head": "turn_end", "text": text, "input_ids": bundle.rows(text, bundle.heads["turn_end"]["questions"]),
                     "logit": round(logit, 6), "expected": {"probability": p, "asks": asks}})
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
                           entries: list[dict[str, Any]], version: str = "0.2.0", base_model: str = "microsoft/deberta-v3-xsmall", tokenizer: Path = ASK_TOKENIZER,
                           trained_from: dict[str, str] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    export_weight_int8(LogitOnly(load_ask_model(checkpoint)), ["logit"], out_dir / "sense.int8.onnx")
    shutil.copyfile(tokenizer, out_dir / "tokenizer.json")
    write_manifest(out_dir, version, base_model, base_heads())

    fitted = calibrate(DecisionBundle(out_dir), calibration)
    heads = [{**h, **fitted.get(h["name"], {})} for h in base_heads()]
    write_manifest(out_dir, version, base_model, heads, trained_from)

    golden = golden_rows(DecisionBundle(out_dir), frames, entries)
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
    result = export_decision_bundle(args.checkpoint, args.out, calibration, frames, entries, args.version,
                                    trained_from=lineage(args.run) if args.run else None)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
