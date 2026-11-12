"""Reads a sense-d bundle as a runtime does (spec/bundle.md): one graph, one tokenizer, each state head's
questions and calibration from the manifest, every row `[CLS] text [SEP] question [SEP]` read as one logit.
It reads the state heads of any bundle that has them, so an older bundle can be reported beside a new one."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from sense.core.encoder import ask_tokenizer, question_row_ids

OUTPUTS = ["logit"]
# Rows per pass: a call's rows are independent, so a long one runs in passes of this many.
ROWS_PER_PASS = 64


def session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Otherwise ONNX Runtime fuses each weight's DequantizeLinear into a matmul that quantizes the
    # activations by batch, and a row's answer would move with its batch mates again.
    opts.add_session_config_entry("session.disable_quant_qdq", "1")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def choice_answer(spec: dict[str, Any], logits: np.ndarray) -> tuple[str, np.ndarray]:
    """The top option, or "unsure" when its probability is below the head's `unsure_below`."""
    probs = softmax(np.asarray(logits, dtype=np.float64) / spec["temperature"])
    top = int(probs.argmax())
    return ("unsure" if probs[top] < spec.get("unsure_below", 0.0) else spec["classes"][top]), probs


def turn_end_answer(spec: dict[str, Any], logit: float) -> tuple[float, bool]:
    """The probability that a reply asks its person, and whether it does: at or above the head's sure cut."""
    p = float(sigmoid(logit / spec["temperature"]))
    return round(p, 6), p >= spec["sure"]


class DecisionBundle:
    def __init__(self, bundle_dir: Path) -> None:
        self.dir = Path(bundle_dir)
        self.manifest: dict[str, Any] = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.heads = {h["name"]: h for h in self.manifest["heads"]}
        self.session = session(self.dir / self.manifest["files"]["model"]["path"])
        self.tokenizer = ask_tokenizer(self.dir / self.manifest["files"]["tokenizer"]["path"])

    def run(self, rows: list[list[int]]) -> np.ndarray:
        """Each row's logit, in passes of `ROWS_PER_PASS` rows padded with 0."""
        logits = []
        for start in range(0, len(rows), ROWS_PER_PASS):
            part = rows[start : start + ROWS_PER_PASS]
            width = max(len(r) for r in part)
            feeds = {
                "input_ids": np.array([r + [0] * (width - len(r)) for r in part], dtype=np.int64),
                "attention_mask": np.array([[1] * len(r) + [0] * (width - len(r)) for r in part], dtype=np.int64),
            }
            logits.append(self.session.run(OUTPUTS, feeds)[0])
        return np.concatenate(logits)

    def rows(self, text: str, questions: list[str]) -> list[list[int]]:
        return [question_row_ids(self.tokenizer, text, q) for q in questions]

    def head_logits(self, head: str, text: str) -> np.ndarray:
        """A choice head's logits for one text, one per class question."""
        return self.run(self.rows(text, self.heads[head]["questions"]))

    def turn_end_logit(self, reply: str) -> float:
        """The turn-end head's logit for a reply already normalized as the head reads it."""
        return float(self.run(self.rows(reply, self.heads["turn_end"]["questions"]))[0])
