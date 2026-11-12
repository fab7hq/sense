"""Reads a sense-d bundle as a runtime does (spec/bundle.md): one graph, one tokenizer, every head's
questions and calibration from the manifest, every row `[CLS] text [SEP] question [SEP]` read as one logit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from sense.core.encoder import ask_tokenizer, question_row_ids
from sense.e.asks import derive_result

OUTPUTS = ["logit"]
# Rows per pass: a call's rows are independent, so a long one runs in passes of this many.
ROWS_PER_PASS = 64
ASK_QUESTION_HEADS = ("ask_task", "ask_effects", "ask_route")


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


def noul_answer(spec: dict[str, Any], logits: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The classes whose probability reaches their own threshold."""
    probs = sigmoid(np.asarray(logits) / spec["temperature"])
    return [c for c, p, t in zip(spec["classes"], probs, spec["thresholds"]) if p >= t], probs


def recall_answer(spec: dict[str, Any], logit: float) -> tuple[float, bool]:
    """The probability that the window does the requirement, and whether it is flagged as not doing it."""
    p = float(sigmoid(logit / spec["temperature"]))
    return p, p <= spec["flag_below"]


def turn_end_answer(spec: dict[str, Any], logit: float) -> tuple[float, bool]:
    """The probability that a reply asks its person, and whether it does: at or above the head's sure cut."""
    p = float(sigmoid(logit / spec["temperature"]))
    return round(p, 6), p >= spec["sure"]


def plan_default(spec: dict[str, Any], logits: dict[str, float]) -> str | None:
    """The plan an Ask's sheet holds by default: the top candidate, when at or above the sure cut and ahead of the
    runner-up by the margin (sense-harden spec/plan-pick.md §3); otherwise none."""
    probs = sorted(((float(sigmoid(z / spec["temperature"])), slug) for slug, z in logits.items()), reverse=True)
    if not probs:
        return None
    top, slug = probs[0]
    runner_up = probs[1][0] if len(probs) > 1 else 0.0
    return slug if top >= spec["sure"] and top - runner_up >= spec["margin"] else None


def convention_of(spec: dict[str, Any], task: list[str], effects: list[str]) -> set[str]:
    """The rules the manifest's convention decides from the Ask's task and effects."""
    on: set[str] = set()
    for entry in spec["convention"]:
        if set(entry["task"]) <= set(task) and (not entry["effects"] or set(entry["effects"]) & set(effects)):
            on.update(entry["rules"])
    return on


def convention_ids(spec: dict[str, Any]) -> set[str]:
    return {rule for entry in spec["convention"] for rule in entry["rules"]}


def proposed_rules(spec: dict[str, Any], task: list[str], effects: list[str], rule_logits: dict[str, float]) -> list[str]:
    """The convention's rules for this Ask, and each other rule whose question reaches the head's threshold."""
    asked = {r for r, z in rule_logits.items() if r not in convention_ids(spec) and sigmoid(z / spec["temperature"]) >= spec["threshold"]}
    return sorted(convention_of(spec, task, effects) | asked)


def ask_answer(heads: dict[str, dict[str, Any]], logits: dict[str, np.ndarray]) -> dict[str, Any]:
    task, _ = noul_answer(heads["ask_task"], logits["ask_task"])
    effects, _ = noul_answer(heads["ask_effects"], logits["ask_effects"])
    route, probs = choice_answer(heads["ask_route"], logits["ask_route"])
    # The result follows from the top route, even when the route itself is shown as "unsure".
    top_route = heads["ask_route"]["classes"][int(probs.argmax())]
    return {"ask_task": task, "ask_effects": effects, "ask_route": route, "ask_result": derive_result(top_route, set(task), set(effects))}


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
        """A choice or noul head's logits for one text, one per class question."""
        return self.run(self.rows(text, self.heads[head]["questions"]))

    def ask_logits(self, text: str) -> dict[str, np.ndarray]:
        """An Ask's three question heads from one call, in the manifest's question order."""
        questions = [q for h in ASK_QUESTION_HEADS for q in self.heads[h]["questions"]]
        logits, start, out = self.run(self.rows(text, questions)), 0, {}
        for h in ASK_QUESTION_HEADS:
            n = len(self.heads[h]["questions"])
            out[h], start = logits[start : start + n], start + n
        return out

    def rule_logits(self, text: str, whens: dict[str, str]) -> dict[str, float]:
        """One row per candidate rule, its question the rule's `when`."""
        if not whens:
            return {}
        return dict(zip(whens, self.run(self.rows(text, list(whens.values()))).tolist()))

    def turn_end_logit(self, reply: str) -> float:
        """The turn-end head's logit for a reply already normalized as the head reads it."""
        return float(self.run(self.rows(reply, self.heads["turn_end"]["questions"]))[0])

    def plan_logits(self, ask: str, candidates: dict[str, str]) -> dict[str, float]:
        """One row per candidate plan: the Ask's words, and the candidate's normalized text in the question."""
        if not candidates:
            return {}
        template = self.heads["plan"]["question_template"]
        logits = self.run(self.rows(ask, [template.format(candidate=c) for c in candidates.values()]))
        return dict(zip(candidates, logits.tolist()))

    def recall_logit(self, window: str, requirement: str) -> float:
        question = self.heads["recall_net"]["question_template"].format(requirement=requirement)
        return float(self.run(self.rows(window, [question]))[0])
