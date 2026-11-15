"""Reads a sense-xs bundle as a runtime does (spec/sense-xs.md §5–§6): one session on the int8 base, each adapter
loaded once, each run naming one adapter; every row `[CLS] text [SEP] question [SEP]` read as one logit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from sense.core.encoder import ask_tokenizer, question_row_ids
from sense.core.onnx_int8 import session
from sense.model.state import sigmoid, softmax
from sense.ask.asks import derive_result
from sense.model.rows import ask_rows, document_rows, memory_term

OUTPUTS = ["logit"]
ROWS_PER_PASS = 64
# The adapter tensors are graph inputs on purpose; ONNX Runtime warns about each one otherwise.
ort.set_default_logger_severity(3)


class XsBundle:
    def __init__(self, bundle_dir: Path) -> None:
        self.dir = Path(bundle_dir)
        self.manifest: dict[str, Any] = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.session = session(self.dir / self.manifest["files"]["model"]["path"])
        self.tokenizer = ask_tokenizer(self.dir / self.manifest["files"]["tokenizer"]["path"])
        self.heads = {a["name"]: {h["name"]: h for h in a["heads"]} for a in self.manifest["adapters"]}
        # RunOptions holds a raw pointer to its adapter: each loaded adapter lives as long as the bundle.
        self._loaded: dict[str, ort.LoraAdapter] = {}
        self._options: dict[str, ort.RunOptions] = {}
        for a in self.manifest["adapters"]:
            lora = ort.LoraAdapter()
            lora.Load(str(self.dir / a["file"]))
            options = ort.RunOptions()
            options.add_active_adapter(lora)
            self._loaded[a["name"]], self._options[a["name"]] = lora, options

    def run(self, adapter: str, rows: list[list[int]]) -> np.ndarray:
        """Each row's logit under one adapter, in passes of `ROWS_PER_PASS` rows padded with 0."""
        out = []
        for start in range(0, len(rows), ROWS_PER_PASS):
            part = rows[start : start + ROWS_PER_PASS]
            width = max(len(r) for r in part)
            feeds = {"input_ids": np.array([r + [0] * (width - len(r)) for r in part], dtype=np.int64),
                     "attention_mask": np.array([[1] * len(r) + [0] * (width - len(r)) for r in part], dtype=np.int64)}
            out.append(self.session.run(OUTPUTS, feeds, run_options=self._options[adapter])[0])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def view(self, adapter: str) -> "AdapterView":
        return AdapterView(self, adapter)

    # The `ask` adapter.

    def ask_logits(self, text: str) -> dict[str, np.ndarray]:
        heads = [h for h in self.heads["ask"].values() if h["kind"] in ("noul", "choice")]
        logits = self.run("ask", ask_rows(self.tokenizer, text, [q for h in heads for q in h["questions"]]))
        out, start = {}, 0
        for h in heads:
            out[h["name"]] = logits[start : start + len(h["questions"])]
            start += len(h["questions"])
        return out

    def ask(self, text: str) -> dict[str, Any]:
        """Task and effects (each class on at or above its threshold), the route (or unsure), and the result they give."""
        logits, heads, out = self.ask_logits(text), self.heads["ask"], {}
        for name in ("ask_task", "ask_effects"):
            spec = heads[name]
            p = sigmoid(logits[name] / spec["temperature"])
            out[name] = [c for c, pc, t in zip(spec["classes"], p, spec["thresholds"]) if pc >= t]
        spec = heads["ask_route"]
        probs = softmax(logits["ask_route"].astype(np.float64) / spec["temperature"])
        top = spec["classes"][int(probs.argmax())]
        out["ask_route"] = "unsure" if probs.max() < spec.get("unsure_below", 0.0) else top
        out["ask_result"] = derive_result(top, set(out["ask_task"]), set(out["ask_effects"]))
        return out

    def document_logits(self, head: str, text: str, documents: list[str]) -> np.ndarray:
        return self.run("ask", document_rows(self.tokenizer, text, self.heads["ask"][head]["question"], documents))

    def rule_probabilities(self, text: str, rules: list[str], counts: list[tuple[int, int] | None] | None = None) -> np.ndarray:
        """Each rule's p = σ(logit / T + w·m); m from the rule's (kept, candidate) counts, 0 without them."""
        spec = self.heads["ask"]["rule_relevance"]
        z = self.document_logits("rule_relevance", text, rules) / spec["temperature"]
        memory = spec.get("memory")
        if memory and counts:
            z = z + np.array([memory["w"] * memory_term(c[0], c[1], memory["a"]) if c else 0.0 for c in counts])
        return sigmoid(z)

    def plan_pick(self, text: str, candidates: list[str]) -> tuple[np.ndarray, int | None]:
        """Every candidate's p; the top one picked when it is sure and leads the next by the margin."""
        spec = self.heads["ask"]["plan"]
        p = sigmoid(self.document_logits("plan", text, candidates) / spec["temperature"])
        order = np.argsort(-p)
        lead = p[order[0]] - (p[order[1]] if len(p) > 1 else 0.0)
        return p, int(order[0]) if p[order[0]] >= spec["sure"] and lead >= spec["margin"] else None


class AdapterView:
    """One adapter of the bundle read as one model with its own heads, so the state heads' calibration, golden rows and
    checks read the `state` adapter unchanged."""

    def __init__(self, bundle: XsBundle, adapter: str) -> None:
        self.bundle, self.adapter = bundle, adapter
        self.manifest, self.tokenizer, self.heads = bundle.manifest, bundle.tokenizer, bundle.heads[adapter]

    def run(self, rows: list[list[int]]) -> np.ndarray:
        return self.bundle.run(self.adapter, rows)

    def rows(self, text: str, questions: list[str]) -> list[list[int]]:
        return [question_row_ids(self.tokenizer, text, q) for q in questions]

    def head_logits(self, head: str, text: str) -> np.ndarray:
        return self.run(self.rows(text, self.heads[head]["questions"]))

    def turn_end_logit(self, reply: str) -> float:
        return float(self.run(self.rows(reply, self.heads["turn_end"]["questions"]))[0])
