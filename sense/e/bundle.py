"""Reads a sense-e bundle as a runtime does (sense-e-bundle.md): every text normalized by the manifest's table,
behind its kind's prompt, cut to its kind's tokens; one graph gives each row's embedding and, for an Ask, its heads."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from sense.core.onnx_int8 import session
from sense.d.bundle import sigmoid, softmax
from sense.e.asks import derive_result

OUTPUTS = ["embedding", "heads"]
ROWS_PER_PASS = 32


class EmbeddingBundle:
    def __init__(self, bundle_dir: Path) -> None:
        self.dir = Path(bundle_dir)
        self.manifest: dict[str, Any] = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.heads = {h["name"]: h for h in self.manifest["heads"]}
        self.session = session(self.dir / self.manifest["files"]["model"]["path"])
        self.tokenizer = Tokenizer.from_file(str(self.dir / self.manifest["files"]["tokenizer"]["path"]))
        self.table = self.manifest["normalize"]["replacements"]

    def normalized(self, text: str) -> str:
        return "".join(self.table.get(ch, ch) for ch in text)

    def row(self, kind: str, text: str) -> list[int]:
        ids = self.tokenizer.encode(self.manifest["prompts"][kind] + self.normalized(text)).ids
        limit = self.manifest["max_tokens"][kind]
        return ids if len(ids) <= limit else ids[: limit - 1] + [ids[-1]]

    def run(self, rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        embeddings, heads = [], []
        for start in range(0, len(rows), ROWS_PER_PASS):
            part = rows[start : start + ROWS_PER_PASS]
            width = max(len(r) for r in part)
            feeds = {"input_ids": np.array([r + [0] * (width - len(r)) for r in part], dtype=np.int64),
                     "attention_mask": np.array([[1] * len(r) + [0] * (width - len(r)) for r in part], dtype=np.int64)}
            e, h = self.session.run(OUTPUTS, feeds)
            embeddings.append(e)
            heads.append(h)
        return np.concatenate(embeddings), np.concatenate(heads)

    def embed(self, kind: str, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return self.run([self.row(kind, t) for t in texts])

    def head_logits(self, logits: np.ndarray, name: str) -> np.ndarray:
        spec = self.heads[name]
        return logits[..., spec["offset"] : spec["offset"] + len(spec["classes"])]

    def ask(self, text: str) -> dict[str, Any]:
        """Task and effects (each class on at or above its threshold), the route (or unsure), and the result they give."""
        _, logits = self.embed("ask", [text])
        out: dict[str, Any] = {}
        for name in ("ask_task", "ask_effects"):
            spec = self.heads[name]
            p = sigmoid(self.head_logits(logits[0], name) / spec["temperature"])
            out[name] = [c for c, pc, t in zip(spec["classes"], p, spec["thresholds"]) if pc >= t]
        spec = self.heads["ask_route"]
        probs = softmax(self.head_logits(logits[0], "ask_route").astype(np.float64) / spec["temperature"])
        out["ask_route"] = "unsure" if probs.max() < spec["unsure_below"] else spec["classes"][int(probs.argmax())]
        out["ask_result"] = derive_result(spec["classes"][int(probs.argmax())], set(out["ask_task"]), set(out["ask_effects"]))
        return out

    def similarity(self, name: str, ask: str, documents: list[str]) -> np.ndarray:
        spec = self.heads[name]
        a, _ = self.embed("ask", [ask])
        d, _ = self.embed("document", documents)
        return sigmoid(spec["scale"] * (d @ a[0] - spec["bias"]))

    def plan_pick(self, ask: str, candidates: list[str]) -> tuple[np.ndarray, int | None]:
        """Every candidate's p; the top one picked when it is sure and leads the next by the margin."""
        spec = self.heads["plan"]
        p = self.similarity("plan", ask, candidates)
        order = np.argsort(-p)
        lead = p[order[0]] - (p[order[1]] if len(p) > 1 else 0.0)
        return p, int(order[0]) if p[order[0]] >= spec["sure"] and lead >= spec["margin"] else None
