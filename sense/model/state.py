"""The `state` adapter's heads (`surface`, `conversation`, `turn_end`): their questions, how each answer is read,
their calibration on the shipped int8 graph, and the golden rows a runtime is checked against.

Calibration is fitted on calibration examples whose text training never saw. Golden rows use HostLab screens and
transcript entries and made-up replies, never the owner's own rows.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from sense.core.calibrate import f1_threshold, fit_sigmoid_temperature, fit_temperature, unsure_below
from sense.core.normalize import decision_entry_text, decision_reply_text, decision_screen_text
from sense.state.jobs import (CONVERSATION_CLASSES, CONVERSATION_QUESTIONS, ENTRY_FIRST_TOKENS, SURFACE_CLASSES, SURFACE_QUESTIONS,
                              TURN_END_QUESTIONS, first_tokens)

NORMALIZER = "fab7.sense.decision.normalize/2"
SCREEN_LAST_LINES = 15
TOLERANCE = 1e-4
# The calibration each head's answer reads.
CALIBRATION = {"surface": ("temperature", "unsure_below"), "conversation": ("temperature",), "turn_end": ("temperature", "sure")}
GOLDEN_REPLIES = ["Done. The tests pass and the change is committed.",
                  "Here is the plan:\n1. Add the parser.\n2. Test it.\nShould I proceed, or do you want changes first?"]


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


def base_heads() -> list[dict[str, Any]]:
    """The three state heads with their questions, before calibration."""
    return [
        {"name": "surface", "kind": "choice", "text": "screen", "classes": SURFACE_CLASSES,
         "questions": [SURFACE_QUESTIONS[c][0] for c in SURFACE_CLASSES]},
        {"name": "conversation", "kind": "choice", "text": "entry", "cut": {"first": ENTRY_FIRST_TOKENS}, "classes": CONVERSATION_CLASSES,
         "questions": [CONVERSATION_QUESTIONS[c][0] for c in CONVERSATION_CLASSES]},
        {"name": "turn_end", "kind": "noul", "text": "reply", "questions": TURN_END_QUESTIONS[:1]},
    ]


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


def calibrate(view: Any, by_job: dict[str, list[Any]]) -> dict[str, dict[str, Any]]:
    """Each head's settings, from the adapter on the int8 graph, on held-out examples."""
    out: dict[str, dict[str, Any]] = {}
    for job, unsure in (("surface", True), ("conversation", False)):
        examples = by_job[job]
        logits = np.stack([view.head_logits(job, e["text"]) for e in examples])
        out[job] = fit_choice(logits, np.array([e["answer"] for e in examples]), unsure)
    replies = by_job["turn_end"]
    logits = np.array([view.turn_end_logit(e["text"]) for e in replies])
    out["turn_end"] = fit_turn_end(logits, np.array([int(e["label"]) for e in replies]))
    return out


def one_per_class(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        seen.setdefault(r["class_name"], r)
    return list(seen.values())


def logit_list(x: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in x]


def first_tokens_text(view: Any, text: str) -> str:
    """The entry cut to its first tokens, as the conversation head's `cut` says."""
    return first_tokens(view.tokenizer, text, view.heads["conversation"]["cut"]["first"])


def golden_rows(view: Any, frames: list[dict[str, Any]], entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalizing rows, then one call per head with its rows, logits and answer."""
    rows: list[dict[str, Any]] = []
    for frame in frames:
        rows.append({"head": "normalize", "kind": "screen", "raw": frame, "normalized": decision_screen_text(frame, SCREEN_LAST_LINES)})
    for e in entries:
        raw = {k: e[k] for k in ("harness", "entry_type", "entry_snippet")}
        rows.append({"head": "normalize", "kind": "entry", "raw": raw, "normalized": decision_entry_text(**raw)})
    for head, texts in (("surface", [decision_screen_text(f, SCREEN_LAST_LINES) for f in frames]),
                        ("conversation", [first_tokens_text(view, decision_entry_text(e["harness"], e["entry_type"], e["entry_snippet"])) for e in entries])):
        for text in texts:
            logits = view.head_logits(head, text)
            rows.append({"head": head, "text": text, "input_ids": view.rows(text, view.heads[head]["questions"]),
                         "logits": logit_list(logits), "expected": choice_answer(view.heads[head], logits)[0]})
    for raw in GOLDEN_REPLIES:
        text = decision_reply_text(raw)
        rows.append({"head": "normalize", "kind": "reply", "raw": raw, "normalized": text})
        logit = view.turn_end_logit(text)
        p, asks = turn_end_answer(view.heads["turn_end"], logit)
        rows.append({"head": "turn_end", "text": text, "input_ids": view.rows(text, view.heads["turn_end"]["questions"]),
                     "logit": round(logit, 6), "expected": {"probability": p, "asks": asks}})
    return rows


def close(a: Any, b: Any) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=TOLERANCE, rtol=0))


def golden_errors(view: Any, rows: list[dict[str, Any]]) -> list[str]:
    """Each golden row read again: its normalized text, rows, logits and answer."""
    errors = []
    for i, row in enumerate(rows):
        head, where = row["head"], f"golden row {i} ({row['head']})"
        if head == "normalize":
            raw = row["raw"]
            if row["kind"] == "screen":
                got = decision_screen_text(raw, view.manifest["normalize"]["screen_last_lines"])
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
            spec = view.heads[head]
            ids = view.rows(row["text"], spec["questions"])
            logits = view.run(ids)
            ok = ids == row["input_ids"] and close(logits, row["logits"]) and choice_answer(spec, logits)[0] == row["expected"]
        elif head == "turn_end":
            ids = view.rows(row["text"], view.heads[head]["questions"])
            logit = view.turn_end_logit(row["text"])
            ok = ids == row["input_ids"] and close(logit, row["logit"]) and turn_end_answer(view.heads[head], logit)[1] == row["expected"]["asks"]
        else:
            errors.append(f"{where}: unknown head")
            continue
        if not ok:
            errors.append(f"{where}: rows, logits or answer differ")
    return errors
