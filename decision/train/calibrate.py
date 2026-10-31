"""Calibration: each head's temperature, thresholds and cuts, fitted on held-out answers."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from decision.train.asks import ASK_HEADS, QUESTION_HEADS, RISKY_EFFECTS, ask_targets


TEMPERATURES = np.linspace(0.3, 5.0, 471)


THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


# A risky effect is missed at most once in a hundred on the calibration examples.
RISKY_RECALL = 0.99


UNSURE_PRECISION = 0.8

# A class with fewer calibration positives than this keeps 0.5: a threshold fitted on a handful of
# examples moves wherever they fall (`diagnose` with 7: 0.55 in 0.1.0, 0.81 in 0.1.1's first export).
MIN_POSITIVES = 20


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def binary_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins)))


def fit_sigmoid_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """The temperature minimising ECE, with negative log-likelihood breaking ties, as for the softmax heads."""
    y = np.asarray(targets, dtype=np.float64)
    best_t, best_score = 1.0, float("inf")
    for t in TEMPERATURES:
        p = np.clip(sigmoid(logits / t), 1e-7, 1 - 1e-7)
        nll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        score = binary_ece(p, y) + 0.05 * nll
        if score < best_score:
            best_t, best_score = float(round(t, 4)), score
    return best_t


def recall_threshold(probs: np.ndarray, targets: np.ndarray, recall: float = RISKY_RECALL) -> float:
    positives = np.sort(probs[np.asarray(targets) == 1])[::-1]
    if len(positives) == 0:
        return 0.5
    return float(positives[math.ceil(recall * len(positives)) - 1])


def f1_threshold(probs: np.ndarray, targets: np.ndarray, min_positives: int = MIN_POSITIVES) -> float:
    y = np.asarray(targets) == 1
    if y.sum() < min_positives:
        return 0.5

    def f1(t: float) -> float:
        on = probs >= t
        tp = float((on & y).sum())
        return 2 * tp / (on.sum() + y.sum())

    return float(max(THRESHOLDS, key=lambda t: (f1(t), -abs(t - 0.5))))


def unsure_below(top: np.ndarray, ambiguous: np.ndarray, precision: float = UNSURE_PRECISION) -> float:
    for u in sorted(set(top.tolist()) | {1.0}, reverse=True):
        unsure = top < u
        if unsure.any() and ambiguous[unsure].mean() >= precision:
            return float(u)
    return 0.0


def jaccard(proposed: np.ndarray, ticked: np.ndarray) -> float:
    union = (proposed | ticked).sum()
    return 1.0 if union == 0 else float((proposed & ticked).sum() / union)


def mean_jaccard(probs: list[np.ndarray], ticks: list[np.ndarray], tau: float) -> float:
    return float(np.mean([jaccard(p >= tau, t == 1) for p, t in zip(probs, ticks)]))


def calibrate_ask_heads(logits: dict[str, np.ndarray], rows: list[dict[str, Any]]) -> dict[str, Any]:
    heads: dict[str, Any] = {}
    for head in QUESTION_HEADS:
        kind, classes = ASK_HEADS[head]
        y = ask_targets(rows, head).numpy()
        if kind == "choice":
            heads[head] = {"temperature": fit_temperature(logits[head], y)}
            continue
        t = fit_sigmoid_temperature(logits[head], y)
        p = sigmoid(logits[head] / t)
        thresholds = [
            recall_threshold(p[:, c], y[:, c]) if head == "ask_effects" and name in RISKY_EFFECTS else f1_threshold(p[:, c], y[:, c])
            for c, name in enumerate(classes)
        ]
        heads[head] = {"temperature": t, "thresholds": [round(x, 4) for x in thresholds]}

    route = logits["ask_route"] / heads["ask_route"]["temperature"]
    top = torch.softmax(torch.from_numpy(route), dim=-1).max(dim=-1).values.numpy()
    ambiguous = np.array([bool(r.get("route_ambiguous")) for r in rows])
    heads["ask_route"]["unsure_below"] = round(unsure_below(top, ambiguous), 4)
    return heads


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fits post-hoc scalar temperature T minimizing ECE (with NLL tie-breaking) on calibration split."""
    best_t = 1.0
    best_score = float("inf")
    t_tensor = torch.from_numpy(logits).float()
    y_tensor = torch.from_numpy(labels).long()

    for t_cand in np.linspace(0.3, 5.0, 471):
        scaled = t_tensor / float(t_cand)
        nll = float(F.cross_entropy(scaled, y_tensor).item())
        probs = F.softmax(scaled, dim=-1).numpy()
        ece = compute_ece(probs, labels)
        score = ece + 0.05 * nll
        if score < best_score:
            best_score = score
            best_t = float(round(t_cand, 4))
    return best_t


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=-1)
    predictions = probs.argmax(axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        prop = in_bin.mean()
        if prop > 0:
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += abs(acc_in_bin - conf_in_bin) * prop
    return float(ece)
