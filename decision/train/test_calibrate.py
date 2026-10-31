"""Tests for decision/train/calibrate.py: temperatures, thresholds and the unsure cut."""
import numpy as np

from decision.train.calibrate import RISKY_RECALL, binary_ece, f1_threshold, fit_sigmoid_temperature, recall_threshold, unsure_below


def test_an_overconfident_sigmoid_head_gets_a_temperature_above_one():
    rng = np.random.default_rng(0)
    targets = rng.random((400, 2)) < 0.5
    # Right 70% of the time, but always at about 99.9% confidence.
    right = rng.random((400, 2)) < 0.7
    logits = np.where(targets == right, 7.0, -7.0)
    t = fit_sigmoid_temperature(logits, targets.astype(float))
    assert t > 1.0
    assert binary_ece(1 / (1 + np.exp(-logits / t)), targets) < binary_ece(1 / (1 + np.exp(-logits)), targets)


def test_risky_effects_aim_above_the_gate_on_the_calibration_split():
    # The calibration split is small, so its threshold aims past the 0.95 gate.
    assert RISKY_RECALL == 0.99


def test_the_recall_threshold_is_the_highest_that_keeps_the_recall():
    probs = np.array([0.9, 0.8, 0.3, 0.1])
    targets = np.array([1, 1, 1, 0])
    assert recall_threshold(probs, targets, recall=0.95) == 0.3
    assert recall_threshold(probs, targets, recall=0.6) == 0.8


def test_the_f1_threshold_separates_the_classes():
    probs = np.array([0.9, 0.7, 0.4, 0.2])
    targets = np.array([1, 1, 0, 0])
    t = f1_threshold(probs, targets, min_positives=1)
    assert 0.4 < t <= 0.7


def test_a_class_with_few_calibration_positives_keeps_one_half():
    probs = np.array([0.95, 0.9] + [0.1] * 40)
    targets = np.array([1, 1] + [0] * 40)
    assert f1_threshold(probs, targets) == 0.5
    many = np.array([0.9] * 25 + [0.7] * 25)
    assert f1_threshold(many, np.array([1] * 25 + [0] * 25)) != 0.5


def test_unsure_below_is_the_largest_value_where_most_unsure_answers_are_ambiguous_rows():
    top = np.array([0.4, 0.5, 0.55, 0.9, 0.95])
    ambiguous = np.array([True, True, False, False, False])
    assert unsure_below(top, ambiguous, precision=0.8) == 0.55
    # When no value reaches the precision, the head is never unsure.
    assert unsure_below(top, np.zeros(5, dtype=bool), precision=0.8) == 0.0
