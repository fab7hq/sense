"""Tests for sense/d/export.py's calibration: each head's settings fitted on held-out answers."""
import numpy as np

from sense.d.export import fit_choice, fit_recall, fit_rules

CONVENTION = [{"rules": ["practice.kiss"], "task": ["implement"], "effects": ["write"]}]


def test_a_choice_head_gets_a_temperature_and_an_unsure_cut_below_which_answers_are_mostly_wrong():
    rng = np.random.default_rng(0)
    answers = rng.integers(0, 3, 200)
    logits = rng.normal(0, 0.3, (200, 3))
    logits[np.arange(150), answers[:150]] += 4.0  # confident and right
    spec = fit_choice(logits, answers, unsure=True)
    assert 0.3 <= spec["temperature"] <= 5.0
    assert 0.0 < spec["unsure_below"] < 1.0
    assert "unsure_below" not in fit_choice(logits, answers, unsure=False)


def test_rules_get_a_temperature_and_the_threshold_with_the_best_jaccard():
    asks = [
        {"task": ["implement"], "effects": ["write"], "logits": {"practice.kiss": -9.0, "practice.dry": 3.0, "practice.occam": -3.0},
         "relevant": {"practice.kiss", "practice.dry"}},
        {"task": ["question"], "effects": ["read"], "logits": {"practice.dry": -3.0, "practice.occam": 1.0}, "relevant": {"practice.occam"}},
    ]
    spec = fit_rules(CONVENTION, asks)
    assert 0.3 <= spec["temperature"] <= 5.0
    p = lambda z: 1 / (1 + np.exp(-z / spec["temperature"]))
    assert p(1.0) >= spec["threshold"] > p(-3.0)


def test_recall_flags_windows_below_the_cut_that_best_finds_the_unexplained_ones():
    logits = np.array([4.0, 3.0, 2.5, -3.0, -2.5, -4.0])
    labels = np.array([1, 1, 1, 0, 0, 0])
    spec = fit_recall(logits, labels)
    p = 1 / (1 + np.exp(-logits / spec["temperature"]))
    assert ((p <= spec["flag_below"]) == (labels == 0)).all()


def test_the_manifest_names_what_the_bundle_was_trained_from(tmp_path):
    import json
    from sense.d.export import write_manifest
    for name in ("sense.int8.onnx", "tokenizer.json"):
        (tmp_path / name).write_text("x")
    write_manifest(tmp_path, "0.3.0", "base", [], trained_from={"snapshot": "s", "run": "r", "commit": "c"})
    assert json.loads((tmp_path / "manifest.json").read_text())["trained_from"] == {"snapshot": "s", "run": "r", "commit": "c"}
    write_manifest(tmp_path, "0.3.0", "base", [])
    assert "trained_from" not in json.loads((tmp_path / "manifest.json").read_text())
