"""Tests for sense/d/export.py's calibration: each head's settings fitted on held-out answers."""
import numpy as np

from sense.d.export import fit_choice, fit_turn_end


def test_a_choice_head_gets_a_temperature_and_an_unsure_cut_below_which_answers_are_mostly_wrong():
    rng = np.random.default_rng(0)
    answers = rng.integers(0, 3, 200)
    logits = rng.normal(0, 0.3, (200, 3))
    logits[np.arange(150), answers[:150]] += 4.0  # confident and right
    spec = fit_choice(logits, answers, unsure=True)
    assert 0.3 <= spec["temperature"] <= 5.0
    assert 0.0 < spec["unsure_below"] < 1.0
    assert "unsure_below" not in fit_choice(logits, answers, unsure=False)


def test_a_turn_end_gets_a_temperature_and_a_sure_cut():
    logits = np.array([3.0, 2.5, 2.0, -1.0, -2.0, -3.0] * 5)
    labels = np.array([1, 1, 1, 0, 0, 0] * 5)
    fitted = fit_turn_end(logits, labels)
    assert set(fitted) == {"temperature", "sure"}
    assert fitted["temperature"] > 0 and 0 < fitted["sure"] < 1


def test_the_manifest_names_what_the_bundle_was_trained_from(tmp_path):
    import json
    from sense.d.export import write_manifest
    for name in ("sense.int8.onnx", "tokenizer.json"):
        (tmp_path / name).write_text("x")
    write_manifest(tmp_path, "0.3.0", "base", [], trained_from={"snapshot": "s", "run": "r", "commit": "c"})
    assert json.loads((tmp_path / "manifest.json").read_text())["trained_from"] == {"snapshot": "s", "run": "r", "commit": "c"}
    write_manifest(tmp_path, "0.3.0", "base", [])
    assert "trained_from" not in json.loads((tmp_path / "manifest.json").read_text())
