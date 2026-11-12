"""Tests for sense/d/bundle.py: reading each head's answer from the decision model's logits, as Weft does."""
import numpy as np

from sense.d.bundle import choice_answer, turn_end_answer
from sense.d.export import base_heads
from sense.d.jobs import turn_end_examples

CHOICE = {"name": "surface", "kind": "choice", "classes": ["a", "b", "c"], "temperature": 2.0, "unsure_below": 0.6}


def test_a_choice_is_the_top_option_or_unsure_below_its_cut():
    sure, probs = choice_answer(CHOICE, np.array([6.0, 0.0, 0.0]))
    assert sure == "a" and abs(probs.sum() - 1) < 1e-6
    unsure, _ = choice_answer(CHOICE, np.array([0.4, 0.0, 0.0]))
    assert unsure == "unsure"
    assert choice_answer({**CHOICE, "unsure_below": 0.0}, np.array([0.4, 0.0, 0.0]))[0] == "a"


def test_the_temperature_scales_the_logits_before_the_softmax():
    _, probs = choice_answer(CHOICE, np.array([2.0, 0.0, 0.0]))
    expected = np.exp([1.0, 0.0, 0.0]) / np.exp([1.0, 0.0, 0.0]).sum()
    assert np.allclose(probs, expected)


def test_the_bundle_has_the_three_state_heads_only():
    heads = base_heads()
    assert [h["name"] for h in heads] == ["surface", "conversation", "turn_end"]
    turn_end = heads[2]
    assert turn_end["kind"] == "noul" and turn_end["text"] == "reply" and len(turn_end["questions"]) == 1


def test_a_turn_end_row_is_one_question_on_the_reply_alone():
    [e] = turn_end_examples([{"text": "x" * 1300 + "\nApprove to proceed?", "asks": True, "harness": "antigravity"}])
    assert e["job"] == "turn_end" and e["kind"] == "noul" and e["label"] == 1.0
    assert e["text"].endswith("x ↵ Approve to proceed?") and not e["text"].startswith("antigravity")


def test_a_turn_end_asks_at_or_above_its_sure_cut_and_says_nothing_below():
    spec = {"temperature": 1.0, "sure": 0.8}
    assert turn_end_answer(spec, 3.0) == (round(float(1 / (1 + np.exp(-3.0))), 6), True)
    assert turn_end_answer(spec, 0.0)[1] is False


def test_the_golden_logits_are_made_on_the_onnx_runtime_weft_links():
    """Golden logits hold to 1e-4 only within one ONNX Runtime; Weft's `ort` links 1.31 too."""
    import onnxruntime

    assert onnxruntime.__version__.startswith("1.31."), onnxruntime.__version__
