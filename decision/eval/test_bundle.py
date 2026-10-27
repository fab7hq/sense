"""Tests for decision/eval/bundle.py: reading each kind of answer from the decision model's logits, as Weft does."""
import numpy as np

from decision.eval.bundle import ask_answer, choice_answer, noul_answer, proposed_rules, recall_answer
from decision.train.asks import ASK_HEADS

CHOICE = {"name": "surface", "kind": "choice", "classes": ["a", "b", "c"], "temperature": 2.0, "unsure_below": 0.6}
NOUL = {"name": "ask_effects", "kind": "noul", "classes": ["read", "write"], "temperature": 1.0, "thresholds": [0.5, 0.2]}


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


def test_a_noul_head_turns_on_each_class_at_its_own_threshold():
    on, probs = noul_answer(NOUL, np.array([0.0, -1.0]))
    assert on == ["read", "write"] and np.allclose(probs, [0.5, 1 / (1 + np.e)])
    assert noul_answer(NOUL, np.array([-0.1, -2.0]))[0] == []


def test_a_window_is_flagged_at_or_below_its_cut():
    spec = {"name": "recall_net", "kind": "noul_per_item", "temperature": 1.0, "flag_below": 0.3}
    assert recall_answer(spec, 0.0) == (0.5, False)
    p, flagged = recall_answer(spec, -2.0)
    assert flagged and abs(p - 1 / (1 + np.e ** 2)) < 1e-9


def test_rules_the_convention_decides_are_proposed_without_asking():
    spec = {"name": "rule_relevance", "temperature": 1.0, "threshold": 0.5,
            "convention": [{"rules": ["practice.kiss"], "task": ["implement"], "effects": ["write"]}]}
    proposed = proposed_rules(spec, ["implement"], ["write"], {"practice.dry": 2.0, "practice.occam": -2.0})
    assert proposed == ["practice.dry", "practice.kiss"]
    assert proposed_rules(spec, ["question"], ["read"], {"practice.dry": -2.0}) == []


def test_an_ask_reads_its_three_heads_and_derives_its_result():
    heads = {
        "ask_task": {"kind": "noul", "classes": ASK_HEADS["ask_task"][1], "temperature": 1.0, "thresholds": [0.5] * 9},
        "ask_effects": {"kind": "noul", "classes": ASK_HEADS["ask_effects"][1], "temperature": 1.0, "thresholds": [0.5] * 4},
        "ask_route": {"kind": "choice", "classes": ASK_HEADS["ask_route"][1], "temperature": 1.0, "unsure_below": 0.0},
    }
    task = np.full(9, -5.0); task[4] = 5.0
    effects = np.array([5.0, 5.0, -5.0, -5.0])
    route = np.array([5.0, 0.0, 0.0, 0.0])
    answer = ask_answer(heads, {"ask_task": task, "ask_effects": effects, "ask_route": route})
    assert answer["ask_task"] == ["implement"] and answer["ask_effects"] == ["read", "write"]
    assert answer["ask_route"] == "direct" and answer["ask_result"] == "workspace_change"


def test_the_golden_logits_are_made_on_the_onnx_runtime_weft_links():
    """Golden logits hold to 1e-4 only within one ONNX Runtime; Weft's `ort` links 1.31 too."""
    import onnxruntime

    assert onnxruntime.__version__.startswith("1.31."), onnxruntime.__version__
