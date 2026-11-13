"""Tests for sense/e/train.py: the rows it learns from, and a short run that saves a model."""
import json

import pytest

from sense.e.train import candidates_by_ask, plans_by_ask, train

RULES = {"practice.kiss": {"text": "KISS: The change adds code.", "pack": "software-development"},
         "practice.drawdown_stop": {"text": "Drawdown Stop: The strategy trades real money.", "pack": "autonomous-trading"},
         "practice.simplest_model": {"text": "Simplest Model: The work introduces a model.", "pack": "machine-learning"}}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def ask(i, split="train", route="direct"):
    return {"kind": "ask", "id": f"a{i}", "text": f"train a small model for case {i}", "task": ["implement"], "result": "workspace_change",
            "effects": ["read", "write"], "route": route, "route_ambiguous": False, "source": "harness", "split": split}


@pytest.fixture
def labels(tmp_path):
    write(tmp_path / "ask.jsonl", [ask(i) for i in range(6)] + [ask(9, "calibration", "plan")])
    write(tmp_path / "rule.jsonl", [
        {"kind": "rule", "ask": f"a{i}", "rule": rule, "relevant": rule == "practice.simplest_model", "split": "train"}
        for i in range(6) for rule in ("practice.kiss", "practice.drawdown_stop", "practice.simplest_model", "practice.gone")])
    write(tmp_path / "plan.jsonl", [
        {"kind": "plan", "ask": "a1", "text": "continue the parser plan", "candidate": f"{slug}: {slug} plan: steps",
         "belongs": slug == "parser", "split": "train"} for slug in ("parser", "toile")])
    return tmp_path


def test_a_rule_the_convention_decides_or_no_pack_ships_is_not_learnt(labels):
    pairs = candidates_by_ask(labels, RULES, "train")
    assert pairs["a0"] == [("Drawdown Stop: The strategy trades real money.", False),
                           ("Simplest Model: The work introduces a model.", True)]


def test_plan_candidates_are_grouped_under_their_ask(labels):
    assert plans_by_ask(labels, "train") == {"a1": ("continue the parser plan", [("parser: parser plan: steps", True),
                                                                                  ("toile: toile plan: steps", False)])}


def test_the_heads_learn_at_their_own_rate():
    from sense.e.model import load_base
    from sense.e.train import HEAD_LEARNING_RATE, LEARNING_RATE, optimizer_for
    model = load_base()
    groups = optimizer_for(model).param_groups
    head = {id(p) for p in model.heads.parameters()} | {id(model.rule_scale), id(model.plan_bias)}
    assert [g["lr"] for g in groups] == [LEARNING_RATE, HEAD_LEARNING_RATE]
    assert {id(p) for p in groups[1]["params"]} >= head and not head & {id(p) for p in groups[0]["params"]}
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))


def test_a_short_run_saves_a_model_and_scores_calibration(labels, tmp_path):
    out = train(labels, RULES, tmp_path / "model.pt", max_steps=2, batch_size=4)
    assert (tmp_path / "model.pt").exists()
    assert out["steps"] == 2 and set(out["scores"]) >= {"ask_route_accuracy"}
