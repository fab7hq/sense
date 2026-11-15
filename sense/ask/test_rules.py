"""Tests for sense/ask/rules.py: the convention's rules, and the rule loss."""
import numpy as np
import torch
import torch.nn.functional as F

from sense.ask.rules import CONVENTION_RULES, convention_rules, pair_loss, proposal_scores


def test_the_loss_is_half_pair_cross_entropy_and_half_softmax_over_the_candidates():
    logits = torch.tensor([2.0, -1.0, 0.5])
    relevant = torch.tensor([1.0, 0.0, 0.0])
    bce = F.binary_cross_entropy_with_logits(logits, relevant)
    softmax = -torch.log_softmax(logits, dim=0)[0]
    assert torch.allclose(pair_loss([logits], [relevant]), 0.5 * bce + 0.5 * softmax)
    # An intent with no ticked rule has no softmax term.
    nothing = torch.zeros(3)
    assert torch.allclose(
        pair_loss([logits], [nothing]), 0.5 * F.binary_cross_entropy_with_logits(logits, nothing)
    )


def test_the_convention_decides_seven_rules_from_task_and_effects():
    assert convention_rules(["implement"], ["read", "write"]) == {"practice.kiss", "practice.yagni", "practice.gall", "practice.boy_scout"}
    assert convention_rules(["diagnose", "implement"], ["read", "execute"]) == {"practice.pesticide"}
    assert convention_rules(["operate"], ["external_effect"]) == {"practice.murphy"}
    assert convention_rules(["plan"], ["write"]) == {"practice.goodhart"}
    assert convention_rules(["plan", "operate"], ["read"]) == set()
    assert sum(len(entry["rules"]) for entry in CONVENTION_RULES) == 7


def test_convention_rules_score_one_or_zero_and_the_rest_keep_their_questions_probability():
    scores = proposal_scores(["practice.kiss", "practice.dry", "practice.gall"], np.array([0.1, 0.6, 0.9]), {"practice.kiss"})
    assert scores.tolist() == [1.0, 0.6, 0.0]


def test_a_rule_document_is_its_label_and_when_with_its_pack(tmp_path):
    from sense.ask.rules import rule_documents
    (tmp_path / "ml.toml").write_text('domain = "machine-learning"\n[[entries]]\nid = "practice.simplest_model"\n'
                                      'label = "Simplest Model"\nwhen = "The work introduces a model."\ntext = "Ship small."\n')
    assert rule_documents(tmp_path) == {"practice.simplest_model": {"text": "Simplest Model: The work introduces a model.",
                                                                   "pack": "machine-learning"}}


def test_a_taught_pack_gives_training_its_rules_under_its_own_domain(tmp_path):
    import json
    from sense.ask.rules import taught_rule_documents
    packs = tmp_path / "packs.jsonl"
    packs.write_text(json.dumps({"domain": "mobile-apps", "rules": [
        {"id": "taught.mobile-apps.offline_first", "label": "Offline First", "when": "The screen loads remote data.", "text": "Cache it."}]}) + "\n")
    assert taught_rule_documents(packs) == {"taught.mobile-apps.offline_first": {"text": "Offline First: The screen loads remote data.", "pack": "mobile-apps"}}
    assert taught_rule_documents(tmp_path / "none.jsonl") == {}
