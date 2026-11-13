"""Tests for sense/e/teach.py: the prompts the teachers get, their answers' shape, and where two teachers agree."""
from sense.e.teach import agreement, ask_id, label_prompt, label_schema, write_prompt, write_schema

RULES = {"practice.drawdown_stop": {"label": "Drawdown Stop", "when": "The strategy trades real money.", "text": "Stop at a set loss.",
                                    "pack": "autonomous-trading"},
         "practice.simplest_model": {"label": "Simplest Model", "when": "The work introduces a model.", "text": "Ship small first.",
                                     "pack": "machine-learning"}}


def test_an_asks_id_comes_from_its_words():
    assert ask_id("Fix the parser") == ask_id("Fix the parser") != ask_id("Fix the parser.")
    assert ask_id("Fix the parser").startswith("w_")


def test_the_write_prompt_names_the_domain_the_count_and_the_focus():
    p = write_prompt("machine-learning", "Building models.", 10, "Mostly plans.")
    assert "machine-learning" in p and "Building models." in p and "Write 10 requests" in p and "Mostly plans." in p
    s = write_schema(10)
    assert s["properties"]["requests"]["minItems"] == 10 == s["properties"]["requests"]["maxItems"]


def test_the_label_prompt_lists_every_rule_with_its_directive_and_numbers_the_asks():
    p = label_prompt(["Add a stop loss", "Pick a model"], RULES)
    assert "- practice.drawdown_stop: Drawdown Stop. When: The strategy trades real money. Rule: Stop at a set loss." in p
    assert "=== 0 ===\nAdd a stop loss" in p and "=== 1 ===\nPick a model" in p
    item = label_schema(2, RULES)["properties"]["labels"]["items"]
    assert item["properties"]["rules"]["items"]["enum"] == sorted(RULES)
    assert item["properties"]["route"]["enum"] == ["direct", "plan", "goal", "review"]


def test_agreement_is_per_field_and_per_rule():
    a = {"route": "plan", "route_ambiguous": False, "task": ["plan"], "effects": ["read", "write"], "rules": ["practice.simplest_model"]}
    b = {"route": "plan", "route_ambiguous": True, "task": ["plan", "research"], "effects": ["write", "read"], "rules": []}
    got = agreement(a, b, list(RULES))
    assert got["route"] and got["effects"] and not got["task"]
    assert got["rules"] == {"practice.drawdown_stop": True, "practice.simplest_model": False}
