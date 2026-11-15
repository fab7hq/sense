"""sense-xs's report: the pieces that turn answers into its suites."""
import numpy as np

from sense.model.report import LIST_ITEM, bm25_pick, convention_scores, outcome, pick, route_suite


def test_the_plan_default_needs_the_sure_cut_and_the_margin():
    assert pick(np.array([0.9, 0.5]), 0.7, 0.15) == 0
    assert pick(np.array([0.9, 0.8]), 0.7, 0.15) is None
    assert pick(np.array([0.6, 0.1]), 0.7, 0.15) is None


def test_a_plan_outcome_is_right_wrong_or_none_by_the_case_kind():
    named = {"case": "names_plan", "belongs": [False, True]}
    new = {"case": "new_plan", "belongs": [False, False]}
    assert [outcome(1, named), outcome(0, named), outcome(None, named)] == ["right", "wrong", "none"]
    assert [outcome(None, new), outcome(0, new)] == ["right", "wrong"]


def test_bm25_defaults_only_on_a_shared_word_that_leads():
    assert bm25_pick("continue the parser plan", ["parser: parser plan: steps", "toile: toile board"]) == 0
    assert bm25_pick("deploy the web app", ["parser: steps", "toile: board"]) is None


def test_a_listed_ask_is_two_or_more_items():
    assert len(LIST_ITEM.findall("Do these:\n- add a\n- add b")) >= 2
    assert len(LIST_ITEM.findall("1) add x 2) add y")) >= 2
    assert len(LIST_ITEM.findall("Add a dry-run flag - quickly.")) < 2


def test_route_and_convention_scores_read_against_gold():
    asks = [{"id": "a", "text": "1) add x 2) add y", "route": "goal", "route_ambiguous": False, "task": ["implement"], "effects": ["write"], "line": "owner"},
            {"id": "b", "text": "why", "route": "direct", "route_ambiguous": True, "task": ["question"], "effects": ["read"], "line": "owner"}]
    reads = {"a": {"ask_route": "goal", "route_p": {"goal": 0.7, "direct": 0.2}, "ask_task": ["implement"], "ask_effects": ["write"]},
             "b": {"ask_route": "unsure", "route_p": {"goal": 0.3, "direct": 0.3}, "ask_task": ["implement"], "ask_effects": ["write"]}}
    suite = route_suite(reads, asks)
    assert suite["lines"]["owner"]["accuracy"] == 1.0 and suite["lines"]["owner"]["ambiguous_right"] == 1.0
    assert suite["named"]["S4.a"] == {"holds": True, "asks": 1, "goal_above_direct": 1.0}
    kiss = convention_scores(reads, asks)["practice.kiss"]
    assert kiss["precision"] == 0.5 and kiss["recall"] == 1.0
