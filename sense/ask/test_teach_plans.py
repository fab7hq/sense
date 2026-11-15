"""Tests for sense/ask/teach_plans.py: a plan's candidate text, the prompts, and where the teachers' picks settle."""
from sense.ask.teach_plans import asks_prompt, candidate, label_prompt, settled

WS = {"id": "ws_1", "project": "Fillbook: an order-fill ledger", "plans": [
    {"slug": "fill-ledger", "title": "Fill ledger", "paragraph": "Status: active. Record every fill once.   " + "x" * 400},
    {"slug": "venue-config", "title": "Venue config", "paragraph": "Proposed. Move venue settings to YAML."}]}


def test_a_candidate_is_slug_title_and_its_paragraph_cut_to_300_characters():
    c = candidate(WS["plans"][0])
    assert c.startswith("fill-ledger: Fill ledger: Status: active. Record every fill once. x")
    assert len(c) == len("fill-ledger: Fill ledger: ") + 300


def test_the_prompts_list_the_plans_and_number_the_requests():
    assert "1. names one plan by its folder or slug" in asks_prompt(WS, ["names_plan", "unrelated"])
    p = label_prompt(WS, ["continue the ledger", "what time is it"])
    assert "- venue-config: Venue config: Proposed." in p and "=== 1 ===\nwhat time is it" in p


def test_agreement_settles_a_pick_and_the_judge_settles_the_rest():
    assert settled({"codex": "fill-ledger", "agy": "fill-ledger"}, {}) == "fill-ledger"
    assert settled({"codex": "fill-ledger", "agy": "none"}, {}) is None
    assert settled({"codex": "fill-ledger", "agy": "none"}, {"plan": "none"}) == "none"
