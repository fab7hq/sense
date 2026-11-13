"""Tests for sense/e/teacher_gold.py: what the readings agree on stands, the judge settles the rest, and gold rows follow."""
from sense.e.teacher_gold import gold_rows, packet

RULES = ["practice.a", "practice.b", "practice.c"]


def reading(route="plan", task=("plan",), effects=("read", "write"), rules=(), ambiguous=False):
    return {"route": route, "route_ambiguous": ambiguous, "task": list(task), "effects": list(effects), "rules": list(rules)}


def test_a_packet_holds_only_what_the_readings_split_on():
    readings = [reading(rules=["practice.a", "practice.b"]), reading(rules=["practice.a"]),
                reading(task=("plan", "research"), rules=["practice.a"]), reading(rules=["practice.a"])]
    p = packet(readings, RULES)
    assert p["agreed"] == {"route": "plan", "effects": ["read", "write"], "rules": {"practice.a": True, "practice.c": False}}
    assert p["split"] == {"task": [["plan"], ["plan"], ["plan", "research"], ["plan"]], "rules": {"practice.b": 1}}


def test_the_judge_settles_each_split_item_and_the_result_follows_the_labels():
    readings = [reading(rules=["practice.a", "practice.b"]), reading(rules=["practice.a"])]
    judged = {"task": ["plan"], "rule:practice.b": False}
    ask = {"id": "w_1", "text": "Plan the parser"}
    a, rules = gold_rows(ask, readings, judged, RULES, "test")
    assert a == {"kind": "ask", "id": "w_1", "text": "Plan the parser", "task": ["plan"], "result": "plan", "effects": ["read", "write"],
                 "route": "plan", "route_ambiguous": False, "source": "teachers", "labelled_by": "teachers", "split": "test"}
    assert [(r["rule"], r["relevant"]) for r in rules] == [("practice.a", True), ("practice.b", False), ("practice.c", False)]


def test_an_item_left_unjudged_keeps_the_ask_out():
    readings = [reading(route="plan"), reading(route="goal")]
    assert gold_rows({"id": "w_1", "text": "x"}, readings, {}, RULES, "train") is None


def test_a_judgement_overrides_even_what_the_readings_agree_on():
    readings = [reading(effects=("read", "write")), reading(effects=("read", "write"))]
    a, _ = gold_rows({"id": "w_1", "text": "Chosen route: review. turn this into a plan"}, readings, {"effects": ["read"]}, RULES, "train")
    assert a["effects"] == ["read"]
