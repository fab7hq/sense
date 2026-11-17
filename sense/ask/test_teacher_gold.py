"""Tests for sense/ask/teacher_gold.py: what the readings agree on stands, the judge settles the rest, and gold rows follow."""
from sense.ask.teacher_gold import gold_rows, packet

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


def test_a_rule_counts_from_the_latest_reading_that_was_given_it_as_it_reads_now(tmp_path, monkeypatch):
    import json
    import sense.ask.teacher_gold as G
    monkeypatch.setattr(G, "PRIVATE", tmp_path)
    (tmp_path / "readings").mkdir()
    (tmp_path / "rule-sets").mkdir()
    old, new = {"when": "old words", "text": "t"}, {"when": "new words", "text": "t"}
    (tmp_path / "rule-sets" / "s1.json").write_text(json.dumps({"r.a": old, "r.b": new}))
    (tmp_path / "rule-sets" / "s2.json").write_text(json.dumps({"r.a": new}))
    for teacher in ("codex", "agy"):
        (tmp_path / "readings" / f"{teacher}.r4.jsonl").write_text(
            json.dumps(reading() | {"ask": "w_1", "teacher": teacher, "rule_set": "s1", "rules": ["r.a", "r.b"], "at": "1"}) + "\n")
    now = {"w_1": {"r.a": new, "r.b": new}}
    assert G.all_readings({"w_1"}, now)["w_1"][0]["unread"] == ["r.a"], "r.a was read only in its old words"
    assert G.all_readings({"w_1"}, now, carry=True)["w_1"][0]["unread"] == ["r.a"], "a rule ticked before it was reworded is not carried"
    assert G.read_rules(G.all_readings({"w_1"}, now)["w_1"], ["r.a", "r.b"]) == ["r.b"], "an unread rule has no label"
    for teacher in ("codex", "agy"):
        with (tmp_path / "readings" / f"{teacher}.r6.jsonl").open("w") as f:
            f.write(json.dumps(reading() | {"ask": "w_1", "teacher": teacher, "rule_set": "s2", "rules": [], "at": "2"}) + "\n")
    got = G.all_readings({"w_1"}, now)
    assert [r["rules"] for r in got["w_1"]] == [["r.b"], ["r.b"]], "r.a from the new reading, r.b from the old one"
    assert got["w_1"][0]["unread"] == []


def test_carry_keeps_old_agreed_negatives_only_for_the_rules_named(tmp_path, monkeypatch):
    import json
    import sense.ask.teacher_gold as G
    monkeypatch.setattr(G, "PRIVATE", tmp_path)
    (tmp_path / "readings").mkdir()
    (tmp_path / "rule-sets").mkdir()
    old, new = {"when": "old words", "text": "t"}, {"when": "new words", "text": "t"}
    (tmp_path / "rule-sets" / "s1.json").write_text(json.dumps({"r.a": old, "r.b": old}))
    for teacher in ("codex", "agy"):
        (tmp_path / "readings" / f"{teacher}.r4.jsonl").write_text(
            json.dumps(reading() | {"ask": "w_1", "teacher": teacher, "rule_set": "s1", "rules": [], "at": "1"}) + "\n")
    now = {"w_1": {"r.a": new, "r.b": new}}
    assert G.all_readings({"w_1"}, now, carry=["r.a"])["w_1"][0]["unread"] == ["r.b"]
    assert G.all_readings({"w_1"}, now, carry=True)["w_1"][0]["unread"] == []


def test_cases_split_by_the_call_that_wrote_them_so_each_rule_has_its_share():
    from sense.ask.teacher_gold import case_splits
    cases = [{"id": f"w_{r}{c}{k}", "rule": r, "call": f"{r}{c}"} for r in "ab" for c in range(7) for k in range(2)]
    got = case_splits(cases)
    for r in "ab":
        by_call = {c: {got[f"w_{r}{c}{k}"] for k in range(2)} for c in range(7)}
        assert by_call == {0: {"test"}, 1: {"calibration"}, 2: {"train"}, 3: {"train"}, 4: {"train"}, 5: {"train"}, 6: {"test"}}


def test_a_rules_calls_take_turns_between_writers_so_each_writer_has_a_share_of_every_split():
    from sense.ask.teacher_gold import case_splits
    cases = [{"id": f"w_{r}{t}{c}", "domain": "d", "rule": r, "call": f"{r}{t}{c}", "written_by": t}
             for r in "ab" for t in ("codex", "agy") for c in range(3)]
    got = case_splits(cases)
    assert [got[f"w_a{t}{c}"] for t, c in (("agy", 0), ("codex", 0), ("agy", 1), ("codex", 1), ("agy", 2), ("codex", 2))] == \
        ["test", "calibration", "train", "train", "train", "train"]
    assert [got[f"w_b{t}{c}"] for t, c in (("codex", 0), ("agy", 0), ("codex", 1), ("agy", 1), ("codex", 2), ("agy", 2))] == \
        ["test", "calibration", "train", "train", "train", "train"]


def test_a_rule_left_out_by_the_judge_has_no_row_but_the_ask_stays():
    readings = [reading(rules=("practice.a",)), reading()]
    a, rules = gold_rows({"id": "w_1", "text": "x"}, readings, {"rule:practice.a": None}, RULES, "train")
    assert a["id"] == "w_1" and {r["rule"] for r in rules} == {"practice.b", "practice.c"}
