"""Tests for sense/ask/teach.py: the prompts the teachers get, their answers' shape, and where two teachers agree."""
from sense.ask.teach import agreement, ask_id, label_prompt, label_schema, write_prompt, write_schema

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


def write_packs(tmp_path):
    import json
    packs = tmp_path / "packs.jsonl"
    packs.write_text(json.dumps({"domain": "mobile-apps", "description": "Phone apps.", "rules": [
        {"id": "taught.mobile-apps.offline_first", "label": "Offline First", "when": "The screen loads remote data.", "text": "Cache it."}]}) + "\n")
    return packs


def test_a_taught_pack_adds_its_rules_only_to_its_own_domains_asks(tmp_path):
    from sense.ask.teach import teacher_rules
    packs = write_packs(tmp_path)
    base = teacher_rules(taught=packs)
    mobile = teacher_rules(domain="mobile-apps", taught=packs)
    assert "taught.mobile-apps.offline_first" not in base
    assert set(mobile) - set(base) == {"taught.mobile-apps.offline_first"}
    assert mobile["taught.mobile-apps.offline_first"]["pack"] == "mobile-apps"


def test_a_taught_packs_description_is_written_for_like_fab7s(tmp_path):
    from sense.ask.teach import packs
    got = packs(taught=write_packs(tmp_path))
    assert got["mobile-apps"] == "Phone apps." and "machine-learning" in got


def test_a_pack_answer_becomes_rules_with_ids_of_their_own():
    from sense.ask.teach import pack_prompt, pack_row, pack_schema
    p = pack_prompt("mobile-apps", "Phone and tablet apps.", 12)
    assert "mobile-apps" in p and "Phone and tablet apps." in p and "12 rules" in p
    assert pack_schema(12)["properties"]["rules"]["minItems"] == 12
    row = pack_row("codex", "mobile-apps", {"description": " Apps. ", "rules": [
        {"slug": "Offline First", "label": "Offline First", "when": "x", "text": " Cache\n it. "},
        {"slug": "offline_first", "label": "Dup", "when": "y", "text": "z"}]})
    assert row["domain"] == "mobile-apps" and row["description"] == "Apps." and row["written_by"] == "codex:gpt-6.1-terra"
    assert [(r["id"], r["text"]) for r in row["rules"]] == [("taught.mobile-apps.offline_first", "Cache it.")]


def test_rule_examples_ask_for_requests_where_each_rule_applies_and_near_misses_where_it_does_not():
    from sense.ask.teach import examples_prompt, examples_rows, examples_schema
    p = examples_prompt("autonomous-trading", RULES, 4)
    assert "practice.drawdown_stop: Drawdown Stop. When: The strategy trades real money. Rule: Stop at a set loss." in p and "4 requests" in p
    s = examples_schema(list(RULES), 4)
    item = s["properties"]["rules"]["items"]
    assert s["properties"]["rules"]["minItems"] == 2 and item["properties"]["rule"]["enum"] == sorted(RULES)
    assert item["properties"]["applies"]["minItems"] == 4 == item["properties"]["near_misses"]["minItems"]
    rows = examples_rows("agy", {"rules": [{"rule": "practice.drawdown_stop", "applies": [" Add a stop ", "Add a stop"], "near_misses": ["Plot PnL"]}]})
    assert [(r["rule"], r["text"], r["applies"]) for r in rows] == [("practice.drawdown_stop", "Add a stop", True), ("practice.drawdown_stop", "Plot PnL", False)]
    assert rows[0]["id"].startswith("x_") and rows[0]["written_by"] == "agy:gemini-4-hydrogen-medium"


PACK = {"practice.drawdown_stop": {"label": "Drawdown Stop", "when": "The strategy trades real money.", "text": "Stop at a set loss.",
                                   "pack": "autonomous-trading"},
        "practice.kill_switch": {"label": "Kill Switch", "when": "The work adds a way to stop trading.", "text": "Flatten all.",
                                 "pack": "autonomous-trading"},
        "practice.simplest_model": RULES["practice.simplest_model"]}


def test_a_case_prompt_names_its_rule_its_packs_other_rules_the_world_and_what_was_written():
    from sense.ask.teach import cases_prompt, cases_schema
    p = cases_prompt("autonomous-trading", "practice.drawdown_stop", PACK, 10, ["Add a stop"])
    assert "- practice.drawdown_stop: Drawdown Stop. When: The strategy trades real money. Rule: Stop at a set loss." in p
    assert "- practice.kill_switch: Kill Switch. When: The work adds a way to stop trading." in p
    assert "Simplest Model" not in p and "Freqtrade" in p and "- Add a stop" in p and "10 requests" in p
    s = cases_schema(10)["properties"]
    assert s["applies"]["minItems"] == 10 == s["near_misses"]["maxItems"]


def test_a_cases_answer_keeps_its_rule_what_the_writer_meant_and_its_call():
    from sense.ask.teach import cases_rows
    rows = cases_rows("codex", "autonomous-trading", "practice.drawdown_stop", "c_1",
                      {"applies": [" Add a  stop ", "Add a stop"], "near_misses": ["Plot PnL"]})
    assert [(r["text"], r["intent"]) for r in rows] == [("Add a stop", "applies"), ("Plot PnL", "near_miss")]
    assert {(r["rule"], r["domain"], r["call"], r["written_by"]) for r in rows} == {
        ("practice.drawdown_stop", "autonomous-trading", "c_1", "codex:gpt-6.1-terra")}


def test_every_rule_of_a_pack_gets_the_same_number_of_calls_from_a_teacher(tmp_path, monkeypatch):
    import sense.ask.teach as T
    monkeypatch.setattr(T, "teacher_rules", lambda **_: PACK)
    asked = []

    def answer(teacher, prompt, schema, kind, round_):
        asked.append(prompt)
        k = len(asked)
        return {"applies": [f"use {k}", f"use {k}b"], "near_misses": [f"miss {k}"]}, f"c_{k}"
    monkeypatch.setattr(T, "ask_teacher", answer)
    path = tmp_path / "cases.jsonl"
    assert T.write_cases("agy", "autonomous-trading", calls=2, n=2, path=path) == 12
    assert T.write_cases("agy", "autonomous-trading", calls=2, n=2, path=path) == 0
    rows = T.read_jsonl(path)
    calls = {(r["rule"], r["call"]) for r in rows}
    assert sorted(r for r, _ in calls) == ["practice.drawdown_stop"] * 2 + ["practice.kill_switch"] * 2
    assert "- use 1" in asked[1]


def test_an_ask_is_labelled_again_when_its_rule_set_changed(tmp_path, monkeypatch):
    import json
    import sense.ask.teach as T
    monkeypatch.setattr(T, "PRIVATE", tmp_path)
    asks = tmp_path / "asks.jsonl"
    asks.write_text(json.dumps({"id": "w_1", "text": "Add a stop", "domain": "autonomous-trading"}) + "\n")
    label = {"item": 0, "route": "direct", "route_ambiguous": False, "task": ["implement"], "effects": ["write"], "rules": []}
    monkeypatch.setattr(T, "ask_teacher", lambda *a, **k: ({"labels": [label]}, "c_1"))
    rules = {"one": PACK}
    monkeypatch.setattr(T, "teacher_rules", lambda **_: rules["one"])
    assert T.label("codex", 10, 4, asks) == 1
    assert T.label("codex", 10, 4, asks) == 0
    rules["one"] = {k: v for k, v in PACK.items() if k != "practice.kill_switch"}
    assert T.label("codex", 10, 4, asks) == 1
    sets = [r["rule_set"] for r in T.read_jsonl(T.readings_path("codex", 4))]
    assert len(set(sets)) == 2 and sets[1] == T.rule_set_digest(rules["one"])


def test_a_round_can_cap_each_kind_of_call_on_its_own(tmp_path, monkeypatch):
    import json
    import pytest
    import sense.ask.teach as T
    monkeypatch.setattr(T, "PRIVATE", tmp_path)
    monkeypatch.setattr(T, "CALL_CAPS", {9: {"cases": 1, "label": 2}})
    (tmp_path / "calls.jsonl").write_text("".join(json.dumps({"teacher": "codex", "round": 9, "kind": k}) + "\n" for k in ("cases", "label")))
    assert T.calls_made("codex", 9) == 2 and T.calls_made("codex", 9, "label") == 1
    with pytest.raises(SystemExit, match="1 cases calls of round 9"):
        T.ask_teacher("codex", "p", {}, "cases", 9)


def test_the_teachers_schemas_come_from_their_fixture_files():
    import sense.ask.teach as T
    s = T.label_schema(3, {"practice.kiss": {}, "practice.yagni": {}})
    labels = s["properties"]["labels"]
    assert labels["minItems"] == labels["maxItems"] == 3
    assert labels["items"]["properties"]["rules"]["items"]["enum"] == ["practice.kiss", "practice.yagni"]
    assert labels["items"]["properties"]["route"]["enum"] == ["direct", "plan", "goal", "review"]
    assert T.cases_schema(10)["properties"]["applies"]["maxItems"] == 10


def test_route_requests_join_the_written_cases_under_their_kind(tmp_path, monkeypatch):
    import json
    import sense.ask.teach as T
    asked = []

    def answer(teacher, prompt, schema, kind, round_):
        asked.append(prompt)
        return {"requests": [f"req {len(asked)} a", f"req {len(asked)} b"]}, f"c_{len(asked)}"
    monkeypatch.setattr(T, "ask_teacher", answer)
    path = tmp_path / "cases.jsonl"
    assert T.write_routes("codex", "machine-learning", "review", calls=2, n=2, path=path) == 4
    assert T.write_routes("codex", "machine-learning", "review", calls=2, n=2, path=path) == 0
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert {r["rule"] for r in rows} == {"route:review"} and len({r["call"] for r in rows}) == 2
    assert "- req 1 a" in asked[1] and "review of existing work" in asked[0]
