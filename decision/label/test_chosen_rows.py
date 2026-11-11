from decision.label.chosen_rows import answers_to_rows, queue_items


ASKS = [
    {"kind": "ask", "id": "a1", "text": "add rate limiting to login", "task": ["implement"], "result": "workspace_change",
     "effects": ["read", "write", "execute"], "route": "direct", "split": "train"},
    {"kind": "ask", "id": "a2", "text": "implement plans/auth", "task": ["implement"], "result": "continuing_objective",
     "effects": ["read", "write", "execute"], "route": "goal", "split": "test"},
]
PLANS = [{"text": "continue the lockout work", "candidate": "auth: Harden sign-in: Lockouts.", "split": "train"}]


def test_each_gold_ask_is_queued_under_every_other_route_and_each_plan_ask_with_its_plan():
    items = queue_items(ASKS, PLANS, {"train": 10, "calibration": 10, "test": 10})
    routes = sorted((i["from"], i["route"]) for i in items if "plan" not in i)
    assert routes == [("a1", "goal"), ("a1", "plan"), ("a1", "review"), ("a2", "direct"), ("a2", "plan"), ("a2", "review")]
    [planned] = [i for i in items if "plan" in i]
    assert planned["plan"] == "auth: Harden sign-in: Lockouts." and planned["route"] in ("goal", "plan")
    assert all(i["words"] and i["split"] for i in items) and len({i["id"] for i in items}) == len(items)


def test_two_readers_that_agree_make_gold_and_a_disagreement_goes_to_review():
    items = {"c1": {"id": "c1", "from": "a1", "words": "add rate limiting to login", "route": "plan", "split": "train"},
             "c2": {"id": "c2", "from": "a1", "words": "add rate limiting to login", "route": "goal",
                    "plan": "auth: Harden sign-in: Lockouts.", "split": "train"}}
    answers = [
        {"id": "c1", "reader": "claude", "task": ["plan"], "effects": ["read", "write"], "rules": ["practice.pareto", "practice.hyrum"]},
        {"id": "c1", "reader": "codex", "task": ["plan"], "effects": ["write", "read"], "rules": ["practice.pareto"]},
        {"id": "c2", "reader": "claude", "task": ["implement"], "effects": ["read", "write", "execute"], "rules": []},
        {"id": "c2", "reader": "codex", "task": ["implement", "operate"], "effects": ["read", "write", "execute"], "rules": []},
    ]
    asks, rules, review = answers_to_rows(items, answers, ["practice.pareto", "practice.hyrum", "practice.occam"])
    [ask] = asks
    assert ask["text"] == "Chosen route: plan. add rate limiting to login"
    assert (ask["route"], ask["result"], ask["task"], ask["effects"]) == ("plan", "plan", ["plan"], ["read", "write"])
    assert {(r["rule"], r["relevant"]) for r in rules} == {("practice.pareto", True), ("practice.occam", False)}
    assert all(r["ask"] == ask["id"] and r["split"] == "train" for r in rules)
    assert [r["id"] for r in review] == ["c2"]


def test_a_goal_with_a_chosen_plan_works_that_plan():
    items = {"c": {"id": "c", "from": "a", "words": "next phase", "route": "goal", "plan": "auth: Harden: x.", "split": "train"}}
    answers = [{"id": "c", "reader": r, "task": ["implement"], "effects": ["write"], "rules": []} for r in ("claude", "grok")]
    [ask], _, _ = answers_to_rows(items, answers, [])
    assert ask["result"] == "workspace_change" and ask["text"].startswith("Chosen route: goal. Chosen plan: auth: Harden: x.. ")


def test_a_reader_counts_once_and_an_item_with_one_reader_goes_to_review():
    items = {"c1": {"id": "c1", "from": "a1", "words": "fix the crash", "route": "direct", "split": "train"},
             "c2": {"id": "c2", "from": "a2", "words": "fix the typo", "route": "direct", "split": "train"}}
    same = {"task": ["implement"], "effects": ["read", "write", "execute"], "rules": []}
    answers = [{"id": "c1", "reader": "m1", **same}, {"id": "c1", "reader": "m1", **same},
               {"id": "c2", "reader": "m1", "dropped": "not answered"}, {"id": "c2", "reader": "m1", **same}]
    asks, _, review = answers_to_rows(items, answers, [])
    assert asks == []
    assert sorted(r["id"] for r in review) == ["c1", "c2"]


def test_a_checked_review_item_becomes_gold_with_the_rules_its_readers_agree_on():
    items = {"c1": {"id": "c1", "from": "a1", "words": "fix the crash", "route": "goal", "split": "test"}}
    answers = [
        {"id": "c1", "reader": "m1", "task": ["implement"], "effects": ["read", "write"], "rules": ["practice.occam"]},
        {"id": "c1", "reader": "m2", "task": ["diagnose", "implement"], "effects": ["read", "write", "execute"],
         "rules": ["practice.occam", "practice.pareto"]},
    ]
    checked = {"c1": {"id": "c1", "task": ["diagnose", "implement"], "effects": ["read", "write", "execute"], "reason": "a fix"}}
    [ask], rules, review = answers_to_rows(items, answers, ["practice.occam", "practice.pareto"], checked)
    assert (ask["task"], ask["effects"], ask["result"], ask["source"]) == (
        ["diagnose", "implement"], ["execute", "read", "write"], "continuing_objective", "harness")
    assert {(r["rule"], r["relevant"]) for r in rules} == {("practice.occam", True)}
    assert review == []
