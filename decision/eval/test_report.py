"""The report's suites (plans/sense-harden/spec/cases.md), scored from rows of truth and answer."""
from decision.eval.report import (
    bm25_plan,
    fresh_pane_suite,
    lists_items,
    newest_version,
    plan_suite,
    held_out,
    route_suite,
    rule_suite,
    screen_suite,
    turn_end_suite,
)


def screen(harness, version, truth, answer, scenario="s", launch="l", ms=0):
    return {"harness": harness, "version": version, "truth": truth, "answer": answer, "scenario": scenario, "launch": launch, "ms": ms}


def test_screens_are_broken_down_by_harness_version_and_class_with_their_confusion():
    rows = [screen("antigravity", "1.5.4", "idle_ready", "idle_ready"), screen("antigravity", "1.5.4", "idle_ready", "working"),
            screen("antigravity", "1.5.4", "working", "unsure"), screen("codex", "0.167.0", "working", "working")]
    s1 = screen_suite(rows, gaps={})
    agy = s1["by_harness"]["antigravity"]
    assert agy["versions"]["1.5.4"]["frames"] == 3
    assert agy["versions"]["1.5.4"]["accuracy"] == round(1 / 3, 4)
    assert agy["versions"]["1.5.4"]["unsure_rate"] == round(1 / 3, 4)
    assert agy["versions"]["1.5.4"]["accuracy_when_sure"] == 0.5
    assert agy["versions"]["1.5.4"]["by_class"]["idle_ready"] == {"right": 1, "frames": 2}
    assert agy["confusion"] == {"idle_ready->working": 1, "working->unsure": 1}


def test_a_gap_state_holds_only_on_the_newest_version_with_20_frames_read_right():
    right = [screen("antigravity", "1.5.4", "waiting_permission", "waiting_permission")] * 20
    older = [screen("antigravity", "1.4.8", "waiting_permission", "working")] * 5
    gaps = {"antigravity": ["waiting_permission"]}
    assert screen_suite(right + older, gaps)["named"]["S1.a"]["holds"] is True
    assert screen_suite(right[:19], gaps)["named"]["S1.a"]["holds"] is False, "fewer than 20 held-out frames"
    wrong = right[:15] + [screen("antigravity", "1.5.4", "waiting_permission", "working")] * 5
    assert screen_suite(wrong, gaps)["named"]["S1.a"]["holds"] is False


def test_antigravity_permission_never_reads_working():
    ok = [screen("antigravity", "1.5.4", "waiting_permission", "waiting_question")]
    assert screen_suite(ok, {})["named"]["S1.b"]["holds"] is True
    assert screen_suite(ok + [screen("antigravity", "1.5.4", "waiting_permission", "working")], {})["named"]["S1.b"]["holds"] is False


def test_a_fresh_pane_reads_ready_once_settled_and_never_before():
    launch = [screen("grok", "1", "working", "working", launch="a", ms=0), screen("grok", "1", "idle_ready", "idle_ready", launch="a", ms=900),
              screen("grok", "1", "idle_ready", "idle_ready", launch="a", ms=2000)]
    s2 = fresh_pane_suite(launch)
    assert s2["by_harness"]["grok"]["first_ready_ms"] == [900]
    assert s2["named"]["S2.a"]["holds"] and s2["named"]["S2.b"]["holds"]
    early = [screen("grok", "1", "working", "idle_ready", launch="b", ms=0), *launch[1:]]
    assert fresh_pane_suite(early)["named"]["S2.b"]["holds"] is False
    never = [launch[0], screen("grok", "1", "idle_ready", "working", launch="c", ms=900)]
    assert fresh_pane_suite(never)["named"]["S2.a"]["holds"] is False


def test_turn_end_reports_no_head_or_precision_and_recall_per_harness():
    rows = [{"harness": "antigravity", "asks": True, "answer": True, "text": "… approve to proceed?"},
            {"harness": "antigravity", "asks": False, "answer": False, "text": "Done. Tests pass."}]
    assert turn_end_suite(None, rows) == {"head": "no head", "rows": 2}
    s3 = turn_end_suite(True, rows)
    assert s3["by_harness"]["antigravity"] == {"precision": 1.0, "recall": 1.0, "unsure_rate": 0.0, "rows": 2}
    assert s3["named"]["S3.a"]["holds"] and s3["named"]["S3.b"]["holds"]


def test_an_ambiguous_route_is_right_when_any_accepted_route_or_unsure():
    rows = [{"route": "goal", "accepted": ["goal"], "ambiguous": False, "answer": "goal", "probs": {"goal": .9, "direct": .1}, "line": "harness", "text": "x"},
            {"route": "plan", "accepted": ["plan", "goal"], "ambiguous": True, "answer": "goal", "probs": {"goal": .6, "direct": .1}, "line": "harness", "text": "x"},
            {"route": "plan", "accepted": ["plan", "goal"], "ambiguous": True, "answer": "unsure", "probs": {"goal": .3, "direct": .1}, "line": "harness", "text": "x"},
            {"route": "direct", "accepted": ["direct"], "ambiguous": False, "answer": "goal", "probs": {"goal": .6, "direct": .3}, "line": "owner since 2026-10-27", "text": "x"}]
    s4 = route_suite(rows)
    assert s4["lines"]["harness"] == {"exact_accuracy": 1.0, "ambiguous_right": 1.0, "rows": 3}
    assert s4["lines"]["owner since 2026-10-27"]["exact_accuracy"] == 0.0
    assert s4["confusion"] == {"direct->goal": 1}


def test_an_ask_listing_items_to_implement_answers_goal_above_direct():
    listed = "Implement these:\n- parse the header\n- write the test"
    assert lists_items(listed) and not lists_items("Fix the typo.")
    row = lambda goal, direct: {"route": "goal", "accepted": ["goal"], "ambiguous": False, "answer": "goal", "probs": {"goal": goal, "direct": direct}, "line": "h", "text": listed}
    assert route_suite([row(.7, .2)])["named"]["S4.a"]["holds"] is True
    assert route_suite([row(.3, .6)])["named"]["S4.a"]["holds"] is False


def test_rules_report_each_rules_precision_and_recall_and_conventions_follow_labels():
    asks = [{"proposed": {"practice.kiss", "practice.dry"}, "ticked": {"practice.kiss"}},
            {"proposed": {"practice.kiss"}, "ticked": {"practice.kiss", "practice.dry"}}]
    s5 = rule_suite(asks, conventions={"practice.kiss"})
    assert s5["per_rule"]["practice.dry"] == {"precision": 0.0, "recall": 0.0, "proposed": 1, "ticked": 1}
    assert s5["per_rule"]["practice.kiss"] == {"precision": 1.0, "recall": 1.0, "proposed": 2, "ticked": 2}
    assert s5["jaccard"] == 0.5
    assert s5["named"]["S5.a"]["holds"] is True
    assert rule_suite(asks, conventions={"practice.dry"})["named"]["S5.a"]["holds"] is False


PLANS = [{"slug": "site", "title": "getfab7.com"}, {"slug": "weft-harden", "title": "Weft fixes from real use"},
         {"slug": "eval-next", "title": "Eval next: the judge reads the change"}]


def test_bm25_takes_any_plan_that_shares_a_word_as_weft_did():
    assert bm25_plan("implement plans/site", PLANS) == "site"
    assert bm25_plan("Fix the typo in the README", PLANS) == "eval-next", "'the' is in a title"
    assert bm25_plan("rename a helper", PLANS) is None


def test_plan_pick_counts_right_wrong_and_none_per_case_kind_and_plan_count():
    many = PLANS * 7
    rows = [{"text": "implement plans/site", "plans": many, "truth": "site", "case": "names_plan"},
            {"text": "Fix the typo in the README", "plans": many, "truth": None, "case": "shares_words"},
            {"text": "What does the release script do?", "plans": many, "truth": None, "case": "unrelated"}]
    s6 = plan_suite(None, rows)
    assert s6["head"] == "no head"
    bm25 = s6["bm25"]
    assert bm25["by_case"]["names_plan"] == {"right": 1, "wrong": 0, "none": 0}
    assert bm25["by_case"]["shares_words"] == {"right": 0, "wrong": 1, "none": 0}
    assert bm25["by_plans"]["20+"]["rows"] == 3
    assert bm25["named"]["S6.a"] == {"holds": False, "none_rate": 0.0, "rows": 2}
    assert bm25["named"]["S6.b"]["holds"] is True


def test_with_no_20_plan_workspace_s6a_is_not_measured():
    rows = [{"text": "Fix the typo in the README", "plans": PLANS, "truth": None, "case": "shares_words"}]
    assert plan_suite(None, rows)["bm25"]["named"]["S6.a"] == {"holds": None, "none_rate": None, "rows": 0}


def test_held_out_rows_include_the_generated_ones_beside_the_job(tmp_path):
    (tmp_path / "plan.jsonl").write_text('{"id": "p1", "split": "test"}\n{"id": "p2", "split": "train"}\n')
    (tmp_path / "generated_plan.jsonl").write_text('{"id": "p3", "split": "test"}\n')
    assert [r["id"] for r in held_out(tmp_path, "plan")] == ["p1", "p3"]
    assert held_out(tmp_path, "turn_end") == []


def test_an_asks_ulid_says_when_it_was_made():
    from decision.eval.report import REAL_SINCE, ulid_ms
    assert ulid_ms("01M403NWAP5152YS14MJH83110") < REAL_SINCE[1] < ulid_ms("01M6ESJYFWXH70JS209G6WX9XS")


def test_only_asks_recorded_since_2026_10_27_get_their_own_line():
    from decision.eval.report import route_rows
    ask = lambda made: {"route": "goal", "route_ambiguous": False, "source": "harness", "text": "x", "from": made}
    read = {"answer": {"ask_route": "goal"}, "probs": {"goal": 1.0, "direct": 0.0}}
    lines = lambda made: [r["line"] for r in route_rows([ask(made)], [read])]
    assert lines("ask_01M6ESJYFWXH70JS209G6WX9XS") == ["harness", "real since 2026-10-27"]
    assert lines("ask_01M403NWAP5152YS14MJH83110") == ["harness"]
    assert lines("claude:7f3e-session-line-12") == ["harness"], "a typed message from a transcript, not an Ask record"


def test_the_newest_version_skips_a_fixtures_placeholder():
    assert newest_version("codex", ["codex-cli 0.163.0", "codex-1.0", "codex-cli 0.167.0"]) == "codex-cli 0.167.0"
