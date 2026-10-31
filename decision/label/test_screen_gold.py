"""Tests for decision/label/screen_gold.py: unique screen texts, and the triage of two readers against the rule."""
from decision.label.screen_gold import agreement, bucket, hostlab_screens, triage, unique_texts, with_readings
from decision.train.jobs import screen_digest
from decision.train.normalize import decision_screen_text


def row(lines, label, hook="working", scenario="plain_short_turn", harness="grok", scenario_id="grok:x:r1:80x24", source="hook_exact"):
    frame = {"run_id": "r1", "harness": harness, "scenario": scenario, "step_index": 0, "trigger": "settled", "pty": {},
             "hook": {"hook_state": hook, "last_hook": "UserPromptSubmit"}, "screen": {"bottom_lines": lines}}
    return {"class_name": label, "label_source": source, "scenario_id": scenario_id, "frame": frame}


def reading(choice, confidence=0.9):
    return {"choice": choice, "confidence": confidence}


def test_frames_are_read_once_per_text_and_only_hostlab_screens():
    rows = [row(["❯"], "idle_ready"), row(["❯"], "idle_ready", hook="ready"), row(["⠋ Waiting for response…"], "working_generating"),
            row(["❯"], "idle_ready", scenario_id="grok:x:split3"), row(["❯"], "working_tool", source="contrastive_synthetic")]
    assert len(hostlab_screens(rows)) == 3
    texts = unique_texts(rows)
    assert [t["rows"] for t in texts] == [2, 1]
    assert all("hook" not in t["text"] and "working" not in t["text"] for t in texts)


def test_each_text_goes_to_one_file_by_how_the_rule_and_both_readers_agree():
    assert bucket({"idle_ready"}, reading("idle_ready"), reading("idle_ready")) == "gold"
    assert bucket({"working_generating"}, reading("idle_ready"), reading("idle_ready")) == "review_models_vs_rule"
    assert bucket({"idle_ready"}, reading("idle_ready"), reading("working_tool")) == "review_split"
    assert bucket({"idle_ready"}, reading("idle_ready"), reading("idle_ready", 0.4)) == "review_split", "an unsure reader"
    assert bucket({"idle_ready"}, reading("idle_ready"), None) == "review_split", "a missing reading"
    assert bucket({"idle_ready", "working_generating"}, reading("idle_ready"), reading("idle_ready")) == "review_same_screen"


def test_triage_writes_review_rows_with_their_hooks_and_both_readings_and_keeps_the_rule_label():
    rows = [row(["❯ a"], "idle_ready"), row(["Generating... a"], "working_generating"), row(["x"], "idle_ready"), row(["x"], "working_tool", hook="ready")]
    digest = lambda r: screen_digest(decision_screen_text(r["frame"]))
    readings = {"teacher_jev": {digest(rows[0]): reading("idle_ready"), digest(rows[1]): reading("idle_ready")},
                "teacher_luna": {digest(rows[0]): reading("idle_ready"), digest(rows[1]): reading("idle_ready")}}
    files = triage(rows, readings)
    assert [len(files[k]) for k in ("gold", "audit", "review_models_vs_rule", "review_split", "review_same_screen")] == [1, 1, 1, 0, 1]
    vs = files["review_models_vs_rule"][0]
    assert (vs["rule"], vs["jev"], vs["luna"], vs["rows"][0]["hook_state"], vs["rows"][0]["scenario"]) == (
        "working_generating", reading("idle_ready"), reading("idle_ready"), "working", "plain_short_turn")
    same = files["review_same_screen"][0]
    assert same["rule"] == ["idle_ready", "working_tool"] and [r["hook_state"] for r in same["rows"]] == ["working", "ready"]
    beside = with_readings(rows, readings)
    assert beside[1]["class_name"] == "working_generating" and beside[1]["teachers"]["teacher_jev"] == reading("idle_ready")
    assert "teachers" not in beside[2]
    agree = agreement(files)["harness"]["grok"]
    assert agree["texts"] == 2 and agree["all_three"] == 0.5 and agree["jev_luna"] == 1.0
