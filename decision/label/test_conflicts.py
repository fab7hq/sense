"""Tests for decision/label/conflicts.py: the screens rows label differently, listed for a person."""
import json

from decision.label.conflicts import write_conflicts
from decision.train.jobs import screen_digest
from decision.train.normalize import decision_screen_text

FRAME = {"run_id": "r1", "harness": "antigravity", "scenario": "plain_short_turn", "step_index": 0, "trigger": "settled",
         "pty": {}, "screen": {"bottom_lines": ["* Generating...", "esc to cancel"]}}


def test_each_conflicting_screen_is_one_line_with_every_row_and_the_teacher_lines_stay(tmp_path):
    rows = [
        {"frame": {**FRAME, "hook": {"hook_state": "ready", "last_hook": "SessionStart"}}, "class_name": "idle_ready", "label_source": "hook_exact"},
        {"frame": {**FRAME, "hook": {"hook_state": "working", "last_hook": "PreInvocation"}}, "class_name": "working_generating",
         "label_source": "hook_exact", "teacher": {"source": "teacher_jev", "choice": "working_generating", "confidence": 0.9}},
        {"frame": {**FRAME, "screen": {"bottom_lines": ["> "]}, "hook": {}}, "class_name": "idle_ready", "label_source": "hook_exact"},
    ]
    (tmp_path / "labeled_surface.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "disagreements.jsonl"
    out.write_text(json.dumps({"kind": "teacher", "rule": "idle_ready"}) + "\n" + json.dumps({"kind": "same_screen", "text": "old"}) + "\n")
    assert write_conflicts(tmp_path, out) == {"texts": 1, "rows": 2, "other_lines": 1}
    teacher, line = [json.loads(l) for l in out.read_text().splitlines()]
    assert teacher["kind"] == "teacher"
    text = decision_screen_text(FRAME)
    assert line["text"] == text and line["text_sha256"] == screen_digest(text)
    assert line["labels"] == {"idle_ready": 1, "working_generating": 1}
    assert [(r["label"], r["hook_state"], r["last_hook"], r["scenario"]) for r in line["rows"]] == [
        ("idle_ready", "ready", "SessionStart", "plain_short_turn"), ("working_generating", "working", "PreInvocation", "plain_short_turn")]
    assert line["rows"][1]["teacher"] == {"source": "teacher_jev", "choice": "working_generating", "confidence": 0.9}
