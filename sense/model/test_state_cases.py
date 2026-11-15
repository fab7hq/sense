"""The report's suites S1–S3 (plans/sense-harden/spec/cases.md), scored from rows of truth and answer."""
from sense.model.state_cases import fresh_pane_suite, held_out, newest_version, screen_suite, turn_end_suite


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


def test_held_out_rows_include_the_generated_ones_beside_the_job(tmp_path):
    (tmp_path / "turn_end.jsonl").write_text('{"id": "t1", "split": "test"}\n{"id": "t2", "split": "train"}\n')
    (tmp_path / "generated_turn_end.jsonl").write_text('{"id": "t3", "split": "test"}\n')
    assert [r["id"] for r in held_out(tmp_path, "turn_end")] == ["t1", "t3"]
    assert held_out(tmp_path / "none", "turn_end") == []


def test_the_newest_version_skips_a_fixtures_placeholder():
    assert newest_version("codex", ["codex-cli 0.163.0", "codex-1.0", "codex-cli 0.167.0"]) == "codex-cli 0.167.0"
