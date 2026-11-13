"""The cycle: every step of a sense-d release in order, stopping where a person or a failure has to act."""
import json

from sense.d import cycle


class Fake:
    """Runs nothing: records each command and answers as told."""

    def __init__(self, fail=(), out=None):
        self.ran, self.fail, self.out = [], set(fail), out or {}

    def __call__(self, step, argv, cwd):
        self.ran.append(step)
        return (1 if step in self.fail else 0), self.out.get(step, "")


def setup(tmp_path, pending=0):
    labels = tmp_path / "store" / "labels"
    labels.mkdir(parents=True)
    (labels / "screen_pending.jsonl").write_text("".join(json.dumps({"text_sha256": str(i)}) + "\n" for i in range(pending)))
    (tmp_path / "store" / "screen-gold").mkdir()
    (tmp_path / "store" / "screen-gold" / "screen_texts.jsonl").write_text("{}\n")
    snap = tmp_path / "store" / "snapshots" / "d" / "abc"
    out = {"snapshot": json.dumps({"snapshot": str(snap), "inputs": 3}), "coverage": json.dumps({"checks": 5, "short": []})}
    return cycle.Context(store=tmp_path / "store", hostlab=tmp_path / "hostlab", observed=tmp_path / "observed", commit="c1"), out


def test_with_nothing_to_review_it_runs_to_the_mac_smoke_and_stops_for_the_pod(tmp_path):
    ctx, out = setup(tmp_path)
    run = Fake(out=out)
    result = cycle.run_cycle(ctx, run)
    names = [s.name for s in cycle.STEPS]
    assert run.ran == names[: names.index("smoke-verify") + 1]
    assert result["stopped"] == "pod" and result["at"] == "smoke-verify"


def test_the_pods_model_goes_on_to_export_verify_and_the_report_for_the_owner(tmp_path):
    ctx, out = setup(tmp_path)
    ctx.snap, ctx.run_dir = tmp_path / "store" / "snapshots" / "d" / "abc", tmp_path / "store" / "runs" / "d" / "r1"
    run = Fake(out=out)
    result = cycle.run_cycle(ctx, run, start="export")
    assert run.ran == ["export", "verify", "report"]
    assert result["stopped"] == "owner" and result["at"] == "report"


def test_the_mac_smoke_trains_only_a_few_steps_and_verifies_its_own_bundle(tmp_path):
    ctx, out = setup(tmp_path)
    seen = {}

    def spy(step, argv, cwd):
        seen[step] = argv
        return 0, out.get(step, "")

    cycle.run_cycle(ctx, spy)
    assert seen["smoke"][seen["smoke"].index("--max-steps") + 1] == str(cycle.SMOKE_STEPS)
    assert str(ctx.run_dir / "smoke.pt") in seen["smoke"] and str(ctx.run_dir / "smoke.pt") in seen["smoke-export"]
    assert str(ctx.run_dir / "smoke-bundle") in seen["smoke-verify"]


def test_it_stops_after_triage_while_texts_wait_for_review(tmp_path):
    ctx, out = setup(tmp_path, pending=6)
    run = Fake(out=out)
    result = cycle.run_cycle(ctx, run)
    assert run.ran[-1] == "triage"
    assert result == {"stopped": "review", "at": "triage", "pending": 6, "steps": result["steps"]}


def test_a_failed_step_stops_the_cycle_and_a_rerun_starts_from_it(tmp_path):
    ctx, out = setup(tmp_path)
    first = Fake(fail={"read"}, out=out)
    assert cycle.run_cycle(ctx, first)["stopped"] == "failed"
    assert first.ran[-1] == "read"
    again = Fake(out=out)
    cycle.run_cycle(ctx, again, start="read")
    assert again.ran[0] == "read"


def test_coverage_short_stops_before_training(tmp_path):
    ctx, out = setup(tmp_path)
    out["coverage"] = json.dumps({"checks": 5, "short": [{"name": "training frames: codex waiting_question", "have": 6, "need": 10}]})
    run = Fake(fail={"coverage"}, out=out)
    result = cycle.run_cycle(ctx, run)
    assert run.ran[-1] == "coverage" and "smoke" not in run.ran
    assert result["stopped"] == "failed" and result["at"] == "coverage"


def test_the_smoke_and_the_report_read_the_snapshot_and_write_into_its_own_run(tmp_path):
    ctx, out = setup(tmp_path)
    seen = {}
    run = Fake(out=out)

    def spy(step, argv, cwd):
        seen[step] = argv
        return run(step, argv, cwd)

    cycle.run_cycle(ctx, spy)
    cycle.run_cycle(ctx, spy, start="export")
    snap_labels = str(tmp_path / "store" / "snapshots" / "d" / "abc" / "labels")
    assert snap_labels in seen["coverage"] and snap_labels in seen["smoke"] and snap_labels in seen["report"]
    run_dir = ctx.run_dir
    assert run_dir.parent == tmp_path / "store" / "runs" / "d"
    assert str(run_dir / "model.pt") in seen["export"] and str(run_dir / "report.json") in seen["report"]
    assert seen["export"][-2:] == ["--run", str(run_dir)]


def test_each_step_is_logged_with_its_outcome(tmp_path):
    ctx, out = setup(tmp_path, pending=1)
    cycle.run_cycle(ctx, Fake(out=out))
    log = [json.loads(line) for line in ctx.log.read_text().splitlines()]
    assert [r["step"] for r in log] == [s.name for s in cycle.STEPS[: len(log)]]
    assert log[-1]["step"] == "triage" and all(r["code"] == 0 for r in log)


def test_the_codex_readers_answers_go_to_its_container_and_come_back(tmp_path):
    ctx, out = setup(tmp_path, pending=1)
    readings = tmp_path / "store" / "screen-gold" / "readings"
    readings.mkdir()
    (readings / "teacher_codex.jsonl").write_text('{"old": 1}\n')

    def reader(step, argv, cwd):
        if step == "read":
            assert (ctx.staged / "readings" / "teacher_codex.jsonl").read_text() == '{"old": 1}\n'
            (ctx.staged / "readings" / "teacher_codex.jsonl").write_text('{"old": 1}\n{"new": 2}\n')
        return 0, out.get(step, "")

    cycle.run_cycle(ctx, reader)
    assert (readings / "teacher_codex.jsonl").read_text() == '{"old": 1}\n{"new": 2}\n'


def test_the_staged_folder_is_owner_only_and_removed_and_a_linked_answer_is_refused(tmp_path):
    import os, stat
    import pytest
    ctx, out = setup(tmp_path, pending=1)
    seen = {}

    def reader(step, argv, cwd):
        if step == "read":
            seen["mode"] = stat.S_IMODE(ctx.staged.stat().st_mode)
        return 0, out.get(step, "")

    cycle.run_cycle(ctx, reader)
    assert seen["mode"] == 0o700 and not ctx.staged.exists()
    assert ctx.staged.parent == tmp_path / "hostlab" / "runs"

    secret = tmp_path / "secret"
    secret.write_text("no")

    def linker(step, argv, cwd):
        if step == "read":
            os.symlink(secret, ctx.staged / "readings" / "teacher_codex.jsonl")
        return 0, out.get(step, "")

    with pytest.raises(ValueError):
        cycle.run_cycle(ctx, linker)


def test_a_failed_read_leaves_no_staged_folder_and_a_pipe_is_refused(tmp_path):
    import os
    import pytest
    ctx, out = setup(tmp_path, pending=1)
    cycle.run_cycle(ctx, Fake(fail={"read"}, out=out))
    assert ctx.staged and not ctx.staged.exists()

    def piper(step, argv, cwd):
        if step == "read":
            os.mkfifo(ctx.staged / "readings" / "teacher_codex.jsonl")
        return 0, out.get(step, "")

    with pytest.raises(ValueError):
        cycle.run_cycle(ctx, piper)
    assert not ctx.staged.exists()
