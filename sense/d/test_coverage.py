"""The coverage check: held-out rows for every named behaviour and every harness, counted before training."""
from sense.d.coverage import MIN, checks, shortfalls

HARNESSES = ["antigravity", "grok"]
GAPS = {"antigravity": ["waiting_permission"]}


def screen(harness, version, truth, scenario="s"):
    return {"harness": harness, "version": version, "truth": truth, "scenario": scenario}


def enough():
    """Rows that meet every minimum on two harnesses."""
    screens = [screen(h, "2.0", "idle_ready") for h in HARNESSES for _ in range(MIN["screens_per_harness"])]
    screens += [screen("antigravity", "2.0", "waiting_permission") for _ in range(MIN["gap_frames"])]
    screens += [screen(h, "2.0", "idle_ready", "cold_boot_idle") for h in HARNESSES for _ in range(MIN["fresh_launch_frames"])]
    entries = [{"harness": h} for h in HARNESSES for _ in range(MIN["entries_per_harness"])]
    labels = [(["diagnose", "implement"], ["read", "write"]), (["operate"], ["execute"]), (["plan"], ["write"])]
    asks = [{"route": r, "text": "- add a\n- add b" if r == "goal" else "fix it", "task": t, "effects": e}
            for r in ("direct", "plan", "goal", "review") for t, e in labels for _ in range(max(MIN["asks_per_route"], MIN["listed_goal_asks"]))]
    turn_ends = [{"harness": h, "asks": a, "text": "approve to proceed?" if a else "done"}
                 for h in HARNESSES for a in (True, False) for _ in range(MIN["turn_ends_per_harness_and_answer"])]
    many = [{"slug": f"p{i}"} for i in range(20)]
    plan_asks = [{"case": c, "plans": many, "truth": None} for c in ("names_plan", "continues", "new_plan", "shares_words", "unrelated")
                 for _ in range(MIN["plan_asks_per_case"])]
    shown = {(s["harness"], s["truth"]) for s in screens}
    train_screens = [screen(h, "2.0", t) for h, t in sorted(shown) for _ in range(MIN["train_frames_per_state"])]
    return dict(screens=screens, train_screens=train_screens, entries=entries, asks=asks, turn_ends=turn_ends, plan_asks=plan_asks,
                harnesses=HARNESSES, gaps=GAPS)


def test_rows_that_meet_every_minimum_leave_no_shortfall():
    assert shortfalls(checks(**enough())) == []


def test_a_harness_with_too_few_held_out_rows_of_a_job_falls_short():
    rows = enough()
    rows["turn_ends"] = [t for t in rows["turn_ends"] if t["harness"] != "grok"]
    names = [c["name"] for c in shortfalls(checks(**rows))]
    assert "S3 turn ends: grok asks" in names and "S3 turn ends: grok reports" in names


def test_a_gap_state_counts_only_the_newest_version():
    rows = enough()
    rows["screens"] = [s if s["truth"] != "waiting_permission" else {**s, "version": "1.0"} for s in rows["screens"]]
    rows["screens"].append(screen("antigravity", "2.0", "working"))
    rows["train_screens"] += [screen("antigravity", "2.0", "working") for _ in range(MIN["train_frames_per_state"])]
    assert [c["name"] for c in shortfalls(checks(**rows))] == ["S1.a antigravity 2.0 waiting_permission"]


def test_antigravitys_approve_reply_and_a_20_plan_workspace_are_each_needed():
    rows = enough()
    rows["turn_ends"] = [{**t, "text": "plan ready, shall I go on?"} for t in rows["turn_ends"]]
    rows["plan_asks"] = [{**a, "plans": a["plans"][:8]} for a in rows["plan_asks"]]
    names = [c["name"] for c in shortfalls(checks(**rows))]
    assert "S3.a antigravity approve to proceed" in names
    assert "S6.a none kinds in a 20+ plan workspace" in names


def test_a_state_a_harness_shows_needs_training_frames_and_a_placeholder_does_not_count():
    rows = enough()
    rows["train_screens"] = [t for t in rows["train_screens"] if (t["harness"], t["truth"]) != ("grok", "idle_ready")]
    rows["train_screens"] += [screen("grok", "grok-1.0", "idle_ready") for _ in range(MIN["train_frames_per_state"])]
    assert [c["name"] for c in shortfalls(checks(**rows))] == ["training frames: grok idle_ready"]


def test_a_state_seen_only_in_a_placeholder_needs_no_training_frames():
    rows = enough()
    rows["screens"].append(screen("grok", "grok-1.0", "working_post_hook"))
    assert shortfalls(checks(**rows)) == []
