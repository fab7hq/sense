from sense.state.screen_split import held_out_cells
from sense.model.multitask import scenario_split_bucket

LINE = lambda r: r["frame"]["lines"][0]


def frame(harness, version, scenario, run, state, n):
    sid = f"{harness}:{scenario}:{run}:120x40"
    return {"scenario_id": sid, "class_name": state,
            "frame": {"harness": harness, "host_version": version, "scenario": scenario, "lines": [f"{sid} {state} {n}"]}}


def cells(n_runs, harness="agy", version="1.5", scenario="permission_prompt", state="waiting_permission", per=10):
    return [frame(harness, version, scenario, f"r{i}", state, j) for i in range(n_runs) for j in range(per)]


def test_cells_holding_a_short_gap_state_on_the_newest_version_go_to_test_until_it_has_enough():
    rows = cells(12) + cells(3, version="1.4") + cells(6, scenario="cold_boot_idle", state="idle_ready")
    moved = held_out_cells(rows, gaps={"agy": ["waiting_permission"]}, need={"screens": 40, "gap": 20, "fresh": 1}, text=LINE)
    in_test = lambda r: r["scenario_id"] in moved or scenario_split_bucket(r["scenario_id"]) == "test"
    newest_permission = [r for r in rows if in_test(r) and r["frame"]["host_version"] == "1.5" and r["class_name"] == "waiting_permission"]
    assert len(newest_permission) >= 20
    assert len([r for r in rows if in_test(r) and r["frame"]["host_version"] == "1.5"]) >= 40
    assert any(in_test(r) and r["frame"]["scenario"] == "cold_boot_idle" for r in rows), "a fresh launch is held out"
    assert not any(r["frame"]["host_version"] == "1.4" and r["scenario_id"] in moved for r in rows), "an older version is not needed"
    assert any(not in_test(r) and r["class_name"] == "waiting_permission" for r in rows), "training keeps some"


def test_nothing_moves_when_the_hash_split_already_holds_enough():
    rows = cells(30)
    assert held_out_cells(rows, gaps={}, need={"screens": 1, "gap": 1, "fresh": 0}, text=LINE) == set()


def test_a_known_cell_keeps_its_split_and_only_new_cells_are_walked():
    rows = cells(12)
    first = held_out_cells(rows, gaps={"agy": ["waiting_permission"]}, need={"screens": 40, "gap": 20, "fresh": 0}, text=LINE)
    known = {r["scenario_id"]: ("test" if r["scenario_id"] in first else scenario_split_bucket(r["scenario_id"])) for r in rows}
    more = rows + cells(12, scenario="permission_prompt_b")
    again = held_out_cells(more, gaps={"agy": ["waiting_permission"]}, need={"screens": 80, "gap": 60, "fresh": 0}, text=LINE, known=known)
    assert not (again & set(known)), "a known cell is never moved"
    assert again, "a raised need takes new cells"


def test_a_screen_shown_many_times_counts_once_toward_what_test_needs():
    same = lambda run: [{**frame("agy", "1.5", "permission_prompt", run, "waiting_permission", 0),
                         "frame": {**frame("agy", "1.5", "permission_prompt", run, "waiting_permission", 0)["frame"], "lines": ["one dialog"]}}
                        for _ in range(30)]
    rows = [r for run in ("a", "b") for r in same(run)] + cells(12)
    moved = held_out_cells(rows, gaps={"agy": ["waiting_permission"]}, need={"screens": 1, "gap": 20, "fresh": 0}, text=LINE)
    held = {LINE(r) for r in rows if r["class_name"] == "waiting_permission"
            and (r["scenario_id"] in moved or scenario_split_bucket(r["scenario_id"]) == "test")}
    assert len(held) >= 20, "thirty frames of one dialog are one screen"
