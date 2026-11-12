import json
import stat

import pytest

from sense.core import store


def files(tmp_path, **texts):
    out = {}
    for name, text in texts.items():
        p = tmp_path / "src" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        out[name.replace("__", "/")] = p
    return out


def test_a_snapshot_is_named_by_its_inputs_and_the_same_inputs_give_the_same_one(tmp_path):
    root = tmp_path / "store"
    inputs = files(tmp_path, labels__a=json.dumps({"x": 1}) + "\n", dataset__b=json.dumps({"y": 2}) + "\n" * 1)
    first = store.snapshot(root, "d", inputs, commit="abc")
    again = store.snapshot(root, "d", inputs, commit="def")
    assert first == again
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["model"] == "d" and manifest["commit"] == "abc"
    assert manifest["inputs"]["labels/a"]["rows"] == 1
    assert (first / "labels" / "a").read_text() == json.dumps({"x": 1}) + "\n"


def test_a_snapshot_is_a_copy_so_editing_a_source_later_does_not_change_it(tmp_path):
    inputs = files(tmp_path, labels__a="1\n")
    snap = store.snapshot(tmp_path / "store", "d", inputs, commit="c")
    inputs["labels/a"].write_text("2\n")
    assert (snap / "labels" / "a").read_text() == "1\n"
    assert store.verify(snap) == []


def test_verify_names_a_file_changed_after_the_snapshot(tmp_path):
    snap = store.snapshot(tmp_path / "store", "d", files(tmp_path, labels__a="1\n"), commit="c")
    (snap / "labels" / "a").chmod(0o600)
    (snap / "labels" / "a").write_text("tampered\n")
    assert store.verify(snap) == ["labels/a"]


def test_private_files_are_owner_only(tmp_path):
    snap = store.snapshot(tmp_path / "store", "d", files(tmp_path, labels__a="1\n"), commit="c")
    mode = lambda p: stat.S_IMODE(p.stat().st_mode)
    assert mode(snap) == 0o700 and mode(snap / "labels") == 0o700
    assert mode(snap / "labels" / "a") & 0o077 == 0
    assert mode(snap / "manifest.json") & 0o077 == 0


def test_raw_is_written_once(tmp_path):
    root = tmp_path / "store"
    src = files(tmp_path, a="1\n")
    store.keep_raw(root, "d/legacy-2026-11-12", src)
    assert (root / "raw" / "d" / "legacy-2026-11-12" / "a").read_text() == "1\n"
    with pytest.raises(FileExistsError):
        store.keep_raw(root, "d/legacy-2026-11-12", src)


def test_a_run_names_its_snapshot_and_commit(tmp_path):
    root = tmp_path / "store"
    snap = store.snapshot(root, "d", files(tmp_path, labels__a="1\n"), commit="c")
    run = store.start_run(root, "d", snap, commit="c", config={"seed": 1}, name="r2")
    record = json.loads((run / "run.json").read_text())
    assert record["snapshot"] == snap.name and record["commit"] == "c" and record["config"] == {"seed": 1}
    with pytest.raises(FileExistsError):
        store.start_run(root, "d", snap, commit="c", config={}, name="r2")


def test_a_snapshot_folder_gives_its_own_dataset_and_a_labels_folder_the_local_one(tmp_path):
    snap = store.snapshot(tmp_path / "store", "d", files(tmp_path, labels__a="1\n", dataset__b="2\n"), commit="c")
    assert store.dataset_dir(snap / "labels") == snap / "dataset"
    plain = tmp_path / "labels"
    plain.mkdir()
    assert store.dataset_dir(plain) == store.paths.DATASET


def test_a_runs_lineage_names_its_snapshot_run_and_commit(tmp_path):
    root = tmp_path / "store"
    snap = store.snapshot(root, "d", files(tmp_path, labels__a="1\n"), commit="c")
    run = store.start_run(root, "d", snap, commit="c9", config={}, name="r3")
    assert store.lineage(run) == {"snapshot": snap.name, "run": "r3", "commit": "c9"}


def aged(root, model, name, snap_text, started, released=False):
    """A snapshot and a run started `started` days before day 100, named by a release when `released`."""
    import os, time
    snap = store.snapshot(root, model, {"labels/a": _src(root, name, snap_text)}, commit="c")
    run = store.start_run(root, model, snap, commit="c", config={}, name=name)
    (run / "model.pt").write_text("w")
    for p in (snap / "manifest.json", run / "run.json"):
        record = json.loads(p.read_text())
        record["created" if "created" in record else "started"] = f"2026-01-{started:02d}T00:00:00+00:00"
        p.chmod(0o600); p.write_text(json.dumps(record))
    if released:
        rel = root / "bundles" / model / name
        rel.mkdir(parents=True)
        (rel / "release.json").write_text(json.dumps({"run": name, "snapshot": snap.name}))
    return snap, run


def _src(root, name, text):
    p = root.parent / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


NOW = __import__("datetime").datetime(2026, 3, 1, tzinfo=__import__("datetime").timezone.utc)


def test_clean_keeps_what_a_release_names_and_what_is_young_and_lists_the_rest(tmp_path):
    root = tmp_path / "store"
    old_snap, old_run = aged(root, "d", "old", "1\n", started=1)
    kept_snap, kept_run = aged(root, "d", "released", "2\n", started=2, released=True)
    young_snap, young_run = aged(root, "d", "young", "3\n", started=1)
    young = __import__("datetime").datetime(2026, 1, 20, tzinfo=__import__("datetime").timezone.utc)
    for p in (young_snap / "manifest.json", young_run / "run.json"):
        record = json.loads(p.read_text())
        record["created" if "created" in record else "started"] = young.isoformat()
        p.write_text(json.dumps(record))
    gone = store.clean(root, NOW, days=30)
    assert old_snap in gone and old_run in gone
    assert not {kept_snap, kept_run, young_snap, young_run} & set(gone)
    assert old_run.exists(), "a listing deletes nothing"


def test_a_model_is_kept_only_for_released_runs_and_each_models_latest(tmp_path):
    root = tmp_path / "store"
    _, first = aged(root, "d", "first", "1\n", started=1, released=True)
    _, second = aged(root, "d", "second", "2\n", started=2)
    _, third = aged(root, "d", "third", "3\n", started=3)
    gone = store.clean(root, NOW, days=10_000)
    assert gone == [second / "model.pt"]


def test_apply_deletes_what_it_lists_and_work_is_disposable(tmp_path):
    import os
    root = tmp_path / "store"
    old_snap, old_run = aged(root, "d", "old", "1\n", started=1)
    aged(root, "d", "latest", "2\n", started=2)
    draft = root / "work" / "draft.jsonl"
    draft.parent.mkdir(parents=True)
    draft.write_text("x")
    os.utime(draft, (0, 0))
    gone = store.clean(root, NOW, days=30, apply=True)
    assert draft in gone and not draft.exists()
    assert not old_snap.exists() and not old_run.exists()
