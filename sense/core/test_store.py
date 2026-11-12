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
