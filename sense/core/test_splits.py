import pytest

from sense.core import splits


def test_a_known_unit_keeps_its_split_and_only_new_units_are_assigned(tmp_path):
    record = tmp_path / "splits" / "d.jsonl"
    splits.append(record, {"a": "train", "b": "test"}, reason="imported")
    rows = {"a": 3, "b": 2, "c": 4, "d": 4}
    # Test is short until it holds 6 rows: b's 2 plus one new unit's 4.
    got = splits.keep_or_assign(record, rows, wanted=lambda test, u: sum(rows[x] for x in test) < 6, calibration_share=0.0, reason="new")
    assert got["a"] == "train" and got["b"] == "test"
    assert sorted([got["c"], got["d"]]) == ["test", "train"]


def test_new_units_fill_test_first_then_calibration_then_train(tmp_path):
    record = tmp_path / "d.jsonl"
    rows = {f"u{i}": 10 for i in range(10)}
    got = splits.keep_or_assign(record, rows, wanted=lambda test, u: sum(rows[x] for x in test) < 20, calibration_share=0.2, reason="new")
    assert sum(s == "test" for s in got.values()) == 2
    assert sum(s == "calibration" for s in got.values()) == 2
    assert sum(s == "train" for s in got.values()) == 6


def test_the_record_is_append_only_and_a_unit_is_never_reassigned(tmp_path):
    record = tmp_path / "d.jsonl"
    splits.append(record, {"a": "train"}, reason="first")
    with pytest.raises(ValueError):
        splits.append(record, {"a": "test"}, reason="again")
    assert splits.read(record) == {"a": "train"}


def test_assignments_are_recorded_with_their_reason(tmp_path):
    record = tmp_path / "d.jsonl"
    splits.keep_or_assign(record, {"x": 1}, wanted=lambda test, u: True, calibration_share=0.0, reason="coverage")
    line = record.read_text().splitlines()[0]
    assert '"reason": "coverage"' in line and '"split": "test"' in line
    assert splits.read(record) == {"x": "test"}


def test_a_named_cases_unit_goes_to_test_even_when_test_is_full(tmp_path):
    got = splits.keep_or_assign(tmp_path / "d.jsonl", {"a": 1, "named": 1}, wanted=lambda test, u: False, calibration_share=0.0,
                                reason="new", first={"named"})
    assert got == {"a": "train", "named": "test"}
