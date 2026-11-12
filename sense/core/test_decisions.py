from sense.core import decisions


def test_a_later_decision_supersedes_an_earlier_one_and_both_stay_on_record(tmp_path):
    log = tmp_path / "checked_screen.jsonl"
    decisions.record(log, {"text_sha256": "a", "class_name": "working"}, reason="spinner")
    decisions.record(log, {"text_sha256": "a", "class_name": "idle_ready"}, reason="the spinner is a footer")
    assert decisions.current(log, "text_sha256") == {"a": {"text_sha256": "a", "class_name": "idle_ready", "reason": "the spinner is a footer",
                                                          "at": decisions.current(log, "text_sha256")["a"]["at"]}}
    assert len(log.read_text().splitlines()) == 2
    assert oct(log.stat().st_mode & 0o777) == "0o600"


def test_a_missing_log_has_no_decisions(tmp_path):
    assert decisions.current(tmp_path / "none.jsonl", "id") == {}
