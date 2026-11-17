"""The build's data rules (spec/data.md §5): what leaves a training set, and what stops a build."""
from collections import Counter

from sense.model.build import dedupe, errors, leak_free, near_train, transcript_unit
from sense.model.build_ask import ask_extra, heads_ok, strip_chosen


def row(i, split, text, unit="u1", **extra):
    return {"id": f"id{i:08d}", "split": split, "text": text, "unit": unit, **extra}


def test_the_chosen_route_and_plan_leave_the_text_for_their_fields():
    assert strip_chosen("Chosen route: goal. Chosen plan: site: Site plan: the landing page. ship the page") == ("ship the page", "goal", "site")
    assert strip_chosen("Chosen route: review. check the PR") == ("check the PR", "review", None)
    assert strip_chosen("check the PR") == ("check the PR", None, None)


def test_a_held_out_text_or_near_copy_of_a_training_text_leaves_the_held_out_set():
    base = "the build fails on the parser test after the refactor of the tokenizer module today"
    train = [row(1, "train", base)]
    held = [row(2, "test", base), row(3, "test", base + " again"), row(4, "test", "a different request about the deploy script and its flags")]
    assert near_train(held, train) == {"id00000002", "id00000003"}
    drop = Counter()
    assert [r["id"] for r in leak_free(train + held, drop, "x")] == ["id00000001", "id00000004"]
    assert drop["x: held-out text in training"] == 2


def test_a_text_read_twice_in_its_unit_counts_once():
    drop = Counter()
    assert len(dedupe([row(1, "train", "a"), row(1, "train", "a")], drop, "x")) == 1 and drop["x: repeat in its unit"] == 1


def test_a_transcript_names_one_unit_for_its_entries_and_replies():
    assert transcript_unit("claude-code:observe-20261026T113206Z/claude-code-120x40") == "observe-20261026T113206Z/claude-code-120x40"
    assert transcript_unit("observe:observe-20261026T113206Z/claude-code-120x40/transcript.jsonl") == "observe-20261026T113206Z/claude-code-120x40"
    assert transcript_unit("claude:abc123") == "claude:abc123"


def test_each_launch_is_a_unit_of_its_own():
    launch = "observe:observe-20261117T052148Z/claude-code-80x24-turn_ends_asking.pick/transcript.jsonl"
    assert transcript_unit(launch) == "observe-20261117T052148Z/claude-code-80x24-turn_ends_asking.pick"
    assert transcript_unit("claude-code:observe-20261117T052148Z/claude-code-80x24-turn_ends_asking.pick") == transcript_unit(launch)


def test_the_labelling_convention_holds_on_every_heads_row():
    assert heads_ok({"task": ["implement"], "effects": ["read", "write", "execute"]})
    assert not heads_ok({"task": ["implement"], "effects": ["read"]})
    assert not heads_ok({"task": ["question"], "effects": ["execute"]})


def test_a_chosen_route_in_the_text_or_a_local_writer_stops_the_build():
    assert ask_extra("heads", {"text": "Chosen route: plan. do it", "task": ["plan"], "effects": ["read"], "source": "owner", "writer": "owner"})
    assert ask_extra("rules", {"text": "x", "source": "written", "writer": "hostlab/qwen3.8:27b"}) == ["a local model wrote it"]
    assert ask_extra("rules", {"text": "x", "source": "written", "writer": "codex:gpt-6.1-terra"}) == []


def test_a_unit_in_two_splits_stops_the_build(monkeypatch):
    import sense.model.build as B
    monkeypatch.setattr(B.fixtures, "row_schema", lambda adapter, job: {"type": "object"})
    found = errors("state", {"entry": [row(1, "train", "a", unit="t1"), row(2, "test", "b", unit="t1")]})
    assert found == ["entry: unit t1 is in ['test', 'train']"]


def test_a_rule_label_comes_from_the_reading_that_gave_the_rule_in_its_current_words():
    from sense.model.build_ask import rule_reading
    old, new = {"when": "old", "text": "t"}, {"when": "new", "text": "t"}
    given = {"s_old_00": {"r.a": old}, "s_new_00": {"r.a": new}, "s_other0": {"r.b": new}}
    reads = {"codex": [{"at": "1", "rule_set": "s_old_00", "rules": ["r.a"]}, {"at": "2", "rule_set": "s_new_00", "rules": []}],
             "agy": [{"at": "1", "rule_set": "s_old_00", "rules": []}, {"at": "3", "rule_set": "s_other0", "rules": []}]}
    assert rule_reading(reads, "r.a", new, given) == ("s_new_00", {"codex": False, "agy": False}), "agy's carried answer is from its old reading"
    assert rule_reading(reads, "r.c", new, given) == ("unread", {})
