from sense.state.turn_end_split import assign_splits


def reply(harness, asks, transcript):
    return {"harness": harness, "asks": asks, "from": transcript, "text": f"{harness} {asks} {transcript}"}


def test_each_harness_test_split_gets_asking_and_reporting_replies_and_a_transcript_stays_whole():
    rows = [reply("grok", i % 3 == 0, f"grok-t{i // 2}") for i in range(40)] + [reply("codex", i % 2 == 0, f"codex-t{i}") for i in range(30)]
    out = assign_splits(rows, need=4)
    for h in ("grok", "codex"):
        test = [r for r in out if r["harness"] == h and r["split"] == "test"]
        assert sum(r["asks"] for r in test) >= 4 and sum(not r["asks"] for r in test) >= 4
        assert any(r["split"] == "train" for r in out if r["harness"] == h)
    by_transcript = {}
    for r in out:
        by_transcript.setdefault(r["from"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_transcript.values())


def test_the_same_rows_get_the_same_splits():
    rows = [reply("agy", i % 2 == 0, f"t{i}") for i in range(20)]
    assert [r["split"] for r in assign_splits(rows, need=3)] == [r["split"] for r in assign_splits(list(reversed(rows)), need=3)][::-1]


def test_a_transcript_holding_a_named_case_goes_to_test_first():
    rows = [reply("antigravity", i % 2 == 0, f"agy-t{i}") for i in range(40)]
    rows.append({**reply("antigravity", True, "owner-plan"), "text": "Decisions to Confirm: OD-1. Approve to proceed?"})
    out = assign_splits(rows, need=2)
    assert next(r["split"] for r in out if r["from"] == "owner-plan") == "test"


def test_a_recorded_transcript_keeps_its_split_when_new_transcripts_arrive(tmp_path):
    record = tmp_path / "splits.jsonl"
    rows = [reply("codex", i % 2 == 0, f"codex-t{i}") for i in range(20)]
    first = {r["from"]: r["split"] for r in assign_splits(rows, need=3, record=record)}
    more = rows + [reply("codex", True, f"codex-new{i}") for i in range(20)]
    second = {r["from"]: r["split"] for r in assign_splits(more, need=30, record=record)}
    assert all(second[t] == s for t, s in first.items())
    assert any(second[f"codex-new{i}"] == "test" for i in range(20)), "a raised need fills test from the new ones"


def test_rows_the_build_leaves_out_do_not_fill_test():
    rows = [reply("codex", i % 2 == 0, f"quick-t{i}") for i in range(10)] + [reply("codex", i % 2 == 0, f"e2e-t{i}") for i in range(40)]
    out = assign_splits(rows, need=3, dropped=lambda source: source.startswith("quick-"))
    kept_test = [r for r in out if r["split"] == "test" and r["from"].startswith("e2e-")]
    assert sum(r["asks"] for r in kept_test) >= 3 and sum(not r["asks"] for r in kept_test) >= 3


def test_test_takes_transcripts_while_it_holds_too_few_entries():
    rows = [reply("antigravity", i % 2 == 0, f"observe:observe-20261117T000000Z/antigravity-80x24-l{i}/transcript.jsonl") for i in range(40)]
    entries = {f"observe-20261117T000000Z/antigravity-80x24-l{i}": {f"entry {i} {k}" for k in range(3)} for i in range(40)}
    out = assign_splits(rows, need=1, entries=entries, need_entries=12)
    test_units = {r["from"].split(":", 1)[1].rsplit("/", 1)[0] for r in out if r["split"] == "test"}
    assert sum(len(entries[u]) for u in test_units) >= 12
