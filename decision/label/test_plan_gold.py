"""Tests for decision/label/plan_gold.py: the generated plan pairs' texts, blind audit, reader scores and triage."""
from decision.label.plan_gold import audit_sample, score, text_of, triage


def pair(i, belongs=False, case="unrelated", writer="claude", split="train"):
    return {"kind": "plan", "id": f"p_{i}", "ask": f"a_{i // 10}", "text": f"ask {i}", "plan": f"plan-{i}",
            "candidate": f"plan-{i}: Plan {i}: does {i}", "belongs": belongs, "case": case, "writer": writer, "split": split}


def reading(choice, confidence=0.9):
    return {"choice": choice, "confidence": confidence}


def test_a_pair_is_read_as_the_request_then_the_plan():
    assert text_of(pair(1)) == "Request: ask 1\n\nPlan: plan-1: Plan 1: does 1"


def test_the_audit_draws_the_same_blind_sample_per_writer_and_case():
    rows = [pair(i, case=c, writer=w) for i in range(40) for c in ("names_plan", "unrelated") for w in ("claude", "agy")]
    rows = [{**r, "id": f"{r['id']}_{r['case']}_{r['writer']}"} for r in rows]
    sample = audit_sample(rows, per_writer=4)
    assert sample == audit_sample(list(reversed(rows)), per_writer=4)
    assert len(sample) == 8
    assert {(s["writer"], s["case"]) for s in sample} == {(w, c) for w in ("claude", "agy") for c in ("names_plan", "unrelated")}
    assert all(set(s) == {"id", "writer", "case", "text"} for s in sample)


def test_a_reader_is_scored_exact_per_writer_and_counts_at_ninety_percent():
    labels = [{"id": f"p_{i}", "writer": "claude" if i < 10 else "agy", "belongs": i % 2 == 0} for i in range(20)]
    good = {f"p_{i}": reading("yes" if i % 2 == 0 else "no") for i in range(20)}
    bad = {**good, "p_1": reading("yes"), "p_3": reading("yes"), "p_5": reading("yes")}
    scores = score(labels, {"teacher_codex": good, "teacher_llm": bad})
    assert scores["teacher_codex"] == {"exact": 1.0, "by_writer": {"agy": 1.0, "claude": 1.0}, "counts": True}
    assert scores["teacher_llm"]["exact"] == 0.85 and not scores["teacher_llm"]["counts"]
    assert scores["teacher_llm"]["by_writer"]["claude"] == 0.7


def test_a_pair_is_gold_when_every_counted_reader_is_sure_and_reads_what_its_ask_was_written_to_be():
    rows = [pair(0, belongs=True), pair(1), pair(2), pair(3), pair(4)]
    readings = {"teacher_codex": {"p_0": reading("yes"), "p_1": reading("no"), "p_2": reading("yes"), "p_3": reading("no", 0.4)},
                "teacher_llm": {"p_0": reading("yes"), "p_1": reading("no"), "p_2": reading("yes"), "p_3": reading("no")}}
    out = triage(rows, readings, counted=("teacher_codex", "teacher_llm"), checked={})
    assert [r["id"] for r in out["gold"]] == ["p_0", "p_1"]
    assert [r["id"] for r in out["review_readers_vs_ask"]] == ["p_2"]
    assert [r["id"] for r in out["review_split"]] == ["p_3", "p_4"]
    assert out["review_split"][0]["readings"]["teacher_codex"] == reading("no", 0.4)


def test_a_checked_pair_is_decided_by_the_harness_and_keeps_its_reason():
    rows = [pair(0), pair(1, belongs=True)]
    checked = {"p_0": {"id": "p_0", "belongs": True, "reason": "continues its step 3"}}
    out = triage(rows, {"teacher_codex": {"p_1": reading("yes")}}, counted=("teacher_codex",), checked=checked)
    assert [(r["id"], r["belongs"], r["source"]) for r in out["gold"]] == [("p_1", True, "harness"), ("p_0", True, "checked")]
    assert out["gold"][1]["reason"] == "continues its step 3"
