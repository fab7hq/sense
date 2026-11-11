"""Bundle 2's heads (fab7.sense.decision/2): turn_end and plan, from their rows to Weft's answers."""
import numpy as np

from decision.eval.bundle import plan_default, turn_end_answer
from decision.train.export import base_heads, fit_plan, fit_turn_end
from decision.train.jobs import plan_examples, turn_end_examples


def test_a_turn_end_row_is_one_question_on_the_reply_alone():
    [e] = turn_end_examples([{"text": "x" * 1300 + "\nApprove to proceed?", "asks": True, "harness": "antigravity"}])
    assert e["job"] == "turn_end" and e["kind"] == "noul" and e["label"] == 1.0
    assert e["text"].endswith("x ↵ Approve to proceed?") and not e["text"].startswith("antigravity")


def test_a_plan_row_is_the_ask_then_the_candidate_in_the_question():
    [e] = plan_examples([{"text": "implement plans/site", "candidate": "site: Site: The homepage…", "belongs": True}])
    assert e["job"] == "plan" and e["kind"] == "noul" and e["label"] == 1.0
    assert e["text"] == "implement plans/site"
    assert e["question"].endswith("site: Site: The homepage...")


def test_bundle_2_carries_both_heads():
    heads = {h["name"]: h for h in base_heads()}
    assert heads["turn_end"]["kind"] == "noul" and heads["turn_end"]["text"] == "reply" and len(heads["turn_end"]["questions"]) == 1
    assert heads["plan"]["kind"] == "noul_per_item" and heads["plan"]["question_from"] == "plan.candidate"
    assert heads["plan"]["margin"] == 0.15 and "{candidate}" in heads["plan"]["question_template"]


def test_a_turn_end_asks_at_or_above_its_sure_cut_and_says_nothing_below():
    spec = {"temperature": 1.0, "sure": 0.8}
    assert turn_end_answer(spec, 3.0) == (round(float(1 / (1 + np.exp(-3.0))), 6), True)
    assert turn_end_answer(spec, 0.0)[1] is False


def test_the_plan_default_is_the_top_candidate_only_when_sure_and_ahead():
    spec = {"temperature": 1.0, "sure": 0.7, "margin": 0.15}
    assert plan_default(spec, {"site": 3.0, "weft": -2.0}) == "site"
    assert plan_default(spec, {"site": 0.2, "weft": -2.0}) is None, "below the sure cut"
    assert plan_default(spec, {"site": 3.0, "weft": 2.9}) is None, "not ahead of the runner-up"
    assert plan_default(spec, {}) is None


def test_calibration_fits_a_temperature_and_a_sure_cut():
    logits = np.array([3.0, 2.5, 2.0, -1.0, -2.0, -3.0] * 5)
    labels = np.array([1, 1, 1, 0, 0, 0] * 5)
    for fitted in (fit_turn_end(logits, labels), fit_plan(logits, labels)):
        assert fitted["temperature"] > 0 and 0 < fitted["sure"] < 1


def test_both_jobs_train_with_the_others_from_their_label_files(tmp_path):
    import json
    from decision.train.asks import ask_tokenizer
    from decision.train.multitask import FAMILIES, load_jobs
    (tmp_path / "turn_end.jsonl").write_text(json.dumps({"kind": "turn_end", "id": "t", "harness": "codex", "text": "Approve?", "asks": True, "split": "train"}) + "\n")
    (tmp_path / "plan.jsonl").write_text(json.dumps({"kind": "plan", "id": "p", "ask": "a", "text": "implement plans/site", "plan": "site", "title": "Site",
                                                     "candidate": "site: Site: x", "belongs": True, "case": "names_plan", "split": "train"}) + "\n")
    assert {"turn_end", "plan"} <= set(FAMILIES["all"])
    by_job = load_jobs(tmp_path, ["turn_end", "plan"], "train", ask_tokenizer())
    assert [e["label"] for e in by_job["turn_end"]] == [1.0] and [e["label"] for e in by_job["plan"]] == [1.0]


def test_the_generated_plan_pairs_train_beside_the_real_ones(tmp_path):
    import json
    from decision.train.asks import ask_tokenizer
    from decision.train.multitask import load_jobs
    row = {"kind": "plan", "ask": "a", "text": "implement plans/site", "plan": "site", "title": "Site", "candidate": "site: Site: x",
           "case": "names_plan", "split": "train"}
    (tmp_path / "plan.jsonl").write_text(json.dumps({**row, "id": "p", "belongs": True}) + "\n")
    (tmp_path / "generated_plan.jsonl").write_text(json.dumps({**row, "id": "g", "belongs": False}) + "\n")
    by_job = load_jobs(tmp_path, ["plan"], "train", ask_tokenizer())
    assert sorted(e["label"] for e in by_job["plan"]) == [0.0, 1.0]
