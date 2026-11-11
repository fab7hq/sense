"""Exports, verifies and reports on a sense-d bundle end to end: the mechanics, from an untrained model."""
import json
import shutil
from pathlib import Path

import pytest
import torch

from decision.eval.report import decision_report
from decision.eval.verify import verify_decision_dir
from decision.train.asks import DECISION_BASE, ask_tokenizer, new_ask_model, read_jsonl, save_ask_model
from decision.train.export import export_decision_bundle, one_per_class
from decision.train.jobs import entry_examples, plan_examples, screen_examples, turn_end_examples, window_examples
from decision.train.multitask import DECISION_DATASET
from decision.train.rules import PRACTICES, load_rules

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = [
    {"requirement": "Retry the upload", "window": "+ for attempt in range(3):\n+     upload(path)", "explained": True},
    {"requirement": "Retry the upload", "window": "+ README: how to install", "explained": False},
    {"requirement": "Log each failure", "window": "+ log.warning('failed: %s', err)", "explained": True},
    {"requirement": "Log each failure", "window": "+ return 42", "explained": False},
]
REPLIES = [{"text": "Done. Tests pass.", "asks": False}, {"text": "Which plan do you want, A or B?", "asks": True},
           {"text": "Committed.", "asks": False}, {"text": "Should I also update the docs?", "asks": True}]
PLAN_PAIRS = [{"text": "implement plans/site", "candidate": "site: Site: The homepage.", "belongs": True},
              {"text": "implement plans/site", "candidate": "weft: Weft: The app.", "belongs": False},
              {"text": "fix the typo in the README", "candidate": "site: Site: The homepage.", "belongs": False},
              {"text": "continue the homepage redesign", "candidate": "site: Site: The homepage.", "belongs": True}]


def examples() -> dict:
    """Public stand-ins for the held-out examples: HostLab screens and entries, template Asks with two rules each."""
    tokenizer, whens = ask_tokenizer(), load_rules(PRACTICES)
    frames = one_per_class(read_jsonl(DECISION_DATASET / "labeled_surface.jsonl"))
    entries = one_per_class(read_jsonl(DECISION_DATASET / "labeled_conversation.jsonl"))
    templates = [t for t in read_jsonl(DECISION_DATASET / "templates.jsonl") if t.get("kind") == "ask"]
    asks = templates[:12]
    rules = lambda i: [{"rule": "practice.dry", "question": whens["practice.dry"], "relevant": i % 2 == 0},
                       {"rule": "practice.occam", "question": whens["practice.occam"], "relevant": i % 3 == 0}]
    return {"surface": screen_examples(frames), "conversation": entry_examples(entries, tokenizer),
            "ask": [{**a, "rules": rules(i)} for i, a in enumerate(asks)], "recall_net": window_examples(WINDOWS),
            "turn_end": turn_end_examples(REPLIES), "plan": plan_examples(PLAN_PAIRS),
            "frames": [r["frame"] for r in frames], "entries": entries, "templates": templates, "whens": whens}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    ckpt = tmp_path_factory.mktemp("ckpt") / "decision.pt"
    torch.manual_seed(0)
    save_ask_model(new_ask_model(DECISION_BASE), ckpt, {"epochs": 0})
    data = examples()
    jobs = {k: data[k] for k in ("surface", "conversation", "ask", "recall_net", "turn_end", "plan")}
    out = tmp_path_factory.mktemp("bundle")
    export_decision_bundle(ckpt, out, jobs, data["frames"], data["entries"], data["templates"], data["whens"])
    return out, jobs


def test_the_exported_bundle_verifies(built):
    bundle_dir, _ = built
    assert verify_decision_dir(bundle_dir) == []
    assert sorted(p.name for p in bundle_dir.iterdir()) == ["golden_vectors.jsonl", "manifest.json", "sense.int8.onnx", "tokenizer.json"]


def test_the_graph_answers_each_row_with_one_logit_and_nothing_else(built):
    import onnx
    graph = onnx.load(str(built[0] / "sense.int8.onnx")).graph
    assert [o.name for o in graph.output] == ["logit"]
    manifest = json.loads((built[0] / "manifest.json").read_text())
    assert "embedding" not in {h["name"] for h in manifest["heads"]}
    rows = [json.loads(l) for l in (built[0] / "golden_vectors.jsonl").read_text().splitlines()]
    assert "embedding" not in {r["head"] for r in rows}


def test_every_head_carries_its_questions_and_calibration_as_data(built):
    manifest = json.loads((built[0] / "manifest.json").read_text())
    assert manifest["schema"] == "fab7.sense.decision/2" and manifest["normalizer"] == "fab7.sense.decision.normalize/2"
    heads = {h["name"]: h for h in manifest["heads"]}
    assert len(heads["surface"]["questions"]) == 7 and "unsure_below" in heads["surface"]
    assert len(heads["ask_task"]["thresholds"]) == 9
    assert {"temperature", "threshold", "convention"} <= set(heads["rule_relevance"])
    assert {"temperature", "flag_below", "question_template"} <= set(heads["recall_net"])


def tampered(bundle_dir: Path, tmp_path: Path, change) -> Path:
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    change(copy)
    return copy


def test_verify_refuses_a_bundle_read_by_another_normalizer(built, tmp_path):
    def change(d):
        m = json.loads((d / "manifest.json").read_text())
        m["normalizer"] = "fab7.sense.decision.normalize/1"
        (d / "manifest.json").write_text(json.dumps(m))
    assert any("normalizer" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_verify_catches_a_question_changed_after_export(built, tmp_path):
    def change(d):
        m = json.loads((d / "manifest.json").read_text())
        m["heads"][0]["questions"][0] = "the agent is asleep"
        (d / "manifest.json").write_text(json.dumps(m))
    assert any("surface" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_verify_catches_a_golden_logit_off_by_more_than_1e_4(built, tmp_path):
    def change(d):
        rows = [json.loads(l) for l in (d / "golden_vectors.jsonl").read_text().splitlines()]
        row = next(r for r in rows if r["head"] == "recall_net")
        row["logit"] += 0.001
        (d / "golden_vectors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert any("recall_net" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_the_report_reads_every_head_as_weft_does(built):
    bundle_dir, jobs = built
    rows = [{"harness": "codex", **r} for r in REPLIES]
    plans = [{"slug": "site", "title": "Site", "candidate": "site: Site: The homepage."}, {"slug": "weft", "title": "Weft", "candidate": "weft: Weft: The app."}]
    report = decision_report(bundle_dir, {**jobs, "turn_end_rows": rows,
                                          "plan_rows": [{"text": "implement plans/site", "plans": plans, "truth": "site", "case": "names_plan"}]})
    assert report["S3_turn_end"]["head"] == "turn_end" and report["S3_turn_end"]["by_harness"]["codex"]["rows"] == 4
    assert report["S6_plan_pick"]["head"]["by_case"]["names_plan"]["right"] + report["S6_plan_pick"]["head"]["by_case"]["names_plan"]["none"] + report["S6_plan_pick"]["head"]["by_case"]["names_plan"]["wrong"] == 1
    assert report["cpu_latency_ms"]["plan"]["candidates"] == 2
    assert report["cpu_latency_ms"]["plan_shortlist"]["candidates"] == 2
    assert report["rows_per_call"] == {"screen": 7, "entry": 5, "ask": 17, "window": 1, "reply": 1, "plan": "one per candidate"}
    assert 0 <= report["surface"]["accuracy"] <= 1 and 0 <= report["ask"]["rule_jaccard"] <= 1
    assert report["recall_net"]["windows"] == 4 and report["cpu_latency_ms"]["screen"]["p50"] > 0
