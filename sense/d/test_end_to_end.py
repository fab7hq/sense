"""Exports, verifies and reports on a sense-d bundle end to end: the mechanics, from an untrained model."""
import json
import shutil
from pathlib import Path

import pytest
import torch

from sense.d.report import decision_report
from sense.d.verify import verify_decision_dir
from sense.core.encoder import ask_tokenizer, new_ask_model, save_ask_model
from sense.core.jsonl import read_jsonl
from sense.core.paths import DECISION_BASE, DECISION_DATASET
from sense.d.export import export_decision_bundle, one_per_class
from sense.d.jobs import entry_examples, screen_examples, turn_end_examples

STATE_HEADS = ["surface", "conversation", "turn_end"]
REPLIES = [{"text": "Done. Tests pass.", "asks": False}, {"text": "Which plan do you want, A or B?", "asks": True},
           {"text": "Committed.", "asks": False}, {"text": "Should I also update the docs?", "asks": True}]


def examples() -> dict:
    """Public stand-ins for the held-out examples: HostLab screens and entries, and made-up last replies."""
    frames = one_per_class(read_jsonl(DECISION_DATASET / "labeled_surface.jsonl"))
    entries = one_per_class(read_jsonl(DECISION_DATASET / "labeled_conversation.jsonl"))
    return {"surface": screen_examples(frames), "conversation": entry_examples(entries, ask_tokenizer()), "turn_end": turn_end_examples(REPLIES),
            "frames": [r["frame"] for r in frames], "entries": entries}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    ckpt = tmp_path_factory.mktemp("ckpt") / "decision.pt"
    torch.manual_seed(0)
    save_ask_model(new_ask_model(DECISION_BASE), ckpt, {"epochs": 0})
    data = examples()
    jobs = {k: data[k] for k in STATE_HEADS}
    out = tmp_path_factory.mktemp("bundle")
    export_decision_bundle(ckpt, out, jobs, data["frames"], data["entries"])
    return out, jobs


def test_the_exported_bundle_verifies(built):
    bundle_dir, _ = built
    assert verify_decision_dir(bundle_dir) == []
    assert sorted(p.name for p in bundle_dir.iterdir()) == ["golden_vectors.jsonl", "manifest.json", "sense.int8.onnx", "tokenizer.json"]


def test_the_graph_answers_each_row_with_one_logit_and_nothing_else(built):
    import onnx
    graph = onnx.load(str(built[0] / "sense.int8.onnx")).graph
    assert [o.name for o in graph.output] == ["logit"]


def test_the_bundle_holds_the_three_state_heads_and_no_ask_head(built):
    manifest = json.loads((built[0] / "manifest.json").read_text())
    assert manifest["schema"] == "fab7.sense.decision/3" and manifest["normalizer"] == "fab7.sense.decision.normalize/2"
    assert [h["name"] for h in manifest["heads"]] == STATE_HEADS
    rows = [json.loads(l) for l in (built[0] / "golden_vectors.jsonl").read_text().splitlines()]
    assert {r["head"] for r in rows} == {"normalize", *STATE_HEADS}
    assert {r["kind"] for r in rows if r["head"] == "normalize"} == {"screen", "entry", "reply"}


def test_every_head_carries_its_questions_and_calibration_as_data(built):
    heads = {h["name"]: h for h in json.loads((built[0] / "manifest.json").read_text())["heads"]}
    assert len(heads["surface"]["questions"]) == 7 and {"temperature", "unsure_below"} <= set(heads["surface"])
    assert len(heads["conversation"]["questions"]) == 5 and "temperature" in heads["conversation"]
    assert len(heads["turn_end"]["questions"]) == 1 and {"temperature", "sure"} <= set(heads["turn_end"])


def tampered(bundle_dir: Path, tmp_path: Path, change) -> Path:
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    change(copy)
    return copy


def edit_manifest(change):
    def edit(d):
        m = json.loads((d / "manifest.json").read_text())
        change(m)
        (d / "manifest.json").write_text(json.dumps(m))
    return edit


def test_verify_refuses_a_bundle_read_by_another_normalizer(built, tmp_path):
    change = edit_manifest(lambda m: m.update(normalizer="fab7.sense.decision.normalize/1"))
    assert any("normalizer" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_verify_refuses_the_schema_that_carried_ask_heads(built, tmp_path):
    change = edit_manifest(lambda m: m.update(schema="fab7.sense.decision/2"))
    assert any("schema" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_verify_refuses_a_head_beyond_the_state_heads(built, tmp_path):
    change = edit_manifest(lambda m: m["heads"].append({"name": "ask_route", "kind": "choice", "classes": ["direct"], "questions": ["x"], "temperature": 1.0}))
    assert any("ask_route" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_verify_catches_a_question_changed_after_export(built, tmp_path):
    change = edit_manifest(lambda m: m["heads"][0]["questions"].__setitem__(0, "the agent is asleep"))
    assert any("surface" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_verify_catches_a_golden_logit_off_by_more_than_1e_4(built, tmp_path):
    def change(d):
        rows = [json.loads(l) for l in (d / "golden_vectors.jsonl").read_text().splitlines()]
        row = next(r for r in rows if r["head"] == "turn_end")
        row["logit"] += 0.001
        (d / "golden_vectors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert any("turn_end" in e for e in verify_decision_dir(tampered(built[0], tmp_path, change)))


def test_the_report_reads_every_head_as_weft_does(built):
    bundle_dir, jobs = built
    rows = [{"harness": "codex", **r} for r in REPLIES]
    report = decision_report(bundle_dir, {**jobs, "turn_end_rows": rows})
    assert set(report) == {"version", "S1_screens", "S2_fresh_pane", "S3_turn_end", "surface", "conversation", "rows_per_call", "cpu_latency_ms"}
    assert report["S3_turn_end"]["head"] == "turn_end" and report["S3_turn_end"]["by_harness"]["codex"]["rows"] == 4
    assert report["rows_per_call"] == {"screen": 7, "entry": 5, "reply": 1}
    assert 0 <= report["surface"]["accuracy"] <= 1 and 0 <= report["conversation"]["accuracy"] <= 1
    assert set(report["cpu_latency_ms"]) == {"screen", "entry", "reply"} and report["cpu_latency_ms"]["screen"]["p50"] > 0
