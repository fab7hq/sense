"""sense-e end to end: a short run on made-up rows, exported and verified as Weft will read it."""
import json

import pytest

from sense.e.bundle import EmbeddingBundle
from sense.e.export import GOLDEN_FILE, export_embedding_bundle
from sense.e.test_train import RULES, ask, write
from sense.e.train import train
from sense.e.verify import verify_embedding_dir


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sense-e")
    labels = tmp / "labels"
    labels.mkdir()
    write(labels / "ask.jsonl", [ask(i) for i in range(6)] + [ask(i, "calibration", "plan") for i in range(6, 9)])
    write(labels / "rule.jsonl", [{"kind": "rule", "ask": f"a{i}", "rule": rule, "relevant": rule == "practice.simplest_model",
                                   "split": "train" if i < 6 else "calibration"}
                                  for i in range(9) for rule in ("practice.drawdown_stop", "practice.simplest_model")])
    write(labels / "plan.jsonl", [{"kind": "plan", "ask": "a1", "text": "continue the parser plan", "candidate": f"{s}: {s} plan: steps",
                                   "belongs": s == "parser", "split": split} for s in ("parser", "toile") for split in ("train", "calibration")])
    train(labels, RULES, tmp / "model.pt", max_steps=2, batch_size=4)
    out = tmp / "bundle"
    export_embedding_bundle(tmp / "model.pt", labels, out, rules=RULES, trained_from={"snapshot": "test"})
    return out


def test_the_exported_bundle_verifies(built):
    assert verify_embedding_dir(built) == []


def test_the_manifest_lays_the_heads_out_as_the_spec_says(built):
    m = json.loads((built / "manifest.json").read_text())
    assert m["schema"] == "fab7.sense.embedding/1" and m["dim"] == 768 and m["trained_from"] == {"snapshot": "test"}
    heads = {h["name"]: h for h in m["heads"]}
    assert [heads[n]["offset"] for n in ("ask_task", "ask_effects", "ask_route")] == [0, 9, 13]
    assert heads["rule_relevance"]["convention"] and {"scale", "bias", "sure"} <= set(heads["rule_relevance"])
    assert {"scale", "bias", "sure", "margin"} <= set(heads["plan"]) and heads["ask_result"]["kind"] == "derived"


def test_golden_vectors_hold_a_ranking_with_a_users_rule_and_a_plan_pick(built):
    rows = [json.loads(line) for line in (built / GOLDEN_FILE).read_text().splitlines()]
    ranking = next(r for r in rows if r["kind"] == "ranking")
    assert ranking["rules"][-1].startswith("Changelog Entry:") and len(ranking["p"]) == len(ranking["rules"])
    pick = next(r for r in rows if r["kind"] == "plan_pick")
    assert len(pick["candidates"]) == 5 and len(pick["p"]) == 5
    assert {r["kind"] for r in rows} >= {"normalize", "ask", "document"}


def test_verify_catches_an_embedding_changed_after_export(built, tmp_path):
    import shutil
    copy = tmp_path / "b"
    shutil.copytree(built, copy)
    rows = [json.loads(line) for line in (copy / GOLDEN_FILE).read_text().splitlines()]
    row = next(r for r in rows if r["kind"] == "ask")
    row["embedding"][0] += 0.01
    (copy / GOLDEN_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert any("embedding differs" in e for e in verify_embedding_dir(copy))


def test_a_rule_no_pack_ships_gets_a_score(built):
    p = EmbeddingBundle(built).similarity("rule_relevance", "Add a changelog line", ["Changelog Entry: The change is visible."])
    assert 0.0 <= float(p[0]) <= 1.0
