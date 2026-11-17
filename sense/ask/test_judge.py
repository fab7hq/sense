"""The judge's parts and their check: calibration decides whether a part's judgements count."""
import json

import sense.ask.judge as J


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_a_rule_part_counts_only_when_the_judge_agrees_with_its_hidden_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "JUDGED", tmp_path / "judged.jsonl")
    name = "rule-practice.leakage-0.jsonl"
    write(tmp_path / "parts" / name, [{"ask": a, "text": a} for a in ("x1", "c1", "c2", "c3")])
    (tmp_path / "calibration.json").write_text(json.dumps({name: {"c1": True, "c2": False, "c3": False}}))
    answer = lambda values: write(tmp_path / "out" / name, [{"ask": a, "item": "rule:practice.leakage", "value": v, "reason": "r"} for a, v in values.items()])
    answer({"x1": True, "c1": True, "c2": False, "c3": False})
    good = J.check(tmp_path, name, append=True)
    assert good["passed"] and good["judged"] == 1
    assert [json.loads(l)["ask"] for l in (tmp_path / "judged.jsonl").read_text().splitlines()] == ["x1"], "calibration Asks never enter the log"
    answer({"x1": True, "c1": False, "c2": False, "c3": False})
    assert not J.check(tmp_path, name, append=True)["passed"]


def test_a_heads_part_needs_every_split_item_once_with_a_valid_value(tmp_path):
    write(tmp_path / "parts" / "heads-00.jsonl", [{"ask": "a1", "text": "t", "agreed": {}, "split": {"route": ["plan", "goal"], "task": [["plan"], ["implement"]]}}])
    write(tmp_path / "out" / "heads-00.jsonl", [{"ask": "a1", "item": "route", "value": "goal", "reason": "r"},
                                                {"ask": "a1", "item": "task", "value": ["implement"], "reason": "r"}])
    assert J.check(tmp_path, "heads-00.jsonl", append=False)["missing"] == 1, "route_ambiguous goes with route"
