"""Tests for sense/ask/asks.py: the decision model's rows, the Ask's heads, targets and loss."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sense.core.encoder import LABEL_SMOOTHING, ask_tokenizer, lr_factor, new_ask_model, plain_ids, question_row_ids
from sense.ask.asks import ASK_HEADS, ASK_QUESTIONS, QUESTION_HEADS, ask_targets, derive_result, effect_weights, head_logits, heads_loss, plans_by_ask, training_rows

# A public checkpoint of the decision base's architecture, standing in for the trained base.
TEST_BASE = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"


def ask_row(i: int, split: str) -> dict:
    planning = i % 2 == 0
    return {
        "kind": "ask",
        "id": f"t_{split}_{i}",
        "text": f"write a plan for feature {i}" if planning else f"what does module {i} do?",
        "task": ["plan"] if planning else ["question"],
        "result": "plan" if planning else "answer",
        "effects": ["read", "write"] if planning else ["read"],
        "route": "plan" if planning else "direct",
        "route_ambiguous": False,
        "source": "harness",
        "split": split,
    }


def test_risky_effects_count_six_times():
    classes = ASK_HEADS["ask_effects"][1]
    weights = dict(zip(classes, effect_weights().tolist()))
    assert weights == {"read": 1.0, "write": 6.0, "execute": 6.0, "external_effect": 6.0}


def test_the_softmax_heads_train_with_label_smoothing():
    logits = {h: torch.zeros(1, len(ASK_HEADS[h][1])) for h in QUESTION_HEADS}
    logits["ask_route"] = torch.tensor([[4.0, 0.0, 0.0, 0.0]])
    targets = {h: ask_targets([ask_row(1, "train")], h) for h in QUESTION_HEADS}
    loss = heads_loss(logits, targets)
    expected = sum(
        F.cross_entropy(logits[h], targets[h], label_smoothing=LABEL_SMOOTHING) if ASK_HEADS[h][0] == "choice"
        else F.binary_cross_entropy_with_logits(logits[h], targets[h], pos_weight=effect_weights() if h == "ask_effects" else None)
        for h in QUESTION_HEADS
    )
    assert torch.allclose(loss, expected)
    assert LABEL_SMOOTHING == 0.1


def test_the_learning_rate_warms_up_over_a_tenth_of_training_then_decays_to_zero():
    assert lr_factor(0, 100) == 0.1
    assert lr_factor(9, 100) == 1.0
    assert abs(lr_factor(55, 100) - 0.5) < 1e-9
    assert lr_factor(100, 100) == 0.0


def test_every_class_of_a_question_head_is_a_question_and_the_result_is_derived():
    assert {h: k for h, (k, _) in ASK_HEADS.items()} == {
        "ask_task": "noul", "ask_result": "derived", "ask_effects": "noul", "ask_route": "choice"}
    assert set(ASK_QUESTIONS) == set(QUESTION_HEADS) == {"ask_task", "ask_effects", "ask_route"}
    for head in QUESTION_HEADS:
        assert len(ASK_QUESTIONS[head]) == len(ASK_HEADS[head][1])
        assert all(isinstance(q, str) and q for q in ASK_QUESTIONS[head])


def test_the_result_follows_from_route_task_and_effects_in_order():
    assert derive_result("goal", {"implement"}, {"write"}) == "continuing_objective"
    assert derive_result("goal", {"implement"}, {"write"}, has_plan=True) == "workspace_change"
    assert derive_result("plan", {"implement"}, {"write"}) == "plan"
    assert derive_result("direct", {"plan"}, {"write"}) == "plan"
    assert derive_result("direct", {"plan", "implement"}, {"write"}) == "workspace_change"
    assert derive_result("review", {"review"}, {"read"}) == "evidence"
    assert derive_result("direct", {"implement"}, {"read", "write"}) == "workspace_change"
    assert derive_result("direct", {"diagnose"}, {"read", "execute"}) == "evidence"
    assert derive_result("direct", {"question"}, {"read"}) == "answer"


def test_a_question_row_is_the_ask_then_the_question_and_keeps_the_asks_end_when_long():
    tokenizer = ask_tokenizer()
    question = ASK_QUESTIONS["ask_task"][0]
    assert question_row_ids(tokenizer, "fix the login page", question) == tokenizer.encode("fix the login page", question).ids
    long_text = " ".join(f"word{i}" for i in range(600))
    long = question_row_ids(tokenizer, long_text, question)
    q_ids = tokenizer.encode(question, add_special_tokens=False).ids
    ask_ids = tokenizer.encode(long_text, add_special_tokens=False).ids
    assert len(long) == 256 and long[-len(q_ids) - 1 :] == [*q_ids, tokenizer.token_to_id("[SEP]")]
    assert long[-len(q_ids) - 2 - 32 : -len(q_ids) - 2] == ask_ids[-32:]


def test_head_logits_hold_one_column_per_class_from_one_row_per_question():
    model = new_ask_model(TEST_BASE).eval()
    rows = [ask_row(0, "train"), ask_row(1, "train")]
    logits = head_logits(model, ask_tokenizer(), rows, torch.device("cpu"))
    assert {h: tuple(x.shape) for h, x in logits.items()} == {h: (2, len(ASK_HEADS[h][1])) for h in QUESTION_HEADS}


def test_training_rows_read_the_gold_asks_and_no_row_a_local_model_made(tmp_path: Path):
    for name in ("ask.jsonl", "teacher_chosen_ask.jsonl", "teacher_ask.jsonl", "case_ask.jsonl", "chosen_ask.jsonl", "paraphrase_ask.jsonl", "llm_ask.jsonl"):
        (tmp_path / name).write_text(json.dumps(ask_row(0, "train") | {"id": name}) + "\n")
    assert [r["id"] for r in training_rows(tmp_path)] == ["ask.jsonl", "teacher_chosen_ask.jsonl", "teacher_ask.jsonl", "case_ask.jsonl"]


def test_rule_rows_read_the_gold_rule_rows_with_the_written_cases(tmp_path: Path):
    from sense.ask.rules import rule_rows
    for name in ("rule.jsonl", "teacher_chosen_rule.jsonl", "teacher_rule.jsonl", "case_rule.jsonl", "llm_rule.jsonl"):
        (tmp_path / name).write_text(json.dumps({"id": name}) + "\n")
    assert [r["id"] for r in rule_rows(tmp_path)] == ["rule.jsonl", "teacher_chosen_rule.jsonl", "teacher_rule.jsonl", "case_rule.jsonl"]


def test_a_text_is_tokenized_once_however_many_rows_and_epochs_read_it():
    class CountingTokenizer:
        calls = 0

        def encode(self, text, add_special_tokens=False):
            CountingTokenizer.calls += 1
            return SimpleNamespace(ids=[len(text)])

    tokenizer = CountingTokenizer()
    assert [plain_ids(tokenizer, "the same Ask") for _ in range(5)] == [[12]] * 5
    assert CountingTokenizer.calls == 1


def test_plan_candidates_are_grouped_under_their_ask(tmp_path):
    rows = [{"kind": "plan", "ask": "a1", "text": "continue the parser plan", "candidate": f"{slug}: {slug} plan: steps",
             "belongs": slug == "parser", "split": "train"} for slug in ("parser", "toile")]
    (tmp_path / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert plans_by_ask(tmp_path, "train") == {"a1": ("continue the parser plan", [("parser: parser plan: steps", True),
                                                                                    ("toile: toile plan: steps", False)])}
