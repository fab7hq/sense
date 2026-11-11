"""Tests for decision/train/multitask.py: training every job on one decision model, and scoring each job."""
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from decision.train.asks import padded, question_row_ids
from decision.train.jobs import screen_examples, window_examples
from decision.train.multitask import (
    MAX_REPEATS,
    RULE_ROWS_PER_PART,
    MIN_ROW_SHARE,
    average_precision,
    epoch_batches,
    item_rows,
    repeats_for,
    rule_part_loss,
    rule_parts,
    unseen_in_training,
    with_paraphrases_at_most,
    job_loss,
    score_jobs,
    train_model,
)
from decision.train.rules import pair_loss

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = Tokenizer.from_file(str(ROOT / "checkpoints" / "ask_tokenizer.json"))
TOKENIZER.no_truncation()
TOKENIZER.no_padding()


class StubModel(nn.Module):
    """A decision model's shape: a yes-minus-no score and a [CLS] vector per row."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.EmbeddingBag(TOKENIZER.get_vocab_size(), 8, mode="sum")
        self.score = nn.Linear(8, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        cls = self.embed(input_ids, per_sample_weights=attention_mask.float())
        return self.score(cls).squeeze(-1), cls


RULES = [
    {"rule": "practice.kiss", "question": "The work writes code.", "relevant": True},
    {"rule": "practice.dry", "question": "Logic repeats.", "relevant": True},
    {"rule": "practice.occam", "question": "A fault is unexplained.", "relevant": False},
]
ASK = {"id": "a1", "text": "Add a retry to the upload client", "task": ["implement"], "effects": ["read", "write"], "route": "direct", "rules": RULES}
SCREEN = {"frame": {"harness": "codex", "pty": {}, "hook": {}, "screen": {"bottom_lines": ["› Allow command? (y/n)"]}}, "class_name": "waiting_permission"}
WINDOW = {"requirement": "Retry the upload", "window": "+ retry(3)", "explained": True}


def test_an_ask_trains_with_the_rules_the_convention_leaves_ranked_among_themselves():
    model = StubModel()
    with_rules = job_loss(model, TOKENIZER, "ask", [ASK], torch.device("cpu"), random.Random(0))
    without = job_loss(model, TOKENIZER, "ask", [{**ASK, "rules": []}], torch.device("cpu"), random.Random(0))
    rows = [question_row_ids(TOKENIZER, ASK["text"], r["question"]) for r in RULES[1:]]
    logits = model(*padded(rows, torch.device("cpu")))[0]
    expected = pair_loss([logits], [torch.tensor([1.0, 0.0])])
    assert torch.allclose(with_rules - without, expected, atol=1e-5)


def test_every_ask_trains_each_epoch_and_small_jobs_repeat_to_their_share_of_rows():
    by_job = {"ask": [ASK] * 40, "surface": screen_examples([SCREEN] * 3), "recall_net": window_examples([WINDOW] * 30)}
    batches = epoch_batches(by_job, repeats_for(by_job), random.Random(0))
    rows = {job: 0 for job in by_job}
    for job, items in batches:
        rows[job] += sum(item_rows(job, x) for x in items)
    assert sum(len(items) for job, items in batches if job == "ask") == 40
    total = sum(rows.values())
    for job in ("surface", "recall_net"):
        assert rows[job] / total >= MIN_ROW_SHARE[job] * 0.8
    assert {job for job, items in batches} == set(by_job)


def test_no_example_repeats_more_than_the_limit_an_epoch():
    by_job = {"ask": [ASK] * 400, "recall_net": window_examples([WINDOW])}
    assert repeats_for(by_job)["recall_net"] == MAX_REPEATS


def test_a_job_trained_alone_repeats_as_it_does_beside_the_others():
    together = {"ask": [ASK] * 40, "surface": screen_examples([SCREEN] * 3)}
    repeats = repeats_for(together)
    alone = epoch_batches({"surface": together["surface"]}, repeats, random.Random(0))
    assert sum(len(items) for _, items in alone) == 3 * repeats["surface"] > 3


def test_every_kind_of_job_gives_a_loss_that_trains_the_model():
    model = StubModel()
    for job, items in (("ask", [ASK]), ("surface", screen_examples([SCREEN])), ("recall_net", window_examples([WINDOW]))):
        model.zero_grad()
        loss = job_loss(model, TOKENIZER, job, items, torch.device("cpu"), random.Random(0))
        loss.backward()
        assert loss.ndim == 0 and loss.item() > 0
        assert model.score.weight.grad is not None and model.score.weight.grad.abs().sum() > 0


def test_average_precision_ranks_the_yes_rows_first():
    assert average_precision([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert abs(average_precision([0.9, 0.8, 0.1], [0, 1, 1]) - (1 / 2 + 2 / 3) / 2) < 1e-9


def test_scores_read_as_the_product_does():
    eval_by_job = {"ask": [ASK, {**ASK, "id": "a2"}], "surface": screen_examples([SCREEN]), "recall_net": window_examples([WINDOW, {**WINDOW, "explained": False}])}
    scores = score_jobs(StubModel(), TOKENIZER, eval_by_job, torch.device("cpu"))
    assert set(scores) == {
        "ask_task_macro_f1", "ask_route_accuracy", "rule_jaccard", "rule_average_precision",
        "surface_accuracy", "recall_net_average_precision",
    }
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_rules_go_in_parts_of_whole_asks_within_the_row_limit():
    many = [{**ASK, "id": f"a{i}", "rules": RULES * 10} for i in range(5)]
    parts = rule_parts(many + [{**ASK, "rules": []}])
    assert [len(p) for p in parts] and sum(len(p) for p in parts) == 5
    assert all(sum(len(r["rules"]) - 10 for r in p) <= RULE_ROWS_PER_PART for p in parts)


def test_rule_parts_sum_to_the_whole_batchs_rule_loss():
    logits = [torch.tensor([2.0, -1.0, 0.5, 0.1]), torch.tensor([0.3, -2.0]), torch.tensor([1.0, 0.0, -1.0])]
    relevant = [torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0]), torch.tensor([0.0, 1.0, 1.0])]
    n_pairs, n_ranked = 9, 2
    parts = rule_part_loss(logits[:1], relevant[:1], n_pairs, n_ranked) + rule_part_loss(logits[1:], relevant[1:], n_pairs, n_ranked)
    assert torch.allclose(parts, pair_loss(logits, relevant))


def test_the_check_can_keep_a_few_paraphrases_of_each_ask():
    asks = [{"id": "a1", "source": "harness"}] + [{"id": f"p{i}", "source": "template", "from": "a1"} for i in range(5)] + [{"id": "g1", "source": "template"}]
    kept = with_paraphrases_at_most(asks, 2)
    assert [a["id"] for a in kept] == ["a1", "p0", "p1", "g1"]


def test_held_out_examples_whose_text_training_saw_are_not_scored():
    seen = screen_examples([SCREEN])
    other = {**SCREEN, "frame": {**SCREEN["frame"], "screen": {"bottom_lines": ["› something else"]}}}
    held = screen_examples([SCREEN, other])
    kept, dropped = unseen_in_training({"surface": held}, {"surface": seen})
    assert [e["text"] for e in kept["surface"]] == [held[1]["text"]] and dropped == {"surface": 1}


def test_training_can_stop_early_and_reports_its_progress(capsys):
    by_job = {"ask": [ASK] * 6, "recall_net": window_examples([WINDOW] * 30)}
    model = train_model(StubModel(), by_job, repeats_for(by_job), TOKENIZER, torch.device("cpu"), epochs=2, seed=0, max_steps=3, log_every=1)
    assert not model.training
    lines = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [l["step"] for l in lines] == [1, 2, 3]
    assert lines[-1]["total_steps"] > 3
    assert all(l["loss"] > 0 and l["rows_per_second"] > 0 and l["eta_seconds"] >= 0 for l in lines)


def test_a_cell_the_labels_move_to_test_is_test_and_the_rest_keep_their_hash_split(tmp_path):
    from decision.train.multitask import scenario_buckets, scenario_split_bucket
    (tmp_path / "screen_split.jsonl").write_text('{"scenario_id": "agy:permission_prompt:r1:120x40", "split": "test"}\n')
    bucket = scenario_buckets(tmp_path)
    assert bucket("agy:permission_prompt:r1:120x40") == "test"
    assert bucket("agy:permission_prompt:r2:120x40") == scenario_split_bucket("agy:permission_prompt:r2:120x40")
    assert scenario_buckets(tmp_path / "none")("x:y:z:1x1") == scenario_split_bucket("x:y:z:1x1")
