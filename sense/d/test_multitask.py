"""Tests for sense/d/multitask.py: training the state jobs on one decision model, and scoring each job."""
import json
import random

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from sense.d.jobs import entry_examples, screen_examples, turn_end_examples
from sense.d.multitask import (
    FAMILIES,
    MAX_REPEATS,
    MIN_ROW_SHARE,
    average_precision,
    epoch_batches,
    item_rows,
    job_loss,
    repeats_for,
    score_jobs,
    train_model,
    unseen_in_training,
)
from sense.core.paths import ASK_TOKENIZER

TOKENIZER = Tokenizer.from_file(str(ASK_TOKENIZER))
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


SCREEN = {"frame": {"harness": "codex", "pty": {}, "hook": {}, "screen": {"bottom_lines": ["› Allow command? (y/n)"]}}, "class_name": "waiting_permission"}
ENTRY = {"harness": "codex", "entry_type": "message", "entry_snippet": "The tests pass.", "class_name": "agent_reply"}
REPLY = {"text": "Should I go on?", "asks": True}


def test_all_means_the_three_state_jobs():
    assert FAMILIES["all"] == ["surface", "conversation", "turn_end"]


def test_every_job_trains_each_epoch_and_small_jobs_repeat_to_their_share_of_rows():
    by_job = {"surface": screen_examples([SCREEN] * 40), "turn_end": turn_end_examples([REPLY] * 3)}
    batches = epoch_batches(by_job, repeats_for(by_job), random.Random(0))
    rows = {job: 0 for job in by_job}
    for job, items in batches:
        rows[job] += sum(item_rows(job, x) for x in items)
    assert sum(len(items) for job, items in batches if job == "surface") == 40
    assert rows["turn_end"] / sum(rows.values()) >= MIN_ROW_SHARE["turn_end"] * 0.8
    assert {job for job, items in batches} == set(by_job)


def test_no_example_repeats_more_than_the_limit_an_epoch():
    by_job = {"surface": screen_examples([SCREEN] * 400), "turn_end": turn_end_examples([REPLY])}
    assert repeats_for(by_job)["turn_end"] == MAX_REPEATS


def test_a_job_trained_alone_repeats_as_it_does_beside_the_others():
    together = {"surface": screen_examples([SCREEN] * 40), "turn_end": turn_end_examples([REPLY] * 3)}
    repeats = repeats_for(together)
    alone = epoch_batches({"turn_end": together["turn_end"]}, repeats, random.Random(0))
    assert sum(len(items) for _, items in alone) == 3 * repeats["turn_end"] > 3


def test_every_kind_of_job_gives_a_loss_that_trains_the_model():
    model = StubModel()
    jobs = (("surface", screen_examples([SCREEN])), ("conversation", entry_examples([ENTRY], TOKENIZER)), ("turn_end", turn_end_examples([REPLY])))
    for job, items in jobs:
        model.zero_grad()
        loss = job_loss(model, TOKENIZER, job, items, torch.device("cpu"), random.Random(0))
        loss.backward()
        assert loss.ndim == 0 and loss.item() > 0
        assert model.score.weight.grad is not None and model.score.weight.grad.abs().sum() > 0


def test_average_precision_ranks_the_yes_rows_first():
    assert average_precision([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert abs(average_precision([0.9, 0.8, 0.1], [0, 1, 1]) - (1 / 2 + 2 / 3) / 2) < 1e-9


def test_scores_read_as_the_product_does():
    eval_by_job = {"surface": screen_examples([SCREEN]), "conversation": entry_examples([ENTRY], TOKENIZER),
                   "turn_end": turn_end_examples([REPLY, {**REPLY, "asks": False}])}
    scores = score_jobs(StubModel(), TOKENIZER, eval_by_job, torch.device("cpu"))
    assert set(scores) == {"surface_accuracy", "conversation_accuracy", "turn_end_average_precision"}
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_held_out_examples_whose_text_training_saw_are_not_scored():
    seen = screen_examples([SCREEN])
    other = {**SCREEN, "frame": {**SCREEN["frame"], "screen": {"bottom_lines": ["› something else"]}}}
    held = screen_examples([SCREEN, other])
    kept, dropped = unseen_in_training({"surface": held}, {"surface": seen})
    assert [e["text"] for e in kept["surface"]] == [held[1]["text"]] and dropped == {"surface": 1}


def test_training_can_stop_early_and_reports_its_progress(capsys):
    by_job = {"surface": screen_examples([SCREEN] * 30), "turn_end": turn_end_examples([REPLY] * 30)}
    model = train_model(StubModel(), by_job, repeats_for(by_job), TOKENIZER, torch.device("cpu"), epochs=2, seed=0, max_steps=3, log_every=1)
    assert not model.training
    lines = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [l["step"] for l in lines] == [1, 2, 3]
    assert lines[-1]["total_steps"] > 3
    assert all(l["loss"] > 0 and l["rows_per_second"] > 0 and l["eta_seconds"] >= 0 for l in lines)


def test_turn_ends_train_from_their_label_file_and_the_generated_one_beside_it(tmp_path):
    from sense.core.encoder import ask_tokenizer
    from sense.d.multitask import load_jobs
    row = {"kind": "turn_end", "harness": "codex", "text": "Approve?", "split": "train"}
    (tmp_path / "turn_end.jsonl").write_text(json.dumps({**row, "id": "t", "asks": True}) + "\n")
    (tmp_path / "generated_turn_end.jsonl").write_text(json.dumps({**row, "id": "g", "asks": False}) + "\n")
    by_job = load_jobs(tmp_path, ["turn_end"], "train", ask_tokenizer())
    assert list(by_job) == ["turn_end"] and sorted(e["label"] for e in by_job["turn_end"]) == [0.0, 1.0]


def test_a_cell_the_labels_move_to_test_is_test_and_the_rest_keep_their_hash_split(tmp_path):
    from sense.d.multitask import scenario_buckets, scenario_split_bucket
    (tmp_path / "screen_split.jsonl").write_text('{"scenario_id": "agy:permission_prompt:r1:120x40", "split": "test"}\n')
    bucket = scenario_buckets(tmp_path)
    assert bucket("agy:permission_prompt:r1:120x40") == "test"
    assert bucket("agy:permission_prompt:r2:120x40") == scenario_split_bucket("agy:permission_prompt:r2:120x40")
    assert scenario_buckets(tmp_path / "none")("x:y:z:1x1") == scenario_split_bucket("x:y:z:1x1")
