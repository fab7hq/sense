"""Tests for sense/model/multitask.py: training the state jobs on one decision model, and scoring each job."""
import json
import random

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from sense.state.jobs import entry_examples, screen_examples, turn_end_examples
from sense.model.multitask import (
    FAMILIES,
    REPEATS,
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


def test_every_job_trains_each_epoch_and_its_examples_repeat_as_the_table_says():
    by_job = {"surface": screen_examples([SCREEN] * 40), "turn_end": turn_end_examples([REPLY] * 3)}
    batches = epoch_batches(by_job, repeats_for(by_job), random.Random(0))
    seen = {job: sum(len(items) for j, items in batches if j == job) for job in by_job}
    assert seen == {"surface": 40 * REPEATS["surface"], "turn_end": 3 * REPEATS["turn_end"]}
    assert REPEATS["turn_end"] > REPEATS["conversation"] > REPEATS["surface"] == 1


def test_a_job_trained_alone_repeats_as_it_does_beside_the_others():
    together = {"surface": screen_examples([SCREEN] * 40), "turn_end": turn_end_examples([REPLY] * 3)}
    assert repeats_for({"turn_end": together["turn_end"]}) == {"turn_end": repeats_for(together)["turn_end"]}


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


def test_jobs_read_a_built_snapshot_each_text_once(tmp_path):
    from sense.model.multitask import load_jobs
    (tmp_path / "rows").mkdir()
    reply = {"harness": "codex", "split": "train"}
    (tmp_path / "rows" / "turn_end.jsonl").write_text("".join(json.dumps({**reply, **r}) + "\n" for r in (
        {"text": "Approve?", "asks": True}, {"text": "Done.", "asks": False}, {"text": "Done.", "asks": False},
        {"text": "Held out.", "asks": False, "split": "test"})))
    by_job = load_jobs(tmp_path, ["turn_end"], "train")
    assert sorted(e["label"] for e in by_job["turn_end"]) == [0.0, 1.0]
    assert len(load_jobs(tmp_path, ["turn_end"], "train", unique=False)["turn_end"]) == 3


def test_a_cell_the_labels_move_to_test_is_test_and_the_rest_keep_their_hash_split(tmp_path):
    from sense.model.multitask import scenario_buckets, scenario_split_bucket
    (tmp_path / "screen_split.jsonl").write_text('{"scenario_id": "agy:permission_prompt:r1:120x40", "split": "test"}\n')
    bucket = scenario_buckets(tmp_path)
    assert bucket("agy:permission_prompt:r1:120x40") == "test"
    assert bucket("agy:permission_prompt:r2:120x40") == scenario_split_bucket("agy:permission_prompt:r2:120x40")
    assert scenario_buckets(tmp_path / "none")("x:y:z:1x1") == scenario_split_bucket("x:y:z:1x1")
