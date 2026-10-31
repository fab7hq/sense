"""Tests for decision/train/jobs.py: every Weft job as questions to the one decision model."""
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from decision.train.jobs import (
    CONVERSATION_QUESTIONS,
    ENTRY_FIRST_TOKENS,
    SURFACE_QUESTIONS,
    WINDOW_QUESTIONS,
    choice_loss,
    entry_examples,
    example_rows,
    screen_examples,
    screen_digest,
    screen_label_conflicts,
    screens_with_checked_labels,
    window_examples,
)
from decision.train.normalize import decision_screen_text
from decision.train.jobs import CONVERSATION_CLASSES, SURFACE_CLASSES

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = Tokenizer.from_file(str(ROOT / "checkpoints" / "ask_tokenizer.json"))
FRAME = {"harness": "codex", "pty": {}, "hook": {}, "screen": {"bottom_lines": ["› Allow command? (y/n)"]}}


def test_every_class_has_a_question_and_a_paraphrase():
    assert list(SURFACE_QUESTIONS) == SURFACE_CLASSES
    assert list(CONVERSATION_QUESTIONS) == CONVERSATION_CLASSES
    for wordings in [*SURFACE_QUESTIONS.values(), *CONVERSATION_QUESTIONS.values(), WINDOW_QUESTIONS]:
        assert len(wordings) >= 2 and len(set(wordings)) == len(wordings)


def test_a_screen_asks_one_question_per_state_and_answers_its_label():
    [example] = screen_examples([{"frame": FRAME, "class_name": "waiting_permission"}])
    assert example["text"] == decision_screen_text(FRAME)
    assert example["kind"] == "choice" and example["answer"] == SURFACE_CLASSES.index("waiting_permission")
    assert example["questions"] == [wordings[0] for wordings in SURFACE_QUESTIONS.values()]


def test_an_entry_keeps_its_first_tokens_only():
    [example] = entry_examples([{"harness": "codex", "entry_type": "message", "entry_snippet": "word " * 400, "class_name": "agent_reply"}], TOKENIZER)
    assert len(TOKENIZER.encode(example["text"], add_special_tokens=False).ids) <= ENTRY_FIRST_TOKENS
    assert example["answer"] == CONVERSATION_CLASSES.index("agent_reply")


def test_a_window_is_asked_whether_it_does_its_requirement():
    [example] = window_examples([{"requirement": "Retry the upload", "window": "+ retry(3)", "explained": True}])
    assert (example["job"], example["kind"], example["text"], example["label"]) == ("recall_net", "noul", "+ retry(3)", 1.0)
    assert example["question"] == WINDOW_QUESTIONS[0].format(requirement="Retry the upload")
    assert example["wordings"] == [w.format(requirement="Retry the upload") for w in WINDOW_QUESTIONS]


def test_rows_fit_256_tokens_and_paraphrases_vary_only_in_training():
    [example] = screen_examples([{"frame": {**FRAME, "screen": {"bottom_lines": ["x " * 300]}}, "class_name": "idle_ready"}])
    canonical = example_rows(TOKENIZER, example)
    assert len(canonical) == 7 and all(len(r) <= 256 for r in canonical)
    varied = {tuple(map(tuple, example_rows(TOKENIZER, example, random.Random(seed)))) for seed in range(20)}
    assert len(varied) > 1


def test_the_choice_loss_is_cross_entropy_across_a_jobs_options():
    logits = torch.tensor([[2.0, -1.0, 0.5], [0.0, 3.0, 1.0]])
    answers = torch.tensor([0, 1])
    assert torch.allclose(choice_loss(logits, answers), F.cross_entropy(logits, answers, label_smoothing=0.1))


def test_a_requirement_too_long_for_a_row_is_cut_so_the_row_still_fits():
    [example] = window_examples([{"requirement": "keep it " * 400, "window": "+ code " * 400, "explained": False}])
    [row] = example_rows(TOKENIZER, example)
    assert len(row) == 256


def test_a_screen_rows_label_differently_takes_its_checked_label_and_stays_out_until_then():
    working = {**FRAME, "hook": {"hook_state": "working", "last_hook": "UserPromptSubmit"}}
    ready = {**FRAME, "hook": {"hook_state": "ready", "last_hook": "SessionStart"}}
    other = {**FRAME, "screen": {"bottom_lines": ["> "]}}
    rows = [{"frame": working, "class_name": "working", "label_source": "hook_exact"},
            {"frame": ready, "class_name": "idle_ready", "label_source": "hook_exact"},
            {"frame": other, "class_name": "idle_ready", "label_source": "hook_exact"}]
    assert list(screen_label_conflicts(rows)) == [decision_screen_text(FRAME)]
    assert screens_with_checked_labels(rows, {}) == ([rows[2]], 2)
    checked = {screen_digest(decision_screen_text(FRAME)): "waiting_permission"}
    kept, waiting = screens_with_checked_labels(rows, checked)
    assert waiting == 0
    assert [(r["class_name"], r["label_source"]) for r in kept] == [("waiting_permission", "checked")] * 2 + [("idle_ready", "hook_exact")]


def test_any_checked_text_takes_its_checked_label_and_a_text_under_review_waits():
    other = {**FRAME, "screen": {"bottom_lines": ["> "]}}
    rows = [{"frame": FRAME, "class_name": "working", "label_source": "hook_exact"},
            {"frame": other, "class_name": "idle_ready", "label_source": "hook_exact"}]
    digest = lambda f: screen_digest(decision_screen_text(f))
    kept, waiting = screens_with_checked_labels(rows, {digest(FRAME): "idle_ready"}, pending={digest(other)})
    assert waiting == 1 and [(r["class_name"], r["label_source"]) for r in kept] == [("idle_ready", "checked")]
