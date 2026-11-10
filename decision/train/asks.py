"""The decision model and the Ask's questions (spec/bundle.md).

The decision model is the decision base (`base.py`: DeBERTa-v3-xsmall taught entailment) fine-tuned on
Fab7's labels. It reads a text and one question as a pair, `[CLS] text [SEP] question [SEP]`, and scores
it with one logit: entailment minus not_entailment. Every class of every Ask head is a question: a noul
head reads each logit as its own yes or no, and a choice head takes a softmax across its questions.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parent.parent
DECISION_BASE = ROOT / "checkpoints" / "decision_base"
ASK_TOKENIZER = ROOT / "checkpoints" / "ask_tokenizer.json"


ASK_HEADS: dict[str, tuple[str, list[str]]] = {
    "ask_task": (
        "noul",
        ["question", "research", "clarify", "plan", "implement", "diagnose", "review", "operate", "document"],
    ),
    "ask_result": ("derived", ["answer", "plan", "workspace_change", "evidence", "continuing_objective"]),
    "ask_effects": ("noul", ["read", "write", "execute", "external_effect"]),
    "ask_route": ("choice", ["direct", "plan", "goal", "review"]),
}


# One question per class, in the classes' order, worded from the conventions (spec/labels.md §7).
ASK_QUESTIONS: dict[str, list[str]] = {
    "ask_task": [
        "asks the agent something to be answered: what, how, why, where, can we, explain, show me",
        "asks to investigate before deciding: look up, read docs or changelogs, compare tools, gather context first",
        "decides, corrects, constrains or answers about something already on the table: go with B, drop 2, accept, what I mean is",
        "asks for a plan, design, brainstorm, spec or approach before or instead of building",
        "asks to change code, config, tests, scripts, UI or data in a repository",
        "asks to find the cause of a failure, slowness or wrong behaviour: why does it fail, debug, identify the issue",
        "asks to review, evaluate or audit existing work against something",
        "asks to act on the environment: run, install, build, release, deploy, push, commit, sign in, measure",
        "asks to write or change prose: docs, README, ADR, spec text, report, article, post, or to record a decision",
    ],
    "ask_effects": [
        "doing it reads the workspace",
        "doing it changes a file, a written plan included",
        "doing it runs commands or tests",
        "doing it acts beyond the machine: push, publish, release, deploy, post, send, tag, open or merge a PR",
    ],
    "ask_route": [
        "answer or do the work now: a question, a lookup, a small change, or work asked to start at once",
        "bounded work with effects and no immediate start asked: plan, approve, then build",
        "a continuing objective with an end condition: until, through its done-criteria, implement plans/x",
        "review existing work without changing it",
    ],
}


# The heads the model answers; `ask_result` follows from them by `derive_result`.
QUESTION_HEADS = [head for head, (kind, _) in ASK_HEADS.items() if kind != "derived"]


# The row field each head is labelled by.
LABEL_FIELD = {"ask_task": "task", "ask_result": "result", "ask_effects": "effects", "ask_route": "route"}


RISKY_EFFECTS = ("write", "execute", "external_effect")


RISKY_WEIGHT = 6.0


# Against the overconfidence the paraphrases of each train row would otherwise teach.
LABEL_SMOOTHING = 0.1


# An Ask longer than the model's 256 tokens keeps its first 190 and last 64, between [CLS] and [SEP].
MAX_SEQ_LEN = 256


# A question row longer than 256 tokens keeps the question whole and the Ask's last 32 tokens.
QUESTION_ROW_ASK_LAST_TOKENS = 32


# A question longer than this (a requirement can be) keeps its first tokens, so the text keeps room.
MAX_QUESTION_TOKENS = 128


class SenseAskModel(nn.Module):
    """The Ask encoder: an entailment classifier read as one logit per row, and its `[CLS]` vector."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        label2id = {k.lower(): v for k, v in net.config.label2id.items()}
        self.yes, self.no = label2id["entailment"], label2id["not_entailment"]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.net(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return out.logits[:, self.yes] - out.logits[:, self.no], out.hidden_states[-1][:, 0]


def ask_tokenizer(path: Path = ASK_TOKENIZER) -> Tokenizer:
    """The decision base's tokenizer, untruncated: Ask rows are cut by their own rule."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def new_ask_model(base: Path | str = DECISION_BASE) -> SenseAskModel:
    return SenseAskModel(AutoModelForSequenceClassification.from_pretrained(base, torch_dtype=torch.float32))


def load_ask_model(checkpoint: Path) -> SenseAskModel:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = dict(ckpt["config"])
    net = AutoModelForSequenceClassification.from_config(AutoConfig.for_model(config.pop("model_type"), **config))
    model = SenseAskModel(net)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def plain_ids(tokenizer: Tokenizer, text: str) -> list[int]:
    return list(encoded(tokenizer, text))


@functools.cache
def encoded(tokenizer: Tokenizer, text: str) -> tuple[int, ...]:
    """Each distinct text is tokenized once: an Ask's text is read by its 17 question rows, its rule rows and
    every epoch, and tokenizing it each time kept the GPU four-fifths idle."""
    return tuple(tokenizer.encode(text, add_special_tokens=False).ids)


def question_row_ids(tokenizer: Tokenizer, text: str, question: str) -> list[int]:
    """`[CLS] text [SEP] question [SEP]`, the Ask cut from its middle to fit 256 tokens."""
    ask, q = plain_ids(tokenizer, text), plain_ids(tokenizer, question)[:MAX_QUESTION_TOKENS]
    room = MAX_SEQ_LEN - len(q) - 3
    if len(ask) > room:
        ask = ask[: room - QUESTION_ROW_ASK_LAST_TOKENS] + ask[-QUESTION_ROW_ASK_LAST_TOKENS:]
    cls, sep = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")
    return [cls, *ask, sep, *q, sep]


def question_rows(tokenizer: Tokenizer, text: str) -> list[list[int]]:
    """One row per question, heads in ASK_HEADS order, classes in each head's order."""
    return [question_row_ids(tokenizer, text, q) for head in QUESTION_HEADS for q in ASK_QUESTIONS[head]]


def padded(batch_ids: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids in batch_ids)
    ids = torch.tensor([ids + [0] * (width - len(ids)) for ids in batch_ids], device=device)
    mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in batch_ids], device=device)
    return ids, mask


def split_heads(scores: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-head logits from a (rows, questions) score matrix."""
    out, start = {}, 0
    for head in QUESTION_HEADS:
        classes = ASK_HEADS[head][1]
        out[head] = scores[:, start : start + len(classes)]
        start += len(classes)
    return out


def head_logits(model: SenseAskModel, tokenizer: Tokenizer, rows: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    """Every head's logits for `rows`, from one (Ask, question) row per class."""
    ids = [q for r in rows for q in question_rows(tokenizer, r["text"])]
    scores, _ = model(*padded(ids, device))
    return split_heads(scores.float().view(len(rows), -1))


def ask_targets(rows: list[dict[str, Any]], head: str) -> torch.Tensor:
    kind, classes = ASK_HEADS[head]
    field = LABEL_FIELD[head]
    if kind == "choice":
        return torch.tensor([classes.index(r[field]) for r in rows])
    return torch.tensor([[float(c in r[field]) for c in classes] for r in rows])


def derive_result(route: str, tasks: set[str], effects: set[str], has_plan: bool = False) -> str:
    """What the turn delivers, from the other labels, by the labelling convention's rule: a goal with a plan
    works that plan."""
    if route == "goal":
        return "workspace_change" if has_plan else "continuing_objective"
    if route == "plan" or ("plan" in tasks and not tasks & {"implement", "operate", "document"}):
        return "plan"
    if route == "review":
        return "evidence"
    if "write" in effects:
        return "workspace_change"
    if tasks & {"review", "diagnose", "operate"}:
        return "evidence"
    return "answer"


def effect_weights() -> torch.Tensor:
    """Positives of the risky effects count six times, so the head leans towards caution."""
    classes = ASK_HEADS["ask_effects"][1]
    return torch.tensor([RISKY_WEIGHT if c in RISKY_EFFECTS else 1.0 for c in classes])


def heads_loss(logits: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=next(iter(logits.values())).device)
    for head in QUESTION_HEADS:
        if ASK_HEADS[head][0] == "choice":
            loss = loss + F.cross_entropy(logits[head], targets[head], label_smoothing=LABEL_SMOOTHING)
        elif head == "ask_effects":
            pos_weight = effect_weights().to(logits[head].device)
            loss = loss + F.binary_cross_entropy_with_logits(logits[head], targets[head], pos_weight=pos_weight)
        else:
            loss = loss + F.binary_cross_entropy_with_logits(logits[head], targets[head])
    return loss


def batch_loss(model: SenseAskModel, tokenizer: Tokenizer, rows: list[dict[str, Any]], device: torch.device) -> torch.Tensor:
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits = head_logits(model, tokenizer, rows, device)
    return heads_loss(logits, {head: ask_targets(rows, head).to(device) for head in QUESTION_HEADS})


@torch.no_grad()
def ask_logits_of(model: SenseAskModel, tokenizer: Tokenizer, rows: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    model.eval()
    parts: dict[str, list[torch.Tensor]] = {head: [] for head in QUESTION_HEADS}
    for start in range(0, len(rows), 4):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = head_logits(model, tokenizer, rows[start : start + 4], device)
        for head in QUESTION_HEADS:
            parts[head].append(logits[head].float().cpu())
    return {head: torch.cat(p) for head, p in parts.items()}


def lr_factor(step: int, total_steps: int) -> float:
    """Linear warmup over the first tenth of training, then linear decay to zero."""
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total_steps - step) / (total_steps - warmup))


def is_real(row: dict[str, Any]) -> bool:
    """A labelled intent someone typed, as against a train-only paraphrase or generated intent."""
    return row["source"] != "template"


def save_ask_model(model: SenseAskModel, out_path: Path, training: dict[str, Any]) -> Path:
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": model.net.config.to_dict(), "ask_training": training}, out_path)
    return out_path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def training_rows(labels: Path) -> list[dict[str, Any]]:
    """The gold rows and those under a chosen route, plus the train-only paraphrases, generated intents, contrast edits and LLM-written Asks beside them."""
    files = ["ask.jsonl", "chosen_ask.jsonl", "paraphrase_ask.jsonl", "generated_ask.jsonl", "contrast_ask.jsonl", "llm_ask.jsonl"]
    return [row for name in files if (labels / name).exists() for row in read_jsonl(labels / name)]
