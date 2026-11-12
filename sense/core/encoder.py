"""The decision model (spec/bundle.md).

The decision model is the decision base (`base.py`: DeBERTa-v3-xsmall taught entailment) fine-tuned on
Fab7's labels. It reads a text and one question as a pair, `[CLS] text [SEP] question [SEP]`, and scores
it with one logit: entailment minus not_entailment.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForSequenceClassification

from sense.core.paths import ASK_TOKENIZER, DECISION_BASE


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


def padded(batch_ids: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids in batch_ids)
    ids = torch.tensor([ids + [0] * (width - len(ids)) for ids in batch_ids], device=device)
    mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in batch_ids], device=device)
    return ids, mask


def lr_factor(step: int, total_steps: int) -> float:
    """Linear warmup over the first tenth of training, then linear decay to zero."""
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total_steps - step) / (total_steps - warmup))


def save_ask_model(model: SenseAskModel, out_path: Path, training: dict[str, Any]) -> Path:
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": model.net.config.to_dict(), "ask_training": training}, out_path)
    return out_path
