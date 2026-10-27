"""The decision base: `microsoft/deberta-v3-xsmall` taught to judge whether a statement holds for a text.

It follows Laurer et al.'s universal classifier (arXiv 2312.17543): every pair is (text, hypothesis)
labelled entailment or not_entailment, trained with their settings (lr 2e-5, batch 32, 3 epochs,
6% linear warmup, weight decay 0.01). The pairs are their published set, `MoritzLaurer/dataset_train_nli`,
keeping only the human-labelled sources their own licence overview marks commercially compatible. The decision model
then fine-tunes from this base on Fab7's own labels.

    python -m decision.train.base <train.parquet> <out-dir>
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DECISION_BASE = "microsoft/deberta-v3-xsmall"


# The commercially compatible sources of the set, by its `datasets_overview.csv`, labelled by people:
# its model-written source (Mixtral) is left out.
COMMERCIAL_TASKS = {
    "mnli", "fevernli", "massive", "banking77", "manifesto",
    "hatexplain", "hateoffensive", "biasframes_sex", "biasframes_intent", "biasframes_offensive",
    "rottentomatoes", "amazonpolarity", "wellformedquery", "spam",
    "wikitoxic_insult", "wikitoxic_toxicaggregated", "wikitoxic_obscene", "wikitoxic_identityhate", "wikitoxic_threat",
}


LABELS = {"entailment": 0, "not_entailment": 1}


MAX_SEQ_LEN = 256


def commercial_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["task_name"] in COMMERCIAL_TASKS]


def pair_length(row: dict[str, Any]) -> int:
    return len(row["text"]) + len(row["hypothesis"])


def length_batches(
    rows: list[dict[str, Any]], batch_size: int, rng: random.Random, length: Callable[[dict[str, Any]], int] = pair_length, pool: int = 50
) -> list[list[dict[str, Any]]]:
    """Shuffled batches of rows of similar length, so a batch pads little: each pool of 50 batches'
    rows is sorted by length before it is cut, then the batches are shuffled."""
    rows = list(rows)
    rng.shuffle(rows)
    batches = []
    for start in range(0, len(rows), batch_size * pool):
        chunk = sorted(rows[start : start + batch_size * pool], key=length)
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def warmup_linear(step: int, total_steps: int, warmup_ratio: float = 0.06) -> float:
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total_steps - step) / (total_steps - warmup))


def train_decision_base(rows: list[dict[str, Any]], out_dir: Path, epochs: int = 3, batch_size: int = 32, seed: int = 42) -> Path:
    """Fine-tunes the base on the pairs, saving it after every epoch so a lost runtime keeps its progress."""
    random.seed(seed)
    torch.manual_seed(seed)
    device = select_device()
    tokenizer = AutoTokenizer.from_pretrained(DECISION_BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        DECISION_BASE, num_labels=2, id2label={v: k for k, v in LABELS.items()}, label2id=LABELS, torch_dtype=torch.float32
    ).to(device)
    no_decay = [p for n, p in model.named_parameters() if "bias" in n or "LayerNorm" in n]
    decay = [p for n, p in model.named_parameters() if not ("bias" in n or "LayerNorm" in n)]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=2e-5)
    rng = random.Random(seed)
    schedule = [length_batches(rows, batch_size, rng) for _ in range(epochs)]
    total_steps = sum(len(batches) for batches in schedule)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_linear(step, total_steps))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    started, step = time.time(), 0
    for epoch, batches in enumerate(schedule):
        model.train()
        for batch in batches:
            enc = tokenizer([r["text"] for r in batch], [r["hypothesis"] for r in batch], truncation="longest_first",
                            max_length=MAX_SEQ_LEN, padding=True, return_tensors="pt").to(device)
            labels = torch.tensor([int(r["labels"]) for r in batch], device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(**enc).logits.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if step % 1000 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "of": total_steps, "loss": round(float(loss), 4),
                                  "pairs_per_s": round(step * batch_size / (time.time() - started), 1)}), flush=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        print(json.dumps({"epoch_done": epoch, "seconds": round(time.time() - started)}), flush=True)
    return out_dir


def select_device(requested: str | None = None) -> torch.device:
    if requested:
        if requested == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description="Train the Sense decision base on commercially usable NLI pairs")
    parser.add_argument("parquet", type=Path, help="MoritzLaurer/dataset_train_nli's train split")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    rows = commercial_rows(pq.read_table(args.parquet).to_pylist())
    print(json.dumps({"pairs": len(rows)}), flush=True)
    train_decision_base(rows, args.out_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
