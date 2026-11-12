"""sense-d's state jobs trained on one decision model, and each job scored on its own held-out rows.

- The jobs are the screen (`surface`), the transcript entry (`conversation`) and the turn's last reply
  (`turn_end`).
- The job with the most question rows trains once each epoch. The others are repeated each epoch up to a
  minimum share of the question rows, so the largest job does not drown them.
- Each step's batch comes from one job. `--family` trains one family alone, so a job's score alone
  and with the others can be compared; `all` is every state job.

    python -m sense.d.multitask <labels-dir> --family all --seed 0 --save model.pt --out scores.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from sense.core import decisions
from sense.core.encoder import ask_tokenizer, lr_factor, new_ask_model, padded, save_ask_model
from sense.core.jsonl import read_jsonl
from sense.core.paths import DECISION_BASE
from sense.core.store import dataset_dir
from sense.d.jobs import choice_loss, entry_examples, example_rows, screen_examples, screens_with_checked_labels, turn_end_examples
from sense.d.base import select_device

# Examples a step takes from each job: a screen is 7 rows, an entry 5, a reply 1.
EXAMPLES_PER_BATCH = {"surface": 8, "conversation": 12, "turn_end": 32}
# The share of an epoch's question rows each smaller job is repeated up to beside the largest one, and the
# most times any example repeats in an epoch.
MIN_ROW_SHARE = {"surface": 0.075, "conversation": 0.075, "turn_end": 0.03}
MAX_REPEATS = 20
FAMILIES = {"screen": ["surface", "conversation"], "turn_end": ["turn_end"]}
FAMILIES["all"] = [job for jobs in FAMILIES.values() for job in jobs]


def item_rows(job: str, item: dict[str, Any]) -> int:
    return len(item["wordings"]) if item["kind"] == "choice" else 1


def repeats_for(by_job: dict[str, list[Any]]) -> dict[str, int]:
    """How often each job's examples repeat an epoch: the job with the most rows once, the others up to their
    row share beside it, at most `MAX_REPEATS`. Worked out on every job's data, then kept for a job trained
    alone, so a job's exposure is the same alone and together."""
    rows = {job: sum(item_rows(job, x) for x in items) for job, items in by_job.items()}
    repeats = {job: 1 for job in by_job}
    if not rows:
        return repeats
    largest = max(rows, key=rows.__getitem__)
    others = sum(MIN_ROW_SHARE.get(job, 0.0) for job in by_job if job != largest)
    for job in by_job:
        if job != largest and rows[job]:
            target = MIN_ROW_SHARE.get(job, 0.0) * rows[largest] / (1 - others)
            repeats[job] = min(MAX_REPEATS, max(1, math.ceil(target / rows[job])))
    return repeats


def epoch_batches(by_job: dict[str, list[Any]], repeats: dict[str, int], rng: random.Random) -> list[tuple[str, list[Any]]]:
    """One epoch: every item of every job, repeated as `repeats` says, each job cut into its own batches,
    the batches shuffled together."""
    batches = []
    for job, items in by_job.items():
        picked = [x for _ in range(repeats.get(job, 1)) for x in rng.sample(items, len(items))]
        size = EXAMPLES_PER_BATCH[job]
        batches += [(job, picked[i : i + size]) for i in range(0, len(picked), size)]
    rng.shuffle(batches)
    return batches


def question_scores(model: torch.nn.Module, tokenizer: Tokenizer, items: list[dict[str, Any]], device: torch.device, rng: random.Random | None) -> torch.Tensor:
    rows = [row for example in items for row in example_rows(tokenizer, example, rng)]
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        scores, _ = model(*padded(rows, device))
    return scores.float()


def loss_parts(model: torch.nn.Module, tokenizer: Tokenizer, job: str, items: list[Any], device: torch.device, rng: random.Random) -> Iterator[torch.Tensor]:
    """A batch's loss: cross-entropy across a choice job's options, yes-or-no for a noul job."""
    scores = question_scores(model, tokenizer, items, device, rng)
    if items[0]["kind"] == "choice":
        yield choice_loss(scores.view(len(items), -1), torch.tensor([e["answer"] for e in items], device=device))
    else:
        yield F.binary_cross_entropy_with_logits(scores, torch.tensor([e["label"] for e in items], device=device))


def job_loss(model: torch.nn.Module, tokenizer: Tokenizer, job: str, items: list[Any], device: torch.device, rng: random.Random) -> torch.Tensor:
    return sum(loss_parts(model, tokenizer, job, items, device, rng))


def fit_jobs(
    by_job: dict[str, list[Any]], repeats: dict[str, int], tokenizer: Tokenizer, base: Path | str, device: torch.device,
    epochs: int, seed: int, max_steps: int | None = None,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    return train_model(new_ask_model(base).to(device), by_job, repeats, tokenizer, device, epochs, seed, max_steps)


def train_model(
    model: torch.nn.Module, by_job: dict[str, list[Any]], repeats: dict[str, int], tokenizer: Tokenizer, device: torch.device,
    epochs: int, seed: int, max_steps: int | None = None, log_every: int = 50,
) -> torch.nn.Module:
    """Trains `model` on every job; stops after `max_steps` when given, on the full run's schedule.
    Every `log_every` steps it prints a progress line: the step, the mean loss, rows a second and the full run's ETA."""
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    plans = [epoch_batches(by_job, repeats, rng) for _ in range(epochs)]
    total_steps = sum(len(p) for p in plans)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total_steps))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    model.train()
    started, rows, losses = time.perf_counter(), 0, []
    steps = [batch for plan in plans for batch in plan][:max_steps]
    for step, (job, items) in enumerate(steps, start=1):
        optimizer.zero_grad()
        loss = 0.0
        for part in loss_parts(model, tokenizer, job, items, device, rng):
            scaler.scale(part).backward()
            loss += part.detach()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        rows += sum(item_rows(job, x) for x in items)
        losses.append(loss)
        if step % log_every == 0 or step == len(steps):
            seconds = time.perf_counter() - started
            print(json.dumps({"step": step, "total_steps": total_steps, "loss": round(float(sum(losses)) / len(losses), 4),
                              "rows_per_second": round(rows / seconds, 1), "elapsed_seconds": round(seconds),
                              "eta_seconds": round(seconds / step * (total_steps - step))}), flush=True)
            losses = []
    return model.eval()


def average_precision(scores: list[float], labels: list[int]) -> float:
    """The mean, over the yes rows, of the precision at each one's rank."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(labels)[order]
    if hits.sum() == 0:
        return 0.0
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits == 1].mean())


@torch.no_grad()
def score_jobs(model: torch.nn.Module, tokenizer: Tokenizer, eval_by_job: dict[str, list[Any]], device: torch.device) -> dict[str, float]:
    """One measure per job on held-out rows, uncalibrated: the scores compare runs, not releases."""
    model.eval()
    scores: dict[str, float] = {}
    for job, items in eval_by_job.items():
        size = EXAMPLES_PER_BATCH[job]
        parts = [question_scores(model, tokenizer, items[i : i + size], device, None).cpu() for i in range(0, len(items), size)]
        out = torch.cat(parts)
        if items[0]["kind"] == "choice":
            picked = out.view(len(items), -1).argmax(1)
            scores[f"{job}_accuracy"] = round(float((picked == torch.tensor([e["answer"] for e in items])).float().mean()), 4)
        else:
            scores[f"{job}_average_precision"] = round(average_precision(out.tolist(), [int(e["label"]) for e in items]), 4)
    return scores


# The jobs whose held-out texts repeat training texts word for word (synthetic screens and entries recur across
# scenarios): half the calibration screens did, so scores read only the unseen ones.
DEDUPED_JOBS = ("surface", "conversation")


def unseen_in_training(held: dict[str, list[Any]], train: dict[str, list[Any]]) -> tuple[dict[str, list[Any]], dict[str, int]]:
    """The held-out examples whose text no training example has, and how many were left out per job."""
    kept, dropped = dict(held), {}
    for job in DEDUPED_JOBS:
        if job in held:
            seen = {e["text"] for e in train.get(job, [])}
            kept[job] = [e for e in held[job] if e["text"] not in seen]
            dropped[job] = len(held[job]) - len(kept[job])
    return kept, dropped


def scenario_split_bucket(scenario_id: str) -> str:
    """Deterministic scenario-grouped split into train / cal / test."""
    if ":split0" in scenario_id or ":split1" in scenario_id or ":split2" in scenario_id or ":split3" in scenario_id:
        return "train"
    if ":split4" in scenario_id:
        return "cal"
    if ":split5" in scenario_id:
        return "test"
    digest = hashlib.sha256(scenario_id.encode("utf-8")).digest()[0]
    if digest < 170:
        return "train"
    if digest < 212:
        return "cal"
    return "test"


def scenario_buckets(labels: Path):
    """Each scenario cell's split: test when the labels moved it there (`screen_split.jsonl`, made by
    `sense.d.screen_split`), else its hash split."""
    path = labels / "screen_split.jsonl"
    moved = {r["scenario_id"]: r["split"] for r in read_jsonl(path)} if path.exists() else {}
    return lambda scenario_id: moved.get(scenario_id) or scenario_split_bucket(scenario_id)


def missing_jobs(by_job: dict[str, list[Any]], jobs: list[str]) -> list[str]:
    return [job for job in jobs if not by_job.get(job)]


def checked_screens(labels: Path) -> dict[str, str]:
    """The checked label of each screen text rows label differently, by the text's digest, from the private folder."""
    return {k: d["class_name"] for k, d in decisions.current(labels / "checked_screen.jsonl", "text_sha256").items()}


def pending_screens(labels: Path) -> set[str]:
    """The screen texts the triage sent to review and no one has checked yet, by digest."""
    path = labels / "screen_pending.jsonl"
    return {r["text_sha256"] for r in read_jsonl(path)} if path.exists() else set()


def load_jobs(labels: Path, jobs: list[str], split: str, tokenizer: Tokenizer) -> dict[str, list[Any]]:
    """Each job's examples of one split (`train`, `calibration` or `test`)."""
    by_job: dict[str, list[Any]] = {}
    bucket = {"train": "train", "calibration": "cal", "test": "test"}[split]
    bucket_of = scenario_buckets(labels)
    in_split = lambda rows: [r for r in rows if r["split"] == split]
    if "surface" in jobs:
        rows, _ = screens_with_checked_labels(read_jsonl(dataset_dir(labels) / "labeled_surface.jsonl"), checked_screens(labels), pending_screens(labels))
        by_job["surface"] = screen_examples([r for r in rows if bucket_of(r["scenario_id"]) == bucket])
    if "conversation" in jobs:
        rows = read_jsonl(dataset_dir(labels) / "labeled_conversation.jsonl")
        by_job["conversation"] = entry_examples([r for r in rows if bucket_of(r["scenario_id"]) == bucket], tokenizer)
    if "turn_end" in jobs:
        files = [labels / "turn_end.jsonl", labels / "generated_turn_end.jsonl"]
        by_job["turn_end"] = turn_end_examples(in_split([r for f in files if f.exists() for r in read_jsonl(f)]))
    return by_job


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sense-d's state jobs on one decision model and score each")
    parser.add_argument("labels", type=Path, help="The private labels folder")
    parser.add_argument("--family", choices=sorted(FAMILIES), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--base", type=str, default=str(DECISION_BASE))
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many steps, on the full run's schedule (a smoke test)")
    parser.add_argument("--save", type=Path, default=None, help="Where to save the trained model, for export.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    device, tokenizer = select_device(), ask_tokenizer()
    train = load_jobs(args.labels, FAMILIES["all"], "train", tokenizer)
    calibration, seen = unseen_in_training(load_jobs(args.labels, FAMILIES["all"], "calibration", tokenizer), train)
    empty = missing_jobs(train, FAMILIES["all"]) + [f"{job} (calibration)" for job in missing_jobs(calibration, FAMILIES["all"])]
    if empty:
        raise SystemExit(f"no rows for: {', '.join(empty)}")
    repeats = repeats_for(train)
    family = {job: train[job] for job in FAMILIES[args.family]}
    model = fit_jobs(family, repeats, tokenizer, args.base, device, args.epochs, args.seed, args.max_steps)
    if args.save:
        save_ask_model(model, args.save, {"family": args.family, "seed": args.seed, "epochs": args.epochs})
    scores = score_jobs(model, tokenizer, calibration, device)
    result = {"family": args.family, "seed": args.seed, "epochs": args.epochs, "max_steps": args.max_steps,
              "train_examples": {job: len(items) for job, items in train.items()}, "repeats": repeats, "calibration_seen_in_training": seen,
              "calibration_scored": {job: len(items) for job, items in calibration.items()}, "scores": scores,
              "seconds": round(time.perf_counter() - started, 1)}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
