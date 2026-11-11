"""Every Weft job trained on one decision model, and each job scored on its own held-out rows.

- An Ask trains with its 17 questions and the practice rules the convention leaves, in one step: the
  rules' loss is yes-or-no plus a ranking among the Ask's candidates.
- Every Ask trains each epoch. The screen, the transcript and code windows are repeated each epoch
  up to a minimum share of the question rows, so the Ask's rows do not drown them.
- Each step's batch comes from one job. `--family` trains one family alone, so a job's score alone
  and with the others can be compared.
- Scores read as the product does: task F1 at per-class thresholds, rule Jaccard per Ask with the
  convention's rules decided from the Ask's own answers.

    python -m decision.train.multitask <labels-dir> --family all --seed 0 --save model.pt --out scores.json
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

from decision.train.asks import (
    ASK_HEADS,
    DECISION_BASE,
    ask_logits_of,
    ask_targets,
    ask_tokenizer,
    batch_loss,
    is_real,
    lr_factor,
    new_ask_model,
    padded,
    question_row_ids,
    read_jsonl,
    save_ask_model,
    training_rows,
)
from decision.train.calibrate import THRESHOLDS, mean_jaccard, sigmoid
from decision.train.jobs import (choice_loss, entry_examples, example_rows, plan_examples, screen_examples, screens_with_checked_labels, turn_end_examples,
                                 window_examples)
from decision.train.rules import CONVENTION_RULE_IDS, PRACTICES, convention_rules, gold_rule_rows, load_rules, proposal_scores, rule_rows
from decision.train.base import select_device

ROOT = Path(__file__).resolve().parent.parent
# Screens and transcript entries labelled for the decision model.
DECISION_DATASET = ROOT / "dataset"

# Examples a step takes from each job: an Ask is 17 rows and its rules, a screen 8, an entry 5, a window 1.
EXAMPLES_PER_BATCH = {"ask": 4, "surface": 8, "conversation": 12, "recall_net": 32, "turn_end": 32, "plan": 32}
# The share of an epoch's question rows each smaller job is repeated up to beside the Ask, and the most
# times any example repeats in an epoch (213 code windows would otherwise repeat about 170 times).
MIN_ROW_SHARE = {"surface": 0.075, "conversation": 0.075, "recall_net": 0.05, "turn_end": 0.03, "plan": 0.08}
MAX_REPEATS = 20
FAMILIES = {"ask": ["ask"], "screen": ["surface", "conversation"], "windows": ["recall_net"], "turn_end": ["turn_end"], "plan": ["plan"]}
FAMILIES["all"] = [job for jobs in FAMILIES.values() for job in jobs]
ASK_QUESTION_ROWS = 17
# Rule rows one part of an Ask batch holds at once, whole Asks at a time: a long Ask's ~45 rules each carry
# its 256 tokens, and four such Asks' rules in one pass peaked at 22.3 of an RTX 4090's 23.7 GB.
RULE_ROWS_PER_PART = 64


def training_rules(ask: dict[str, Any]) -> list[dict[str, Any]]:
    """The Ask's candidate rules a question decides: those the convention leaves."""
    return [r for r in ask.get("rules", []) if r["rule"] not in CONVENTION_RULE_IDS]


def item_rows(job: str, item: dict[str, Any]) -> int:
    if job == "ask":
        return ASK_QUESTION_ROWS + len(training_rules(item))
    return len(item["wordings"]) if item["kind"] == "choice" else 1


def repeats_for(by_job: dict[str, list[Any]]) -> dict[str, int]:
    """How often each job's examples repeat an epoch: the smaller jobs up to their row share beside the Ask,
    at most `MAX_REPEATS`. Worked out on every job's data, then kept for a job trained alone, so a job's
    exposure is the same alone and together."""
    rows = {job: sum(item_rows(job, x) for x in items) for job, items in by_job.items()}
    others = sum(MIN_ROW_SHARE[job] for job in by_job if job in MIN_ROW_SHARE)
    repeats = {job: 1 for job in by_job}
    for job in by_job:
        if "ask" in by_job and job in MIN_ROW_SHARE and rows[job]:
            target = MIN_ROW_SHARE[job] * rows["ask"] / (1 - others)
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


def rule_question_logits(model: torch.nn.Module, tokenizer: Tokenizer, asks: list[dict[str, Any]], device: torch.device, rules_of) -> list[torch.Tensor]:
    """Each Ask's logits for its rules (`rules_of(ask)`), from one pass over all their rows."""
    rows = [question_row_ids(tokenizer, a["text"], r["question"]) for a in asks for r in rules_of(a)]
    if not rows:
        return [torch.zeros(0, device=device) for _ in asks]
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        scores, _ = model(*padded(rows, device))
    return list(scores.float().split([len(rules_of(a)) for a in asks]))


def question_scores(model: torch.nn.Module, tokenizer: Tokenizer, items: list[dict[str, Any]], device: torch.device, rng: random.Random | None) -> torch.Tensor:
    rows = [row for example in items for row in example_rows(tokenizer, example, rng)]
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        scores, _ = model(*padded(rows, device))
    return scores.float()


def rule_parts(asks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The batch's Asks with rules, in groups whose rule rows stay within `RULE_ROWS_PER_PART` (an Ask is never split)."""
    parts, part, rows = [], [], 0
    for ask in (a for a in asks if training_rules(a)):
        if part and rows + len(training_rules(ask)) > RULE_ROWS_PER_PART:
            parts.append(part)
            part, rows = [], 0
        part.append(ask)
        rows += len(training_rules(ask))
    return parts + ([part] if part else [])


def rule_part_loss(logits: list[torch.Tensor], relevant: list[torch.Tensor], n_pairs: int, n_ranked: int) -> torch.Tensor:
    """One part's share of the batch's `pair_loss`: its pairs' cross-entropy over the batch's `n_pairs`, and its Asks'
    ranking terms over the batch's `n_ranked` Asks with a relevant rule, so the parts sum to the batch's loss."""
    bce = F.binary_cross_entropy_with_logits(torch.cat(logits), torch.cat(relevant), reduction="sum") / n_pairs
    ranking = [-(r / r.sum() * torch.log_softmax(l, dim=0)).sum() for l, r in zip(logits, relevant) if r.sum() > 0]
    return 0.5 * bce + (0.5 * torch.stack(ranking).sum() / n_ranked if ranking else 0.0)


def loss_parts(model: torch.nn.Module, tokenizer: Tokenizer, job: str, items: list[Any], device: torch.device, rng: random.Random) -> Iterator[torch.Tensor]:
    """A batch's loss in parts, each built only when the one before it is done with: training backpropagates
    each part on its own. An Ask batch's questions go in one pass, then its rules in groups of whole Asks,
    normalized by the whole batch, so the parts sum to the batch's loss."""
    if job == "ask":
        yield batch_loss(model, tokenizer, items, device)
        rules = [training_rules(a) for a in items]
        n_pairs = sum(len(r) for r in rules)
        n_ranked = sum(1 for r in rules if any(x["relevant"] for x in r))
        for part in rule_parts(items):
            logits = rule_question_logits(model, tokenizer, part, device, training_rules)
            relevant = [torch.tensor([float(r["relevant"]) for r in training_rules(a)], device=device) for a in part]
            yield rule_part_loss(logits, relevant, n_pairs, n_ranked)
        return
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


def best_thresholds(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per class, the logit cut with the best F1 on these rows, as calibration would pick it."""
    cuts = np.linspace(-6, 6, 121)
    def f1(c: int, cut: float) -> float:
        on = logits[:, c] >= cut
        denom = on.sum() + y[:, c].sum()
        return 1.0 if denom == 0 else 2 * (on & y[:, c]).sum() / denom
    return np.array([max(cuts, key=lambda cut: f1(c, cut)) for c in range(y.shape[1])])


def macro_f1(on: np.ndarray, y: np.ndarray) -> float:
    tp = (on & y).sum(0)
    denom = on.sum(0) + y.sum(0)
    return float(np.mean(np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1))))


def rule_scores(model: torch.nn.Module, tokenizer: Tokenizer, asks: list[dict[str, Any]], logits: dict[str, torch.Tensor], device: torch.device) -> dict[str, float]:
    """Rule Jaccard per Ask, the convention's rules decided from the Ask's own task and effects answers, the rest
    by their question at the best τ; and the average precision of the questions alone."""
    on = {}
    for head in ("ask_task", "ask_effects"):
        z = logits[head].numpy()
        on[head] = z >= best_thresholds(z, ask_targets(asks, head).numpy() == 1)
    classes = {head: ASK_HEADS[head][1] for head in on}
    with_rules = [i for i, a in enumerate(asks) if a.get("rules")]
    per_ask, ticks, pair_p, pair_y = [], [], [], []
    for i in with_rules:
        a = asks[i]
        with torch.no_grad():
            [q] = rule_question_logits(model, tokenizer, [a], device, lambda x: x["rules"])
        probs = sigmoid(q.cpu().numpy())
        names = [r["rule"] for r in a["rules"]]
        decided = convention_rules(
            [c for c, o in zip(classes["ask_task"], on["ask_task"][i]) if o], [c for c, o in zip(classes["ask_effects"], on["ask_effects"][i]) if o]
        )
        y = np.array([int(r["relevant"]) for r in a["rules"]])
        per_ask.append(proposal_scores(names, probs, decided))
        ticks.append(y)
        pair = np.array([n not in CONVENTION_RULE_IDS for n in names])
        pair_p += probs[pair].tolist()
        pair_y += y[pair].tolist()
    if not with_rules:
        return {}
    return {
        "rule_jaccard": round(max(mean_jaccard(per_ask, ticks, t) for t in THRESHOLDS), 4),
        "rule_average_precision": round(average_precision(pair_p, pair_y), 4),
    }


@torch.no_grad()
def score_jobs(model: torch.nn.Module, tokenizer: Tokenizer, eval_by_job: dict[str, list[Any]], device: torch.device) -> dict[str, float]:
    """One measure per job, as the product reads it. Thresholds and τ are picked on these same rows, so the
    scores are optimistic alike for every run: they compare runs, not releases."""
    model.eval()
    scores: dict[str, float] = {}
    for job, items in eval_by_job.items():
        if job == "ask":
            logits = ask_logits_of(model, tokenizer, items, device)
            z, task_y = logits["ask_task"].numpy(), ask_targets(items, "ask_task").numpy() == 1
            scores["ask_task_macro_f1"] = round(macro_f1(z >= best_thresholds(z, task_y), task_y), 4)
            route = logits["ask_route"].argmax(1) == ask_targets(items, "ask_route")
            scores["ask_route_accuracy"] = round(float(route.float().mean()), 4)
            scores.update(rule_scores(model, tokenizer, items, logits, device))
            continue
        size = EXAMPLES_PER_BATCH[job]
        parts = [question_scores(model, tokenizer, items[i : i + size], device, None).cpu() for i in range(0, len(items), size)]
        out = torch.cat(parts)
        if items[0]["kind"] == "choice":
            picked = out.view(len(items), -1).argmax(1)
            scores[f"{job}_accuracy"] = round(float((picked == torch.tensor([e["answer"] for e in items])).float().mean()), 4)
        else:
            scores[f"{job}_average_precision"] = round(average_precision(out.tolist(), [int(e["label"]) for e in items]), 4)
    return scores


def with_paraphrases_at_most(asks: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """The Asks with at most `n` paraphrases of each real Ask: a smaller set the interference check can afford.
    Paraphrases carry their source's labels; generated Asks, which have no source, all stay."""
    kept: dict[str, int] = {}
    out = []
    for a in asks:
        source = a.get("from") if not is_real(a) else None
        if source:
            if kept.get(source, 0) >= n:
                continue
            kept[source] = kept.get(source, 0) + 1
        out.append(a)
    return out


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
    `decision.label.screen_split`), else its hash split."""
    path = labels / "screen_split.jsonl"
    moved = {r["scenario_id"]: r["split"] for r in read_jsonl(path)} if path.exists() else {}
    return lambda scenario_id: moved.get(scenario_id) or scenario_split_bucket(scenario_id)


def missing_jobs(by_job: dict[str, list[Any]], jobs: list[str]) -> list[str]:
    return [job for job in jobs if not by_job.get(job)]


def checked_screens(labels: Path) -> dict[str, str]:
    """The checked label of each screen text rows label differently, by the text's digest, from the private folder."""
    path = labels / "checked_screen.jsonl"
    return {r["text_sha256"]: r["class_name"] for r in read_jsonl(path)} if path.exists() else {}


def pending_screens(labels: Path) -> set[str]:
    """The screen texts the triage sent to review and no one has checked yet, by digest."""
    path = labels / "screen_pending.jsonl"
    return {r["text_sha256"] for r in read_jsonl(path)} if path.exists() else set()


def load_jobs(labels: Path, jobs: list[str], split: str, tokenizer: Tokenizer) -> dict[str, list[Any]]:
    """Each job's examples of one split (`train`, `calibration` or `test`); scoring reads real Asks only."""
    by_job: dict[str, list[Any]] = {}
    asks = training_rows(labels)
    bucket = {"train": "train", "calibration": "cal", "test": "test"}[split]
    bucket_of = scenario_buckets(labels)
    in_split = lambda rows: [r for r in rows if r["split"] == split]
    if "ask" in jobs:
        whens = load_rules(PRACTICES)
        pairs = rule_rows(labels) if split == "train" else gold_rule_rows(labels)
        rules_of: dict[str, list[dict[str, Any]]] = {}
        for p in in_split(pairs):
            rules_of.setdefault(p["ask"], []).append({"rule": p["rule"], "question": whens[p["rule"]], "relevant": p["relevant"]})
        by_job["ask"] = [{**r, "rules": rules_of.get(r["id"], [])} for r in in_split(asks) if split == "train" or is_real(r)]
    if "surface" in jobs:
        rows, _ = screens_with_checked_labels(read_jsonl(DECISION_DATASET / "labeled_surface.jsonl"), checked_screens(labels), pending_screens(labels))
        by_job["surface"] = screen_examples([r for r in rows if bucket_of(r["scenario_id"]) == bucket])
    if "conversation" in jobs:
        rows = read_jsonl(DECISION_DATASET / "labeled_conversation.jsonl")
        by_job["conversation"] = entry_examples([r for r in rows if bucket_of(r["scenario_id"]) == bucket], tokenizer)
    if "recall_net" in jobs:
        windows = in_split(read_jsonl(labels / "window.jsonl") + read_jsonl(labels / "paper_window.jsonl"))
        by_job["recall_net"] = window_examples(windows)
    for job, examples in (("turn_end", turn_end_examples), ("plan", plan_examples)):
        if job in jobs:
            files = [labels / f"{job}.jsonl", labels / f"generated_{job}.jsonl"]
            by_job[job] = examples(in_split([r for f in files if f.exists() for r in read_jsonl(f)]))
    return by_job


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Weft's jobs on one decision model and score each")
    parser.add_argument("labels", type=Path, help="The private labels folder")
    parser.add_argument("--family", choices=sorted(FAMILIES), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--base", type=str, default=str(DECISION_BASE))
    parser.add_argument("--max-paraphrases", type=int, default=None, help="Paraphrases kept of each real Ask (all when not given)")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many steps, on the full run's schedule (a smoke test)")
    parser.add_argument("--save", type=Path, default=None, help="Where to save the trained model, for export_decision.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    device, tokenizer = select_device(), ask_tokenizer()
    train = load_jobs(args.labels, FAMILIES["all"], "train", tokenizer)
    calibration, seen = unseen_in_training(load_jobs(args.labels, FAMILIES["all"], "calibration", tokenizer), train)
    empty = missing_jobs(train, FAMILIES["all"]) + [f"{job} (calibration)" for job in missing_jobs(calibration, FAMILIES["all"])]
    if empty:
        raise SystemExit(f"no rows for: {', '.join(empty)}")
    if args.max_paraphrases is not None:
        train["ask"] = with_paraphrases_at_most(train["ask"], args.max_paraphrases)
    repeats = repeats_for(train)
    family = {job: train[job] for job in FAMILIES[args.family]}
    model = fit_jobs(family, repeats, tokenizer, args.base, device, args.epochs, args.seed, args.max_steps)
    if args.save:
        save_ask_model(model, args.save, {"family": args.family, "seed": args.seed, "epochs": args.epochs, "max_paraphrases": args.max_paraphrases})
    scores = score_jobs(model, tokenizer, calibration, device)
    result = {"family": args.family, "seed": args.seed, "epochs": args.epochs, "max_paraphrases": args.max_paraphrases, "max_steps": args.max_steps,
              "train_asks": len(train["ask"]), "repeats": repeats, "calibration_seen_in_training": seen,
              "calibration_scored": {job: len(items) for job, items in calibration.items()}, "scores": scores,
              "seconds": round(time.perf_counter() - started, 1)}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
