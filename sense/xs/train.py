"""Train one sense-xs adapter on the frozen base (spec/sense-xs.md §7), or with `--full` a full fine-tune of the same
job on the same schedule, the reference the adapter's gate compares against (ADR-0007 §6).

- `state`: sense-d's jobs (screen, entry, turn end), their schedule and repeats, 3 epochs.
- `ask`: each step reads 4 Asks with their 17 class questions and their candidate rules (every positive, up to 15
  negatives), and 8 plan Asks with their candidates. After each epoch it scores a fixed sample of calibration Asks
  and keeps the best epoch.

    python -m sense.xs.train state|ask <labels> --save <adapter.pt> --out <scores.json> [--full] [--epochs N] [--max-steps N]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sense.core.encoder import ask_tokenizer, lr_factor, new_ask_model, padded, save_ask_model
from sense.core.jsonl import read_jsonl
from sense.core.normalize import decision_text
from sense.core.paths import DECISION_BASE
from sense.d.base import select_device
from sense.e.asks import ask_targets, batch_loss, head_logits, training_rows
from sense.e.rules import CONVENTION_RULE_IDS, PRACTICES, pair_loss, rule_documents, rule_rows, taught_rule_documents
from sense.e.teach import CASES
from sense.e.train import plans_by_ask
from sense.xs.adapter import ALPHA, RANK, add_adapter, save_adapter
from sense.xs.rows import PLAN_QUESTION, RULE_QUESTION, document_rows

LEARNING_RATE = {"adapter": 2e-4, "state": 5e-5, "ask": 3e-5}
EPOCHS = {"state": 3, "ask": 3}
NEGATIVES, ASKS, PLANS, PLANS_PER_PASS = 15, 4, 8, 2
SPLITS = ("train", "calibration", "test")
# Calibration Asks scored after each epoch of the `ask` adapter, to keep the best epoch, and test Asks scored at the end.
EPOCH_SAMPLE, TEST_SAMPLE = 400, 1000


def new_model(full: bool, base: str) -> torch.nn.Module:
    model = new_ask_model(base)
    return model if full else add_adapter(model, RANK, ALPHA)


def train_state(labels: Path, model: torch.nn.Module, device: torch.device, epochs: int, seed: int, max_steps: int | None,
                lr: float) -> tuple[torch.nn.Module, dict[str, Any]]:
    from sense.d.multitask import FAMILIES, load_jobs, repeats_for, score_jobs, train_model, unseen_in_training
    tok = ask_tokenizer()
    train = load_jobs(labels, FAMILIES["all"], "train", tok)
    calibration, _ = unseen_in_training(load_jobs(labels, FAMILIES["all"], "calibration", tok), train)
    test, _ = unseen_in_training(load_jobs(labels, FAMILIES["all"], "test", tok), train)
    model = train_model(model.to(device), train, repeats_for(train), tok, device, epochs, seed, max_steps, lr=lr)
    return model, {"calibration": score_jobs(model, tok, calibration, device), "test": score_jobs(model, tok, test, device),
                   "test_scored": {job: len(items) for job, items in test.items()},
                   "train_examples": {job: len(items) for job, items in train.items()}}


class AskData:
    """The `ask` adapter's rows: gold Asks, each one's candidate rules (fab7's packs and the taught ones, without the
    convention's rules), and plan Asks with their candidates."""

    def __init__(self, labels: Path) -> None:
        self.docs = rule_documents(PRACTICES) | taught_rule_documents()
        self.domain = {c["id"]: c["domain"] for c in read_jsonl(CASES)} if CASES.exists() else {}
        # The heads read an Ask through the normalizer as the runtime does; it changes nothing twice.
        asks = [{**a, "text": decision_text(a["text"])} for a in training_rows(labels)]
        self.asks = {s: [a for a in asks if a.get("split") == s] for s in SPLITS}
        self.rules: dict[str, dict[str, list[tuple[str, bool]]]] = {s: defaultdict(list) for s in SPLITS}
        for r in rule_rows(labels):
            if r.get("split") in self.rules and r["rule"] in self.docs and r["rule"] not in CONVENTION_RULE_IDS:
                self.rules[r["split"]][r["ask"]].append((r["rule"], bool(r["relevant"])))
        self.plans = {s: list(plans_by_ask(labels, s).values()) for s in SPLITS}

    def rule_text(self, rule: str) -> str:
        return self.docs[rule]["text"]

    def sample(self, split: str, n: int) -> list[dict[str, Any]]:
        """Asks of the written cases with a positive rule in their pack, a fixed sample of one split."""
        rules = self.rules[split]
        keep = [a for a in self.asks[split] if a["id"] in self.domain and any(
            y for r, y in rules.get(a["id"], []) if self.docs[r]["pack"] == self.domain[a["id"]])]
        return random.Random(0).sample(sorted(keep, key=lambda a: a["id"]), min(n, len(keep)))


def rule_logits(model, tok, data: AskData, asks: list[dict[str, Any]], groups: list[list[tuple[str, bool]]], device) -> list[torch.Tensor]:
    rows = [row for a, g in zip(asks, groups) for row in document_rows(tok, a["text"], RULE_QUESTION, [data.rule_text(r) for r, _ in g])]
    scores, _ = model(*padded(rows, device))
    return list(scores.float().split([len(g) for g in groups]))


def ask_step(model, tok, data: AskData, batch: list[dict[str, Any]], plans: list, rng: random.Random, device) -> float:
    """One step's gradients, each part's graph freed by its own backward so the peak is the largest part."""
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        part = batch_loss(model, tok, batch, device)
    part.backward()
    loss = float(part.detach())
    groups = []
    for a in batch:
        g = data.rules["train"].get(a["id"], [])
        pos, neg = [x for x in g if x[1]], [x for x in g if not x[1]]
        groups.append(pos + rng.sample(neg, min(NEGATIVES, len(neg))))
    keep = [(a, g) for a, g in zip(batch, groups) if g]
    if keep:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = rule_logits(model, tok, data, [a for a, _ in keep], [g for _, g in keep], device)
        part = pair_loss(lg, [torch.tensor([float(y) for _, y in g], device=device) for _, g in keep])
        part.backward()
        loss += float(part.detach())
    for j in range(0, len(plans), PLANS_PER_PASS):
        chunk = plans[j : j + PLANS_PER_PASS]
        rows = [row for words, cands in chunk for row in document_rows(tok, words, PLAN_QUESTION, [c for c, _ in cands])]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            scores, _ = model(*padded(rows, device))
        part = pair_loss(list(scores.float().split([len(c) for _, c in chunk])),
                         [torch.tensor([float(b) for _, b in c], device=device) for _, c in chunk]) * len(chunk) / len(plans)
        part.backward()
        loss += float(part.detach())
    return loss


def average_precision(y: list[bool], s: np.ndarray) -> float:
    k = np.asarray(y, bool)[np.argsort(-np.asarray(s), kind="stable")]
    return float(np.sum(np.cumsum(k)[k] / (np.flatnonzero(k) + 1)) / k.sum())


@torch.no_grad()
def score_asks(model, tok, data: AskData, sample: list[dict[str, Any]], device, split: str = "calibration") -> dict[str, Any]:
    """Within-pack rule MAP per pack and the heads (route accuracy, task and effects F1) on `sample`."""
    was_training = model.training
    model.eval()
    by_pack: dict[str, list[float]] = defaultdict(list)
    for i in range(0, len(sample), 4):
        part = sample[i : i + 4]
        groups = [[(r, y) for r, y in data.rules[split][a["id"]] if data.docs[r]["pack"] == data.domain[a["id"]]] for a in part]
        for a, g, lg in zip(part, groups, rule_logits(model, tok, data, part, groups, device)):
            by_pack[data.domain[a["id"]]].append(average_precision([y for _, y in g], lg.cpu().numpy()))
    heads = score_heads(model, tok, sample, device)
    model.train(was_training)
    rule_map = {p: round(float(np.mean(v)), 4) for p, v in sorted(by_pack.items())}
    score = 0.5 * float(np.mean(list(rule_map.values()) or [0.0])) + 0.5 * float(np.mean(list(heads.values())))
    return {"rule_map": rule_map, "heads": heads, "score": round(score, 4)}


@torch.no_grad()
def score_heads(model, tok, asks: list[dict[str, Any]], device) -> dict[str, float]:
    """Route accuracy, and task and effects F1 at 0.5, uncalibrated."""
    was_training = model.training
    model.eval()
    logits: dict[str, list[torch.Tensor]] = defaultdict(list)
    for i in range(0, len(asks), 8):
        for h, v in head_logits(model, tok, asks[i : i + 8], device).items():
            logits[h].append(v.float().cpu())
    lg = {h: torch.cat(v) for h, v in logits.items()}
    heads = {"route_accuracy": float((lg["ask_route"].argmax(-1) == ask_targets(asks, "ask_route")).float().mean())}
    for h in ("ask_task", "ask_effects"):
        pr, y = (torch.sigmoid(lg[h]) > 0.5).numpy(), ask_targets(asks, h).numpy() == 1
        heads[f"{h}_f1"] = float(2 * (pr & y).sum() / max(1, pr.sum() + y.sum()))
    model.train(was_training)
    return {k: round(v, 4) for k, v in heads.items()}


def train_ask(labels: Path, model: torch.nn.Module, device: torch.device, epochs: int, seed: int, max_steps: int | None,
              lr: float) -> tuple[torch.nn.Module, dict[str, Any]]:
    tok, data, rng = ask_tokenizer(), AskData(labels), random.Random(seed)
    asks, plans, sample = list(data.asks["train"]), data.plans["train"], data.sample("calibration", EPOCH_SAMPLE)
    model = model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = min((len(asks) // ASKS) * epochs, max_steps or 10**9)
    step, started, losses, epochs_scored = 0, time.perf_counter(), [], []
    best: tuple[float, dict[str, torch.Tensor] | None] = (-1.0, None)
    for epoch in range(epochs):
        rng.shuffle(asks)
        for i in range(0, len(asks) - ASKS + 1, ASKS):
            if step >= total:
                break
            optimizer.zero_grad()
            losses.append(ask_step(model, tok, data, asks[i : i + ASKS], rng.sample(plans, min(PLANS, len(plans))), rng, device))
            for g in optimizer.param_groups:
                g["lr"] = lr * lr_factor(step, total)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if device.type == "mps":
                torch.mps.empty_cache()
            step += 1
            if step % 50 == 0 or step == total:
                seconds = time.perf_counter() - started
                print(json.dumps({"step": step, "total_steps": total, "loss": round(float(np.mean(losses)), 4),
                                  "elapsed_seconds": round(seconds), "eta_seconds": round(seconds / step * (total - step))}), flush=True)
                losses = []
        scored = {"epoch": epoch + 1, "step": step, **score_asks(model, tok, data, sample, device)}
        epochs_scored.append(scored)
        print(json.dumps(scored), flush=True)
        if scored["score"] > best[0]:
            best = (scored["score"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if step >= total:
            break
    model.load_state_dict(best[1])
    model.eval()
    test = data.sample("test", TEST_SAMPLE)
    chosen = [a for a in data.asks["test"] if a["id"] not in data.domain]
    return model.eval(), {"test": score_asks(model, tok, data, test, device, "test"), "test_scored": len(test),
                          "chosen_test_heads": score_heads(model, tok, chosen, device) if chosen else None,
                          "epochs_scored": epochs_scored, "kept_epoch": max(epochs_scored, key=lambda e: e["score"])["epoch"],
                          "train_asks": len(asks), "train_plan_asks": len(plans), "epoch_sample": len(sample)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter", choices=["state", "ask"])
    parser.add_argument("labels", type=Path, help="A snapshot's labels folder")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="A full fine-tune of the job, the gate's reference; not exported")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many steps, on the full run's schedule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", default=str(DECISION_BASE))
    args = parser.parse_args()

    started = time.perf_counter()
    torch.manual_seed(args.seed)
    device = select_device()
    epochs = args.epochs or EPOCHS[args.adapter]
    lr = LEARNING_RATE[args.adapter] if args.full else LEARNING_RATE["adapter"]
    model = new_model(args.full, args.base)
    fit = train_state if args.adapter == "state" else train_ask
    model, scores = fit(args.labels, model, device, epochs, args.seed, args.max_steps, lr)
    training = {"adapter": args.adapter, "full": args.full, "epochs": epochs, "max_steps": args.max_steps, "seed": args.seed, "lr": lr}
    if args.full:
        save_ask_model(model.cpu(), args.save, training)
    else:
        save_adapter(model.cpu(), args.save, args.adapter, RANK, ALPHA, args.base, training)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result = {**training, "device": device.type, "trainable": trainable, **scores, "seconds": round(time.perf_counter() - started)}
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
