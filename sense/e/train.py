"""Train sense-e: the Ask heads (task, effects, route) and the similarity of an Ask to the rules that apply to it
and to the plan it works on, from one embedding.

Each step reads a batch of Asks with their candidate rules, and a batch of Asks with their plan candidates. A rule
the convention decides (`rules.CONVENTION_RULES`) is not learnt; Weft decides it by code.

    python -m sense.e.train <labels> --save model.pt [--max-steps N] [--out scores.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sense.core.encoder import lr_factor
from sense.core.jsonl import read_jsonl
from sense.e.asks import QUESTION_HEADS, ask_targets, heads_loss, training_rows
from sense.e.model import AskEmbedder, load_base, save_model, similarity_logit, split_heads
from sense.e.rules import CONVENTION_RULE_IDS, PRACTICES, pair_loss, rule_documents, rule_rows, taught_rule_documents
from sense.e.texts import leaf_tokenizer, token_ids

# The owner's plan rows, labelled by the harness, and the teachers' judged ones; rows a local model wrote are not read.
PLAN_FILES = ("plan.jsonl", "teacher_plan.jsonl")
NEGATIVES_PER_ASK = 15
# The encoder and the heads learn at their own rates: the heads read a unit-length embedding, and at the
# encoder's rate their logits barely leave zero. Measured on all gold, 2026-11-13.
LEARNING_RATE = 1e-4
HEAD_LEARNING_RATE = 1e-3
EPOCHS = 10


def candidates_by_ask(labels: Path, rules: dict[str, dict[str, str]], split: str) -> dict[str, list[tuple[str, bool]]]:
    """Each Ask's candidate rules as (text, relevant), without the convention's rules or rules no pack ships."""
    pairs: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for r in rule_rows(labels):
        if r.get("split") == split and r["rule"] in rules and r["rule"] not in CONVENTION_RULE_IDS:
            pairs[r["ask"]].append((rules[r["rule"]]["text"], bool(r["relevant"])))
    return dict(pairs)


def plans_by_ask(labels: Path, split: str) -> dict[str, tuple[str, list[tuple[str, bool]]]]:
    """Each Ask's words and its plan candidates as (text, belongs)."""
    out: dict[str, tuple[str, list[tuple[str, bool]]]] = {}
    for name in PLAN_FILES:
        if (labels / name).exists():
            for r in read_jsonl(labels / name):
                if r.get("split") == split:
                    out.setdefault(r["ask"], (r["text"], []))[1].append((r["candidate"], bool(r["belongs"])))
    return out


def device_of() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def encode(model: AskEmbedder, tok: Any, kind: str, texts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [token_ids(tok, kind, t) for t in texts]
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device)
    return model(ids, mask)


def similarity_loss(model: AskEmbedder, tok: Any, asks: list[str], groups: list[list[tuple[str, bool]]], which: str,
                    device: torch.device) -> torch.Tensor:
    docs = sorted({text for group in groups for text, _ in group})
    ask_emb, _ = encode(model, tok, "ask", asks, device)
    doc_emb, _ = encode(model, tok, "document", docs, device)
    index = {t: i for i, t in enumerate(docs)}
    scale, bias = (model.rule_scale, model.rule_bias) if which == "rule" else (model.plan_scale, model.plan_bias)
    logits, relevant = [], []
    for a, group in enumerate(groups):
        cos = doc_emb[[index[t] for t, _ in group]] @ ask_emb[a]
        logits.append(similarity_logit(cos, scale, bias))
        relevant.append(torch.tensor([float(y) for _, y in group], device=device))
    return pair_loss(logits, relevant)


def sampled(group: list[tuple[str, bool]], rng: random.Random) -> list[tuple[str, bool]]:
    """Every relevant candidate, and up to `NEGATIVES_PER_ASK` of the others."""
    pos = [c for c in group if c[1]]
    neg = [c for c in group if not c[1]]
    return pos + rng.sample(neg, min(NEGATIVES_PER_ASK, len(neg)))


def optimizer_for(model: AskEmbedder) -> torch.optim.Optimizer:
    """AdamW with the encoder at `LEARNING_RATE` and the heads, scales and biases at `HEAD_LEARNING_RATE`."""
    head = list(model.heads.parameters()) + [model.rule_scale, model.rule_bias, model.plan_scale, model.plan_bias]
    ids = {id(p) for p in head}
    return torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in ids], "lr": LEARNING_RATE},
                              {"params": head, "lr": HEAD_LEARNING_RATE}], weight_decay=0.01)


@torch.no_grad()
def calibration_scores(model: AskEmbedder, tok: Any, labels: Path, rules: dict[str, dict[str, str]], device: torch.device) -> dict[str, float]:
    model.eval()
    asks = [r for r in training_rows(labels) if r.get("split") == "calibration"]
    scores: dict[str, float] = {}
    if asks:
        logits = torch.cat([encode(model, tok, "ask", [r["text"] for r in asks[i : i + 32]], device)[1].float().cpu()
                            for i in range(0, len(asks), 32)])
        route = split_heads(logits)["ask_route"].argmax(-1)
        scores["ask_route_accuracy"] = round(float((route == ask_targets(asks, "ask_route")).float().mean()), 4)
    text = {r["id"]: r["text"] for r in training_rows(labels)}
    ap = []
    for ask_id, group in candidates_by_ask(labels, rules, "calibration").items():
        if ask_id not in text or not any(y for _, y in group):
            continue
        a, _ = encode(model, tok, "ask", [text[ask_id]], device)
        d, _ = encode(model, tok, "document", [t for t, _ in group], device)
        order = np.argsort(-(d @ a[0]).float().cpu().numpy())
        ranked = np.array([group[i][1] for i in order])
        hits = np.cumsum(ranked)
        ap.append(float(np.sum(hits[ranked] / (np.flatnonzero(ranked) + 1)) / ranked.sum()))
    if ap:
        scores["rule_map"] = round(float(np.mean(ap)), 4)
    model.train()
    return scores


def train(labels: Path, rules: dict[str, dict[str, str]], save: Path, epochs: int = EPOCHS, batch_size: int = 16,
          max_steps: int | None = None, seed: int = 0) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = device_of()
    tok = leaf_tokenizer()
    model = load_base().to(device).train()
    asks = [r for r in training_rows(labels) if r.get("split") == "train"]
    rule_pairs = candidates_by_ask(labels, rules, "train")
    plans = list(plans_by_ask(labels, "train").values())
    steps_per_epoch = math.ceil(len(asks) / batch_size)
    total = max_steps if max_steps is not None else epochs * steps_per_epoch
    optimizer = optimizer_for(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total))
    order: list[dict[str, Any]] = []
    for step in range(total):
        if len(order) < batch_size:
            order += rng.sample(asks, len(asks))
        batch, order = order[:batch_size], order[batch_size:]
        _, heads = encode(model, tok, "ask", [r["text"] for r in batch], device)
        loss = heads_loss(split_heads(heads), {h: ask_targets(batch, h).to(device) for h in QUESTION_HEADS})
        with_rules = [r for r in batch if r["id"] in rule_pairs]
        if with_rules:
            loss = loss + similarity_loss(model, tok, [r["text"] for r in with_rules],
                                          [sampled(rule_pairs[r["id"]], rng) for r in with_rules], "rule", device)
        if plans:
            picked = rng.sample(plans, min(batch_size // 2 or 1, len(plans)))
            loss = loss + similarity_loss(model, tok, [t for t, _ in picked], [g for _, g in picked], "plan", device)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "total_steps": total, "loss": round(float(loss), 4)}), flush=True)
    training = {"steps": total, "epochs": epochs, "batch_size": batch_size, "seed": seed, "asks": len(asks),
                "asks_with_rules": len(rule_pairs), "plan_asks": len(plans)}
    save_model(model.cpu(), save, training)
    model.to(device)
    return {**training, "scores": calibration_scores(model, tok, labels, rules, device)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = train(args.labels, rule_documents(PRACTICES) | taught_rule_documents(), args.save, epochs=args.epochs, max_steps=args.max_steps, seed=args.seed)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
