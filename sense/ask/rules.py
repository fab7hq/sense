"""Practice rules for an Ask (spec/bundle.md): the convention decides some from the Ask's task and effects,
and the decision model is asked about each other one, its question the rule's `when` line."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sense.core.jsonl import read_jsonl
from sense.core.paths import ROOT

# fab7's practice rules; a bundle that leaves the workspace carries its own copy and names it.
PRACTICES = Path(os.environ["SENSE_PRACTICES"]) if os.environ.get("SENSE_PRACTICES") else (
    ROOT.parent.parent / "fab7" / "products" / "ringframe" / "config" / "deltas" / "practices")


# Rule packs the teachers wrote in other domains (Sense's input), a stand-in for a person's own rules: the report
# scores them on rules no training row named. No bundle ships them.
TAUGHT_PACKS = ROOT.parent / "data" / "ask" / "packs.jsonl"


# The rules the labelling convention decides from an Ask's task and effects: an entry's rules are on when
# the Ask has every task it names and, if it names effects, any one of them. The decision model is asked about the rest.
CONVENTION_RULES = [
    {"rules": ["practice.kiss", "practice.yagni", "practice.gall", "practice.boy_scout"], "task": ["implement"], "effects": ["write"]},
    {"rules": ["practice.pesticide"], "task": ["diagnose", "implement"], "effects": []},
    {"rules": ["practice.murphy"], "task": ["operate"], "effects": ["execute", "external_effect"]},
    {"rules": ["practice.goodhart"], "task": ["plan"], "effects": ["write"]},
]
CONVENTION_RULE_IDS = {rule for entry in CONVENTION_RULES for rule in entry["rules"]}


def convention_rules(task: list[str], effects: list[str]) -> set[str]:
    on = set()
    for entry in CONVENTION_RULES:
        if set(entry["task"]) <= set(task) and (not entry["effects"] or set(entry["effects"]) & set(effects)):
            on.update(entry["rules"])
    return on


def proposal_scores(rules: list[str], pair_probs: np.ndarray, decided: set[str]) -> np.ndarray:
    """A score per candidate rule: 1 or 0 where the convention decides it, the question's probability elsewhere."""
    return np.array([float(rule in decided) if rule in CONVENTION_RULE_IDS else float(p) for rule, p in zip(rules, pair_probs)])


def pair_loss(logits: list[torch.Tensor], relevant: list[torch.Tensor], weights: list[torch.Tensor] | None = None) -> torch.Tensor:
    """Binary cross-entropy over every pair plus a softmax over each intent's candidates, 0.5 each. `weights` (per pair)
    let each rule's positives weigh the same, however often the rule applies."""
    w = torch.cat(weights) if weights else None
    bce = F.binary_cross_entropy_with_logits(torch.cat(logits), torch.cat(relevant), weight=w)
    targets = [r * wt for r, wt in zip(relevant, weights)] if weights else relevant
    softmax = [
        -(t / t.sum() * torch.log_softmax(l, dim=0)).sum() for l, t in zip(logits, targets) if t.sum() > 0
    ]
    if not softmax:
        return 0.5 * bce
    return 0.5 * bce + 0.5 * torch.stack(softmax).mean()


def load_rules(practices_dir: Path) -> dict[str, str]:
    """Each practice rule's `when` line. The practices carry none yet, so their directive text stands in."""
    rules = {}
    for path in sorted(practices_dir.glob("*.toml")):
        for entry in tomllib.loads(path.read_text(encoding="utf-8")).get("entries", []):
            rules[entry["id"]] = entry.get("when", entry["text"])
    return rules


def rule_text(label: str, when: str) -> str:
    """A rule as the teachers and the model read it: `<label>: <when>`."""
    return f"{label}: {when}"


def rule_documents(practices_dir: Path) -> dict[str, dict[str, str]]:
    """Each rule's text as the model reads it, `<label>: <when>`, and its pack."""
    docs = {}
    for path in sorted(practices_dir.glob("*.toml")):
        pack = tomllib.loads(path.read_text(encoding="utf-8"))
        for entry in pack.get("entries", []):
            docs[entry["id"]] = {"text": rule_text(entry["label"], entry.get("when", entry["text"])), "pack": pack.get("domain", path.stem)}
    return docs


def taught_rule_documents(packs: Path = TAUGHT_PACKS) -> dict[str, dict[str, str]]:
    """Each taught rule's text as the model reads it, under its pack's domain."""
    if not packs.exists():
        return {}
    return {r["id"]: {"text": rule_text(r["label"], r["when"]), "pack": p["domain"]} for p in read_jsonl(packs) for r in p["rules"]}


RULE_FILES = ["rule.jsonl", "teacher_chosen_rule.jsonl", "teacher_rule.jsonl", "case_rule.jsonl"]


def rule_rows(labels: Path) -> list[dict[str, Any]]:
    """The gold rule rows, beside the gold Asks of `asks.ASK_FILES`."""
    return [row for name in RULE_FILES if (labels / name).exists() for row in read_jsonl(labels / name)]
