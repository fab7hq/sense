"""The rows the `ask` adapter reads (spec/sense-xs.md §4), the same in training, export and the runtime: an Ask
through the normalizer, and a question per class or per candidate document."""
from __future__ import annotations

import math

from tokenizers import Tokenizer

from sense.core.encoder import question_row_ids
from sense.core.normalize import decision_candidate_text, decision_text
from sense.ask.asks import ASK_QUESTIONS, QUESTION_HEADS

RULE_QUESTION = "{document}"
PLAN_QUESTION = "The work asked for continues, implements or amends this plan: {document}"
# Counts memory on a rule's answer (ask-memory.md): its weight and its prior count. Measured on the memory replay,
# 2026-11-14.
MEMORY = {"w": 0.05, "a": 1.0}


def ask_rows(tok: Tokenizer, text: str, questions: list[str] | None = None) -> list[list[int]]:
    """One row per class question, heads in `QUESTION_HEADS` order."""
    qs = questions if questions is not None else [q for head in QUESTION_HEADS for q in ASK_QUESTIONS[head]]
    return [question_row_ids(tok, decision_text(text), q) for q in qs]


def document_question(template: str, document: str) -> str:
    return template.replace("{document}", decision_candidate_text(document))


def document_rows(tok: Tokenizer, text: str, template: str, documents: list[str]) -> list[list[int]]:
    ask = decision_text(text)
    return [question_row_ids(tok, ask, document_question(template, d)) for d in documents]


def memory_term(kept: int, candidate: int, a: float) -> float:
    """`ln((kept + a) / (candidate − kept + a))`: how often the person kept the rule when it was offered."""
    return math.log((kept + a) / (candidate - kept + a))
