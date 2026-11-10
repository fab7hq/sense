"""Every Weft job as questions to the decision model (spec/bundle.md).

An example is a text and its questions, each row `[CLS] text [SEP] question [SEP]`:
- `choice`: one question per class, the answer the labelled class (the screen, a transcript entry);
- `noul`: one question, a yes-or-no label (a requirement for a code window).

The first wording of each question is the one the bundle ships; training picks among all of them,
so the model learns what a question means rather than its words. The Ask's own questions stay in
`asks.py`; practice rules train with their Ask (`multitask.py`).
"""
from __future__ import annotations

import hashlib

import random
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from decision.train.asks import LABEL_SMOOTHING, question_row_ids
from decision.train.normalize import decision_candidate_text, decision_entry_text, decision_reply_text, decision_screen_text

# Worded from the class meanings in spec/labels.md.
SURFACE_QUESTIONS: dict[str, list[str]] = {
    "idle_ready": ["the agent is at its idle prompt, ready for the next message", "the prompt is empty and waits for input"],
    "working": [
        "the agent is at work: thinking, writing a reply, running a command, editing a file or running a subagent",
        "the turn is in progress",
    ],
    "working_post_hook": [
        "the turn ended but the agent still runs a follow-up check, such as a goal or summary check",
        "after the turn's hook, a check is still running",
    ],
    "waiting_permission": [
        "the agent waits for the person to allow a command, tool or file change",
        "a permission prompt asks to approve an action",
    ],
    "waiting_question": [
        "the agent waits for the person to answer a question or pick from a menu",
        "the agent asked something and waits for an answer or a choice",
    ],
    "waiting_trust_or_auth": [
        "the agent waits for the person to trust the folder, sign in or confirm an update",
        "a trust, login or update confirmation blocks the agent",
    ],
    "error_or_limit": ["the agent stopped on an error, a rate limit or a usage cap", "an error or a limit has halted the agent"],
}
CONVERSATION_QUESTIONS: dict[str, list[str]] = {
    "person_message": ["this entry is a message the person typed", "a human wrote this prompt"],
    "agent_reply": ["this entry is a reply the agent wrote for the person", "the assistant says this to the person"],
    "tool_step_ok": ["this entry is a tool step that succeeded", "a command or tool ran and worked"],
    "tool_step_failed": ["this entry is a tool step that failed", "a command or tool ran and failed or returned an error"],
    "internal_skip": [
        "this entry is internal: reasoning, a system message, hook feedback or bookkeeping",
        "this is not shown to the person: internal reasoning or system text",
    ],
}
SURFACE_CLASSES = list(SURFACE_QUESTIONS)
CONVERSATION_CLASSES = list(CONVERSATION_QUESTIONS)
WINDOW_QUESTIONS = ["This change implements, tests or documents: {requirement}", "This window is part of doing: {requirement}"]

# Bundle 2 (fab7.sense.decision/2): whether a turn's last reply asks its person, and whether an Ask belongs to a plan.
TURN_END_QUESTIONS = ["The reply asks its person to decide, approve, choose or answer before the work goes on",
                      "The agent is waiting for its person's answer"]
PLAN_QUESTIONS = ["The work asked for continues, implements or amends this plan: {candidate}",
                  "This request is part of the plan: {candidate}"]

# A transcript entry keeps its first tokens: they hold what kind of entry it is.
ENTRY_FIRST_TOKENS = 96


def choice_example(job: str, text: str, questions: dict[str, list[str]], answer: str) -> dict[str, Any]:
    wordings = list(questions.values())
    return {"job": job, "kind": "choice", "text": text, "questions": [w[0] for w in wordings], "wordings": wordings,
            "answer": list(questions).index(answer)}


def noul_example(job: str, text: str, wordings: list[str], label: bool) -> dict[str, Any]:
    return {"job": job, "kind": "noul", "text": text, "question": wordings[0], "wordings": wordings, "label": float(label)}


def first_tokens(tokenizer: Tokenizer, text: str, n: int) -> str:
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    return text if len(offsets) <= n else text[: offsets[n - 1][1]]


def screen_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def screen_label_conflicts(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The screen texts, as the model reads them, that rows label differently, each with its rows. The labels come
    from the hooks, and a hook can lag the screen: the same screen then carries two labels."""
    by_text: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_text.setdefault(decision_screen_text(r["frame"]), []).append(r)
    return {t: rs for t, rs in by_text.items() if len({r["class_name"] for r in rs}) > 1}


def screens_with_checked_labels(rows: list[dict[str, Any]], checked: dict[str, str],
                                pending: set[str] = frozenset()) -> tuple[list[dict[str, Any]], int]:
    """The screen rows training takes (pipeline.md §4): a checked text takes its checked label (`checked`: text digest
    to class); a text still under review (`pending`), or one whose rows label differently, stays out until it is
    checked. Also returns how many rows stay out."""
    conflicts = screen_label_conflicts(rows)
    out, waiting = [], 0
    for r in rows:
        text = decision_screen_text(r["frame"])
        digest = screen_digest(text)
        if digest in checked:
            out.append({**r, "class_name": checked[digest], "label_source": "checked"})
        elif text in conflicts or digest in pending:
            waiting += 1
        else:
            out.append(r)
    return out, waiting


def screen_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each screen's example, with where it came from for the report's breakdowns."""
    return [{**choice_example("surface", decision_screen_text(r["frame"]), SURFACE_QUESTIONS, r["class_name"]), "meta": screen_meta(r)}
            for r in rows]


def screen_meta(row: dict[str, Any]) -> dict[str, Any]:
    f = row["frame"]
    return {"harness": f.get("harness"), "version": f.get("host_version", "unknown"), "scenario": f.get("scenario"), "launch": row.get("scenario_id"),
            "ms": f.get("timestamp_ms", 0), "step": f.get("step_index", 0)}


def entry_examples(rows: list[dict[str, Any]], tokenizer: Tokenizer) -> list[dict[str, Any]]:
    return [
        choice_example(
            "conversation",
            first_tokens(tokenizer, decision_entry_text(r["harness"], r["entry_type"], r["entry_snippet"]), ENTRY_FIRST_TOKENS),
            CONVERSATION_QUESTIONS,
            r["class_name"],
        )
        for r in rows
    ]


def window_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        noul_example("recall_net", r["window"], [w.format(requirement=r["requirement"]) for w in WINDOW_QUESTIONS], r["explained"])
        for r in rows
    ]


def example_rows(tokenizer: Tokenizer, example: dict[str, Any], rng: random.Random | None = None) -> list[list[int]]:
    """The example's question rows: the shipped wordings, or with `rng` a wording picked per question."""
    pick = (lambda wordings: wordings[0]) if rng is None else rng.choice
    if example["kind"] == "choice":
        return [question_row_ids(tokenizer, example["text"], pick(w)) for w in example["wordings"]]
    return [question_row_ids(tokenizer, example["text"], pick(example["wordings"]))]


def choice_loss(logits: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    """Cross-entropy across each example's option rows, smoothed as the Ask's route is."""
    return F.cross_entropy(logits, answers, label_smoothing=LABEL_SMOOTHING)


def turn_end_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A turn's last reply, alone, asked whether it asks its person (labels.md `turn_end`)."""
    return [noul_example("turn_end", decision_reply_text(r["text"]), TURN_END_QUESTIONS, r["asks"]) for r in rows]


def plan_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An Ask's words, asked whether its work belongs to one candidate plan (labels.md `plan`)."""
    return [noul_example("plan", r["text"], [w.format(candidate=decision_candidate_text(r["candidate"])) for w in PLAN_QUESTIONS], r["belongs"])
            for r in rows]
