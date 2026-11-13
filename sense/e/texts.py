"""What sense-e reads (sense-e-bundle.md §3): an Ask, a rule or a plan candidate, through the decision
normalizer, behind its kind's prompt, cut to its kind's tokens with its start kept."""
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from sense.core.normalize import decision_text
from sense.core.paths import LEAF_BASE

PROMPTS = {"ask": "Represent this sentence for searching relevant passages: ", "document": ""}
MAX_TOKENS = {"ask": 256, "document": 128}


def rule_text(label: str, when: str) -> str:
    """A rule as the teachers and the model read it: `<label>: <when>`."""
    return f"{label}: {when}"


def leaf_tokenizer(path: Path = LEAF_BASE / "tokenizer.json") -> Tokenizer:
    """The base's WordPiece, with the fixed padding and truncation its file carries turned off: the cut is `token_ids`'s."""
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def token_ids(tok: Tokenizer, kind: str, text: str) -> list[int]:
    """`[CLS] prompt text [SEP]`, cut to the kind's tokens: the start kept, `[SEP]` last."""
    ids = tok.encode(PROMPTS[kind] + decision_text(text)).ids
    limit = MAX_TOKENS[kind]
    return ids if len(ids) <= limit else ids[: limit - 1] + [ids[-1]]
