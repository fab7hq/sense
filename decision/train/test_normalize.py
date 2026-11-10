"""Tests for decision/train/normalize.py's text for the decision model: nothing its tokenizer cannot read."""
import json
from pathlib import Path

from tokenizers import Tokenizer

from decision.train.jobs import screens_with_checked_labels
from decision.train.normalize import decision_entry_text, decision_screen_text, decision_text

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = Tokenizer.from_file(str(ROOT / "checkpoints" / "ask_tokenizer.json"))
UNK = TOKENIZER.token_to_id("[UNK]")


def test_glyphs_the_tokenizer_loses_become_words_it_reads():
    assert decision_text("✢ Thinking… ⏸ plan mode") == "* Thinking... [pause] plan mode"
    assert decision_text("⎿  Done ╭──╮ ℹ ☒ ⇣ 5µs ⌫  main") == "└  Done +──+ [info] [x] [down] 5us [backspace] [branch] main"
    assert decision_text("a b ╺╸ ╌╌") == "a b -- --"


def test_a_line_break_becomes_a_word():
    assert decision_text("line one\nline two") == "line one ↵ line two"


def test_every_screen_and_transcript_entry_reads_without_unknown_tokens():
    read = lambda name: [json.loads(l) for l in (ROOT / "dataset" / name).read_text().splitlines() if l.strip()]
    screens = [decision_screen_text(r["frame"]) for r in read("labeled_surface.jsonl")]
    entries = [decision_entry_text(r["harness"], r["entry_type"], r["entry_snippet"]) for r in read("labeled_conversation.jsonl")]
    assert screens and entries
    assert [t for t in screens + entries if UNK in TOKENIZER.encode(t).ids] == []
    assert all("\n" not in t for t in screens + entries)


FRAME = {
    "harness": "claude-code",
    "dims": {"cols": 120, "rows": 40},
    "pty": {"ms_since_last_output": 320, "alt_screen": False, "cursor": {"row": 37, "col": 4, "visible": True}},
    "hook": {"hook_state": "turn_ended"},
    "screen": {"bottom_lines": ["● ok", "⠋ Evaluating goal completion… (12s · esc to interrupt)", "❯ "]},
}


def test_a_screen_reads_as_plain_words_then_its_lines():
    assert decision_screen_text(FRAME) == (
        "claude-code, cursor 2 4, quiet 1 ↵ ● ok ↵ * Evaluating goal completion... (<TIME> · esc to interrupt) ↵ ❯ "
    )
    alt = {**FRAME, "pty": {**FRAME["pty"], "alt_screen": True}}
    assert decision_screen_text(alt).startswith("claude-code, alternate screen, cursor 2 4, quiet 1 ↵ ")


def test_a_transcript_entry_reads_as_its_harness_and_kind_then_its_text():
    out = decision_entry_text("antigravity", "TOOL_RESPONSE", "The command exited with code 1.\nerror\x07")
    assert out == "antigravity, tool response ↵ The command exited with code 1. ↵ error"


def test_a_screen_carries_no_hook():
    after_tool = {**FRAME, "hook": {"hook_state": "working", "last_hook": "PostToolUse"}}
    after_prompt = {**FRAME, "hook": {"hook_state": "working", "last_hook": "UserPromptSubmit"}}
    no_hook = {k: v for k, v in FRAME.items() if k != "hook"}
    assert decision_screen_text(after_tool) == decision_screen_text(after_prompt) == decision_screen_text(no_hook) == decision_screen_text(FRAME)
    assert "hook" not in decision_screen_text(after_tool)


def test_no_screen_text_the_model_is_taught_carries_two_labels():
    rows = [json.loads(l) for l in (ROOT / "dataset" / "labeled_surface.jsonl").read_text().splitlines() if l.strip()]
    taught, waiting = screens_with_checked_labels(rows, {})
    labels: dict[str, set[str]] = {}
    for r in taught:
        labels.setdefault(decision_screen_text(r["frame"]), set()).add(r["class_name"])
    assert [t for t, classes in labels.items() if len(classes) > 1] == []
    # Where a hook lags the screen, the text waits for a checked label; those stay a small share.
    assert waiting == len(rows) - len(taught) <= 0.03 * len(rows)


def test_bundle_2_reads_a_reply_by_its_last_1200_characters():
    """fab7.sense.decision/2: the turn-end head's text."""
    from decision.train.export import SCHEMA
    from decision.train.normalize import decision_reply_text
    assert SCHEMA == "fab7.sense.decision/2"
    reply = "x" * 1300 + "\x07\nWhich do you want…?"
    text = decision_reply_text(reply)
    assert text.endswith("x ↵ Which do you want...?")
    assert len(text.replace(" ↵ ", "\n").replace("...", "…")) == 1200


def test_bundle_2_reads_a_plan_candidate_through_the_table():
    """fab7.sense.decision/2: the plan head's question text."""
    from decision.train.normalize import decision_candidate_text
    assert decision_candidate_text("site: Site: The homepage…\x00") == "site: Site: The homepage..."


def test_bundle_2_puts_the_persons_chosen_route_and_plan_before_the_words():
    """fab7.sense.decision/2: what the person chose on the sheet is part of the Ask's text."""
    from decision.train.normalize import decision_chosen_text
    words = "add rate limiting to login"
    assert decision_chosen_text(words) == words
    assert decision_chosen_text(words, route="plan") == "Chosen route: plan. add rate limiting to login"
    auth = "auth: Harden sign-in: Rate limits and lockouts…"
    assert decision_chosen_text(words, plan=auth) == "Chosen plan: auth: Harden sign-in: Rate limits and lockouts.... add rate limiting to login"
    assert decision_chosen_text(words, "goal", auth).startswith("Chosen route: goal. Chosen plan: auth: Harden sign-in:")
