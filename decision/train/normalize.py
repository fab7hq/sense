"""Text as the decision model reads it (spec/bundle.md §4, `fab7.sense.decision.normalize/1`).

Weft builds the same strings before tokenizing; the bundle's golden normalizing vectors check it.

A screen: its facts in words, then its last lines, cleaned:
  claude-code, hook working, last hook post tool use, cursor 2 4, quiet 1 ↵ <line> ↵ ...
A transcript entry: its harness and kind, then its text:
  codex, function call output ↵ <text>
"""
from __future__ import annotations

import re
from typing import Any


VALID_HARNESSES = {"claude-code", "codex", "grok", "antigravity", "unknown"}


VALID_HOOK_STATES = {"ready", "working", "waiting", "turn_ended", "ended", "none"}


BRAILLE_SPINNER_RE = re.compile(r"[\u2800-\u28ff]")


PAREN_ELAPSED_RE = re.compile(r"\((?:\d+m\s*)?\d+s(?:\s*[·•])?")


BARE_ELAPSED_RE = re.compile(r"\b\d+m\s+\d+s\b|\b\d+s\b(?=\s*[·•)])")


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


HRULE_RUN_RE = re.compile(r"[─━═]{4,}")


BLOCK_ART_RUN_RE = re.compile(r"[▀▄█▌▐░▒▓]{2,}")


WIDE_SPACE_RE = re.compile(r"[ \t]{4,}")


def quiet_bucket(ms_since_last_output: int | float) -> str:
    if ms_since_last_output < 150:
        return "0"
    if ms_since_last_output <= 1000:
        return "1"
    if ms_since_last_output <= 5000:
        return "2"
    return "3"


def normalize_terminal_line(line: str) -> str:
    out = BRAILLE_SPINNER_RE.sub("*", line)
    # Normalize parenthesized pure elapsed counters like `(12s)` -> `(<TIME>)`
    out = re.sub(r"\((?:\d+m\s*)?\d+s\)", "(<TIME>)", out)
    # Normalize elapsed counters inside status parens like `(12s · esc` or `3m 14s`
    out = re.sub(r"\b\d+m\s+\d+s\b", "(<TIME>)", out)
    out = re.sub(r"(?<=\()\d+s(?=\s*[·•])", "<TIME>", out)
    # Collapse 120-column horizontal rules, ASCII block art, and wide status-bar padding
    out = HRULE_RUN_RE.sub("───", out)
    out = BLOCK_ART_RUN_RE.sub("▀", out)
    out = WIDE_SPACE_RE.sub("  ", out)
    return out


def surface_fields(frame: dict[str, Any], max_bottom_lines: int = 15) -> dict[str, Any]:
    """What a screen frame says: the harness, hook state, alternate screen, cursor, quiet bucket and its last lines."""
    raw_harness = str(frame.get("harness") or "unknown")
    hook_obj = frame.get("hook") or {}
    raw_hook = hook_obj.get("hook_state")
    pty_obj = frame.get("pty") or {}
    dims_obj = frame.get("dims") or {}
    rows = int(dims_obj.get("rows", 40))
    cursor_obj = pty_obj.get("cursor") or {}
    cursor_row = int(cursor_obj.get("row", rows - 1))
    screen_obj = frame.get("screen") or {}
    raw_lines = [str(x) for x in (screen_obj.get("bottom_lines") or []) if str(x).strip() != ""]
    return {
        "harness": raw_harness if raw_harness in VALID_HARNESSES else "unknown",
        "hook": str(raw_hook) if raw_hook in VALID_HOOK_STATES else "none",
        "last_hook": str(hook_obj.get("last_hook") or ""),
        "alt": bool(pty_obj.get("alt_screen")),
        "row_from_bottom": max(0, min(40, (rows - 1) - cursor_row)),
        "col": max(0, int(cursor_obj.get("col", 0))),
        "quiet": quiet_bucket(int(pty_obj.get("ms_since_last_output", 0))),
        "lines": [normalize_terminal_line(line) for line in raw_lines[-max_bottom_lines:]],
    }


def truncate_utf8_bytes(text: str, max_bytes: int = 512) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def clean_entry(entry_snippet: str, max_bytes: int = 512) -> str:
    return truncate_utf8_bytes(CONTROL_CHARS_RE.sub("", entry_snippet or ""), max_bytes=max_bytes)


# The decision model's tokenizer (DeBERTa-v3's) reads none of these and drops line breaks, so each becomes
# something it reads. The bundle carries this table, and Weft applies the same one.
DECISION_TEXT_REPLACEMENTS: dict[str, str] = {
    "\n": " ↵ ",
    " ": " ",
    "…": "...",
    "⏸": "[pause]",
    "⎿": "└",
    "✢": "*",
    "╭": "+",
    "╮": "+",
    "╌": "-",
    "╸": "-",
    "╺": "-",
    "⇣": "[down]",
    "ℹ": "[info]",
    "☒": "[x]",
    "µ": "u",
    "⌫": "[backspace]",
    "⏵": ">",
    # A broken character from the terminal capture carries nothing to read.
    "\ufffd": "",
    "": "[branch]",
}


def decision_text(text: str) -> str:
    """Text the decision model reads: every character it cannot tokenize replaced by one it can."""
    return "".join(DECISION_TEXT_REPLACEMENTS.get(ch, ch) for ch in text)


def spaced_words(name: str) -> str:
    """A hook event's name in lower-case words: `PostToolUse` becomes `post tool use`."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def decision_screen_text(frame: dict[str, Any], max_bottom_lines: int = 15) -> str:
    """A screen for the decision model: its facts in plain words, which its tokenizer reads in a third of the tokens.
    Which hook fired last is one of them: the same screen is a tool running after `PostToolUse` and a reply being
    written after `UserPromptSubmit`."""
    f = surface_fields(frame, max_bottom_lines)
    facts = [f["harness"], f"hook {f['hook'].replace('_', ' ')}"]
    if f["last_hook"]:
        facts.append(f"last hook {spaced_words(f['last_hook'])}")
    if f["alt"]:
        facts.append("alternate screen")
    facts += [f"cursor {f['row_from_bottom']} {f['col']}", f"quiet {f['quiet']}"]
    return decision_text("\n".join([", ".join(facts), *f["lines"]]))


def decision_entry_text(harness: str, entry_type: str, entry_snippet: str, max_bytes: int = 512) -> str:
    """A transcript entry for the decision model: its harness and kind in plain words, then its text."""
    h = harness if harness in VALID_HARNESSES else "unknown"
    kind = ((entry_type or "unknown").strip() or "unknown").replace("_", " ").lower()
    return decision_text(f"{h}, {kind}\n{clean_entry(entry_snippet, max_bytes)}")
