"""The harness's review decisions: an append-only log per job (`checked_<job>.jsonl`), where a later decision
on the same row supersedes an earlier one and both stay on record (plans/sense-harden/spec/layout-and-data.md §3)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sense.core.jsonl import read_jsonl


def record(log: Path, decision: dict[str, Any], reason: str) -> None:
    """Appends one decision with its reason and time; the log is never rewritten."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**decision, "reason": reason, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    log.chmod(0o600)


def current(log: Path, key: str) -> dict[str, dict[str, Any]]:
    """Each row's latest decision, by `key`."""
    return {d[key]: d for d in read_jsonl(log)} if log.exists() else {}
