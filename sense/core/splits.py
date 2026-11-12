"""Splits that hold across releases (plans/sense-harden/spec/layout-and-data.md §4).

A unit (a scenario cell, a transcript, a workspace, an Ask) gets its split once, the first time it is
seen, and keeps it. The record is `~/.fab7/sense-private/splits/<model>.jsonl`, append-only: one line per
unit with its split and why. New units fill test first while the caller says test is short, then
calibration up to its share of all rows, then train; they are taken in the order of their digest.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def read(record: Path) -> dict[str, str]:
    if not record.exists():
        return {}
    return {r["unit"]: r["split"] for r in map(json.loads, record.read_text(encoding="utf-8").splitlines()) if r}


def append(record: Path, assigned: dict[str, str], reason: str) -> None:
    """Adds units to the record; a unit already in it is refused, never reassigned."""
    known = read(record)
    again = sorted(u for u in assigned if u in known)
    if again:
        raise ValueError(f"already assigned: {', '.join(again[:5])}")
    if not assigned:
        return
    record.parent.mkdir(parents=True, exist_ok=True)
    record.parent.chmod(0o700)
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with record.open("a", encoding="utf-8") as f:
        for unit, split in assigned.items():
            f.write(json.dumps({"unit": unit, "split": split, "reason": reason, "at": at}) + "\n")
    record.chmod(0o600)


def keep_or_assign(record: Path | None, rows: dict[str, int], wanted: Callable[[list[str], str], bool], calibration_share: float,
                   reason: str, first: set[str] = frozenset()) -> dict[str, str]:
    """Every unit's split: its recorded one, or a new one for a unit seen for the first time, which is then
    recorded (nothing is recorded when `record` is None). `rows` is each unit's row count; `wanted(test_units,
    unit)` says whether test is short of something this unit has; new units in `first` (a named case's) go
    to test before any other."""
    known = read(record) if record else {}
    test = [u for u in rows if known.get(u) == "test"]
    calibration_rows = sum(n for u, n in rows.items() if known.get(u) == "calibration")
    total = sum(rows.values())
    new: dict[str, str] = {}
    order = lambda u: (u not in first, hashlib.sha256(u.encode()).hexdigest())
    for unit in sorted((u for u in rows if u not in known), key=order):
        if unit in first or wanted(test, unit):
            new[unit] = "test"
            test.append(unit)
        elif calibration_rows < calibration_share * total:
            new[unit], calibration_rows = "calibration", calibration_rows + rows[unit]
        else:
            new[unit] = "train"
    if record:
        append(record, new, reason)
    return {u: known.get(u) or new[u] for u in rows}
