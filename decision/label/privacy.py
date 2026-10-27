"""The owner's labels stay outside the repository: this finds any owner row inside a tree."""

import json
from pathlib import Path

# A `harness` row labels the owner's own text, so it is private too.
OWNER_SOURCES = {"owner", "owner_edit", "harness"}
SKIPPED_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}


def _rows(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    if not any(source in text for source in OWNER_SOURCES):
        return
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
        return
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return
    yield from doc if isinstance(doc, list) else [doc]


def find_owner_rows(root: Path) -> list[str]:
    """Every `.json` or `.jsonl` file under `root` holding a row whose source is the owner's."""
    found = []
    for path in sorted(root.rglob("*.json*")):
        if path.suffix not in {".json", ".jsonl"} or SKIPPED_DIRS & set(path.relative_to(root).parts):
            continue
        if any(isinstance(row, dict) and row.get("source") in OWNER_SOURCES for row in _rows(path)):
            found.append(str(path.relative_to(root)))
    return found
