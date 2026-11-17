"""Builds an adapter's training set from `.trained-data/` (spec/data.md §3–§5): every row in its job's contract, the
rows the data rules forbid left out with their reason counted, and a manifest of what went in. A row that breaks its
schema, or a split that leaks, stops the build: nothing is written.

    python -m sense.model.build state|ask [--check]

`--check` reports without writing. The snapshot is `.trained-data/snapshots/<adapter>/<digest>/`: `rows/<job>.jsonl`
and `manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from sense.core import fixtures, paths
from sense.core.jsonl import read_jsonl
from sense.core.normalize import surface_fields
from sense.core.store import head_commit

SPLITS = ("train", "calibration", "test")
NEAR = 0.9            # word 5-gram Jaccard at or above which two texts are one text (split_by_unit)
COMMON = 200          # a 5-gram in more texts than this (a footer, a status line) says nothing about nearness


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semver(version: str | None) -> str:
    found = re.search(r"\d+\.\d+(?:\.\d+)?", version or "")
    return found.group() if found else "0.0"


# The state adapter.

# Launches that run no model: their screens are the harness's own, whatever tier the lab was on.
NO_MODEL = {"hostlab-missing:0b"}


def labeller_digest() -> str:
    """The rule labeller's and the readers' fixture as one digest: a row labelled under another one is stale."""
    teacher = (paths.ROOT / "state" / "teacher.mjs").read_text(encoding="utf-8")
    return sha(teacher + fixtures.fixture_digest("state", "read") + (fixtures.DATA / "state" / "questions.json").read_text(encoding="utf-8"))


def transcript_unit(scenario_or_from: str) -> str:
    """A transcript's unit, shared by its entries and its last replies: its session's folder,
    `observe-<run>/<harness>-<geometry>[-<launch>]` (each launch is a session of its own), or the owner's session as
    its source names it."""
    m = re.search(r"(observe-\d{8}T\d{6}Z/[^/\s]+?)(?:/|$)", scenario_or_from)
    return m.group(1) if m else scenario_or_from


def state_rows(drop: Counter) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Path]]:
    from sense.core.encoder import ask_tokenizer
    from sense.model.multitask import checked_screens, pending_screens, scenario_buckets
    from sense.state.jobs import entry_examples, screens_with_checked_labels, turn_end_examples
    from sense.core.normalize import decision_screen_text

    inputs = {"surface": paths.DATASET / "labeled_surface.jsonl", "conversation": paths.DATASET / "labeled_conversation.jsonl",
              "turn_end": paths.STATE_LABELS / "turn_end.jsonl", "checked_screen": paths.STATE_LABELS / "checked_screen.jsonl",
              "screen_pending": paths.STATE_LABELS / "screen_pending.jsonl", "screen_split": paths.STATE_LABELS / "screen_split.jsonl"}
    fixture = labeller_digest()
    bucket = scenario_buckets(paths.STATE_LABELS)
    split_of = lambda unit: {"cal": "calibration"}.get(bucket(unit), bucket(unit))
    checked = checked_screens(paths.STATE_LABELS)
    out: dict[str, list[dict[str, Any]]] = {"screen": [], "entry": [], "turn_end": []}

    rows, waiting = screens_with_checked_labels(read_jsonl(inputs["surface"]), checked, pending_screens(paths.STATE_LABELS))
    drop["screen: waiting for review"] += waiting
    for r in rows:
        f = r["frame"]
        if r["label_source"] == "contrastive_synthetic":
            drop["screen: synthetic"] += 1
            continue
        if f.get("model_profile") == "local" and f.get("model") not in NO_MODEL:
            drop["screen: quick tier"] += 1
            continue
        text, facts = decision_screen_text(f), surface_fields(f)
        labelled = [f"rule:{'checked' if r['label_source'] == 'checked' else r['label_source']}@{fixture}"]
        reader = (r.get("teachers") or {}).get("teacher_codex", {})
        if reader.get("choice") == r["class_name"]:
            labelled.append("reader:gpt-6-luna")
        version = semver(f.get("host_version"))
        out["screen"].append({
            "id": sha(f"screen\n{r['scenario_id']}\n{text}"), "job": "state/screen", "unit": r["scenario_id"], "split": split_of(r["scenario_id"]),
            "text": text, "source": "hostlab", "writer": f"{f['harness']}@{version}/{f.get('model', 'unknown')}", "labelled_by": labelled,
            "raw": f"hostlab:{f['run_id']}:{f.get('seq', 0)}", "fixture": fixture, "label": r["class_name"], "harness": f["harness"],
            "harness_version": version, "facts": {"alt": facts["alt"], "cursor": [facts["row_from_bottom"], facts["col"]], "quiet": facts["quiet"]},
            "scenario": f.get("scenario") or "unknown", "step": int(f.get("step_index", 0)), "at_ms": int(f.get("timestamp_ms", 0))})

    # Replies first: a transcript keeps the split its replies were given, and its entries follow it.
    replies = read_jsonl(inputs["turn_end"])
    transcript_split: dict[str, str] = {}
    quick_runs = {run for run in quick_tier_runs()}
    for r, ex in zip(replies, turn_end_examples(replies)):
        unit = transcript_unit(r["from"])
        run = re.search(r"observe-(\d{8}T\d{6}Z)", r["from"])
        if run and run.group(1) in quick_runs:
            drop["turn_end: quick tier"] += 1
            continue
        transcript_split.setdefault(unit, r["split"])
        owner = not r["from"].startswith("observe:")
        out["turn_end"].append({
            "id": sha(f"turn_end\n{unit}\n{ex['text']}"), "job": "state/turn_end", "unit": unit, "split": transcript_split[unit], "text": ex["text"],
            "source": "owner" if owner else "hostlab", "writer": f"{r['harness']}" + ("/owner-session" if owner else "/hostlab-e2e"),
            "labelled_by": ["harness"], "raw": r["from"], "fixture": fixture, "asks": bool(r["asks"]), "harness": r["harness"]})

    entries = read_jsonl(inputs["conversation"])
    texts = entry_examples(entries, ask_tokenizer())
    for r, ex in zip(entries, texts):
        if r["label_source"] == "contrastive_synthetic" or re.match(r"[a-z-]+:conv_", r["scenario_id"]):
            drop["entry: synthetic"] += 1
            continue
        unit = transcript_unit(r["scenario_id"])
        out["entry"].append({
            "id": sha(f"entry\n{unit}\n{ex['text']}"), "job": "state/entry", "unit": unit,
            "split": transcript_split.get(unit) or split_of(unit), "text": ex["text"], "source": "hostlab",
            "writer": f"{r['harness']}/hostlab-e2e", "labelled_by": [f"rule:{r['label_source']}@{fixture}"], "raw": f"hostlab:{r['scenario_id']}",
            "fixture": fixture, "label": r["class_name"], "harness": r["harness"], "entry_type": r["entry_type"]})
    return out, inputs


def quick_tier_runs(runs: Path = paths.ROOT.parent.parent / "hostlab" / "runs") -> set[str]:
    """The observation runs made on the quick tier, by run id, from each run's own record."""
    found = set()
    for record in runs.glob("observe-*/run.json"):
        try:
            if json.loads(record.read_text()).get("model_profile") == "local":
                found.add(record.parent.name.removeprefix("observe-"))
        except (OSError, ValueError):
            continue
    return found


# Checks every build runs.


def dedupe(rows: list[dict[str, Any]], drop: Counter, job: str) -> list[dict[str, Any]]:
    """One row per id: a text read twice in one unit counts once."""
    seen, out = set(), []
    for r in rows:
        if r["id"] in seen:
            drop[f"{job}: repeat in its unit"] += 1
            continue
        seen.add(r["id"])
        out.append(r)
    return out


def shingles(text: str) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(" ".join(words[i : i + 5])) for i in range(max(1, len(words) - 4))}


def near_train(held: list[dict[str, Any]], train: list[dict[str, Any]]) -> set[str]:
    """Ids of held-out rows whose text, or a near copy of it, is a training text."""
    exact = {r["text"] for r in train}
    sets = [shingles(t) for t in exact]
    index: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        for g in s:
            index[g].append(i)
    found = set()
    for r in held:
        if r["text"] in exact:
            found.add(r["id"])
            continue
        mine = shingles(r["text"])
        hits = Counter(i for g in mine if len(index.get(g, ())) <= COMMON for i in index.get(g, ()))
        for i, n in hits.most_common(20):
            if n / len(mine | sets[i]) >= NEAR:
                found.add(r["id"])
                break
    return found


def leak_free(rows: list[dict[str, Any]], drop: Counter, job: str) -> list[dict[str, Any]]:
    """Held-out rows whose text or a near copy is in training leave the held-out set (leakage)."""
    train = [r for r in rows if r["split"] == "train"]
    gone = near_train([r for r in rows if r["split"] != "train"], train)
    drop[f"{job}: held-out text in training"] += len(gone)
    return [r for r in rows if r["id"] not in gone]


def errors(adapter: str, by_job: dict[str, list[dict[str, Any]]], extra: Callable[[str, dict[str, Any]], list[str]] | None = None) -> list[str]:
    out: list[str] = []
    for job, rows in by_job.items():
        spec = fixtures.row_schema(adapter, job)
        bad = [(r["id"], e) for r in rows for e in fixtures.errors(r, spec) + (extra(job, r) if extra else [])]
        out += [f"{job} {i}: {e}" for i, e in bad[:20]] + ([f"{job}: {len(bad) - 20} more"] if len(bad) > 20 else [])
        units: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            units[r["unit"]].add(r["split"])
        out += [f"{job}: unit {u} is in {sorted(s)}" for u, s in units.items() if len(s) > 1][:20]
    return out


def counts(rows: Iterable[dict[str, Any]], *keys: str) -> dict[str, dict[str, int]]:
    """Rows and unique texts per key value, joined with '/', per split."""
    by: dict[str, dict[str, Any]] = defaultdict(lambda: {s: [0, set()] for s in SPLITS})
    for r in rows:
        k = "/".join(str(r.get(key)) for key in keys)
        by[k][r["split"]][0] += 1
        by[k][r["split"]][1].add(r["text"])
    return {k: {s: {"rows": v[s][0], "texts": len(v[s][1])} for s in SPLITS} for k, v in sorted(by.items())}


def state_extra(job: str, r: dict[str, Any]) -> list[str]:
    out = []
    if "fixtures/" in r["text"] and job == "screen":
        out.append("a fixture path in the text")
    return out


def build(adapter: str, write: bool = True) -> dict[str, Any]:
    drop: Counter = Counter()
    if adapter == "state":
        by_job, inputs = state_rows(drop)
        extra = state_extra
        report_keys = {"screen": ("harness", "label"), "entry": ("harness", "label"), "turn_end": ("source", "harness", "asks")}
    elif adapter == "ask":
        from sense.model.build_ask import ask_extra, ask_rows
        by_job, inputs = ask_rows(drop)
        extra = ask_extra
        report_keys = {"heads": ("source", "pack", "route"), "rules": ("pack", "rule", "relevant"), "plan": ("source", "case")}
    else:
        raise SystemExit(f"no adapter {adapter}")
    by_job = {job: leak_free(dedupe(rows, drop, job), drop, job) if job != "rules" else dedupe(rows, drop, job) for job, rows in by_job.items()}
    problems = errors(adapter, by_job, extra)
    manifest = {
        "adapter": adapter, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": head_commit(),
        "inputs": {name: {"path": str(p.relative_to(paths.DATA)) if p.is_relative_to(paths.DATA) else str(p), "sha256": file_sha(p)}
                   for name, p in inputs.items() if p.exists()},
        "fixtures": {job: file_sha(fixtures.DATA / adapter / job / "row.schema.json") for job in by_job},
        "rows": {job: len(rows) for job, rows in by_job.items()},
        "left_out": dict(sorted(drop.items())),
        "counts": {job: counts(rows, *report_keys[job]) for job, rows in by_job.items()},
        "errors": problems,
    }
    digest = sha(json.dumps({"inputs": manifest["inputs"], "fixtures": manifest["fixtures"], "rows": manifest["rows"], "commit": manifest["commit"]}, sort_keys=True), 12)
    manifest["id"] = digest
    if problems or not write:
        return manifest
    out = paths.SNAPSHOTS / adapter / digest
    (out / "rows").mkdir(parents=True, exist_ok=True)
    for job, rows in by_job.items():
        (out / "rows" / f"{job}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for p in [out, out / "rows", *out.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    manifest["snapshot"] = str(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter", choices=["state", "ask"])
    parser.add_argument("--check", action="store_true", help="Report without writing")
    args = parser.parse_args()
    m = build(args.adapter, write=not args.check)
    print(json.dumps({k: m[k] for k in ("id", "rows", "left_out", "errors") if k in m} | ({"snapshot": m["snapshot"]} if "snapshot" in m else {})))
    raise SystemExit(1 if m["errors"] else 0)


if __name__ == "__main__":
    main()
