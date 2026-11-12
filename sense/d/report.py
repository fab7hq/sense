"""Reports a sense-d model's performance (spec/bundle.md §7): each state head read as Weft reads it, with the
manifest's own calibration, on held-out examples whose text training never saw; the rows each call takes; and
CPU latency. The suites S1–S3 and their named behaviours are plans/sense-harden/spec/cases.md's. Aggregates have
no bar: they are recorded, not judged; a named behaviour holds or does not. It reads the state heads of any
bundle, so an older one can be reported on the same rows."""
from __future__ import annotations

import argparse
import json
import re
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from sense.d.bundle import DecisionBundle, choice_answer, turn_end_answer
from sense.core.normalize import decision_reply_text
from sense.core.jsonl import read_jsonl

LATENCY_READS = 30
HARNESS_FILES = Path(__file__).resolve().parents[3] / "fab7" / "products" / "weft" / "harnesses"
# The state each gap a harness file names leaves Sense to read.
GAP_STATES = {"start": "idle_ready", "interrupt": "idle_ready", "permission": "waiting_permission"}
FRESH_SCENARIOS = {"cold_boot_idle", "fresh_first_prompt"}
GAP_FRAMES = 20
GAP_ACCURACY = 0.9


def rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def version_key(version: str) -> tuple[int, ...]:
    found = re.search(r"\d+(?:\.\d+)+", version)
    return tuple(int(n) for n in found.group().split(".")) if found else ()


def observed(harness: str, version: str) -> bool:
    """A version a harness was observed at; a fixture's placeholder (`<harness>-1.0`) is not one."""
    return not re.match(rf"{re.escape(harness)}-\d", version)


def newest_version(harness: str, versions: list[str]) -> str | None:
    """The newest version a harness was observed at."""
    return max((v for v in versions if observed(harness, v)), key=version_key, default=None)


def harness_gaps(folder: Path = HARNESS_FILES) -> dict[str, list[str]]:
    """Each harness's states Sense must read because its harness file names a gap for them."""
    gaps = {}
    for path in sorted(folder.glob("*.toml")):
        named = tomllib.loads(path.read_text(encoding="utf-8")).get("signal", {}).get("gaps", [])
        if named:
            gaps[path.stem] = sorted({GAP_STATES[g] for g in named})
    return gaps


def screen_suite(rows: list[dict[str, Any]], gaps: dict[str, list[str]]) -> dict[str, Any]:
    """S1: every screen, by harness × version × class, with the confusion between states per harness."""
    by_harness: dict[str, Any] = {}
    for harness in sorted({r["harness"] for r in rows}):
        mine = [r for r in rows if r["harness"] == harness]
        versions = {}
        for version in sorted({r["version"] for r in mine}, key=version_key):
            rs = [r for r in mine if r["version"] == version]
            sure = [r for r in rs if r["answer"] != "unsure"]
            versions[version] = {
                "frames": len(rs),
                "accuracy": rate(sum(r["answer"] == r["truth"] for r in rs), len(rs)),
                "unsure_rate": rate(len(rs) - len(sure), len(rs)),
                "accuracy_when_sure": rate(sum(r["answer"] == r["truth"] for r in sure), len(sure)),
                "by_class": {c: {"right": sum(r["answer"] == c for r in rs if r["truth"] == c), "frames": sum(r["truth"] == c for r in rs)}
                             for c in sorted({r["truth"] for r in rs})},
            }
        confusion = Counter(f"{r['truth']}->{r['answer']}" for r in mine if r["answer"] != r["truth"])
        by_harness[harness] = {"versions": versions, "confusion": dict(sorted(confusion.items()))}
    gap_reads = {}
    for harness, states in gaps.items():
        mine = [r for r in rows if r["harness"] == harness]
        newest = newest_version(harness, [r["version"] for r in mine])
        for state in states:
            rs = [r for r in mine if r["version"] == newest and r["truth"] == state]
            accuracy = rate(sum(r["answer"] == state for r in rs), len(rs))
            gap_reads[f"{harness} {newest} {state}"] = {"frames": len(rs), "accuracy": accuracy,
                                                        "holds": len(rs) >= GAP_FRAMES and (accuracy or 0) >= GAP_ACCURACY}
    agy_permission = [r for r in rows if r["harness"] == "antigravity" and r["truth"] == "waiting_permission"]
    return {"by_harness": by_harness, "named": {
        "S1.a": {"holds": all(g["holds"] for g in gap_reads.values()) if gap_reads else None, "gaps": gap_reads},
        "S1.b": {"holds": not any(r["answer"] == "working" for r in agy_permission), "frames": len(agy_permission)},
    }}


def fresh_pane_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S2: each fresh launch's frames up to its first prompt, in order."""
    launches = defaultdict(list)
    for r in rows:
        launches[(r["harness"], r["launch"])].append(r)
    by_harness: dict[str, Any] = defaultdict(lambda: {"launches": 0, "first_ready_ms": []})
    settled_ready, none_early = True, True
    for (harness, _), frames in sorted(launches.items()):
        frames.sort(key=lambda r: r["ms"])
        start = frames[0]["ms"]
        first = next((r for r in frames if r["answer"] == "idle_ready"), None)
        h = by_harness[harness]
        h["launches"] += 1
        h["first_ready_ms"].append(first["ms"] - start if first else None)
        settled_ready &= frames[-1]["answer"] == "idle_ready"
        ready_at = next((i for i, r in enumerate(frames) if r["truth"] == "idle_ready"), len(frames))
        none_early &= not any(r["answer"] == "idle_ready" for r in frames[:ready_at])
    return {"by_harness": dict(by_harness), "named": {"S2.a": {"holds": settled_ready}, "S2.b": {"holds": none_early}}}


def approve_reply(t: dict[str, Any]) -> bool:
    """S3.a's row: Antigravity's plan reply ending "approve to proceed", which asks."""
    return t["harness"] == "antigravity" and bool(t["asks"]) and "approve to proceed" in t["text"].lower()


def turn_end_suite(head: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S3: last replies, asks or reports; `answer` is True, False or "unsure" (below the sure cut)."""
    if head is None:
        return {"head": "no head", "rows": len(rows)}
    by_harness = {}
    for harness in sorted({r["harness"] for r in rows}):
        rs = [r for r in rows if r["harness"] == harness]
        said_asks = [r for r in rs if r["answer"] is True]
        asking = [r for r in rs if r["asks"]]
        by_harness[harness] = {"precision": rate(sum(r["asks"] for r in said_asks), len(said_asks)),
                               "recall": rate(sum(r["answer"] is True for r in asking), len(asking)),
                               "unsure_rate": rate(sum(r["answer"] == "unsure" for r in rs), len(rs)), "rows": len(rs)}
    approve = [r for r in rows if approve_reply(r)]
    return {"head": "turn_end", "by_harness": by_harness, "named": {
        "S3.a": {"holds": all(r["answer"] is True for r in approve) if approve else None, "rows": len(approve)},
        "S3.b": {"holds": not any(r["answer"] is True for r in rows if not r["asks"])},
    }}


def choice_scores(bundle: DecisionBundle, head: str, examples: list[dict[str, Any]]) -> dict[str, float]:
    answers = [choice_answer(bundle.heads[head], bundle.head_logits(head, e["text"]))[0] for e in examples]
    truth = [bundle.heads[head]["classes"][e["answer"]] for e in examples]
    sure = [(a, t) for a, t in zip(answers, truth) if a != "unsure"]
    return {
        "accuracy": round(float(np.mean([a == t for a, t in zip(answers, truth)])), 4),
        "unsure_rate": round(1 - len(sure) / len(answers), 4),
        "accuracy_when_sure": round(float(np.mean([a == t for a, t in sure])), 4) if sure else 0.0,
        "examples": len(examples),
    }


def screen_rows(bundle: DecisionBundle, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each screen example's truth and answer, read once per distinct text."""
    head, answers = bundle.heads["surface"], {}
    rows = []
    for e in examples:
        if e["text"] not in answers:
            answers[e["text"]] = choice_answer(head, bundle.head_logits("surface", e["text"]))[0]
        rows.append({**e["meta"], "truth": head["classes"][e["answer"]], "answer": answers[e["text"]]})
    return rows


def latency_ms(bundle: DecisionBundle, rows: list[list[int]]) -> dict[str, float]:
    bundle.run(rows)
    times = []
    for _ in range(LATENCY_READS):
        start = time.perf_counter()
        bundle.run(rows)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50": round(float(np.percentile(times, 50)), 1), "p95": round(float(np.percentile(times, 95)), 1)}


def decision_report(bundle_dir: Path, by_job: dict[str, list[Any]]) -> dict[str, Any]:
    bundle = DecisionBundle(bundle_dir)
    heads = bundle.heads
    screen, entry = by_job["surface"][0]["text"], by_job["conversation"][0]["text"]
    reply = decision_reply_text(next((r["text"] for r in by_job.get("turn_end_rows", [])), "Done."))
    screens = screen_rows(bundle, by_job["surface"])
    return {
        "version": bundle.manifest["version"],
        "S1_screens": screen_suite(screens, harness_gaps()),
        "S2_fresh_pane": fresh_pane_suite([s for s in screens if s["scenario"] in FRESH_SCENARIOS and s["step"] == 0]),
        "S3_turn_end": turn_end_suite(heads.get("turn_end"), turn_end_reads(bundle, by_job.get("turn_end_rows", []))),
        "surface": choice_scores(bundle, "surface", by_job["surface"]),
        "conversation": choice_scores(bundle, "conversation", by_job["conversation"]),
        "rows_per_call": {"screen": len(heads["surface"]["questions"]), "entry": len(heads["conversation"]["questions"]),
                          **({"reply": len(heads["turn_end"]["questions"])} if "turn_end" in heads else {})},
        "cpu_latency_ms": {
            "screen": latency_ms(bundle, bundle.rows(screen, heads["surface"]["questions"])),
            "entry": latency_ms(bundle, bundle.rows(entry, heads["conversation"]["questions"])),
            **({"reply": latency_ms(bundle, bundle.rows(reply, heads["turn_end"]["questions"]))} if "turn_end" in heads else {}),
        },
    }


def turn_end_reads(bundle: DecisionBundle, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each last reply's truth beside the head's answer: asks at or above its sure cut, and nothing said below."""
    if "turn_end" not in bundle.heads:
        return rows
    spec = bundle.heads["turn_end"]
    return [{**r, "answer": turn_end_answer(spec, bundle.turn_end_logit(decision_reply_text(r["text"])))[1]} for r in rows]


def held_out(labels: Path, job: str) -> list[dict[str, Any]]:
    """A job's test rows, its generated rows included, as training reads both."""
    files = [labels / f"{job}.jsonl", labels / f"generated_{job}.jsonl"]
    return [r for f in files if f.exists() for r in read_jsonl(f) if r["split"] == "test"]


def main() -> None:
    from sense.core.encoder import ask_tokenizer
    from sense.d.multitask import FAMILIES, load_jobs, unseen_in_training

    parser = argparse.ArgumentParser(description="Report a sense-d model's performance on the test split")
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("labels", type=Path, help="The private labels folder")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    tokenizer = ask_tokenizer()
    train = load_jobs(args.labels, FAMILIES["all"], "train", tokenizer)
    test, seen = unseen_in_training(load_jobs(args.labels, FAMILIES["all"], "test", tokenizer), train)
    test["turn_end_rows"] = held_out(args.labels, "turn_end")
    report = {**decision_report(args.bundle_dir, test), "test_seen_in_training": seen}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
