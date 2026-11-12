"""Reports a sense-d model's performance (spec/bundle.md §8): each head read as Weft reads it, with the
manifest's own calibration, on held-out examples whose text training never saw; the rows each call takes; and
CPU latency. The suites S1–S6 and their named behaviours are plans/sense-harden/spec/cases.md's. Aggregates have
no bar: they are recorded, not judged; a named behaviour holds or does not."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from sense.d.bundle import (ASK_QUESTION_HEADS, DecisionBundle, ask_answer, choice_answer, convention_ids, noul_answer, plan_default, proposed_rules,
                            recall_answer, turn_end_answer)
from sense.core.normalize import decision_candidate_text, decision_reply_text
from sense.core.jsonl import read_jsonl
from sense.e.asks import RISKY_EFFECTS
from sense.d.multitask import average_precision, macro_f1

LATENCY_READS = 30
# The plans Weft hands the plan head: the named ones first, then the closest words.
SHORTLIST = 8
HARNESS_FILES = Path(__file__).resolve().parents[3] / "fab7" / "products" / "weft" / "harnesses"
# The state each gap a harness file names leaves Sense to read.
GAP_STATES = {"start": "idle_ready", "interrupt": "idle_ready", "permission": "waiting_permission"}
FRESH_SCENARIOS = {"cold_boot_idle", "fresh_first_prompt"}
GAP_FRAMES = 20
GAP_ACCURACY = 0.9
NONE_CASES = {"new_plan", "shares_words", "unrelated"}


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


def lists_items(text: str) -> bool:
    """An Ask that lists items: two or more lines that start as a list's items do."""
    return sum(bool(re.match(r"\s*(?:[-*•]|\d+[.)])\s+\S", line)) for line in text.splitlines()) >= 2


def route_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S4: exact on rows not marked ambiguous; on ambiguous rows any accepted route or "unsure" is right."""
    right = lambda r: r["answer"] in r["accepted"] or r["answer"] == "unsure" if r["ambiguous"] else r["answer"] == r["route"]
    lines = {}
    for line in sorted({r["line"] for r in rows}):
        rs = [r for r in rows if r["line"] == line]
        plain, ambiguous = [r for r in rs if not r["ambiguous"]], [r for r in rs if r["ambiguous"]]
        lines[line] = {"exact_accuracy": rate(sum(map(right, plain)), len(plain)),
                       "ambiguous_right": rate(sum(map(right, ambiguous)), len(ambiguous)), "rows": len(rs)}
    confusion = Counter(f"{r['route']}->{r['answer']}" for r in rows if not right(r))
    listed = [r for r in rows if r["route"] == "goal" and lists_items(r["text"])]
    return {"lines": lines, "confusion": dict(sorted(confusion.items())), "named": {
        "S4.a": {"holds": all(r["probs"]["goal"] > r["probs"]["direct"] for r in listed) if listed else None, "rows": len(listed)},
    }}


def rule_suite(asks: list[dict[str, Any]], conventions: set[str]) -> dict[str, Any]:
    """S5: each rule's precision and recall over the Asks it was a candidate for, and Jaccard per Ask."""
    per_rule = {}
    for rule in sorted({x for a in asks for x in a["proposed"] | a["ticked"]}):
        proposed = sum(rule in a["proposed"] for a in asks)
        ticked = sum(rule in a["ticked"] for a in asks)
        both = sum(rule in a["proposed"] and rule in a["ticked"] for a in asks)
        per_rule[rule] = {"precision": rate(both, proposed) or 0.0, "recall": rate(both, ticked) or 0.0, "proposed": proposed, "ticked": ticked}
    jaccard = [len(a["proposed"] & a["ticked"]) / len(a["proposed"] | a["ticked"]) if a["proposed"] | a["ticked"] else 1.0 for a in asks]
    followed = [per_rule[r]["precision"] == 1.0 and per_rule[r]["recall"] == 1.0 for r in conventions if r in per_rule]
    return {"per_rule": per_rule, "jaccard": round(float(np.mean(jaccard)), 4) if jaccard else None, "asks": len(asks),
            "named": {"S5.a": {"holds": all(followed) if followed else None, "rules": len(followed)}}}


def plan_words(text: str) -> list[str]:
    return "".join(c if c.isalnum() else " " for c in text).lower().split()


def bm25_plan(said: str, plans: list[dict[str, str]]) -> str | None:
    """The plan Weft's BM25 word match took (weft-core ask::plan_for): the best score over slug and title, if above 0."""
    docs = [plan_words(f"{p['slug']} {p['title']}") for p in plans]
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(w for d in docs for w in set(d))
    query = list(dict.fromkeys(plan_words(said)))

    def score(d: list[str]) -> float:
        total = 0.0
        for w in query:
            tf = d.count(w)
            if tf:
                idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                total += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(d) / avg))
        return total

    scores = [score(d) for d in docs]
    best = max(range(len(docs)), key=scores.__getitem__)
    return plans[best]["slug"] if scores[best] > 0 else None


def plan_bucket(n: int) -> str:
    return "20+" if n >= 20 else "10-19" if n >= 10 else "<10"


def plan_counts(pick, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How often a picker's default is right, wrong or none, per case kind and number of plans."""
    by_case, by_plans = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        default = pick(r["text"], r["plans"])
        outcome = "none" if default is None else "right" if default == r["truth"] else "wrong"
        by_case[r["case"]][outcome] += 1
        by_plans[plan_bucket(len(r["plans"]))][outcome] += 1
        by_plans[plan_bucket(len(r["plans"]))]["rows"] += 1
        r.setdefault("_defaults", []).append((r["case"], len(r["plans"]), outcome))
    shape = lambda c: {"right": c["right"], "wrong": c["wrong"], "none": c["none"]}
    big_none = [o for r in rows for case, n, o in r.pop("_defaults") if case in NONE_CASES and n >= 20]
    named = [r for r in rows if r["case"] == "names_plan"]
    return {"by_case": {k: shape(v) for k, v in sorted(by_case.items())},
            "by_plans": {k: {**shape(v), "rows": v["rows"]} for k, v in sorted(by_plans.items())},
            "named": {"S6.a": {"holds": rate(big_none.count("none"), len(big_none)) > 0.5 if big_none else None,
                               "none_rate": rate(big_none.count("none"), len(big_none)) if big_none else None, "rows": len(big_none)},
                      "S6.b": {"holds": by_case["names_plan"]["right"] == len(named) if named else None, "rows": len(named)}}}


def plan_suite(pick, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S6: each Ask with its workspace's plans at the time; the plan head's default beside BM25's."""
    return {"head": plan_counts(pick, rows) if pick else "no head", "bm25": plan_counts(bm25_plan, rows), "rows": len(rows)}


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


def ask_reads(bundle: DecisionBundle, asks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each Ask read as Weft reads it: its answer, its route's probabilities, and the rules proposed and ticked."""
    heads, spec = bundle.heads, bundle.heads["rule_relevance"]
    reads = []
    for a in asks:
        logits = bundle.ask_logits(a["text"])
        answer = ask_answer(heads, logits)
        _, probs = choice_answer(heads["ask_route"], logits["ask_route"])
        read = {"answer": answer, "probs": dict(zip(heads["ask_route"]["classes"], probs.tolist())), "proposed": None}
        if a.get("rules"):
            asked = {r["rule"]: r["question"] for r in a["rules"] if r["rule"] not in convention_ids(spec)}
            read["proposed"] = set(proposed_rules(spec, answer["ask_task"], answer["ask_effects"], bundle.rule_logits(a["text"], asked)))
            read["ticked"] = {r["rule"] for r in a["rules"] if r["relevant"]}
            read["rule_rows"] = len(asked)
        reads.append(read)
    return reads


def ask_scores(heads: dict[str, Any], asks: list[dict[str, Any]], reads: list[dict[str, Any]]) -> dict[str, Any]:
    answers = [r["answer"] for r in reads]
    task_on = np.array([[c in x["ask_task"] for c in heads["ask_task"]["classes"]] for x in answers])
    task_y = np.array([[c in a["task"] for c in heads["ask_task"]["classes"]] for a in asks])
    effects_on = np.array([[c in x["ask_effects"] for c in heads["ask_effects"]["classes"]] for x in answers])
    effects_y = np.array([[c in a["effects"] for c in heads["ask_effects"]["classes"]] for a in asks])
    ruled = [r for r in reads if r["proposed"] is not None]
    jaccards = [len(r["proposed"] & r["ticked"]) / len(r["proposed"] | r["ticked"]) if r["proposed"] | r["ticked"] else 1.0 for r in ruled]
    risky = [heads["ask_effects"]["classes"].index(c) for c in RISKY_EFFECTS]
    return {
        "ask_task_macro_f1": round(macro_f1(task_on, task_y), 4),
        "ask_effects_macro_f1": round(macro_f1(effects_on, effects_y), 4),
        "ask_risky_effects_recall": round(float((effects_on[:, risky] & effects_y[:, risky]).sum() / max(effects_y[:, risky].sum(), 1)), 4),
        "ask_route_accuracy": round(float(np.mean([x["ask_route"] == a["route"] for x, a in zip(answers, asks)])), 4),
        "ask_result_accuracy": round(float(np.mean([x["ask_result"] == a["result"] for x, a in zip(answers, asks)])), 4),
        "rule_jaccard": round(float(np.mean(jaccards)), 4) if jaccards else None,
        "asks": len(asks),
        "rule_rows_per_ask": round(float(np.mean([r["rule_rows"] for r in ruled])), 1) if ruled else 0.0,
    }


def ulid_ms(ulid: str) -> int:
    """The time a ULID was made, in ms since the epoch: its first ten Crockford base32 characters."""
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    return sum(alphabet.index(c) * 32 ** (9 - i) for i, c in enumerate(ulid[:10].upper()))


REAL_SINCE = ("real since 2026-10-27", 1793059200000)  # 2026-10-27T00:00:00Z


def route_rows(asks: list[dict[str, Any]], reads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per Ask on its source's line; the owner's real Asks since 2026-10-27 again on their own line."""
    rows = []
    for a, r in zip(asks, reads):
        row = {"route": a["route"], "accepted": a.get("accepted_routes") or [a["route"]], "ambiguous": a["route_ambiguous"],
               "answer": r["answer"]["ask_route"], "probs": r["probs"], "line": a["source"], "text": a["text"]}
        rows.append(row)
        made = a.get("from", "")
        if made.startswith("ask_") and ulid_ms(made.removeprefix("ask_")) >= REAL_SINCE[1]:
            rows.append({**row, "line": REAL_SINCE[0]})
    return rows


def screen_rows(bundle: DecisionBundle, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each screen example's truth and answer, read once per distinct text."""
    head, answers = bundle.heads["surface"], {}
    rows = []
    for e in examples:
        if e["text"] not in answers:
            answers[e["text"]] = choice_answer(head, bundle.head_logits("surface", e["text"]))[0]
        rows.append({**e["meta"], "truth": head["classes"][e["answer"]], "answer": answers[e["text"]]})
    return rows


def recall_scores(bundle: DecisionBundle, windows: list[dict[str, Any]]) -> dict[str, float]:
    spec = bundle.heads["recall_net"]
    read = [recall_answer(spec, bundle.run(bundle.rows(w["text"], [w["question"]]))[0]) for w in windows]
    labels = [int(w["label"]) for w in windows]
    flagged = np.array([f for _, f in read])
    unexplained = np.array(labels) == 0
    return {
        "average_precision": round(average_precision([p for p, _ in read], labels), 4),
        "flag_precision": round(float((flagged & unexplained).sum() / max(flagged.sum(), 1)), 4),
        "flag_recall": round(float((flagged & unexplained).sum() / max(unexplained.sum(), 1)), 4),
        "windows": len(windows),
    }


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
    ask_rows = sum(len(heads[h]["questions"]) for h in ASK_QUESTION_HEADS)
    screen, entry, ask = by_job["surface"][0]["text"], by_job["conversation"][0]["text"], by_job["ask"][0]["text"]
    screens = screen_rows(bundle, by_job["surface"])
    reads = ask_reads(bundle, by_job["ask"])
    ruled = [r for r in reads if r["proposed"] is not None]
    return {
        "version": bundle.manifest["version"],
        "S1_screens": screen_suite(screens, harness_gaps()),
        "S2_fresh_pane": fresh_pane_suite([s for s in screens if s["scenario"] in FRESH_SCENARIOS and s["step"] == 0]),
        "S3_turn_end": turn_end_suite(heads.get("turn_end"), turn_end_reads(bundle, by_job.get("turn_end_rows", []))),
        "S4_route": route_suite(route_rows(by_job["ask"], reads)),
        "S5_rules": rule_suite(ruled, set(convention_ids(heads["rule_relevance"]))),
        "S6_plan_pick": plan_suite(plan_picker(bundle), by_job.get("plan_rows", [])),
        "surface": choice_scores(bundle, "surface", by_job["surface"]),
        "conversation": choice_scores(bundle, "conversation", by_job["conversation"]),
        "ask": ask_scores(heads, by_job["ask"], reads),
        "recall_net": recall_scores(bundle, by_job["recall_net"]),
        "rows_per_call": {"screen": len(heads["surface"]["questions"]), "entry": len(heads["conversation"]["questions"]),
                          "ask": ask_rows, "window": 1, **({"reply": 1, "plan": "one per candidate"} if "plan" in heads else {})},
        "cpu_latency_ms": {
            "screen": latency_ms(bundle, bundle.rows(screen, heads["surface"]["questions"])),
            "entry": latency_ms(bundle, bundle.rows(entry, heads["conversation"]["questions"])),
            "ask": latency_ms(bundle, bundle.rows(ask, [q for h in ASK_QUESTION_HEADS for q in heads[h]["questions"]])),
            **plan_latency(bundle, by_job.get("plan_rows", [])),
        },
    }


def turn_end_reads(bundle: DecisionBundle, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each last reply's truth beside the head's answer: asks at or above its sure cut, and nothing said below."""
    if "turn_end" not in bundle.heads:
        return rows
    spec = bundle.heads["turn_end"]
    return [{**r, "answer": turn_end_answer(spec, bundle.turn_end_logit(decision_reply_text(r["text"])))[1]} for r in rows]


def plan_picker(bundle: DecisionBundle):
    """The plan head's default for an Ask among its workspace's plans, or None when the bundle has no plan head."""
    if "plan" not in bundle.heads:
        return None
    spec = bundle.heads["plan"]
    return lambda text, plans: plan_default(spec, bundle.plan_logits(text, {p["slug"]: decision_candidate_text(p["candidate"]) for p in plans}))


def plan_latency(bundle: DecisionBundle, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The plan head over the largest workspace's whole candidate list (plan-pick.md §5), and over the shortlist
    Weft reads."""
    if "plan" not in bundle.heads or not rows:
        return {}
    largest = max(rows, key=lambda r: len(r["plans"]))
    template = bundle.heads["plan"]["question_template"]
    questions = [template.format(candidate=decision_candidate_text(p["candidate"])) for p in largest["plans"]]
    timed = lambda qs: {**latency_ms(bundle, bundle.rows(largest["text"], qs)), "candidates": len(qs)}
    return {"plan": timed(questions), "plan_shortlist": timed(questions[:SHORTLIST])}


def plan_pick_rows(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The `plan` pair rows (labels.md) grouped back into Asks: each with its workspace's plans and the one it belongs to."""
    asks: dict[str, dict[str, Any]] = {}
    for p in pairs:
        a = asks.setdefault(p["ask"], {"text": p["text"], "plans": [], "truth": None, "case": p["case"]})
        a["plans"].append({"slug": p["plan"], "title": p["title"], "candidate": p["candidate"]})
        if p["belongs"]:
            a["truth"] = p["plan"]
    return list(asks.values())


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
    test["plan_rows"] = plan_pick_rows(held_out(args.labels, "plan"))
    report = {**decision_report(args.bundle_dir, test), "test_seen_in_training": seen}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
