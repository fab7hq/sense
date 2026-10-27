"""Reports a sense-d model's performance (spec/bundle.md §8): each head read as Weft reads it, with the
manifest's own calibration, on held-out examples whose text training never saw; the rows each call takes; and
CPU latency. No head has a bar: the numbers are recorded, not judged."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from decision.eval.bundle import ASK_QUESTION_HEADS, DecisionBundle, ask_answer, choice_answer, convention_ids, noul_answer, proposed_rules, recall_answer
from decision.train.asks import RISKY_EFFECTS
from decision.train.multitask import average_precision, macro_f1

LATENCY_READS = 30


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


def ask_scores(bundle: DecisionBundle, asks: list[dict[str, Any]]) -> dict[str, Any]:
    heads, spec = bundle.heads, bundle.heads["rule_relevance"]
    task_on, task_y, effects_on, effects_y, routes, results, jaccards, rule_rows = [], [], [], [], [], [], [], []
    for a in asks:
        answer = ask_answer(heads, bundle.ask_logits(a["text"]))
        task_on.append([c in answer["ask_task"] for c in heads["ask_task"]["classes"]])
        task_y.append([c in a["task"] for c in heads["ask_task"]["classes"]])
        effects_on.append([c in answer["ask_effects"] for c in heads["ask_effects"]["classes"]])
        effects_y.append([c in a["effects"] for c in heads["ask_effects"]["classes"]])
        routes.append(answer["ask_route"] == a["route"])
        results.append(answer["ask_result"] == a["result"])
        if a.get("rules"):
            asked = {r["rule"]: r["question"] for r in a["rules"] if r["rule"] not in convention_ids(spec)}
            proposed = set(proposed_rules(spec, answer["ask_task"], answer["ask_effects"], bundle.rule_logits(a["text"], asked)))
            ticked = {r["rule"] for r in a["rules"] if r["relevant"]}
            jaccards.append(1.0 if not proposed | ticked else len(proposed & ticked) / len(proposed | ticked))
            rule_rows.append(len(asked))
    effects_on, effects_y = np.array(effects_on), np.array(effects_y)
    risky = [heads["ask_effects"]["classes"].index(c) for c in RISKY_EFFECTS]
    return {
        "ask_task_macro_f1": round(macro_f1(np.array(task_on), np.array(task_y)), 4),
        "ask_effects_macro_f1": round(macro_f1(effects_on, effects_y), 4),
        "ask_risky_effects_recall": round(float((effects_on[:, risky] & effects_y[:, risky]).sum() / max(effects_y[:, risky].sum(), 1)), 4),
        "ask_route_accuracy": round(float(np.mean(routes)), 4),
        "ask_result_accuracy": round(float(np.mean(results)), 4),
        "rule_jaccard": round(float(np.mean(jaccards)), 4) if jaccards else None,
        "asks": len(asks),
        "rule_rows_per_ask": round(float(np.mean(rule_rows)), 1) if rule_rows else 0.0,
    }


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
    ask_rows = sum(len(bundle.heads[h]["questions"]) for h in ASK_QUESTION_HEADS)
    screen, entry, ask = by_job["surface"][0]["text"], by_job["conversation"][0]["text"], by_job["ask"][0]["text"]
    return {
        "version": bundle.manifest["version"],
        "surface": choice_scores(bundle, "surface", by_job["surface"]),
        "conversation": choice_scores(bundle, "conversation", by_job["conversation"]),
        "ask": ask_scores(bundle, by_job["ask"]),
        "recall_net": recall_scores(bundle, by_job["recall_net"]),
        "rows_per_call": {"screen": len(bundle.heads["surface"]["questions"]), "entry": len(bundle.heads["conversation"]["questions"]),
                          "ask": ask_rows, "window": 1},
        "cpu_latency_ms": {
            "screen": latency_ms(bundle, bundle.rows(screen, bundle.heads["surface"]["questions"])),
            "entry": latency_ms(bundle, bundle.rows(entry, bundle.heads["conversation"]["questions"])),
            "ask": latency_ms(bundle, bundle.rows(ask, [q for h in ASK_QUESTION_HEADS for q in bundle.heads[h]["questions"]])),
        },
    }


def main() -> None:
    from decision.train.asks import ask_tokenizer
    from decision.train.multitask import FAMILIES, load_jobs, unseen_in_training

    parser = argparse.ArgumentParser(description="Report a sense-d model's performance on the test split")
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("labels", type=Path, help="The private labels folder")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    tokenizer = ask_tokenizer()
    train = load_jobs(args.labels, FAMILIES["all"], "train", tokenizer)
    test, seen = unseen_in_training(load_jobs(args.labels, FAMILIES["all"], "test", tokenizer), train)
    report = {**decision_report(args.bundle_dir, test), "test_seen_in_training": seen}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
