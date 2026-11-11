"""Ask rows under the person's choice (sense-harden ADR-0003, labels.md "A chosen line").

    python -m decision.label.chosen_rows queue <private-dir> <queue.json> [--plan-asks <gen-plan-asks-dir>]
    python -m decision.label.chosen_rows rows <private-dir> <queue.json> <answers.jsonl>

`queue` writes HostLab's input (`bin/hostlab generate chosen-routes --queue`): gold Asks under each route their
label is not, and Asks that belong to a plan with that plan chosen. `rows` keeps what both readers agree on as
gold, `labels/chosen_ask.jsonl` and `labels/chosen_rule.jsonl`, and queues the rest for the harness review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from decision.train.asks import ASK_HEADS, derive_result, read_jsonl
from decision.train.normalize import decision_chosen_text
from decision.train.rules import CONVENTION_RULE_IDS, PRACTICES, load_rules

ROUTES = ASK_HEADS["ask_route"][1]


def digest(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:16]


SIZES = {"train": 240, "calibration": 60, "test": 60}


def queue_items(asks: list[dict[str, Any]], plan_asks: list[dict[str, Any]], sizes: dict[str, int]) -> list[dict[str, Any]]:
    """Up to `sizes[split]` gold Asks per split, each under every route but its own; and each plan Ask with its plan
    chosen, under goal or plan."""
    items = []
    for split, size in sizes.items():
        chosen = sorted((a for a in asks if a["split"] == split), key=lambda a: digest(a["id"]))[:size]
        for a in chosen:
            items += [{"id": f"c_{digest(a['id'], r)}", "from": a["id"], "words": a["text"], "route": r, "split": split}
                      for r in ROUTES if r != a["route"]]
    for p in plan_asks:
        route = ("goal", "plan")[int(digest(p["text"]), 16) % 2]
        items.append({"id": f"c_{digest(p['text'], p['candidate'])}", "from": p.get("from", ""), "words": p["text"],
                      "route": route, "plan": p["candidate"], "split": p["split"]})
    return items


def answers_to_rows(items: dict[str, dict[str, Any]], answers: list[dict[str, Any]], asked_rules: list[str]):
    """Ask and rule rows where two readers agree on the task and effects; rules only where they agree."""
    by_item: dict[str, dict[str, dict[str, Any]]] = {}
    for a in answers:
        if "dropped" not in a:
            by_item.setdefault(a["id"], {})[a["reader"]] = a
    asks, rules, review = [], [], []
    for item_id, by_reader in by_item.items():
        item, got = items[item_id], list(by_reader.values())
        if len(got) < 2:
            review.append({**item, "answers": got})
            continue
        a, b = got[:2]
        if set(a["task"]) != set(b["task"]) or set(a["effects"]) != set(b["effects"]):
            review.append({**item, "answers": got})
            continue
        task, effects = sorted(a["task"]), sorted(a["effects"])
        ask_id = f"a_{item_id}"
        asks.append({"kind": "ask", "id": ask_id, "text": decision_chosen_text(item["words"], item["route"], item.get("plan")),
                     "task": task, "result": derive_result(item["route"], set(task), set(effects), "plan" in item),
                     "effects": effects, "route": item["route"], "route_ambiguous": False, "source": "harness",
                     "split": item["split"], "from": item["from"], "readers": [a["reader"], b["reader"]]})
        for rule in asked_rules:
            ticked = (rule in a["rules"], rule in b["rules"])
            if ticked[0] == ticked[1]:
                rules.append({"kind": "rule", "id": f"r_{ask_id}_{rule}", "ask": ask_id, "rule": rule, "relevant": ticked[0],
                              "source": "harness", "split": item["split"]})
    return asks, rules, review


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    path.chmod(0o600)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["queue", "rows"])
    parser.add_argument("private_dir", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("answers", type=Path, nargs="?")
    parser.add_argument("--plan-asks", type=Path)
    args = parser.parse_args()
    labels = args.private_dir / "labels"
    whens = {r: w for r, w in load_rules(PRACTICES).items() if r not in CONVENTION_RULE_IDS}
    if args.command == "queue":
        plan_asks = [r for r in read_jsonl(labels / "plan.jsonl") if r.get("belongs")]
        if args.plan_asks:
            gen = [json.loads(line) for line in (args.plan_asks / "asks.jsonl").read_text().splitlines() if line.strip()]
            plans = {w["name"]: {p["slug"]: p for p in w["plans"]} for w in json.loads((args.plan_asks / "workspaces.json").read_text())}
            for a in (g for g in gen if not g.get("dropped") and g.get("belongs")):
                p = plans[a["workspace"]][a["belongs"]]
                plan_asks.append({"text": a["text"], "candidate": f"{p['slug']}: {p['title']}: {str(p['paragraph'])[:300]}", "split": "train"})
        items = queue_items(read_jsonl(labels / "ask.jsonl"), plan_asks, SIZES)
        args.queue.write_text(json.dumps({"rules": [{"id": r, "when": w} for r, w in sorted(whens.items())], "items": items}, indent=1))
        print(f"{len(items)} items -> {args.queue}")
        return
    items = {i["id"]: i for i in json.loads(args.queue.read_text())["items"]}
    asks, rules, review = answers_to_rows(items, read_jsonl(args.answers), sorted(whens))
    write_jsonl(labels / "chosen_ask.jsonl", asks)
    write_jsonl(labels / "chosen_rule.jsonl", rules)
    write_jsonl(args.private_dir / "queue" / "chosen_review.jsonl", review)
    print(f"{len(asks)} gold Asks, {len(rules)} rule rows, {len(review)} to review")


if __name__ == "__main__":
    main()
