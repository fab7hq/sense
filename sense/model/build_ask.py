"""The `ask` adapter's rows for `sense.model.build` (spec/data.md §3): the written cases and the owner's Asks for the
heads, the written cases' rule labels, and the plan Asks with the plans their workspace had.

The owner's Asks carry the route or plan the person chose as fields, never in their text. Rows a local model wrote
are left out. The owner's rule labels are an evaluation set and are never read here.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sense.core import fixtures, paths
from sense.core.jsonl import read_jsonl
from sense.ask.rules import CONVENTION_RULE_IDS, PRACTICES, rule_documents, taught_rule_documents
from sense.ask.teach import teacher_rules
from sense.model.build import sha

CHOSEN = re.compile(r"^Chosen route: (?P<route>\w+)\.\s*(?:Chosen plan: (?P<plan>.*?)\.\s+)?")
TEACHER_ROUNDS = ("r4", "r5", "r6")       # the readings made against the current packs


def strip_chosen(text: str) -> tuple[str, str | None, str | None]:
    """The words the person typed, and the route and plan they chose, from a "Chosen route: X. Chosen plan: Y." line."""
    m = CHOSEN.match(text)
    if not m:
        return text, None, None
    plan = m.group("plan")
    return text[m.end():].strip(), m.group("route"), plan.split(":")[0].strip() if plan else None


def readings() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Each Ask's readings per teacher against the current packs, oldest first."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for name in ("codex", "agy"):
        for rnd in TEACHER_ROUNDS:
            path = paths.ASK_TEACH / "readings" / f"{name}.{rnd}.jsonl"
            for r in read_jsonl(path) if path.exists() else []:
                out[r["ask"]][name].append(r)
    return {a: {t: sorted(rs, key=lambda r: r["at"]) for t, rs in per.items()} for a, per in out.items()}


def latest(reads: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {t: rs[-1] for t, rs in reads.items() if rs}


def rule_reading(reads: dict[str, list[dict[str, Any]]], rule: str, current: dict[str, str] | None,
                 given: dict[str, dict[str, dict[str, str]]]) -> tuple[str, dict[str, bool]]:
    """Where an Ask's rule label comes from: the latest rule set that gave each teacher the rule in its current words,
    or, for a carried negative, the latest that gave it at all; and what each teacher said there. Whether the label
    may be kept at all is the teacher gold's to decide (`teacher_gold.all_readings`)."""
    now = (current or {}).get("when"), (current or {}).get("text")
    sets, ticks = [], {}
    for teacher, rs in reads.items():
        gave = [r for r in rs if rule in given.get(r.get("rule_set", ""), {})]
        fresh = [r for r in gave if (given[r["rule_set"]][rule].get("when"), given[r["rule_set"]][rule].get("text")) == now]
        r = (fresh or gave or [None])[-1]
        if r is not None:
            sets.append((r["at"], r["rule_set"]))
            ticks[teacher] = rule in r.get("rules", [])
    return (max(sets)[1] if sets else "unread"), ticks


def judged() -> dict[tuple[str, str], str]:
    """The latest judgement of each (Ask, item), named by its line's digest."""
    path = paths.ASK_TEACH / "judged.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if line.strip():
            import json
            j = json.loads(line)
            out[(j["ask"], j["item"])] = sha(line)
    return out


def rule_sets() -> dict[str, dict[str, dict[str, str]]]:
    """The rules each reading was given, by its rule set's digest."""
    import json
    folder = paths.ASK_TEACH / "rule-sets"
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")} if folder.exists() else {}


def teachers_of(reads: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(r["teacher"] for r in reads.values())


def heads_ok(r: dict[str, Any]) -> bool:
    """The labelling convention's invariants: effects hold read; an implementation writes and executes."""
    return "read" in r["effects"] and ("implement" not in r["task"] or {"write", "execute"} <= set(r["effects"]))


def ask_rows(drop: Counter) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Path]]:
    L, D = paths.ASK_LABELS, fixtures.DATA / "ask"
    inputs = {"case_ask": L / "case_ask.jsonl", "case_rule": L / "case_rule.jsonl", "teacher_chosen_ask": L / "teacher_chosen_ask.jsonl",
              "chosen_ask": L / "chosen_ask.jsonl", "owner_asks": L / "ask.jsonl", "teacher_plan": L / "teacher_plan.jsonl",
              "plan": L / "plan.jsonl", "owner_gold": L / "owner_ask.jsonl", "cases": D / "cases.jsonl", "workspaces": D / "workspaces.jsonl", "plan_asks": D / "plan_asks.jsonl",
              "judged": paths.ASK_TEACH / "judged.jsonl"}
    docs = rule_documents(PRACTICES) | taught_rule_documents()
    now = {d: teacher_rules(domain=d) for d in {doc["pack"] for doc in docs.values()}}
    given = rule_sets()
    cases = {c["id"]: c for c in read_jsonl(inputs["cases"])}
    reads, judgements = readings(), judged()
    label_fixture = fixtures.fixture_digest("ask", "label")
    out: dict[str, list[dict[str, Any]]] = {"heads": [], "rules": [], "plan": []}

    def labelled(ask: str, items: list[str]) -> list[str]:
        by = teachers_of(latest(reads.get(ask, {}))) or ["teachers"]
        js = [f"judged:{judgements[(ask, i)]}" for i in items if (ask, i) in judgements]
        return by + js

    case_split: dict[str, tuple[str, str]] = {}
    for r in read_jsonl(inputs["case_ask"]):
        c = cases.get(r["id"])
        if c is None:
            drop["heads: written Ask with no call"] += 1
            continue
        if not heads_ok(r):
            drop["heads: breaks the labelling convention"] += 1
            continue
        case_split[r["id"]] = (c["call"], r["split"])
        out["heads"].append({
            "id": sha(f"heads\n{r['id']}"), "job": "ask/heads", "unit": c["call"], "split": r["split"], "text": r["text"], "source": "written",
            "writer": c["written_by"], "labelled_by": labelled(r["id"], ["route", "task", "effects"]), "raw": c["call"],
            "fixture": latest(reads.get(r["id"], {})).get("codex", {}).get("fixture") or f"legacy:{label_fixture}", "task": sorted(r["task"]),
            "effects": sorted(r["effects"]), "route": r["route"], "route_ambiguous": bool(r["route_ambiguous"]), "chosen_route": None,
            "chosen_plan": None, "pack": c["domain"], "ask": r["id"]})

    owner_asks = {a["id"]: a for a in read_jsonl(inputs["owner_asks"])}
    owner_ids = set(owner_asks)
    source_of = {a["id"]: a.get("from") or "" for a in read_jsonl(inputs["chosen_ask"])}
    request_split: dict[str, str] = {}
    for r in read_jsonl(inputs["teacher_chosen_ask"]):
        origin = source_of.get(r["id"], "")
        if not (origin in owner_ids or origin.startswith(("claude:", "codex:", "agy:", "ask_"))):
            drop["heads: written by a local model"] += 1
            continue
        if not heads_ok(r):
            drop["heads: breaks the labelling convention"] += 1
            continue
        words, route, plan = strip_chosen(r["text"])
        request_split.setdefault(origin, owner_asks[origin]["split"] if origin in owner_asks else r["split"])
        out["heads"].append({
            "id": sha(f"heads\n{r['id']}"), "job": "ask/heads", "unit": origin, "split": request_split[origin], "text": words, "source": "owner",
            "writer": "owner", "labelled_by": labelled(r["id"], ["route", "task", "effects"]), "raw": origin,
            "fixture": f"legacy:{label_fixture}", "task": sorted(r["task"]), "effects": sorted(r["effects"]), "route": r["route"],
            "route_ambiguous": bool(r["route_ambiguous"]), "chosen_route": route, "chosen_plan": plan, "pack": "owner", "ask": r["id"]})

    # The owner's Asks as typed, relabelled by the teachers: no chosen route, so the route head reads their words.
    gold_owner = L / "owner_ask.jsonl"
    for r in read_jsonl(gold_owner) if gold_owner.exists() else []:
        if not heads_ok(r):
            drop["heads: breaks the labelling convention"] += 1
            continue
        split = request_split.setdefault(r["id"], r["split"])
        out["heads"].append({
            "id": sha(f"heads\n{r['id']}"), "job": "ask/heads", "unit": r["id"], "split": split, "text": r["text"], "source": "owner",
            "writer": "owner", "labelled_by": labelled(r["id"], ["route", "task", "effects"]), "raw": r["id"],
            "fixture": f"legacy:{label_fixture}", "task": sorted(r["task"]), "effects": sorted(r["effects"]), "route": r["route"],
            "route_ambiguous": bool(r["route_ambiguous"]), "chosen_route": None, "chosen_plan": None, "pack": "owner", "ask": r["id"]})

    text_of = {r["id"]: r["text"] for r in read_jsonl(inputs["case_ask"])}
    for r in read_jsonl(inputs["case_rule"]):
        rule = r["rule"]
        if rule in CONVENTION_RULE_IDS:
            drop["rules: convention rule"] += 1
            continue
        if rule not in docs:
            drop["rules: rule no longer in a pack"] += 1
            continue
        if r["ask"] not in case_split:
            drop["rules: its Ask is not a training Ask"] += 1
            continue
        unit, split = case_split[r["ask"]]
        both = latest(reads.get(r["ask"], {}))
        pack = docs[rule]["pack"]
        rule_set, ticks = rule_reading(reads.get(r["ask"], {}), rule, now.get(cases[r["ask"]]["domain"], {}).get(rule), given)
        if not ticks:
            drop["rules: no reading gave the rule"] += 1
            continue
        if len(ticks) == 2 and len(set(ticks.values())) == 1:
            decided = "unanimous"
        else:
            decided = f"judged:{judgements.get((r['ask'], f'rule:{rule}'), 'harness')}"
        out["rules"].append({
            "id": sha(f"rules\n{r['ask']}\n{rule}"), "job": "ask/rules", "unit": unit, "split": split, "text": text_of[r["ask"]], "source": "written",
            "writer": cases[r["ask"]]["written_by"], "labelled_by": teachers_of(both) or ["teachers"], "raw": unit,
            "fixture": f"legacy:{label_fixture}", "ask": r["ask"], "rule": rule, "relevant": bool(r["relevant"]), "decided_by": decided,
            "pack": pack, "rule_set": rule_set})

    # The owner's Asks' rules, as the teachers read them and the judge settled: each in its Ask's split.
    owner_now = teacher_rules()
    owner_rule = L / "owner_rule.jsonl"
    owner_text = {r["id"]: r["text"] for r in read_jsonl(gold_owner)} if gold_owner.exists() else {}
    for r in read_jsonl(owner_rule) if owner_rule.exists() else []:
        rule = r["rule"]
        if rule in CONVENTION_RULE_IDS or rule not in docs:
            drop["rules: convention rule" if rule in CONVENTION_RULE_IDS else "rules: rule no longer in a pack"] += 1
            continue
        if r["ask"] not in request_split or r["ask"] not in owner_text:
            drop["rules: its Ask is not a training Ask"] += 1
            continue
        rule_set, ticks = rule_reading(reads.get(r["ask"], {}), rule, owner_now.get(rule), given)
        if not ticks:
            drop["rules: no reading gave the rule"] += 1
            continue
        decided = "unanimous" if len(ticks) == 2 and len(set(ticks.values())) == 1 else f"judged:{judgements.get((r['ask'], f'rule:{rule}'), 'harness')}"
        out["rules"].append({
            "id": sha(f"rules\n{r['ask']}\n{rule}"), "job": "ask/rules", "unit": r["ask"], "split": request_split[r["ask"]],
            "text": owner_text[r["ask"]], "source": "owner", "writer": "owner", "labelled_by": teachers_of(latest(reads.get(r["ask"], {}))) or ["teachers"],
            "raw": r["ask"], "fixture": f"legacy:{label_fixture}", "ask": r["ask"], "rule": rule, "relevant": bool(r["relevant"]),
            "decided_by": decided, "pack": docs[rule]["pack"], "rule_set": rule_set})

    workspaces = {w["id"]: w for w in read_jsonl(inputs["workspaces"])}
    plan_writer = {a["id"]: a for a in read_jsonl(inputs["plan_asks"])}
    plan_fixture = fixtures.fixture_digest("ask", "label_plan")
    for name, source in (("teacher_plan", "written"), ("plan", "owner")):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in read_jsonl(inputs[name]):
            groups[r["ask"]].append(r)
        for ask, rs in groups.items():
            first = rs[0]
            belongs = [x["plan"] for x in rs if x["belongs"]]
            unit = first.get("workspace") or first.get("from") or ask
            writer = plan_writer.get(ask, {}).get("written_by") if source == "written" else "owner"
            if source == "written" and not writer:
                drop["plan: written Ask with no writer"] += 1
                continue
            out["plan"].append({
                "id": sha(f"plan\n{ask}"), "job": "ask/plan", "unit": unit, "split": first["split"], "text": first["text"], "source": source,
                "writer": writer, "labelled_by": ["teachers"] if source == "written" else ["harness"], "raw": unit,
                "fixture": f"legacy:{plan_fixture}", "ask": ask, "workspace": unit,
                "candidates": [{"slug": x["plan"].split("/")[-1], "project": x["plan"].split("/")[0] if "/" in x["plan"] else None,
                                "path": f"plans/{x['plan']}/plan.md", "text": x["candidate"]} for x in rs],
                "plan": belongs[0] if belongs else None, "case": first.get("case") or ("continues" if belongs else "unrelated")})

    # A text trains one job and is held out in another: the held-out row goes (leakage across jobs).
    trained = {r["text"] for job in ("heads", "plan") for r in out[job] if r["split"] == "train"}
    for job in ("heads", "plan"):
        keep = [r for r in out[job] if r["split"] == "train" or r["text"] not in trained]
        drop[f"{job}: held-out text trained in another job"] += len(out[job]) - len(keep)
        out[job] = keep
    return out, inputs


def ask_extra(job: str, r: dict[str, Any]) -> list[str]:
    out = []
    if job == "heads":
        if CHOSEN.match(r["text"]):
            out.append("the chosen route is in the text")
        if not heads_ok(r):
            out.append("breaks the labelling convention")
    if r.get("writer") and re.search(r"qwen|granite|llama|ollama", r["writer"], re.I) and r["source"] in ("written", "owner"):
        out.append("a local model wrote it")
    return out
