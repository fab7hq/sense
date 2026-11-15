"""Reports a sense-xs bundle (spec/sense-xs.md §9): each adapter read as Weft reads it, with the manifest's calibration,
on held-out rows, beside an earlier bundle read on the same rows. The suites and named behaviours are cases.md's:
S1–S3 for `state`; S4–S6 for `ask`, with each pack's within-pack MAP, the owner's chosen Asks, the held-out taught
packs and the counts replay. Aggregates are recorded, never barred; a named behaviour holds or does not.

    python -m sense.model.report <bundle> --state-labels <labels> --ask-labels <labels> --out <report.json>
        [--reference <an earlier bundle>] [--owner-rules <teacher_chosen_rule.jsonl>]
        [--taught-asks <asks.jsonl> --taught-readings <dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from sense.core.encoder import ask_tokenizer
from sense.core.jsonl import read_jsonl
from sense.model.state import sigmoid, softmax
from sense.model.state_cases import held_out, latency_ms, rate, state_report
from sense.ask.asks import PLAN_FILES
from sense.ask.rules import CONVENTION_RULE_IDS, PRACTICES, convention_rules, rule_documents, taught_rule_documents
from sense.model.bundle import XsBundle
from sense.model.rows import ask_rows, document_rows, memory_term
from sense.model.train import TEST_SAMPLE, AskData, average_precision

NONE_KINDS = ("new_plan", "shares_words", "unrelated")
NAMED_KINDS = ("names_plan", "continues")
# Two or more list items, on their own lines or numbered inline: an Ask that lists items to implement (S4.a).
LIST_ITEM = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s|(?:^|\s)\(?\d+[.)]\s")
# The owner's chosen Asks repeat one request under each route the sheet offered; a request is its words without them.
VARIANT = re.compile(r"^(Chosen route: \w+\. )?(Chosen plan: .*?\. )?")
LATENCY_TEXT = "Add a retry to the order client so a dropped connection does not lose a fill, and test it against the sandbox."


class AskReader:
    """A bundle's `ask` adapter, read as Weft reads it."""

    def __init__(self, bundle: XsBundle, docs: dict[str, dict[str, str]]) -> None:
        self.bundle, self.docs, self.heads = bundle, docs, bundle.heads["ask"]
        self.name = f"sense-xs {bundle.manifest['version']} ({next(a['sha256'] for a in bundle.manifest['adapters'] if a['name'] == 'ask')[:8]})"
        self.rule_sure, self.temperature = self.heads["rule_relevance"]["sure"], self.heads["rule_relevance"]["temperature"]
        self.memory = self.heads["rule_relevance"].get("memory")

    def read(self, text: str) -> dict[str, Any]:
        out = self.bundle.ask(text)
        spec = self.heads["ask_route"]
        p = softmax(self.bundle.ask_logits(text)["ask_route"].astype(np.float64) / spec["temperature"])
        return {**out, "route_p": dict(zip(spec["classes"], p.tolist()))}

    def rule_logits(self, text: str, rules: list[str]) -> np.ndarray:
        return self.bundle.document_logits("rule_relevance", text, [self.docs[r]["text"] for r in rules])

    def rules(self, text: str, rules: list[str]) -> np.ndarray:
        return sigmoid(self.rule_logits(text, rules) / self.temperature)

    def plan(self, text: str, candidates: list[str]) -> tuple[np.ndarray, int | None]:
        return self.bundle.plan_pick(text, candidates)


def pick(p: np.ndarray, sure: float, margin: float) -> int | None:
    order = np.argsort(-p)
    lead = p[order[0]] - (p[order[1]] if len(p) > 1 else 0.0)
    return int(order[0]) if p[order[0]] >= sure and lead >= margin else None


def mean_and_error(xs: list[float]) -> dict[str, float | int | None]:
    """The mean and its standard error, so two scores can be read against their spread."""
    if not xs:
        return {"mean": None, "error": None, "n": 0}
    return {"mean": round(float(np.mean(xs)), 4), "error": round(float(np.std(xs) / math.sqrt(len(xs))), 4), "n": len(xs)}


# S4 and S5.a: the heads.


def route_suite(reads: dict[str, dict[str, Any]], asks: list[dict[str, Any]]) -> dict[str, Any]:
    """S4: route accuracy per line (written cases, the owner's chosen Asks), and S4.a."""
    lines: dict[str, Any] = {}
    for line in sorted({a["line"] for a in asks}):
        rs = [a for a in asks if a["line"] == line]
        answer = {a["id"]: reads[a["id"]]["ask_route"] for a in rs}
        clear, unclear = [a for a in rs if not a["route_ambiguous"]], [a for a in rs if a["route_ambiguous"]]
        lines[line] = {
            "asks": len(rs),
            "accuracy": rate(sum(answer[a["id"]] == a["route"] for a in clear), len(clear)),
            "ambiguous_right": rate(sum(answer[a["id"]] in (a["route"], "unsure") for a in unclear), len(unclear)),
            "unsure_rate": rate(sum(answer[a["id"]] == "unsure" for a in rs), len(rs)),
            "confusion": dict(sorted(Counter(f"{a['route']}->{answer[a['id']]}" for a in rs if answer[a["id"]] != a["route"]).items())),
        }
    listed = [a for a in asks if "implement" in a["task"] and len(LIST_ITEM.findall(a["text"])) >= 2]
    above = [reads[a["id"]]["route_p"]["goal"] > reads[a["id"]]["route_p"]["direct"] for a in listed]
    return {"lines": lines, "named": {"S4.a": {"holds": all(above) if above else None, "asks": len(listed),
                                               "goal_above_direct": rate(sum(above), len(above))}}}


def convention_scores(reads: dict[str, dict[str, Any]], asks: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Each convention rule as code derives it from the heads' task and effects, against the gold labels' own."""
    out = {}
    for rule in sorted(CONVENTION_RULE_IDS):
        tp = fp = fn = 0
        for a in asks:
            said = rule in convention_rules(reads[a["id"]]["ask_task"], reads[a["id"]]["ask_effects"])
            true = rule in convention_rules(a["task"], a["effects"])
            tp, fp, fn = tp + (said and true), fp + (said and not true), fn + (true and not said)
        out[rule] = {"f1": rate(2 * tp, 2 * tp + fp + fn), "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn), "on": tp + fn}
    return out


def heads_scores(reads: dict[str, dict[str, Any]], asks: list[dict[str, Any]]) -> dict[str, float | None]:
    """Task and effects micro F1 at the manifest's thresholds."""
    out = {}
    for head in ("ask_task", "ask_effects"):
        tp = sum(len(set(reads[a["id"]][head]) & set(a[head.removeprefix("ask_")])) for a in asks)
        said = sum(len(reads[a["id"]][head]) for a in asks)
        true = sum(len(a[head.removeprefix("ask_")]) for a in asks)
        out[f"{head}_f1"] = rate(2 * tp, said + true)
    return out


# S5: the rules.


def rule_suite(reader: Any, data: AskData, sample: list[dict[str, Any]]) -> dict[str, Any]:
    """Each written test Ask over its own pack's rules: within-pack MAP per pack, precision and recall per rule at the
    sure cut, and Jaccard per Ask."""
    ap, jaccard = defaultdict(list), defaultdict(list)
    per_rule: dict[str, Counter] = defaultdict(Counter)
    for a in sample:
        pack = data.domain[a["id"]]
        group = [(r, y) for r, y in data.rules["test"][a["id"]] if data.docs[r]["pack"] == pack]
        p = reader.rules(a["text"], [r for r, _ in group])
        ap[pack].append(average_precision([y for _, y in group], p))
        said, true = {r for (r, _), pr in zip(group, p) if pr >= reader.rule_sure}, {r for r, y in group if y}
        jaccard[pack].append(len(said & true) / len(said | true) if said | true else 1.0)
        for r, _ in group:
            per_rule[r]["tp"] += r in said and r in true
            per_rule[r]["fp"] += r in said and r not in true
            per_rule[r]["fn"] += r in true and r not in said
    return {
        "within_pack_map": {pack: mean_and_error(v) for pack, v in sorted(ap.items())},
        "jaccard": {pack: round(float(np.mean(v)), 4) for pack, v in sorted(jaccard.items())},
        "per_rule": {r: {"precision": rate(c["tp"], c["tp"] + c["fp"]), "recall": rate(c["tp"], c["tp"] + c["fn"])}
                     for r, c in sorted(per_rule.items())},
    }


def owner_groups(asks: list[dict[str, Any]], rows: list[dict[str, Any]], docs: dict[str, dict[str, str]]) -> list[tuple[dict[str, Any], str, list[tuple[str, bool]]]]:
    """Each owner Ask's rules, one group per pack that holds a rule applying to it."""
    gold: dict[str, dict[str, bool]] = defaultdict(dict)
    for r in rows:
        if r["rule"] in docs and r["rule"] not in CONVENTION_RULE_IDS:
            gold[r["ask"]][r["rule"]] = bool(r["relevant"])
    out = []
    for a in asks:
        by_pack: dict[str, list[tuple[str, bool]]] = defaultdict(list)
        for rule, y in sorted(gold.get(a["id"], {}).items()):
            by_pack[docs[rule]["pack"]].append((rule, y))
        out += [(a, pack, g) for pack, g in sorted(by_pack.items()) if any(y for _, y in g)]
    return out


def owner_rule_suite(reader: Any, groups: list[tuple[dict[str, Any], str, list[tuple[str, bool]]]]) -> dict[str, Any]:
    """The owner's chosen test Asks: no rule row of theirs was trained on."""
    ap = defaultdict(list)
    for a, pack, g in groups:
        ap[pack].append(average_precision([y for _, y in g], reader.rules(a["text"], [r for r, _ in g])))
    return {pack: mean_and_error(v) for pack, v in sorted(ap.items())}


def replay(reader: AskReader, groups: list[tuple[str, str, list[tuple[str, bool]]]]) -> dict[str, Any]:
    """Each group scored in order with the counts of the ones before it: a rule is offered each time its pack is
    scored, and kept where it applied. Within-pack MAP per pack without and with the counts, overall and on the
    later half, where the counts have something to say."""
    w, a0 = reader.memory["w"], reader.memory["a"]
    offered, kept = Counter(), Counter()
    rows: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for i, (text, pack, g) in enumerate(groups):
        rules, y = [r for r, _ in g], [v for _, v in g]
        z = reader.rule_logits(text, rules) / reader.temperature
        m = np.array([memory_term(kept[r], offered[r], a0) for r in rules])
        rows[pack].append((i, average_precision(y, z), average_precision(y, z + w * m)))
        offered.update(rules)
        kept.update(r for r, v in g if v)
    half = len(groups) // 2
    return {pack: {"without_counts": mean_and_error([b for _, b, _ in v]), "with_counts": mean_and_error([c for _, _, c in v]),
                   "later_half": {"without_counts": mean_and_error([b for i, b, _ in v if i >= half]),
                                  "with_counts": mean_and_error([c for i, _, c in v if i >= half])}}
            for pack, v in sorted(rows.items())}


def owner_requests(asks: list[dict[str, Any]], groups: list[tuple[dict[str, Any], str, list[tuple[str, bool]]]]) -> list[tuple[str, str, list[tuple[str, bool]]]]:
    """One variant per request, in the order the labels hold them."""
    first: dict[str, str] = {}
    for a in asks:
        first.setdefault(VARIANT.sub("", a["text"]), a["id"])
    keep = set(first.values())
    return [(a["text"], pack, g) for a, pack, g in groups if a["id"] in keep]


def taught_groups(asks_file: Path, readings: Path) -> list[tuple[str, str, list[tuple[str, bool]]]]:
    """The taught packs' Asks in the order they were written, over their pack's rules, where both teachers agree."""
    docs = taught_rule_documents()
    domains = {d["pack"] for d in docs.values()}
    asks = sorted((a for a in read_jsonl(asks_file) if a.get("domain") in domains), key=lambda a: (a.get("at", ""), a["id"]))
    seen = {t: {r["ask"]: set(r["rules"]) for r in read_jsonl(readings / f"{t}.r3.jsonl")} for t in ("codex", "agy")}
    out = []
    for a in asks:
        if a["id"] not in seen["codex"] or a["id"] not in seen["agy"]:
            continue
        g = [(r, r in seen["codex"][a["id"]]) for r, d in sorted(docs.items()) if d["pack"] == a["domain"]
             and (r in seen["codex"][a["id"]]) == (r in seen["agy"][a["id"]])]
        if any(y for _, y in g):
            out.append((a["text"], a["domain"], g))
    return out


# S6: the plan pick.


def bm25(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    words = lambda t: re.findall(r"\w+", t.lower())
    docs = [words(d) for d in documents]
    avg = float(np.mean([len(d) for d in docs])) or 1.0
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    scores = []
    for d in docs:
        tf = Counter(d)
        scores.append(sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
                          for w in set(words(query)) if w in tf))
    return np.array(scores)


def bm25_pick(query: str, documents: list[str]) -> int | None:
    """BM25's default: the top candidate when it shares a word with the Ask and leads the runner-up."""
    s = bm25(query, documents)
    order = np.argsort(-s)
    return int(order[0]) if s[order[0]] > 0 and (len(s) == 1 or s[order[0]] > s[order[1]]) else None


def plan_cases(labels: Path) -> list[dict[str, Any]]:
    """Each test Ask with the plan list its workspace had, its case kind and where it came from."""
    cases: dict[str, dict[str, Any]] = {}
    for name in PLAN_FILES:
        if (labels / name).exists():
            for r in read_jsonl(labels / name):
                if r.get("split") == "test":
                    c = cases.setdefault(r["ask"], {"text": r["text"], "case": r.get("case"), "source": name, "candidates": [], "belongs": []})
                    c["candidates"].append(r["candidate"])
                    c["belongs"].append(bool(r["belongs"]))
    return list(cases.values())


def outcome(chosen: int | None, case: dict[str, Any]) -> str:
    expected = case["belongs"].index(True) if case["case"] in NAMED_KINDS and True in case["belongs"] else None
    if chosen == expected:
        return "right"
    return "none" if chosen is None else "wrong"


def plan_suite(reader: Any, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """S6: how often the default is right, wrong or missing, per case kind and per number of plans; S6.a, S6.b."""
    picks = [reader.plan(c["text"], c["candidates"])[1] for c in cases]
    rows = [{"case": c["case"], "plans": len(c["candidates"]), "source": c["source"], "outcome": outcome(p, c), "pick": p,
             "bm25": outcome(bm25_pick(c["text"], c["candidates"]), c)} for c, p in zip(cases, picks)]
    by = lambda key: {k: dict(Counter(r["outcome"] for r in rows if r[key] == k)) for k in sorted({r[key] for r in rows})}
    owner_none = [r for r in rows if r["source"] == "plan.jsonl" and r["case"] in NONE_KINDS]
    no_default = rate(sum(r["pick"] is None for r in owner_none), len(owner_none))
    named = [r for r in rows if r["case"] == "names_plan"]
    return {"by_case": by("case"), "by_plans": by("plans"), "by_source": by("source"), "named": {
        "S6.a": {"holds": (no_default or 0) > 0.5 if owner_none else None, "asks": len(owner_none), "no_default": no_default,
                 "bm25_no_default": rate(sum(r["bm25"] == "right" for r in owner_none), len(owner_none))},
        "S6.b": {"holds": all(r["outcome"] == "right" for r in named) if named else None, "asks": len(named),
                 "right": rate(sum(r["outcome"] == "right" for r in named), len(named))}}}


# The report.


def ask_latency(bundle: XsBundle, data: AskData, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Rows per call and CPU p50/p95: the heads, the largest pack's rules, and the plan head over the largest list."""
    view, tok, heads = bundle.view("ask"), bundle.tokenizer, bundle.heads["ask"]
    questions = [q for h in heads.values() if h["kind"] in ("noul", "choice") for q in h["questions"]]
    packs = Counter(d["pack"] for r, d in data.docs.items() if r not in CONVENTION_RULE_IDS and r in rule_documents(PRACTICES))
    pack = packs.most_common(1)[0][0]
    rules = [d["text"] for r, d in sorted(data.docs.items()) if d["pack"] == pack and r not in CONVENTION_RULE_IDS]
    plans = max((c["candidates"] for c in cases), key=len, default=[])
    calls = {"heads": ask_rows(tok, LATENCY_TEXT, questions),
             f"rules ({pack})": document_rows(tok, LATENCY_TEXT, heads["rule_relevance"]["question"], rules)}
    if plans:
        calls["plan (largest list)"] = document_rows(tok, LATENCY_TEXT, heads["plan"]["question"], plans)
    return {name: {"rows": len(rows), **latency_ms(view, rows)} for name, rows in calls.items()}


def state_part(bundle: XsBundle, labels: Path, reference: XsBundle | None) -> dict[str, Any]:
    from sense.model.multitask import FAMILIES, load_jobs, unseen_in_training
    tok = ask_tokenizer()
    train = load_jobs(labels, FAMILIES["all"], "train", tok)
    test, seen = unseen_in_training(load_jobs(labels, FAMILIES["all"], "test", tok), train)
    test["turn_end_rows"] = held_out(labels, "turn_end")
    out = {"bundle": state_report(bundle.view("state"), test), "test_seen_in_training": seen}
    if reference:
        out["reference"] = state_report(reference.view("state"), test)
    return out


def ask_part(bundle: XsBundle, labels: Path, reference: XsBundle | None, owner_rules: Path | None,
             taught: tuple[Path, Path] | None) -> dict[str, Any]:
    data = AskData(labels)
    readers = [AskReader(bundle, data.docs)] + ([AskReader(reference, data.docs)] if reference else [])
    sample = data.sample("test", TEST_SAMPLE)
    owner = [a for a in data.asks["test"] if a.get("source") == "owner"]
    asks = [{**a, "line": "written cases"} for a in sample] + [{**a, "line": "owner"} for a in owner]
    groups = owner_groups(owner, read_jsonl(owner_rules), data.docs) if owner_rules else []
    cases = plan_cases(labels)
    out: dict[str, Any] = {"asks": {"written_test_sample": len(sample), "owner_test": len(owner), "plan_test": len(cases)}}
    conventions = {}
    for reader in readers:
        reads = {a["id"]: reader.read(a["text"]) for a in asks}
        conventions[reader.name] = convention_scores(reads, asks)
        out[reader.name] = {
            "S4_route": route_suite(reads, asks),
            "heads": {line: heads_scores(reads, [a for a in asks if a["line"] == line]) for line in ("written cases", "owner")},
            "S5_rules": rule_suite(reader, data, sample),
            "S5_owner_rules": owner_rule_suite(reader, groups) if groups else None,
            "S5a_convention": conventions[reader.name],
            "S6_plan": plan_suite(reader, cases),
        }
        print(json.dumps({reader.name: "read"}), flush=True)
    if reference:
        ours, theirs = conventions[readers[0].name], conventions[readers[1].name]
        out["S5.a"] = {"holds": all((ours[r]["f1"] or 0) >= (theirs[r]["f1"] or 0) for r in ours), "against": readers[1].name}
    xs = readers[0]
    if groups:
        out["counts_replay_owner"] = replay(xs, owner_requests(data.asks["train"] + data.asks["calibration"] + owner,
                                                                owner_groups(data.asks["train"] + data.asks["calibration"] + owner,
                                                                             read_jsonl(owner_rules), data.docs)))
    if taught:
        out["taught_packs"] = replay(xs, taught_groups(*taught))
    out["cpu_latency_ms"] = ask_latency(bundle, data, cases)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--state-labels", type=Path, required=True)
    parser.add_argument("--ask-labels", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="An earlier bundle, read on the same rows")
    parser.add_argument("--owner-rules", type=Path)
    parser.add_argument("--taught-asks", type=Path)
    parser.add_argument("--taught-readings", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle = XsBundle(args.bundle_dir)
    reference = XsBundle(args.reference) if args.reference else None
    taught = (args.taught_asks, args.taught_readings) if args.taught_asks and args.taught_readings else None
    report = {"version": bundle.manifest["version"],
              "state": state_part(bundle, args.state_labels, reference),
              "ask": ask_part(bundle, args.ask_labels, reference, args.owner_rules, taught)}
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"report: {args.out}")


if __name__ == "__main__":
    main()
