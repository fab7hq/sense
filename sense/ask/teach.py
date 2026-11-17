"""The Ask's teachers: frontier models through their own harnesses, on the person's subscription, write Asks and
label them (the owner, 2026-11-12). Codex runs `gpt-6.1-terra`, Antigravity `gemini-4-hydrogen-medium`.

What is sent is Sense's input: the instructions in `data/ask/` and the written Asks in `data/ask/asks.jsonl`.
What comes back stays private: each teacher's labels in `.trained-data/ask/teach/readings/`, and every call in
`calls.jsonl`, which holds each teacher to its cap. The practices are fab7's packs, read in place; the rules the
convention decides are not asked about.

    python -m sense.ask.teach pack --teacher codex --domain mobile-apps [--n 12]     a rule pack for a new domain
    python -m sense.ask.teach write --teacher codex --domain machine-learning --focus 0 [--n 10]
    python -m sense.ask.teach label --teacher agy [--batch 10]
    python -m sense.ask.teach agreement
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sense.core import fixtures
from sense.core.jsonl import read_jsonl
from sense.core.paths import ASK_TEACH
from sense.ask.asks import ASK_HEADS
from sense.ask.rules import CONVENTION_RULE_IDS, PRACTICES, TAUGHT_PACKS

INPUTS = Path(__file__).resolve().parents[2] / "data" / "ask"
PRIVATE = ASK_TEACH
TEACHERS = {"codex": "gpt-6.1-terra", "agy": "gemini-4-hydrogen-medium"}
# Calls each teacher may make per round, as the owner capped them: the pilot, then its relabel with sharper instructions.
# Later rounds build the full data set with no cap (the owner, 2026-11-13).
# The owner's cap per teacher and round, on all its calls or on each kind of call.
CALL_CAPS: dict[int, int | dict[str, int]] = {1: 30, 2: 20, 5: {"cases": 220, "label": 1000}, 6: 1400}
# Asks a write call is shown so it writes different ones.
AVOID = 40
TIMEOUT_S = 900


def ask_id(text: str) -> str:
    return "w_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def taught_packs(taught: Path = TAUGHT_PACKS) -> list[dict[str, Any]]:
    return list(read_jsonl(taught)) if taught.exists() else []


def teacher_rules(practices: Path = PRACTICES, domain: str | None = None, taught: Path = TAUGHT_PACKS) -> dict[str, dict[str, str]]:
    """Every rule the teachers judge for an Ask of `domain`: fab7's packs without the rules the convention decides,
    and the taught pack of that domain."""
    rules = {}
    for path in sorted(practices.glob("*.toml")):
        pack = tomllib.loads(path.read_text(encoding="utf-8"))
        for e in pack.get("entries", []):
            if e["id"] not in CONVENTION_RULE_IDS:
                rules[e["id"]] = {"label": e["label"], "when": e.get("when", ""), "text": " ".join(e["text"].split()),
                                  "pack": pack.get("domain", path.stem)}
    for pack in taught_packs(taught):
        if pack["domain"] == domain:
            rules |= {r["id"]: {"label": r["label"], "when": r["when"], "text": r["text"], "pack": domain} for r in pack["rules"]}
    return rules


def packs(practices: Path = PRACTICES, taught: Path = TAUGHT_PACKS) -> dict[str, str]:
    fab7 = {d["domain"]: " ".join(d["description"].split()) for d in
            (tomllib.loads(p.read_text(encoding="utf-8")) for p in sorted(practices.glob("*.toml")))}
    return fab7 | {p["domain"]: p["description"] for p in taught_packs(taught)}


def pack_prompt(domain: str, scope: str, n: int) -> str:
    return fixtures.prompt("ask", "write_pack", domain=domain, scope=scope, n=n)


def pack_schema(n: int) -> dict[str, Any]:
    return fixtures.schema("ask", "write_pack", n=n)


def pack_row(teacher: str, domain: str, answer: dict[str, Any]) -> dict[str, Any]:
    """The teacher's pack, each rule's id `taught.<domain>.<slug>`; a slug written twice keeps its first rule."""
    rules: dict[str, dict[str, str]] = {}
    for r in answer["rules"]:
        rid = f"taught.{domain}." + "_".join(re.findall(r"[a-z0-9]+", r["slug"].lower()))
        rules.setdefault(rid, {"id": rid, **{k: " ".join(r[k].split()) for k in ("label", "when", "text")}})
    return {"domain": domain, "description": " ".join(answer["description"].split()), "rules": list(rules.values()),
            "written_by": f"{teacher}:{TEACHERS[teacher]}", "at": now()}


def write_pack(teacher: str, domain: str, n: int) -> dict[str, Any]:
    if any(p["domain"] == domain for p in taught_packs()) or domain in packs():
        raise SystemExit(f"{domain} has a pack already")
    scope = json.loads((INPUTS / "pack_domains.json").read_text(encoding="utf-8"))[domain]
    answer, call = ask_teacher(teacher, pack_prompt(domain, scope, n), pack_schema(n), "pack", 3)
    row = {**pack_row(teacher, domain, answer), "call": call}
    append(TAUGHT_PACKS, [row])
    return row


def write_prompt(domain: str, description: str, n: int, focus: str, avoid: list[str] = ()) -> str:
    written = "\n".join(f"- {a}" for a in avoid) or "- (none yet)"
    return fixtures.prompt("ask", "write", domain=domain, description=description, n=n, focus=focus, avoid=written)


def write_schema(n: int) -> dict[str, Any]:
    return fixtures.schema("ask", "write", n=n)


def label_prompt(asks: list[str], rules: dict[str, dict[str, str]]) -> str:
    listed = "\n".join(f"- {rid}: {r['label']}. When: {r['when']} Rule: {r['text']}" for rid, r in sorted(rules.items()))
    items = "\n\n".join(f"=== {i} ===\n{a}" for i, a in enumerate(asks))
    return fixtures.prompt("ask", "label", rules=listed, asks=items)


def label_schema(n: int, rules: dict[str, dict[str, str]]) -> dict[str, Any]:
    return fixtures.schema("ask", "label", n=n, routes=ASK_HEADS["ask_route"][1], tasks=ASK_HEADS["ask_task"][1],
                           effects=ASK_HEADS["ask_effects"][1], rules=sorted(rules))


def agreement(a: dict[str, Any], b: dict[str, Any], rule_ids: list[str]) -> dict[str, Any]:
    """Where two teachers' labels of one Ask agree: route, task and effects as sets, and each rule."""
    return {"route": a["route"] == b["route"], "task": set(a["task"]) == set(b["task"]),
            "effects": set(a["effects"]) == set(b["effects"]),
            "rules": {r: (r in a["rules"]) == (r in b["rules"]) for r in rule_ids}}


def calls_made(teacher: str, round_: int = 1, kind: str | None = None) -> int:
    log = PRIVATE / "calls.jsonl"
    return sum(1 for c in read_jsonl(log) if c["teacher"] == teacher and c.get("round", 1) == round_
               and kind in (None, c.get("kind"))) if log.exists() else 0


def readings_path(teacher: str, round_: int = 1) -> Path:
    return PRIVATE / "readings" / (f"{teacher}.jsonl" if round_ == 1 else f"{teacher}.r{round_}.jsonl")


def append(path: Path, rows: list[dict[str, Any]]) -> None:
    """One write per call, so processes appending to one file side by side never interleave their lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def rule_set_digest(rules: dict[str, dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:16]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ask_teacher(teacher: str, prompt: str, schema: dict[str, Any], kind: str, round_: int = 1) -> tuple[dict[str, Any], str]:
    """One call through the teacher's harness, in an empty folder with nothing to read, its answer held to `schema`.
    Returns the answer and the call's id; the call log names the prompt's and schema's digests, and the prompt is
    kept under its digest, so every row traces back to what was asked."""
    cap, of = CALL_CAPS.get(round_), None
    if isinstance(cap, dict):
        cap, of = cap.get(kind), kind
    if cap is not None and calls_made(teacher, round_, of) >= cap:
        raise SystemExit(f"{teacher} has made its {cap} {of + ' ' if of else ''}calls of round {round_}: the owner's cap")
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "schema.json").write_text(json.dumps(schema))
        if teacher == "codex":
            cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "-m", TEACHERS[teacher],
                   "-c", 'model_reasoning_effort="medium"', "--output-schema", "schema.json", "-o", "out.json", "-"]
            run = subprocess.run(cmd, cwd=d, input=prompt, capture_output=True, text=True, timeout=TIMEOUT_S)
            answer = json.loads((d / "out.json").read_text()) if run.returncode == 0 and (d / "out.json").exists() else None
            usage = None
        else:
            cmd = ["agy", "-p", prompt, "--model", TEACHERS[teacher], "--json-schema", str(d / "schema.json"),
                   "--output-format", "json", "--disable-slash-commands", "--sandbox"]
            run = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=TIMEOUT_S)
            out = json.loads(run.stdout) if run.returncode == 0 and run.stdout.strip() else {}
            answer, usage = out.get("structured_output"), out.get("usage")
    prompt_sha, schema_sha = fixtures.digest(prompt), fixtures.digest(json.dumps(schema, sort_keys=True))
    kept = PRIVATE / "prompts" / f"{prompt_sha}.md"
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(prompt, encoding="utf-8")
    call = "c_" + fixtures.digest(f"{teacher}\n{kind}\n{prompt_sha}\n{start}")[:16]
    append(PRIVATE / "calls.jsonl", [{"call": call, "teacher": teacher, "model": TEACHERS[teacher], "kind": kind, "round": round_, "at": now(),
                                      "prompt_sha256": prompt_sha, "schema_sha256": schema_sha,
                                      "ok": answer is not None, "seconds": round(time.time() - start), "usage": usage}])
    if answer is None:
        raise SystemExit(f"{teacher} failed ({run.returncode}): {(run.stderr or '')[-400:]}")
    return answer, call


def examples_prompt(domain: str, rules: dict[str, dict[str, str]], n: int) -> str:
    listed = "\n".join(f"- {rid}: {r['label']}. When: {r['when']} Rule: {r['text']}" for rid, r in sorted(rules.items()))
    return fixtures.prompt("ask", "write_examples", domain=domain, rules=listed, n=n)


def examples_schema(rule_ids: list[str], n: int) -> dict[str, Any]:
    return fixtures.schema("ask", "write_examples", n=n, m=len(rule_ids), rules=sorted(rule_ids))


def examples_rows(teacher: str, answer: dict[str, Any]) -> list[dict[str, Any]]:
    """Each written request under its rule, as the writer meant it (applies or a near miss); a request written twice
    for one rule is kept once."""
    rows: dict[str, dict[str, Any]] = {}
    for r in answer["rules"]:
        for applies, texts in ((True, r["applies"]), (False, r["near_misses"])):
            for t in (" ".join(t.split()) for t in texts):
                if t:
                    rid = "x_" + hashlib.sha256(f"{r['rule']}\n{t}".encode()).hexdigest()[:16]
                    rows.setdefault(rid, {"id": rid, "rule": r["rule"], "text": t, "applies": applies,
                                          "written_by": f"{teacher}:{TEACHERS[teacher]}", "at": now()})
    return list(rows.values())


def write_examples(teacher: str, domain: str, n: int, chunk: int = 6) -> int:
    """Example requests for every rule of `domain` this teacher has written none for, `chunk` rules per call."""
    path = INPUTS / "rule_examples.jsonl"
    done = {r["rule"] for r in read_jsonl(path) if r["written_by"].startswith(teacher + ":")} if path.exists() else set()
    rules = {k: v for k, v in teacher_rules(domain=domain).items() if v["pack"] == domain and k not in done}
    ids = sorted(rules)
    written = 0
    for start in range(0, len(ids), chunk):
        part = {k: rules[k] for k in ids[start : start + chunk]}
        answer, call = ask_teacher(teacher, examples_prompt(domain, part, n), examples_schema(list(part), n), "examples", 3)
        rows = [{**r, "call": call} for r in examples_rows(teacher, answer)]
        append(path, rows)
        written += len(rows)
    return written


CASES = INPUTS / "cases.jsonl"
CASE_ROUND = 5


def cases_prompt(domain: str, rule_id: str, rules: dict[str, dict[str, str]], n: int, avoid: list[str] = ()) -> str:
    r = rules[rule_id]
    siblings = "\n".join(f"- {k}: {v['label']}. When: {v['when']}" for k, v in sorted(rules.items()) if k != rule_id and v["pack"] == domain)
    world = json.loads((INPUTS / "worlds.json").read_text(encoding="utf-8"))[domain]
    return fixtures.prompt("ask", "write_cases", 
        domain=domain, world=world, rule_id=rule_id, label=r["label"], when=r["when"], text=r["text"], siblings=siblings or "- (none)",
        n=n, avoid="\n".join(f"- {a}" for a in avoid) or "- (none yet)")


def cases_schema(n: int) -> dict[str, Any]:
    return fixtures.schema("ask", "write_cases", n=n)


def cases_rows(teacher: str, domain: str, rule: str, call: str, answer: dict[str, Any]) -> list[dict[str, Any]]:
    """One call's requests for `rule`, each with what its writer meant: a use case of the rule, or a near miss."""
    rows: dict[str, dict[str, Any]] = {}
    for intent, texts in (("applies", answer["applies"]), ("near_miss", answer["near_misses"])):
        for t in (" ".join(t.split()) for t in texts):
            if t:
                rows.setdefault(ask_id(t), {"id": ask_id(t), "text": t, "domain": domain, "rule": rule, "intent": intent, "call": call,
                                            "written_by": f"{teacher}:{TEACHERS[teacher]}", "at": now()})
    return list(rows.values())


def write_cases(teacher: str, domain: str, calls: int, n: int = 10, path: Path = CASES, only: set[str] | None = None, round_: int = CASE_ROUND) -> int:
    """Until this teacher has made `calls` calls for every rule of `domain`'s pack, one call per rule at a time, so every
    rule gets the same number of use cases and near misses. A request already written is kept once."""
    rules = {k: v for k, v in teacher_rules(domain=domain).items() if v["pack"] == domain}
    written = 0
    for rule in sorted(r for r in rules if only is None or r in only):
        while True:
            have = list(read_jsonl(path)) if path.exists() else []
            if len({r["call"] for r in have if r["rule"] == rule and r["written_by"].startswith(teacher + ":")}) >= calls:
                break
            avoid = [r["text"] for r in have if r["rule"] == rule][-AVOID:]
            answer, call = ask_teacher(teacher, cases_prompt(domain, rule, rules, n, avoid), cases_schema(n), "cases", round_)
            seen = {r["id"] for r in have}
            rows = [r for r in cases_rows(teacher, domain, rule, call, answer) if r["id"] not in seen]
            append(path, rows)
            written += len(rows)
    return written


# Each kind of route a written request is for, worded from the labelling convention (data/ask/label.md).
ROUTE_KINDS = {
    "plan": "Bounded work with effects that should be planned and approved before it is built, where the person does not ask "
            "to start at once: a feature, a migration, a redesign, a new pipeline. It asks for the work, not only for a document.",
    "review": "A review of existing work without changing it: a pull request, a diff, a module, a config, a design, or an "
              "experiment's results.",
    "goal": "A continuing objective with an end condition the agent works toward over many steps: until the suite passes, "
            "through its done-criteria, keep going until a number is reached, or implement a named plan.",
    "goal_list": "A request that lists two or more separate items to implement in one go, as a numbered or bulleted list or "
                 "several items in one sentence, so the agent carries them through as one objective.",
}


def write_routes(teacher: str, domain: str, kind: str, calls: int, n: int = 10, path: Path = CASES, round_: int = 6) -> int:
    """Requests of one route kind in `domain`, until this teacher has made `calls` calls for it; they join the written
    cases under the rule `route:<kind>`, so their split follows their call as every case's does."""
    world = json.loads((INPUTS / "worlds.json").read_text(encoding="utf-8"))[domain]
    key = f"route:{kind}"
    written = 0
    while True:
        have = list(read_jsonl(path)) if path.exists() else []
        if len({r["call"] for r in have if r["rule"] == key and r["domain"] == domain and r["written_by"].startswith(teacher + ":")}) >= calls:
            return written
        avoid = "\n".join([f"- {r['text']}" for r in have if r["rule"] == key and r["domain"] == domain][-AVOID:]) or "- (none yet)"
        prompt = fixtures.prompt("ask", "write_routes", domain=domain, world=world, n=n, meaning=ROUTE_KINDS[kind], avoid=avoid)
        answer, call = ask_teacher(teacher, prompt, write_schema(n), "routes", round_)
        seen = {r["id"] for r in have}
        rows = [{"id": ask_id(t), "text": t, "domain": domain, "rule": key, "intent": "route", "call": call,
                 "written_by": f"{teacher}:{TEACHERS[teacher]}", "at": now()}
                for t in (" ".join(x.split()) for x in answer["requests"]) if t and ask_id(t) not in seen]
        append(path, rows)
        written += len(rows)


def write(teacher: str, domain: str, focus_index: int, n: int, round_: int = 1) -> list[dict[str, Any]]:
    focus = json.loads((INPUTS / "focus.json").read_text(encoding="utf-8"))[focus_index]
    written = list(read_jsonl(INPUTS / "asks.jsonl")) if (INPUTS / "asks.jsonl").exists() else []
    avoid = [r["text"] for r in written if r["domain"] == domain and r["focus"] == focus_index][-AVOID:]
    answer, call = ask_teacher(teacher, write_prompt(domain, packs()[domain], n, focus, avoid), write_schema(n), "write", round_)
    seen = {r["id"] for r in written}
    rows = [{"id": ask_id(t.strip()), "text": t.strip(), "domain": domain, "focus": focus_index,
             "written_by": f"{teacher}:{TEACHERS[teacher]}", "call": call, "at": now()} for t in answer["requests"] if t.strip()]
    rows = [r for r in rows if r["id"] not in seen]
    append(INPUTS / "asks.jsonl", rows)
    return rows


def label(teacher: str, batch: int, round_: int = 1, asks: Path = INPUTS / "asks.jsonl", shard: tuple[int, int] = (0, 1),
          only: set[str] | None = None, rule_ids: set[str] | None = None) -> int:
    """Labels the Asks in `asks` (the written ones, or the owner's in the private store) this teacher has not labelled
    against their domain's current rules, `batch` per call, until none is left or the cap. A shard `(i, n)` takes every
    n-th Ask from the i-th, so n processes can label one file side by side."""
    readings = readings_path(teacher, round_)
    todo = [a for k, a in enumerate(a for a in read_jsonl(asks) if only is None or a["id"] in only) if k % shard[1] == shard[0]]
    by_domain: dict[str | None, list[dict[str, Any]]] = {}
    for a in todo:
        by_domain.setdefault(a.get("domain"), []).append(a)
    labelled = 0
    for domain, todo in by_domain.items():
        rules = {k: v for k, v in teacher_rules(domain=domain).items() if rule_ids is None or k in rule_ids}
        labelled += label_part(teacher, batch, round_, readings, rules, todo)
    return labelled


def label_part(teacher: str, batch: int, round_: int, readings: Path, rules: dict[str, dict[str, str]], todo: list[dict[str, Any]]) -> int:
    digest = rule_set_digest(rules)
    done = {r["ask"] for path in (PRIVATE / "readings").glob(f"{teacher}*.jsonl") for r in read_jsonl(path) if r.get("rule_set") == digest}
    todo = [a for a in todo if a["id"] not in done]
    sets = PRIVATE / "rule-sets" / f"{digest}.json"
    sets.parent.mkdir(parents=True, exist_ok=True)
    sets.write_text(json.dumps(rules, indent=1, ensure_ascii=False))
    labelled = 0
    for start in range(0, len(todo), batch):
        part = todo[start : start + batch]
        answer, call = ask_teacher(teacher, label_prompt([a["text"] for a in part], rules), label_schema(len(part), rules), "label", round_)
        by_item = {x["item"]: x for x in answer["labels"]}
        append(readings, [{"ask": a["id"], "teacher": f"{teacher}:{TEACHERS[teacher]}", "rule_set": digest, "call": call,
                           "fixture": fixtures.fixture_digest("ask", "label"), "at": now(),
                           **{k: by_item[i][k] for k in ("route", "route_ambiguous", "task", "effects", "rules")}}
                          for i, a in enumerate(part) if i in by_item])
        labelled += len(by_item)
    return labelled


def agreement_report(round_: int = 1) -> dict[str, Any]:
    read = {t: {r["ask"]: r for r in read_jsonl(readings_path(t, round_))} for t in TEACHERS if readings_path(t, round_).exists()}
    if len(read) < 2:
        return {"teachers": list(read)}
    rule_ids = sorted(teacher_rules())
    both = sorted(set(read["codex"]) & set(read["agy"]))
    rows = [agreement(read["codex"][a], read["agy"][a], rule_ids) for a in both]
    pairs = [ok for r in rows for ok in r["rules"].values()]
    ticked = [(r in read["codex"][a]["rules"], r in read["agy"][a]["rules"]) for a in both for r in rule_ids]
    either = [x for x in ticked if x[0] or x[1]]
    return {"asks": len(both), **{f: round(sum(r[f] for r in rows) / len(rows), 3) for f in ("route", "task", "effects")},
            "rule_pairs": round(sum(pairs) / len(pairs), 3),
            "ticked_by_either": len(either), "ticked_by_both": sum(1 for x in either if x[0] and x[1]),
            "asks_fully_agreed": sum(1 for r in rows if r["route"] and r["task"] and r["effects"] and all(r["rules"].values()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack")
    pk.add_argument("--teacher", choices=TEACHERS, required=True)
    pk.add_argument("--domain", required=True)
    pk.add_argument("--n", type=int, default=12)
    cs = sub.add_parser("cases")
    cs.add_argument("--teacher", choices=TEACHERS, required=True)
    cs.add_argument("--domain", required=True)
    cs.add_argument("--calls", type=int, required=True, help="calls per rule from this teacher")
    cs.add_argument("--n", type=int, default=10)
    cs.add_argument("--rules", help="Comma-separated rule ids: write for these rules only")
    cs.add_argument("--round", type=int, default=CASE_ROUND)
    ex = sub.add_parser("examples")
    ex.add_argument("--teacher", choices=TEACHERS, required=True)
    ex.add_argument("--domain", required=True)
    ex.add_argument("--n", type=int, default=6)
    rt = sub.add_parser("routes")
    rt.add_argument("--teacher", choices=TEACHERS, required=True)
    rt.add_argument("--domain", required=True)
    rt.add_argument("--kind", choices=sorted(ROUTE_KINDS), required=True)
    rt.add_argument("--calls", type=int, required=True, help="calls for this kind and domain from this teacher")
    rt.add_argument("--n", type=int, default=10)
    w = sub.add_parser("write")
    w.add_argument("--teacher", choices=TEACHERS, required=True)
    w.add_argument("--domain", required=True)
    w.add_argument("--focus", type=int, required=True)
    w.add_argument("--n", type=int, default=10)
    w.add_argument("--round", type=int, default=1)
    lb = sub.add_parser("label")
    lb.add_argument("--teacher", choices=TEACHERS, required=True)
    lb.add_argument("--batch", type=int, default=10)
    lb.add_argument("--round", type=int, default=1)
    lb.add_argument("--asks", type=Path, default=INPUTS / "asks.jsonl")
    lb.add_argument("--shard", default="0/1", help="i/n: every n-th Ask from the i-th")
    lb.add_argument("--only", type=Path, help="A JSON list of the Ask ids to read; others are skipped")
    lb.add_argument("--rules", help="Comma-separated rule ids: ask about these rules only")
    ag = sub.add_parser("agreement")
    ag.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    if args.cmd == "pack":
        row = write_pack(args.teacher, args.domain, args.n)
        print(json.dumps({"domain": row["domain"], "rules": len(row["rules"])}))
    elif args.cmd == "cases":
        only = set(args.rules.split(",")) if args.rules else None
        print(json.dumps({"written": write_cases(args.teacher, args.domain, args.calls, args.n, only=only, round_=args.round)}))
    elif args.cmd == "routes":
        print(json.dumps({"written": write_routes(args.teacher, args.domain, args.kind, args.calls, args.n)}))
    elif args.cmd == "examples":
        print(json.dumps({"written": write_examples(args.teacher, args.domain, args.n)}))
    elif args.cmd == "write":
        print(json.dumps({"written": len(write(args.teacher, args.domain, args.focus, args.n, args.round)), "calls": calls_made(args.teacher, args.round)}))
    elif args.cmd == "label":
        only = set(json.loads(args.only.read_text())) if args.only else None
        rule_ids = set(args.rules.split(",")) if args.rules else None
        print(json.dumps({"labelled": label(args.teacher, args.batch, args.round, args.asks, tuple(map(int, args.shard.split("/"))), only, rule_ids),
                          "calls": calls_made(args.teacher, args.round)}))
    else:
        print(json.dumps(agreement_report(args.round), indent=1))


if __name__ == "__main__":
    main()
