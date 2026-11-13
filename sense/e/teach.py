"""sense-e's teachers: frontier models through their own harnesses, on the person's subscription, write Asks and
label them (the owner, 2026-11-12). Codex runs `gpt-6.1-terra`, Antigravity `gemini-4-hydrogen-medium`.

What is sent is Sense's input: the instructions in `inputs/e/` and the written Asks in `inputs/e/asks.jsonl`.
What comes back stays private: each teacher's labels in `~/.fab7/sense-private/e-teach/readings/`, and every call in
`calls.jsonl`, which holds each teacher to its cap. The practices are fab7's packs, read in place; the rules the
convention decides are not asked about.

    python -m sense.e.teach pack --teacher codex --domain mobile-apps [--n 12]     a rule pack for a new domain
    python -m sense.e.teach write --teacher codex --domain machine-learning --focus 0 [--n 10]
    python -m sense.e.teach label --teacher agy [--batch 10]
    python -m sense.e.teach agreement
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

from sense.core.jsonl import read_jsonl
from sense.e.asks import ASK_HEADS
from sense.e.rules import CONVENTION_RULE_IDS, PRACTICES, TAUGHT_PACKS

INPUTS = Path(__file__).resolve().parents[2] / "inputs" / "e"
PRIVATE = Path.home() / ".fab7" / "sense-private" / "e-teach"
TEACHERS = {"codex": "gpt-6.1-terra", "agy": "gemini-4-hydrogen-medium"}
# Calls each teacher may make per round, as the owner capped them: the pilot, then its relabel with sharper instructions.
# Later rounds build the full data set with no cap (the owner, 2026-11-13).
CALL_CAPS = {1: 30, 2: 20}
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
    return (INPUTS / "write_pack.md").read_text(encoding="utf-8").format(domain=domain, scope=scope, n=n)


def pack_schema(n: int) -> dict[str, Any]:
    rule = {"type": "object", "additionalProperties": False, "required": ["slug", "label", "when", "text"],
            "properties": {k: {"type": "string"} for k in ("slug", "label", "when", "text")}}
    return {"type": "object", "additionalProperties": False, "required": ["description", "rules"],
            "properties": {"description": {"type": "string"}, "rules": {"type": "array", "minItems": n, "maxItems": n, "items": rule}}}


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
    row = pack_row(teacher, domain, ask_teacher(teacher, pack_prompt(domain, scope, n), pack_schema(n), "pack", 3))
    append(TAUGHT_PACKS, [row])
    return row


def write_prompt(domain: str, description: str, n: int, focus: str, avoid: list[str] = ()) -> str:
    written = "\n".join(f"- {a}" for a in avoid) or "- (none yet)"
    return (INPUTS / "write.md").read_text(encoding="utf-8").format(domain=domain, description=description, n=n, focus=focus, avoid=written)


def write_schema(n: int) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": ["requests"],
            "properties": {"requests": {"type": "array", "minItems": n, "maxItems": n, "items": {"type": "string"}}}}


def label_prompt(asks: list[str], rules: dict[str, dict[str, str]]) -> str:
    listed = "\n".join(f"- {rid}: {r['label']}. When: {r['when']} Rule: {r['text']}" for rid, r in sorted(rules.items()))
    items = "\n\n".join(f"=== {i} ===\n{a}" for i, a in enumerate(asks))
    return (INPUTS / "label.md").read_text(encoding="utf-8").format(rules=listed, asks=items)


def label_schema(n: int, rules: dict[str, dict[str, str]]) -> dict[str, Any]:
    def enum_list(values: list[str], at_least: int) -> dict[str, Any]:
        return {"type": "array", "minItems": at_least, "items": {"type": "string", "enum": values}}
    item = {"type": "object", "additionalProperties": False,
            "required": ["item", "route", "route_ambiguous", "task", "effects", "rules"],
            "properties": {"item": {"type": "integer"}, "route": {"type": "string", "enum": ASK_HEADS["ask_route"][1]},
                           "route_ambiguous": {"type": "boolean"}, "task": enum_list(ASK_HEADS["ask_task"][1], 1),
                           "effects": enum_list(ASK_HEADS["ask_effects"][1], 1), "rules": enum_list(sorted(rules), 0)}}
    return {"type": "object", "additionalProperties": False, "required": ["labels"],
            "properties": {"labels": {"type": "array", "minItems": n, "maxItems": n, "items": item}}}


def agreement(a: dict[str, Any], b: dict[str, Any], rule_ids: list[str]) -> dict[str, Any]:
    """Where two teachers' labels of one Ask agree: route, task and effects as sets, and each rule."""
    return {"route": a["route"] == b["route"], "task": set(a["task"]) == set(b["task"]),
            "effects": set(a["effects"]) == set(b["effects"]),
            "rules": {r: (r in a["rules"]) == (r in b["rules"]) for r in rule_ids}}


def calls_made(teacher: str, round_: int = 1) -> int:
    log = PRIVATE / "calls.jsonl"
    return sum(1 for c in read_jsonl(log) if c["teacher"] == teacher and c.get("round", 1) == round_) if log.exists() else 0


def readings_path(teacher: str, round_: int = 1) -> Path:
    return PRIVATE / "readings" / (f"{teacher}.jsonl" if round_ == 1 else f"{teacher}.r{round_}.jsonl")


def append(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ask_teacher(teacher: str, prompt: str, schema: dict[str, Any], kind: str, round_: int = 1) -> dict[str, Any]:
    """One call through the teacher's harness, in an empty folder with nothing to read, its answer held to `schema`."""
    cap = CALL_CAPS.get(round_)
    if cap is not None and calls_made(teacher, round_) >= cap:
        raise SystemExit(f"{teacher} has made its {cap} calls of round {round_}: the owner's cap")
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
    append(PRIVATE / "calls.jsonl", [{"teacher": teacher, "model": TEACHERS[teacher], "kind": kind, "round": round_, "at": now(),
                                      "ok": answer is not None, "seconds": round(time.time() - start), "usage": usage}])
    if answer is None:
        raise SystemExit(f"{teacher} failed ({run.returncode}): {(run.stderr or '')[-400:]}")
    return answer


def examples_prompt(domain: str, rules: dict[str, dict[str, str]], n: int) -> str:
    listed = "\n".join(f"- {rid}: {r['label']}. When: {r['when']} Rule: {r['text']}" for rid, r in sorted(rules.items()))
    return (INPUTS / "write_examples.md").read_text(encoding="utf-8").format(domain=domain, rules=listed, n=n)


def examples_schema(rule_ids: list[str], n: int) -> dict[str, Any]:
    texts = {"type": "array", "minItems": n, "maxItems": n, "items": {"type": "string"}}
    item = {"type": "object", "additionalProperties": False, "required": ["rule", "applies", "near_misses"],
            "properties": {"rule": {"type": "string", "enum": sorted(rule_ids)}, "applies": texts, "near_misses": texts}}
    return {"type": "object", "additionalProperties": False, "required": ["rules"],
            "properties": {"rules": {"type": "array", "minItems": len(rule_ids), "maxItems": len(rule_ids), "items": item}}}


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
        rows = examples_rows(teacher, ask_teacher(teacher, examples_prompt(domain, part, n), examples_schema(list(part), n), "examples", 3))
        append(path, rows)
        written += len(rows)
    return written


def write(teacher: str, domain: str, focus_index: int, n: int, round_: int = 1) -> list[dict[str, Any]]:
    focus = json.loads((INPUTS / "focus.json").read_text(encoding="utf-8"))[focus_index]
    written = list(read_jsonl(INPUTS / "asks.jsonl")) if (INPUTS / "asks.jsonl").exists() else []
    avoid = [r["text"] for r in written if r["domain"] == domain and r["focus"] == focus_index][-AVOID:]
    answer = ask_teacher(teacher, write_prompt(domain, packs()[domain], n, focus, avoid), write_schema(n), "write", round_)
    seen = {r["id"] for r in written}
    rows = [{"id": ask_id(t.strip()), "text": t.strip(), "domain": domain, "focus": focus_index,
             "written_by": f"{teacher}:{TEACHERS[teacher]}", "at": now()} for t in answer["requests"] if t.strip()]
    rows = [r for r in rows if r["id"] not in seen]
    append(INPUTS / "asks.jsonl", rows)
    return rows


def label(teacher: str, batch: int, round_: int = 1, asks: Path = INPUTS / "asks.jsonl", shard: tuple[int, int] = (0, 1)) -> int:
    """Labels the Asks in `asks` (the written ones, or the owner's in the private store) this teacher has not labelled
    in any round, `batch` per call, until none is left or the cap. A shard `(i, n)` takes every n-th Ask from the
    i-th, so n processes can label one file side by side."""
    readings = readings_path(teacher, round_)
    done = {r["ask"] for path in (PRIVATE / "readings").glob(f"{teacher}*.jsonl") for r in read_jsonl(path)}
    todo = [a for k, a in enumerate(read_jsonl(asks)) if a["id"] not in done and k % shard[1] == shard[0]]
    by_domain: dict[str | None, list[dict[str, Any]]] = {}
    for a in todo:
        by_domain.setdefault(a.get("domain"), []).append(a)
    labelled = 0
    for domain, todo in by_domain.items():
        labelled += label_part(teacher, batch, round_, readings, teacher_rules(domain=domain), todo)
    return labelled


def label_part(teacher: str, batch: int, round_: int, readings: Path, rules: dict[str, dict[str, str]], todo: list[dict[str, Any]]) -> int:
    digest = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:16]
    sets = PRIVATE / "rule-sets" / f"{digest}.json"
    sets.parent.mkdir(parents=True, exist_ok=True)
    sets.write_text(json.dumps(rules, indent=1, ensure_ascii=False))
    labelled = 0
    for start in range(0, len(todo), batch):
        part = todo[start : start + batch]
        answer = ask_teacher(teacher, label_prompt([a["text"] for a in part], rules), label_schema(len(part), rules), "label", round_)
        by_item = {x["item"]: x for x in answer["labels"]}
        append(readings, [{"ask": a["id"], "teacher": f"{teacher}:{TEACHERS[teacher]}", "rule_set": digest, "at": now(),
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
    ex = sub.add_parser("examples")
    ex.add_argument("--teacher", choices=TEACHERS, required=True)
    ex.add_argument("--domain", required=True)
    ex.add_argument("--n", type=int, default=6)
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
    ag = sub.add_parser("agreement")
    ag.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    if args.cmd == "pack":
        row = write_pack(args.teacher, args.domain, args.n)
        print(json.dumps({"domain": row["domain"], "rules": len(row["rules"])}))
    elif args.cmd == "examples":
        print(json.dumps({"written": write_examples(args.teacher, args.domain, args.n)}))
    elif args.cmd == "write":
        print(json.dumps({"written": len(write(args.teacher, args.domain, args.focus, args.n, args.round)), "calls": calls_made(args.teacher, args.round)}))
    elif args.cmd == "label":
        print(json.dumps({"labelled": label(args.teacher, args.batch, args.round, args.asks, tuple(map(int, args.shard.split("/")))), "calls": calls_made(args.teacher, args.round)}))
    else:
        print(json.dumps(agreement_report(args.round), indent=1))


if __name__ == "__main__":
    main()
