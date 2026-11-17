"""The plan head's data from the frontier teachers (the owner, 2026-11-13): a teacher invents a project with its
`plans/` folder, the teachers write requests against it of five kinds (`data/ask/plan_kinds.json`), and both say
which plan each request works on, or none. Where they agree the label stands; the harness judges the rest.

Workspaces and requests are Sense's input (`data/ask/workspaces.jsonl`, `data/ask/plan_asks.jsonl`); the teachers'
answers and the gold rows stay private. A workspace keeps its requests in one split.

    python -m sense.ask.teach_plans workspace --teacher codex --domain machine-learning [--plans 12]
    python -m sense.ask.teach_plans asks --teacher agy [--per-kind 2]       requests for every workspace it has not written for
    python -m sense.ask.teach_plans label --teacher codex                    every request this teacher has not labelled
    python -m sense.ask.teach_plans packets <out.jsonl> | build
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from sense.core import fixtures, splits
from sense.core.paths import ASK_SPLITS
from sense.core.jsonl import read_jsonl
from sense.ask.teach import INPUTS, PRIVATE, TEACHERS, append, ask_teacher, now, packs
from sense.ask.teacher_gold import LABELS, judged_items

WORKSPACES, PLAN_ASKS = INPUTS / "workspaces.jsonl", INPUTS / "plan_asks.jsonl"
READINGS = PRIVATE / "plan-readings"
SPLITS = ASK_SPLITS / "teacher_workspaces.jsonl"
NONE = "none"
PARAGRAPH_CHARS = 300
ROUND = 6


def digest_id(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def candidate(plan: dict[str, str]) -> str:
    """`<slug>: <title>: <first paragraph>`, the paragraph cut to 300 characters, as RingFrame lists a plan; a plan of a
    workspace's project (`plans/<project>/<slug>/`) is `<project> / <slug>: …`, so its project tells it from a plan of
    the same name elsewhere."""
    head = f"{plan['project']} / {plan['slug']}" if plan.get("project") else plan["slug"]
    return f"{head}: {plan['title']}: {' '.join(plan['paragraph'].split())[:PARAGRAPH_CHARS]}"


def plan_key(plan: dict[str, str]) -> str:
    """A plan's name in its workspace: `<project>/<slug>` when the workspace has projects."""
    return f"{plan['project']}/{plan['slug']}" if plan.get("project") else plan["slug"]


def plan_path(plan: dict[str, str]) -> str:
    return f"plans/{plan['project']}/{plan['slug']}/plan.md" if plan.get("project") else f"plans/{plan['slug']}/plan.md"


def kinds() -> dict[str, str]:
    return json.loads((INPUTS / "plan_kinds.json").read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict[str, Any]]:
    return list(read_jsonl(path)) if path.exists() else []


def workspace_prompt(domain: str, n: int, avoid: list[str]) -> str:
    return fixtures.prompt("ask", "write_workspace", 
        domain=domain, description=packs()[domain], n=n, avoid="; ".join(avoid) or "none yet")


def asks_prompt(ws: dict[str, Any], order: list[str]) -> str:
    listed = "\n".join(f"- {candidate(p)}" for p in ws["plans"])
    wanted = "\n".join(f"{i + 1}. {kinds()[k]}" for i, k in enumerate(order))
    return fixtures.prompt("ask", "write_plan_asks", project=ws["project"], plans=listed, n=len(order), kinds=wanted)


def label_prompt(ws: dict[str, Any], asks: list[str]) -> str:
    listed = "\n".join(f"- {candidate(p)}" for p in ws["plans"])
    items = "\n\n".join(f"=== {i} ===\n{a}" for i, a in enumerate(asks))
    return fixtures.prompt("ask", "label_plan", plans=listed, asks=items)


def write_workspace_multi(teacher: str, domain: str, n: int, projects: int = 3, round_: int = 6) -> dict[str, Any]:
    """A workspace of several projects, its plans under `plans/<project>/<plan>/`."""
    avoid = [w["project"].split(":")[0] for w in rows(WORKSPACES) if w["domain"] == domain]
    prompt = fixtures.prompt("ask", "write_workspace_multi", domain=domain, description=packs()[domain], n=n, projects=projects,
                             avoid="; ".join(avoid) or "none yet")
    answer, call = ask_teacher(teacher, prompt, fixtures.schema("ask", "write_workspace_multi", projects=projects), "workspace", round_)
    plans = list({(p["slug"].strip(), pr["name"].strip()): {**{k: p[k].strip() for k in p}, "project": pr["name"].strip()}
                  for pr in answer["projects"] for p in pr["plans"]}.values())
    ws = {"id": digest_id("ws_", answer["workspace"]), "project": answer["workspace"].strip(), "domain": domain, "plans": plans,
          "projects": [{"name": pr["name"].strip(), "description": pr["description"].strip()} for pr in answer["projects"]],
          "written_by": f"{teacher}:{TEACHERS[teacher]}", "call": call, "at": now()}
    append(WORKSPACES, [ws])
    return ws


def write_workspace(teacher: str, domain: str, n: int) -> dict[str, Any]:
    avoid = [w["project"].split(":")[0] for w in rows(WORKSPACES) if w["domain"] == domain]
    answer, call = ask_teacher(teacher, workspace_prompt(domain, n, avoid), fixtures.schema("ask", "write_workspace", n=n), "workspace", ROUND)
    plans = list({p["slug"].strip(): {k: p[k].strip() for k in p} for p in answer["plans"]}.values())
    ws = {"id": digest_id("ws_", answer["project"]), "project": answer["project"].strip(), "domain": domain, "plans": plans,
          "written_by": f"{teacher}:{TEACHERS[teacher]}", "call": call, "at": now()}
    append(WORKSPACES, [ws])
    return ws


def write_asks(teacher: str, per_kind: int) -> int:
    done = {(a["workspace"], a["written_by"]) for a in rows(PLAN_ASKS)}
    by = f"{teacher}:{TEACHERS[teacher]}"
    written = 0
    for ws in rows(WORKSPACES):
        if (ws["id"], by) in done:
            continue
        order = [k for k in kinds() for _ in range(per_kind)]
        answer, call = ask_teacher(teacher, asks_prompt(ws, order), fixtures.schema("ask", "write_plan_asks", n=len(order)), "plan_asks", ROUND)
        new = [{"id": digest_id("pa_", ws["id"], t.strip()), "workspace": ws["id"], "kind": k, "text": t.strip(), "written_by": by,
                "call": call, "at": now()}
               for k, t in zip(order, answer["requests"]) if t.strip()]
        append(PLAN_ASKS, new)
        written += len(new)
    return written


def label(teacher: str, batch: int) -> int:
    path = READINGS / f"{teacher}.jsonl"
    done = {r["ask"] for r in rows(path)}
    workspaces = {w["id"]: w for w in rows(WORKSPACES)}
    todo: dict[str, list[dict[str, Any]]] = {}
    for a in rows(PLAN_ASKS):
        if a["id"] not in done:
            todo.setdefault(a["workspace"], []).append(a)
    labelled = 0
    for ws_id, asks in todo.items():
        ws = workspaces[ws_id]
        slugs = [plan_key(p) for p in ws["plans"]] + [NONE]
        for start in range(0, len(asks), batch):
            part = asks[start : start + batch]
            schema = fixtures.schema("ask", "label_plan", n=len(part), plans=slugs)
            answer, call = ask_teacher(teacher, label_prompt(ws, [a["text"] for a in part]), schema, "label_plan", ROUND)
            by_item = {x["item"]: x["plan"] for x in answer["labels"]}
            append(path, [{"ask": a["id"], "plan": by_item[i], "teacher": f"{teacher}:{TEACHERS[teacher]}", "call": call,
                           "fixture": fixtures.fixture_digest("ask", "label_plan"), "at": now()}
                          for i, a in enumerate(part) if i in by_item])
            labelled += len(by_item)
    return labelled


def picks() -> dict[str, dict[str, str]]:
    """Each request's plan per teacher, for the requests every teacher has labelled."""
    out: dict[str, dict[str, str]] = {}
    for teacher in TEACHERS:
        for r in rows(READINGS / f"{teacher}.jsonl"):
            out.setdefault(r["ask"], {})[teacher] = r["plan"]
    return {a: p for a, p in out.items() if set(p) == set(TEACHERS)}


def settled(teacher_picks: dict[str, str], judged: dict[str, Any]) -> str | None:
    """The request's plan: the teachers' when they agree, else the judge's, else not yet."""
    values = set(teacher_picks.values())
    return values.pop() if len(values) == 1 else judged.get("plan")


def write_packets(out: Path) -> int:
    workspaces = {w["id"]: w for w in rows(WORKSPACES)}
    asks = {a["id"]: a for a in rows(PLAN_ASKS)}
    judged = judged_items()
    packets = []
    for a, p in sorted(picks().items()):
        if settled(p, judged.get(a, {})) is None:
            ws = workspaces[asks[a]["workspace"]]
            packets.append({"ask": a, "text": asks[a]["text"], "plans": [candidate(x) for x in ws["plans"]], "picks": sorted(set(p.values()))})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in packets), encoding="utf-8")
    return len(packets)


def build() -> dict[str, int]:
    workspaces = {w["id"]: w for w in rows(WORKSPACES)}
    asks = {a["id"]: a for a in rows(PLAN_ASKS)}
    judged, chosen = judged_items(), picks()
    ready = {a: settled(p, judged.get(a, {})) for a, p in chosen.items()}
    ready = {a: plan for a, plan in ready.items() if plan is not None}
    units: dict[str, int] = {}
    for a in ready:
        units[asks[a]["workspace"]] = units.get(asks[a]["workspace"], 0) + 1
    total = sum(units.values())
    assigned = splits.keep_or_assign(SPLITS, units, lambda test, _: sum(units[u] for u in test) < 0.25 * total, 0.15,
                                     "teacher workspaces: test first to a quarter of the requests, then calibration, then train")
    out = []
    for a, plan in sorted(ready.items()):
        ask, ws = asks[a], workspaces[asks[a]["workspace"]]
        for p in ws["plans"]:
            out.append({"kind": "plan", "id": digest_id("p_", a, plan_key(p)), "ask": a, "text": ask["text"], "plan": plan_key(p), "title": p["title"],
                        "candidate": candidate(p), "belongs": plan_key(p) == plan, "case": ask["kind"], "source": "teachers",
                        "split": assigned[ws["id"]], "workspace": ws["id"]})
    (LABELS / "teacher_plan.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    (LABELS / "teacher_plan.jsonl").chmod(0o600)
    return {"requests": len(ready), "rows": len(out), "waiting_for_the_judge": len(chosen) - len(ready),
            **{s: sum(1 for a in ready if assigned[asks[a]["workspace"]] == s) for s in ("train", "calibration", "test")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("workspace")
    w.add_argument("--teacher", choices=TEACHERS, required=True)
    w.add_argument("--domain", required=True)
    w.add_argument("--plans", type=int, default=12)
    w.add_argument("--projects", type=int, default=0, help="A workspace of this many projects, plans under plans/<project>/")
    a = sub.add_parser("asks")
    a.add_argument("--teacher", choices=TEACHERS, required=True)
    a.add_argument("--per-kind", type=int, default=2)
    lb = sub.add_parser("label")
    lb.add_argument("--teacher", choices=TEACHERS, required=True)
    lb.add_argument("--batch", type=int, default=10)
    sub.add_parser("packets").add_argument("out", type=Path)
    sub.add_parser("build")
    args = parser.parse_args()
    if args.cmd == "workspace":
        ws = write_workspace_multi(args.teacher, args.domain, args.plans, args.projects) if args.projects else write_workspace(args.teacher, args.domain, args.plans)
        print(json.dumps({"workspace": ws["id"], "project": ws["project"][:80], "plans": len(ws["plans"])}))
    elif args.cmd == "asks":
        print(json.dumps({"written": write_asks(args.teacher, args.per_kind)}))
    elif args.cmd == "label":
        print(json.dumps({"labelled": label(args.teacher, args.batch)}))
    elif args.cmd == "packets":
        print(json.dumps({"packets": write_packets(args.out)}))
    else:
        print(json.dumps(build()))


if __name__ == "__main__":
    main()

