"""One sense-d release, from labelled frames to a report, in order (plans/sense-harden/spec/layout-and-data.md §5).

    python -m sense.d.cycle [--from <step>]

It stops where a person or a failure has to act: texts waiting for review after triage, a step that failed
(coverage short among them), and the report, which the owner reads before anything is published. A rerun with
`--from` starts at the step that stopped it. Observation runs before it (`bin/hostlab observe`); nothing here
spends money or publishes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from sense.core import paths, store

SENSE = paths.ROOT.parent
PY = sys.executable


@dataclass
class Context:
    store: Path
    hostlab: Path                      # the qualification lab, whose `runs/` its sample containers see as /runs
    observed: Path                     # the observation lab's runs
    commit: str
    snap: Path | None = None
    run_dir: Path | None = None
    log: Path = field(init=False)

    def __post_init__(self) -> None:
        self.log = self.store / "work" / "cycle" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".jsonl")

    @property
    def labels(self) -> Path:
        return self.store / "labels"

    @property
    def gold(self) -> Path:
        return self.store / "screen-gold"

    @property
    def staged(self) -> Path:
        return self.hostlab / "runs" / "sense-read"


@dataclass
class Step:
    name: str
    argv: Callable[[Context], list[str]]
    after: Callable[[Context, str], None] | None = None


def _stage(ctx: Context) -> list[str]:
    """The Codex reader runs in a sample container, which sees only the lab's runs: the texts and the answers so
    far go into a fresh owner-only folder there, and its answers come back."""
    if ctx.staged.is_symlink() or ctx.staged.exists():
        shutil.rmtree(ctx.staged) if ctx.staged.is_dir() and not ctx.staged.is_symlink() else ctx.staged.unlink()
    (ctx.staged / "readings").mkdir(parents=True)
    for d in (ctx.staged, ctx.staged / "readings"):
        d.chmod(0o700)
    _copy_in(ctx.gold / "screen_texts.jsonl", ctx.staged / "screen_texts.jsonl")
    answered = ctx.gold / "readings" / "teacher_codex.jsonl"
    if answered.exists():
        _copy_in(answered, ctx.staged / "readings" / "teacher_codex.jsonl")
    return [str(ctx.hostlab / "bin" / "hostlab"), "sample", "node", str(SENSE / "sense" / "d" / "codex_reader.mjs"),
            "/runs/sense-read/screen_texts.jsonl", "/runs/sense-read/readings"]


def _copy_in(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)
    dst.chmod(0o600)


def _unstage(ctx: Context, _: str) -> None:
    """The reader's answers come back only as a plain file inside the staged folder, never through a link; the
    staged folder is then removed."""
    got = ctx.staged / "readings" / "teacher_codex.jsonl"
    if got.is_symlink() or (got.exists() and not got.is_file()):
        raise ValueError(f"{got} is not a plain file")
    if got.exists():
        (ctx.gold / "readings").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(got, ctx.gold / "readings" / "teacher_codex.jsonl", follow_symlinks=False)
    shutil.rmtree(ctx.staged)


def _snapshot(ctx: Context, out: str) -> None:
    ctx.snap = Path(json.loads(out.strip().splitlines()[-1])["snapshot"])
    ctx.run_dir = store.start_run(ctx.store, "d", ctx.snap, ctx.commit, {"family": "all", "seed": 0, "epochs": 3})


def _snap_labels(ctx: Context) -> str:
    return str(ctx.snap / "labels")


STEPS = [
    Step("label", lambda c: ["node", "sense/d/teacher.mjs", str(c.observed), "sense/dataset"]),
    Step("texts", lambda c: [PY, "-m", "sense.d.screen_gold", "texts", "sense/dataset", str(c.gold / "screen_texts.jsonl")]),
    Step("read", _stage, _unstage),
    Step("read-local", lambda c: ["node", "sense/d/review.mjs", str(c.gold / "screen_texts.jsonl"), str(c.gold / "readings"), "--reader", "llm"]),
    Step("triage", lambda c: [PY, "-m", "sense.d.screen_gold", "triage", "sense/dataset", str(c.gold / "readings"), str(c.gold / "triage"),
                              "--labels", str(c.labels)]),
    Step("turn-end-split", lambda c: [PY, "-m", "sense.d.turn_end_split", str(c.labels / "turn_end.jsonl")]),
    Step("screen-split", lambda c: [PY, "-m", "sense.d.screen_split", str(c.labels)]),
    Step("snapshot", lambda c: [PY, "-m", "sense.core.store", "snapshot", "d", "--labels", str(c.labels), "--dataset", "sense/dataset"], _snapshot),
    Step("coverage", lambda c: [PY, "-m", "sense.d.coverage", _snap_labels(c)]),
    Step("train", lambda c: [PY, "-m", "sense.d.multitask", _snap_labels(c), "--family", "all", "--seed", "0",
                             "--save", str(c.run_dir / "model.pt"), "--out", str(c.run_dir / "scores.json")]),
    Step("export", lambda c: [PY, "-m", "sense.d.export", str(c.run_dir / "model.pt"), _snap_labels(c), "--out", str(c.run_dir / "bundle"),
                              "--run", str(c.run_dir)]),
    Step("verify", lambda c: [PY, "-m", "sense.d.verify", str(c.run_dir / "bundle")]),
    Step("report", lambda c: [PY, "-m", "sense.d.report", str(c.run_dir / "bundle"), _snap_labels(c), "--out", str(c.run_dir / "report.json")]),
]


def pending(labels: Path) -> int:
    path = labels / "screen_pending.jsonl"
    return sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0


def run_cycle(ctx: Context, run: Callable[[str, list[str], Path], tuple[int, str]], start: str | None = None) -> dict:
    names = [s.name for s in STEPS]
    steps = STEPS[names.index(start):] if start else STEPS
    ctx.log.parent.mkdir(parents=True, exist_ok=True)
    done = []
    for step in steps:
        code, out = run(step.name, step.argv(ctx), SENSE)
        with ctx.log.open("a") as f:
            f.write(json.dumps({"step": step.name, "code": code, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
        done.append(step.name)
        if code != 0:
            return {"stopped": "failed", "at": step.name, "steps": done}
        if step.after:
            step.after(ctx, out)
        if step.name == "triage" and pending(ctx.labels):
            return {"stopped": "review", "at": "triage", "pending": pending(ctx.labels), "steps": done}
    return {"stopped": "owner", "at": done[-1], "steps": done}


def shell(step: str, argv: list[str], cwd: Path) -> tuple[int, str]:
    """Runs a step, its output shown as it comes and kept for the step that reads it."""
    print(f"== {step}: {' '.join(argv)}", flush=True)
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, text=True)
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return proc.wait(), "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", choices=[s.name for s in STEPS])
    parser.add_argument("--hostlab", type=Path, default=SENSE.parent / "sandbox" / "hostlab")
    parser.add_argument("--snapshot", type=Path, default=None, help="With --from after snapshot: the snapshot the stopped cycle made")
    args = parser.parse_args()
    names = [s.name for s in STEPS]
    if args.start and names.index(args.start) > names.index("snapshot") and not args.snapshot:
        parser.error(f"--from {args.start} needs --snapshot: the snapshot the stopped cycle made")
    ctx = Context(store=store.STORE, hostlab=args.hostlab, observed=SENSE.parent / "hostlab" / "runs", commit=store.head_commit())
    if args.snapshot:
        ctx.snap = args.snapshot
        ctx.run_dir = store.start_run(ctx.store, "d", ctx.snap, ctx.commit, {"family": "all", "seed": 0, "epochs": 3})
    result = run_cycle(ctx, shell, args.start)
    print(json.dumps(result))
    sys.exit(0 if result["stopped"] == "owner" else 1)


if __name__ == "__main__":
    main()
