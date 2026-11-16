"""The `state` adapter's data for a release, from observed frames to a checked snapshot, in order.

    python -m sense.state.cycle [--from <step>]

It stops where a person or a failure has to act: texts waiting for review after triage, a step that failed
(coverage short among them), and the end, the snapshot that training reads. Training, export, verify and the report
are the model's (`sense.model`): a partial run on the Mac proves the training runs, and the whole training runs on a
Runpod pod, on the owner's yes and cap. Observation runs before it (`bin/hostlab observe`); nothing here spends money
or publishes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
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
    staged: Path | None = None             # the reader's folder in the lab's runs, made fresh for each read
    log: Path = field(init=False)

    def __post_init__(self) -> None:
        self.log = self.store / "work" / "cycle" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".jsonl")

    @property
    def labels(self) -> Path:
        return self.store / "state" / "labels"

    @property
    def gold(self) -> Path:
        return self.store / "state" / "gold"

    @property
    def dataset(self) -> Path:
        return self.store / "state" / "dataset"


@dataclass
class Step:
    name: str
    argv: Callable[[Context], list[str]]
    after: Callable[[Context, str], None] | None = None
    cleanup: Callable[[Context], None] | None = None
    stop: str | None = None                # the cycle stops after this step, for whoever must act next


def _stage(ctx: Context) -> list[str]:
    """The Codex reader runs in a sample container, which sees only the lab's runs (as /runs): the texts and the
    answers so far go into a fresh owner-only folder there under a random name, and its answers come back."""
    runs = ctx.hostlab / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    ctx.staged = Path(tempfile.mkdtemp(prefix="sense-read-", dir=runs))
    os.mkdir(ctx.staged / "readings", 0o700)
    _copy_in(ctx.gold / "screen_texts.jsonl", ctx.staged / "screen_texts.jsonl")
    answered = ctx.gold / "readings" / "teacher_codex.jsonl"
    if answered.exists():
        _copy_in(answered, ctx.staged / "readings" / "teacher_codex.jsonl")
    inside = f"/runs/{ctx.staged.name}"
    return [str(ctx.hostlab / "bin" / "hostlab"), "sample", "node", str(SENSE / "sense" / "state" / "codex_reader.mjs"),
            f"{inside}/screen_texts.jsonl", f"{inside}/readings"]


def _copy_in(src: Path, dst: Path) -> None:
    """A new owner-only file, never written through an existing path."""
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out, src.open("rb") as f:
        shutil.copyfileobj(f, out)


def _unstage(ctx: Context, _: str) -> None:
    """The reader's answers come back only from a plain file, each folder on the way opened without following a
    link and the file opened without blocking, so a link or a pipe put there is refused."""
    flags = os.O_RDONLY | os.O_NOFOLLOW
    opened: list[int] = []
    try:
        opened.append(os.open(ctx.staged, flags | os.O_DIRECTORY))
        opened.append(os.open("readings", flags | os.O_DIRECTORY, dir_fd=opened[-1]))
        fd = os.open("teacher_codex.jsonl", flags | os.O_NONBLOCK, dir_fd=opened[-1])
    except FileNotFoundError:
        return
    except OSError as e:
        raise ValueError(f"the reader's answers are not a plain file under its folder: {e}") from e
    finally:
        for d in opened:
            os.close(d)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("the reader's answers are not a plain file")
        os.set_blocking(f.fileno(), True)
        (ctx.gold / "readings").mkdir(parents=True, exist_ok=True)
        tmp = ctx.gold / "readings" / ".teacher_codex.jsonl.partial"
        with tmp.open("wb") as out:
            shutil.copyfileobj(f, out)
        os.replace(tmp, ctx.gold / "readings" / "teacher_codex.jsonl")


def _clear(ctx: Context) -> None:
    """The reader's folder goes whatever the step's outcome."""
    if ctx.staged:
        shutil.rmtree(ctx.staged, ignore_errors=True)


def _snapshot(ctx: Context, out: str) -> None:
    ctx.snap = Path(json.loads(out.strip().splitlines()[-1])["snapshot"])


def _snap_labels(ctx: Context) -> str:
    return str(ctx.snap / "labels")


STEPS = [
    Step("label", lambda c: ["node", "sense/state/teacher.mjs", str(c.observed), str(c.dataset)]),
    Step("texts", lambda c: [PY, "-m", "sense.state.screen_gold", "texts", str(c.dataset), str(c.gold / "screen_texts.jsonl")]),
    Step("read", _stage, _unstage, _clear),
    Step("read-local", lambda c: ["node", "sense/state/review.mjs", str(c.gold / "screen_texts.jsonl"), str(c.gold / "readings"), "--reader", "llm"]),
    Step("triage", lambda c: [PY, "-m", "sense.state.screen_gold", "triage", str(c.dataset), str(c.gold / "readings"), str(c.gold / "triage"),
                              "--labels", str(c.labels)]),
    Step("turn-end-split", lambda c: [PY, "-m", "sense.state.turn_end_split", str(c.labels / "turn_end.jsonl")]),
    Step("screen-split", lambda c: [PY, "-m", "sense.state.screen_split", str(c.labels)]),
    Step("snapshot", lambda c: [PY, "-m", "sense.core.store", "snapshot", "state", "--labels", str(c.labels), "--dataset", str(c.dataset)], _snapshot),
    Step("coverage", lambda c: [PY, "-m", "sense.state.coverage", _snap_labels(c)], stop="train"),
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
        try:
            code, out = run(step.name, step.argv(ctx), SENSE)
            with ctx.log.open("a") as f:
                f.write(json.dumps({"step": step.name, "code": code, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
            done.append(step.name)
            if code != 0:
                return {"stopped": "failed", "at": step.name, "steps": done}
            if step.after:
                step.after(ctx, out)
        finally:
            if step.cleanup:
                step.cleanup(ctx)
        if step.name == "triage" and pending(ctx.labels):
            return {"stopped": "review", "at": "triage", "pending": pending(ctx.labels), "steps": done}
        if step.stop:
            return {"stopped": step.stop, "at": step.name, "steps": done, **({"snapshot": str(ctx.snap)} if ctx.snap else {})}
    return {"stopped": "train", "at": done[-1], "steps": done, **({"snapshot": str(ctx.snap)} if ctx.snap else {})}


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
    result = run_cycle(ctx, shell, args.start)
    print(json.dumps(result))
    sys.exit(0 if result["stopped"] == "train" else 1)


if __name__ == "__main__":
    main()
