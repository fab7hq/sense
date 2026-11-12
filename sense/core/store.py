"""The private store (plans/sense-harden/spec/layout-and-data.md §3): raw data kept once, snapshots named
by what they hold, and runs that name their snapshot and commit.

    python -m sense.core.store snapshot <model> --labels <dir> --dataset <dir> [--files a.jsonl …]
    python -m sense.core.store verify <snapshot-dir>
    python -m sense.core.store clean [--days 30] [--apply]

A snapshot is a copy, never a link: today's tools still rewrite label files in place, and a link would
change with them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from sense.core import paths

STORE = Path(os.environ.get("SENSE_STORE", Path.home() / ".fab7/sense-private"))


def _dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rows(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def _copy_private(src: Path, dst: Path) -> None:
    _dir(dst.parent)
    shutil.copyfile(src, dst)
    dst.chmod(0o400)


def keep_raw(root: Path, name: str, files: dict[str, Path]) -> Path:
    """Copies `files` into `raw/<name>/`, once: a raw folder that exists is never written again."""
    out = root / "raw" / name
    if out.exists():
        raise FileExistsError(out)
    for rel, src in files.items():
        _copy_private(src, out / rel)
    _dir(out)
    return out


def snapshot(root: Path, model: str, inputs: dict[str, Path], commit: str) -> Path:
    """An immutable copy of `inputs` (relative path → file) under `snapshots/<model>/<id>/`, where the id is
    the digest of every input's path and digest: the same inputs give the same snapshot."""
    digests = {rel: _sha256(src) for rel, src in sorted(inputs.items())}
    sid = hashlib.sha256("".join(f"{rel} {d}\n" for rel, d in digests.items()).encode()).hexdigest()[:12]
    out = root / "snapshots" / model / sid
    if (out / "manifest.json").exists():
        return out
    tmp = _dir(root / "snapshots" / model / f".{sid}.partial")
    for rel, src in inputs.items():
        _copy_private(src, tmp / rel)
    manifest = {"model": model, "id": sid, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
                "inputs": {rel: {"sha256": d, "rows": _rows(tmp / rel)} for rel, d in digests.items()}}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (tmp / "manifest.json").chmod(0o400)
    tmp.rename(out)
    return out


def verify(snap: Path) -> list[str]:
    """The inputs whose file no longer matches the snapshot's manifest."""
    manifest = json.loads((snap / "manifest.json").read_text())
    return [rel for rel, m in manifest["inputs"].items() if not (snap / rel).exists() or _sha256(snap / rel) != m["sha256"]]


def start_run(root: Path, model: str, snap: Path, commit: str, config: dict, name: str | None = None) -> Path:
    """`runs/<model>/<name>/run.json`: the snapshot and commit a training run starts from, and its settings."""
    name = name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / "runs" / model / name
    if out.exists():
        raise FileExistsError(out)
    _dir(out)
    record = {"model": model, "run": name, "snapshot": snap.name, "commit": commit, "config": config,
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / "run.json").chmod(0o600)
    return out


def lineage(run_dir: Path) -> dict[str, str]:
    """What a bundle names as trained from: its run's snapshot, the run and the code commit."""
    record = json.loads((run_dir / "run.json").read_text())
    return {"snapshot": record["snapshot"], "run": record["run"], "commit": record["commit"]}


def _when(record: dict, key: str) -> datetime:
    return datetime.fromisoformat(record[key])


def clean(root: Path, now: datetime, days: int = 30, apply: bool = False) -> list[Path]:
    """What retention removes (layout-and-data.md §3), deleted only when `apply`: snapshots and runs older than
    `days` that no release names, except each model's latest run and its snapshot; every model.pt but a released
    run's and each model's latest; anything in work/ older than `days`. raw/, decisions/ and splits/ are never
    touched."""
    gone: list[Path] = []
    for model_runs in sorted((root / "runs").glob("*")):
        model = model_runs.name
        releases = [json.loads(r.read_text()) for r in (root / "bundles" / model).glob("*/release.json")]
        runs = {r.parent: json.loads(r.read_text()) for r in model_runs.glob("*/run.json")}
        latest = max(runs, key=lambda r: _when(runs[r], "started"), default=None)
        kept_runs = {r for r in runs if r == latest or any(rel.get("run") == r.name for rel in releases)}
        kept_snaps = {runs[r]["snapshot"] for r in kept_runs} | {rel.get("snapshot") for rel in releases}
        for run, record in sorted(runs.items()):
            if run in kept_runs:
                continue
            if (now - _when(record, "started")).days > days:
                gone.append(run)
            elif (run / "model.pt").exists():
                gone.append(run / "model.pt")
        for manifest in sorted((root / "snapshots" / model).glob("*/manifest.json")):
            if manifest.parent.name not in kept_snaps and (now - _when(json.loads(manifest.read_text()), "created")).days > days:
                gone.append(manifest.parent)
    cutoff = now.timestamp() - days * 86400
    gone += [p for p in sorted((root / "work").glob("*")) if p.stat().st_mtime < cutoff]
    if apply:
        for p in gone:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    return gone


def dataset_dir(labels: Path) -> Path:
    """The dataset folder beside a snapshot's labels, or this machine's local one for a plain labels folder."""
    beside = labels.parent / "dataset"
    return beside if (labels.parent / "manifest.json").exists() and beside.is_dir() else paths.DATASET


def head_commit() -> str:
    out = subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(paths.ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("model")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--dataset", type=Path, required=True)
    s.add_argument("--files", nargs="*", default=None, help="Label files to take (all *.jsonl when not given)")
    v = sub.add_parser("verify")
    v.add_argument("snapshot", type=Path)
    c = sub.add_parser("clean", help="List what retention removes; --apply deletes it")
    c.add_argument("--days", type=int, default=30)
    c.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.cmd == "clean":
        gone = clean(STORE, datetime.now(timezone.utc), args.days, args.apply)
        print(json.dumps({"removed" if args.apply else "would_remove": [str(p.relative_to(STORE)) for p in gone]}, indent=1))
        return
    if args.cmd == "verify":
        changed = verify(args.snapshot)
        print(json.dumps({"snapshot": args.snapshot.name, "changed": changed}))
        raise SystemExit(1 if changed else 0)
    names = args.files or sorted(p.name for p in args.labels.glob("*.jsonl"))
    inputs = {f"labels/{n}": args.labels / n for n in names}
    inputs |= {f"dataset/{p.name}": p for p in sorted(args.dataset.glob("*.jsonl"))}
    snap = snapshot(STORE, args.model, inputs, head_commit())
    print(json.dumps({"snapshot": str(snap), "inputs": len(inputs)}))


if __name__ == "__main__":
    main()
