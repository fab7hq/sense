"""Pack sense-xs's whole training for one GPU pod (spec/sense-xs.md §7): the code, the base, the inputs, the rules
and both snapshots in one zip, so nothing on the pod comes from outside it, and the script that runs there.

On the pod, after `python -m zipfile -e <zip> work`:
    bash work/run.sh smoke    # 5 steps of each run, where the CUDA path runs
    bash work/run.sh          # the state adapter, the ask adapter and the ask full fine-tune, then out.tgz

    python -m sense.model.pod <state snapshot> <ask snapshot> --out <zip>
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from sense.core.paths import ASK_TOKENIZER, DATA, DECISION_BASE, ROOT
from sense.ask.rules import PRACTICES, TAUGHT_PACKS
from sense.ask.teach import CASES

# Run on the pod: the GPU's runs in parallel, each with its log; out.tgz holds the adapters, the reference and scores.
RUN_SH = """#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python -c "import torch, sys; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if v >= (2, 5) and torch.cuda.is_available() else 'needs torch 2.5+ with CUDA')"
pip install -q "transformers==5.19.0" "tokenizers==0.23.3" "safetensors>=0.4.0" sentencepiece protobuf onnx "onnxruntime==1.31.*" numpy
export PYTHONPATH="$PWD" SENSE_PRACTICES="$PWD/practices" SENSE_DATA="$PWD/trained"
mkdir -p out
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv -l 30 > out/gpu.log 2>&1 &
GPU=$!
if [ "${1:-}" = "smoke" ]; then STEPS="--max-steps 5"; TAG=smoke; else STEPS=""; TAG=run; fi
python -m sense.model.train state snapshots/state/labels --save out/state.$TAG.pt --out out/state.$TAG.json $STEPS > out/state.$TAG.log 2>&1 &
python -m sense.model.train ask snapshots/ask/labels --save out/ask.$TAG.pt --out out/ask.$TAG.json $STEPS > out/ask.$TAG.log 2>&1 &
python -m sense.model.train ask snapshots/ask/labels --full --save out/ask-full.$TAG.pt --out out/ask-full.$TAG.json $STEPS > out/ask-full.$TAG.log 2>&1 &
fail=0; for job in $(jobs -p); do [ "$job" = "$GPU" ] || wait "$job" || fail=1; done
kill "$GPU" 2>/dev/null || true
tail -n 2 out/*.$TAG.log
[ "$fail" = 0 ] || { echo "a run failed"; exit 1; }
cp out/gpu.log out/gpu.$TAG.log
tar czf out.$TAG.tgz out/*.$TAG.json out/*.$TAG.log out/state.$TAG.pt out/ask.$TAG.pt
echo "done: out.$TAG.tgz"
"""


def add_tree(z: zipfile.ZipFile, src: Path, arc: str, suffixes: tuple[str, ...] | None = None) -> int:
    n = 0
    for path in sorted(src.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and (suffixes is None or path.suffix in suffixes):
            z.write(path, f"{arc}/{path.relative_to(src)}")
            n += 1
    return n


def pack(state_snapshot: Path, ask_snapshot: Path, out: Path) -> dict[str, int]:
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        counts["code"] = add_tree(z, ROOT, "sense", (".py",))
        counts["base"] = add_tree(z, DECISION_BASE, f"trained/{DECISION_BASE.relative_to(DATA)}")
        z.write(ASK_TOKENIZER, f"trained/{ASK_TOKENIZER.relative_to(DATA)}")
        for path in (TAUGHT_PACKS, CASES):
            z.write(path, f"data/ask/{path.name}")
        counts["practices"] = add_tree(z, PRACTICES, "practices", (".toml",))
        counts["state"] = add_tree(z, state_snapshot, "snapshots/state")
        counts["ask"] = add_tree(z, ask_snapshot, "snapshots/ask")
        z.writestr("run.sh", RUN_SH)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("state_snapshot", type=Path)
    parser.add_argument("ask_snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    counts = pack(args.state_snapshot, args.ask_snapshot, args.out)
    print({**counts, "mb": round(args.out.stat().st_size / 2**20, 1)})


if __name__ == "__main__":
    main()
