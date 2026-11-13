"""Verify a sense-e bundle (sense-e-bundle.md §6): its files' digests, its schema and normalizer, its heads laid out
on the graph's width, every golden row read again to 1e-4, and each row's outputs the same alone as in one batch.

    python -m sense.e.verify <bundle dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from sense.core.jsonl import read_jsonl
from sense.core.onnx_int8 import sha256_file
from sense.e.bundle import EmbeddingBundle
from sense.e.export import GOLDEN_FILE, NORMALIZER, SCHEMA

TOLERANCE = 1e-4


def close(a: Any, b: Any) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=TOLERANCE, rtol=0))


def manifest_errors(bundle_dir: Path, m: dict[str, Any]) -> list[str]:
    errors = [f"schema {m.get('schema')} is not {SCHEMA}"] if m.get("schema") != SCHEMA else []
    if m.get("normalizer") != NORMALIZER:
        errors.append(f"normalizer {m.get('normalizer')} is not {NORMALIZER}")
    for name, f in m["files"].items():
        path = bundle_dir / f["path"]
        if not path.exists():
            errors.append(f"{name}: {f['path']} is missing")
        elif sha256_file(path) != f["sha256"]:
            errors.append(f"{name}: {f['path']} does not match its sha256")
    return errors


def golden_errors(bundle: EmbeddingBundle, rows: list[dict[str, Any]]) -> list[str]:
    errors = []
    width = sum(len(h["classes"]) for h in bundle.manifest["heads"] if "offset" in h)
    for i, r in enumerate(rows):
        if r["kind"] == "normalize":
            if bundle.normalized(r["raw"]) != r["normalized"]:
                errors.append(f"row {i}: normalizes differently")
        elif r["kind"] in ("ask", "document"):
            if bundle.row(r["kind"], r["text"]) != r["input_ids"]:
                errors.append(f"row {i}: input_ids differ")
            emb, heads = bundle.embed(r["kind"], [r["text"]])
            if not close(emb[0], r["embedding"]):
                errors.append(f"row {i}: embedding differs by more than {TOLERANCE}")
            if r["kind"] == "ask":
                if heads.shape[1] != width or not close(heads[0], r["heads"]):
                    errors.append(f"row {i}: heads differ")
                if bundle.ask(r["text"]) != r["answers"]:
                    errors.append(f"row {i}: answers differ")
        elif r["kind"] == "ranking":
            p = bundle.similarity("rule_relevance", r["ask"], r["rules"])
            sure = bundle.heads["rule_relevance"]["sure"]
            if not close(p, r["p"]) or [t for t, x in zip(r["rules"], p) if x >= sure] != r["ticked"]:
                errors.append(f"row {i}: the ranking differs")
        elif r["kind"] == "plan_pick":
            p, pick = bundle.plan_pick(r["ask"], r["candidates"])
            if not close(p, r["p"]) or pick != r["pick"]:
                errors.append(f"row {i}: the plan pick differs")
    return errors


def independence_errors(bundle: EmbeddingBundle, rows: list[dict[str, Any]]) -> list[str]:
    texts = [(r["kind"], r["text"]) for r in rows if r["kind"] in ("ask", "document")]
    together, heads = bundle.run([bundle.row(k, t) for k, t in texts])
    errors = []
    for i, (k, t) in enumerate(texts):
        alone, alone_heads = bundle.embed(k, [t])
        if not close(alone[0], together[i]) or not close(alone_heads[0], heads[i]):
            errors.append(f"{k} {t[:40]!r}: its outputs move with its batch")
    return errors


def verify_embedding_dir(bundle_dir: Path) -> list[str]:
    m = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    errors = manifest_errors(bundle_dir, m)
    if errors:
        return errors
    bundle = EmbeddingBundle(bundle_dir)
    rows = list(read_jsonl(bundle_dir / GOLDEN_FILE))
    return golden_errors(bundle, rows) + independence_errors(bundle, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    errors = verify_embedding_dir(parser.parse_args().bundle)
    for e in errors:
        print(e)
    print("bundle verified" if not errors else f"{len(errors)} errors")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
