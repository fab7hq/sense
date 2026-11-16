"""A job's fixture in `data/` (spec/data.md §2): the prompt a writer or labeller is given, the structure its answer is
held to, the training row a build makes, and a public gold set.

A schema file is plain JSON Schema, except that a string value `"$name"` stands for what a call fills in: a count
(`"minItems": "$n"`) or a list (`"enum": "$rules"`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from sense.core.paths import ROOT

DATA = ROOT.parent / "data"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt(adapter: str, name: str, **slots: Any) -> str:
    """`data/<adapter>/<name>.md` with its `{slots}` filled."""
    return (DATA / adapter / f"{name}.md").read_text(encoding="utf-8").format(**slots)


def fill(node: Any, values: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        return {k: fill(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [fill(v, values) for v in node]
    if isinstance(node, str) and node.startswith("$"):
        if node[1:] not in values:
            raise KeyError(f"the schema needs {node}")
        return values[node[1:]]
    return node


def schema(adapter: str, name: str, **values: Any) -> dict[str, Any]:
    """`data/<adapter>/<name>.schema.json` with its `"$name"` values filled."""
    return fill(json.loads((DATA / adapter / f"{name}.schema.json").read_text(encoding="utf-8")), values)


def errors(value: Any, spec: dict[str, Any], where: str = "$") -> list[str]:
    """What in `value` breaks `spec`: the JSON Schema keywords the fixtures use (type, enum, const, required,
    properties, additionalProperties, items, minItems, maxItems, minLength, minimum, maximum, pattern, anyOf)."""
    import re
    out: list[str] = []
    kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    t = spec.get("type")
    if t is not None:
        allowed = t if isinstance(t, list) else [t]
        ok = any((k == "integer" and isinstance(value, int) and not isinstance(value, bool))
                 or (k == "number" and isinstance(value, (int, float)) and not isinstance(value, bool))
                 or (k in kinds and isinstance(value, kinds[k])) for k in allowed)
        if not ok:
            return [f"{where}: not {t}"]
    if "const" in spec and value != spec["const"]:
        out.append(f"{where}: not {spec['const']!r}")
    if "enum" in spec and value not in spec["enum"]:
        out.append(f"{where}: {value!r} not one of {spec['enum']}")
    if "anyOf" in spec and all(errors(value, s, where) for s in spec["anyOf"]):
        out.append(f"{where}: matches none of anyOf")
    if isinstance(value, str):
        if len(value) < spec.get("minLength", 0):
            out.append(f"{where}: shorter than {spec['minLength']}")
        if "pattern" in spec and not re.search(spec["pattern"], value):
            out.append(f"{where}: does not match {spec['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in spec and value < spec["minimum"]:
            out.append(f"{where}: below {spec['minimum']}")
        if "maximum" in spec and value > spec["maximum"]:
            out.append(f"{where}: above {spec['maximum']}")
    if isinstance(value, list):
        if len(value) < spec.get("minItems", 0) or len(value) > spec.get("maxItems", len(value)):
            out.append(f"{where}: {len(value)} items")
        if spec.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            out.append(f"{where}: items repeat")
        for i, v in enumerate(value):
            out += errors(v, spec.get("items", {}), f"{where}[{i}]")
    if isinstance(value, dict):
        props = spec.get("properties", {})
        out += [f"{where}: no {k}" for k in spec.get("required", []) if k not in value]
        for k, v in value.items():
            if k in props:
                out += errors(v, props[k], f"{where}.{k}")
            elif spec.get("additionalProperties") is False:
                out.append(f"{where}: unexpected {k}")
    return out


def row_schema(adapter: str, job: str) -> dict[str, Any]:
    return json.loads((DATA / adapter / job / "row.schema.json").read_text(encoding="utf-8"))


def gold(adapter: str, job: str) -> list[dict[str, Any]]:
    path = DATA / adapter / job / "gold.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fixture_digest(adapter: str, *names: str) -> str:
    """The digest of the prompts and schemas a reading answered, so a changed fixture marks its readings stale."""
    parts = []
    for name in names:
        for suffix in (".md", ".schema.json"):
            path = DATA / adapter / f"{name}{suffix}"
            if path.exists():
                parts.append(path.read_text(encoding="utf-8"))
    return digest("\n\0".join(parts))[:16]
