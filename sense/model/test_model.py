"""sense-xs end to end: two adapters on one base exported, read and verified; the mechanics, from untrained adapters."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sense.core.encoder import ask_tokenizer, new_ask_model, padded
from sense.core.jsonl import read_jsonl
from sense.core.paths import DECISION_BASE, DECISION_DATASET
from sense.model.state import one_per_class
from sense.state.jobs import entry_examples, screen_examples, turn_end_examples
from sense.model.adapter import ALPHA, RANK, ExportModel, LoRALinear, add_adapter, load_adapter, save_adapter
from sense.model.bundle import XsBundle
from sense.model.export import export_bundle
from sense.model.rows import memory_term
from sense.model.verify import verify_bundle

REPLIES = [{"text": "Done. Tests pass.", "asks": False}, {"text": "Which plan do you want, A or B?", "asks": True},
           {"text": "Committed.", "asks": False}, {"text": "Should I also update the docs?", "asks": True}]
ASKS = [("Add a dry-run flag to the deploy script.", ["implement"], ["read", "write"], "direct"),
        ("Why does the nightly job time out?", ["diagnose"], ["read", "execute"], "direct"),
        ("Plan the migration of the billing tables.", ["plan"], ["read"], "plan"),
        ("Review the retry change in the order client.", ["review"], ["read"], "review")] * 3


def rows_for(model, text="Fix the flaky test.", question="asks to change code"):
    tok = ask_tokenizer()
    from sense.core.encoder import question_row_ids
    return padded([question_row_ids(tok, text, question)], torch.device("cpu"))


def test_a_new_adapter_answers_as_the_base():
    torch.manual_seed(0)
    base = new_ask_model(DECISION_BASE).eval()
    adapted = add_adapter(new_ask_model(DECISION_BASE)).eval()
    with torch.no_grad():
        assert torch.allclose(base(*rows_for(base))[0], adapted(*rows_for(adapted))[0], atol=1e-6)
    wrapped = [m for m in adapted.modules() if isinstance(m, LoRALinear)]
    assert len(wrapped) == 72
    assert all(not p.requires_grad for n, p in adapted.named_parameters() if not (n.endswith((".A", ".B")) or ".pooler." in n or ".classifier." in n))


def test_the_export_model_gives_the_adapters_logit(tmp_path):
    torch.manual_seed(1)
    model = add_adapter(new_ask_model(DECISION_BASE))
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.B.normal_(0, 0.02)
    path = save_adapter(model, tmp_path / "a.pt", "ask", RANK, ALPHA, DECISION_BASE, {})
    loaded, ckpt = load_adapter(path)
    ids, mask = rows_for(loaded)
    with torch.no_grad():
        assert torch.allclose(loaded(ids, mask)[0], model.eval()(ids, mask)[0], atol=1e-6)
        assert torch.allclose(ExportModel(loaded).eval()(ids, mask), loaded(ids, mask)[0], atol=1e-5)
    assert ckpt["adapter"] == "ask"


def test_memory_term_leans_with_the_counts():
    assert memory_term(0, 0, 1.0) == 0.0
    assert memory_term(5, 5, 1.0) > 0 > memory_term(0, 5, 1.0)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from sense.ask.rules import CONVENTION_RULE_IDS, PRACTICES, rule_documents
    tmp = tmp_path_factory.mktemp("xs")
    torch.manual_seed(0)
    state = save_adapter(add_adapter(new_ask_model(DECISION_BASE)), tmp / "state.pt", "state", RANK, ALPHA, DECISION_BASE, {})
    ask_model = add_adapter(new_ask_model(DECISION_BASE))
    with torch.no_grad():
        for m in ask_model.modules():
            if isinstance(m, LoRALinear):
                m.B.normal_(0, 0.02)
    ask = save_adapter(ask_model, tmp / "ask.pt", "ask", RANK, ALPHA, DECISION_BASE, {})
    snap = tmp / "snapshot"
    (snap / "rows").mkdir(parents=True)
    rules = sorted(r for r in rule_documents(PRACTICES) if r not in CONVENTION_RULE_IDS)[:6]
    heads = [{"ask": f"a{i}", "text": t, "task": task, "effects": eff, "route": route, "route_ambiguous": False, "chosen_route": None,
              "chosen_plan": None, "source": "written", "pack": "software-development", "split": "calibration"}
             for i, (t, task, eff, route) in enumerate(ASKS)]
    write_jsonl(snap / "rows" / "heads.jsonl", heads)
    write_jsonl(snap / "rows" / "rules.jsonl", [{"ask": a["ask"], "rule": r, "relevant": (i + j) % 3 == 0, "split": "calibration"}
                                                for i, a in enumerate(heads) for j, r in enumerate(rules)])
    write_jsonl(snap / "rows" / "plan.jsonl", [{"ask": a["ask"], "text": a["text"], "split": "calibration", "plan": f"plan-{i % 3}",
                                                "candidates": [{"slug": f"plan-{j}", "text": f"plan-{j}: Plan {j}: about {a['text']}"} for j in range(3)]}
                                               for i, a in enumerate(heads)])
    frames = one_per_class(read_jsonl(DECISION_DATASET / "labeled_surface.jsonl"))
    entries = one_per_class(read_jsonl(DECISION_DATASET / "labeled_conversation.jsonl"))
    calibration = {"surface": screen_examples(frames), "conversation": entry_examples(entries, ask_tokenizer()), "turn_end": turn_end_examples(REPLIES)}
    out = tmp / "bundle"
    result = export_bundle(state, ask, snap, snap, out, state_calibration=calibration, frames=[r["frame"] for r in frames], entries=entries)
    return out, result


def test_the_bundle_verifies(built):
    out, result = built
    assert verify_bundle(out) == []
    assert result["adapter_tensors"] == 148


def test_switching_adapters_on_one_session_gives_each_its_own_answers(built):
    bundle = XsBundle(built[0])
    rows = bundle.view("state").rows("Fix the flaky test.", ["asks to change code", "the agent is working"])
    state, ask, again = bundle.run("state", rows), bundle.run("ask", rows), bundle.run("state", rows)
    assert np.abs(state - ask).max() > 1e-3
    assert np.array_equal(state, again)


def test_a_changed_golden_logit_fails_verify(built, tmp_path):
    import shutil
    out = tmp_path / "b"
    shutil.copytree(built[0], out)
    lines = (out / "golden_vectors.jsonl").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if '"head": "plan"' in l)
    row = json.loads(lines[i])
    row["logits"][0] += 0.01
    lines[i] = json.dumps(row)
    (out / "golden_vectors.jsonl").write_text("\n".join(lines) + "\n")
    assert any("plan" in e for e in verify_bundle(out))
