"""Tests for sense/e/texts.py and sense/e/model.py: what sense-e reads, and the embedder with its Ask heads."""
import torch

from sense.e.model import HEAD_SPECS, HEAD_WIDTH, load_base
from sense.e.texts import MAX_TOKENS, PROMPTS, leaf_tokenizer, rule_text, token_ids


def test_a_rule_reads_as_its_label_and_when():
    assert rule_text("Simplest Model", "The work introduces a model.") == "Simplest Model: The work introduces a model."


def test_an_ask_reads_behind_its_prompt_and_is_cut_from_the_end_keeping_its_start():
    tok = leaf_tokenizer()
    ids = token_ids(tok, "ask", "Fix the parser")
    assert ids == tok.encode(PROMPTS["ask"] + "Fix the parser").ids
    assert ids[0] == tok.token_to_id("[CLS]") and ids[-1] == tok.token_to_id("[SEP]")
    long = token_ids(tok, "document", "word " * 500)
    assert len(long) == MAX_TOKENS["document"] and long[-1] == tok.token_to_id("[SEP]")
    assert long[:20] == token_ids(tok, "document", "word " * 30)[:20]


def test_the_heads_sit_side_by_side_in_the_ask_heads_order():
    assert [(h["name"], h["offset"], len(h["classes"])) for h in HEAD_SPECS] == [
        ("ask_task", 0, 9), ("ask_effects", 9, 4), ("ask_route", 13, 4)]
    assert HEAD_WIDTH == 17


def test_the_base_gives_a_unit_embedding_and_the_heads_and_a_row_does_not_depend_on_its_batch():
    tok = leaf_tokenizer()
    model = load_base().eval()
    rows = [token_ids(tok, "ask", "Fix the parser"), token_ids(tok, "document", "KISS: The change adds code.")]
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
    with torch.no_grad():
        emb, heads = model(ids, mask)
        alone, _ = model(ids[:1, : len(rows[0])], mask[:1, : len(rows[0])])
    assert emb.shape == (2, 768) and heads.shape == (2, HEAD_WIDTH)
    assert torch.allclose(emb.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(alone[0], emb[0], atol=1e-5)
