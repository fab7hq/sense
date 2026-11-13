"""sense-e's model (sense-e-bundle.md §1): mdbr-leaf-ir's encoder, mean pooling, its dense layer to 768 and unit
length give the embedding; one linear layer on the embedding gives the Ask heads' logits side by side.

Rules and plans are scored by similarity, `σ(scale · (cos − bias))`, with a scale and bias learnt for each."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel

from sense.core.paths import LEAF_BASE
from sense.e.asks import ASK_HEADS, QUESTION_HEADS

DIM = 768


def head_specs() -> list[dict[str, Any]]:
    specs, offset = [], 0
    for name in QUESTION_HEADS:
        kind, classes = ASK_HEADS[name]
        specs.append({"name": name, "kind": kind, "classes": classes, "offset": offset})
        offset += len(classes)
    return specs


HEAD_SPECS = head_specs()
HEAD_WIDTH = sum(len(h["classes"]) for h in HEAD_SPECS)


class AskEmbedder(nn.Module):
    def __init__(self, encoder: nn.Module, dense: nn.Linear) -> None:
        super().__init__()
        self.encoder, self.dense = encoder, dense
        self.heads = nn.Linear(DIM, HEAD_WIDTH)
        self.rule_scale, self.rule_bias = nn.Parameter(torch.tensor(20.0)), nn.Parameter(torch.tensor(0.5))
        self.plan_scale, self.plan_bias = nn.Parameter(torch.tensor(20.0)), nn.Parameter(torch.tensor(0.5))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=torch.zeros_like(input_ids)).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        embedding = F.normalize(self.dense(pooled), dim=-1)
        return embedding, self.heads(embedding)


def split_heads(logits: torch.Tensor) -> dict[str, torch.Tensor]:
    return {h["name"]: logits[:, h["offset"] : h["offset"] + len(h["classes"])] for h in HEAD_SPECS}


def similarity_logit(cos: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return scale * (cos - bias)


def _dense(base: Path) -> nn.Linear:
    weights = load_file(str(base / "2_Dense" / "model.safetensors"))
    dense = nn.Linear(weights["linear.weight"].shape[1], weights["linear.weight"].shape[0])
    dense.load_state_dict({"weight": weights["linear.weight"], "bias": weights["linear.bias"]})
    return dense


def load_base(base: Path = LEAF_BASE) -> AskEmbedder:
    return AskEmbedder(AutoModel.from_pretrained(str(base), add_pooling_layer=False), _dense(base))


def save_model(model: AskEmbedder, path: Path, training: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "training": training}, path)
    return path


def load_model(checkpoint: Path, base: Path = LEAF_BASE) -> AskEmbedder:
    """A trained model: the base's shape, the checkpoint's weights."""
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(base)), add_pooling_layer=False)
    model = AskEmbedder(encoder, _dense(base))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    return model.eval()
