"""sense-xs's adapter (spec/sense-xs.md §1): a low-rank update on every linear layer of the frozen base's encoder,
and a classification head of its own; the base never changes.

An adapter's checkpoint holds only what it trains, with its rank and the base it was trained on, so it loads onto
the one base every adapter shares.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from sense.core.encoder import SenseAskModel, new_ask_model
from sense.core.onnx_int8 import sha256_file
from sense.core.paths import DECISION_BASE

RANK = 16
ALPHA = 32.0
# The head every adapter trains beside its low-rank updates.
HEAD = ("net.pooler.", "net.classifier.")


class LoRALinear(nn.Module):
    """`W·x + (alpha / r)·B·(A·x)`; `B` starts at zero, so a new adapter answers as the base does."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def base_sha256(base: Path = DECISION_BASE) -> str:
    return sha256_file(Path(base) / "model.safetensors")


def add_adapter(model: SenseAskModel, rank: int = RANK, alpha: float = ALPHA) -> SenseAskModel:
    """Freezes the model, wraps each encoder layer's linear layers, and trains them and the head."""
    for p in model.parameters():
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and ".encoder.layer." in name:
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, LoRALinear(module, rank, alpha))
    for name, p in model.named_parameters():
        if name.startswith(HEAD):
            p.requires_grad_(True)
    return model


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def save_adapter(model: nn.Module, path: Path, name: str, rank: int, alpha: float, base: Path | str, training: dict[str, Any]) -> Path:
    torch.save({"adapter": name, "rank": rank, "alpha": alpha, "base_sha256": base_sha256(Path(base)),
                "state": adapter_state(model), "training": training}, path)
    return path


def load_adapter(path: Path, base: Path | str = DECISION_BASE) -> tuple[SenseAskModel, dict[str, Any]]:
    """The base with the adapter's tensors in place; refuses an adapter trained on another base."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["base_sha256"] != base_sha256(Path(base)):
        raise ValueError(f"{path} was trained on another base ({ckpt['base_sha256'][:12]})")
    model = add_adapter(new_ask_model(base), ckpt["rank"], ckpt["alpha"])
    missing = set(ckpt["state"]) - {n for n, _ in model.named_parameters()}
    if missing:
        raise ValueError(f"{path} names tensors the base lacks, such as {sorted(missing)[0]}")
    model.load_state_dict(ckpt["state"], strict=False)
    return model.eval(), ckpt


class ExportLoRA(nn.Module):
    """`W·x + s·(x·A)·B` with `A` [in, r] and `B` [r, out]: no transpose sits between an adapter tensor and its product,
    so each stays a named tensor in the graph."""

    def __init__(self, lora: LoRALinear) -> None:
        super().__init__()
        self.base, self.scale = lora.base, lora.scale
        self.A = nn.Parameter(lora.A.detach().T.contiguous())
        self.B = nn.Parameter(lora.B.detach().T.contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + torch.matmul(torch.matmul(x, self.A), self.B) * self.scale


class ExportModel(nn.Module):
    """The encoder with an adapter, then its head as plain products: the pooler [in, in] and one yes-minus-no vector.
    Output: one logit per row."""

    def __init__(self, model: SenseAskModel) -> None:
        super().__init__()
        net = model.net
        if net.config.pooler_hidden_act != "gelu":
            raise ValueError(f"the head's activation is {net.config.pooler_hidden_act}, not gelu")
        for name, m in list(net.named_modules()):
            if isinstance(m, LoRALinear):
                parent, child = name.rsplit(".", 1)
                setattr(net.get_submodule(parent), child, ExportLoRA(m))
        self.encoder = net.deberta
        w, b = net.classifier.weight.detach(), net.classifier.bias.detach()
        self.pool_w = nn.Parameter(net.pooler.dense.weight.detach().T.contiguous())
        self.pool_b = nn.Parameter(net.pooler.dense.bias.detach().clone())
        self.cls_w = nn.Parameter((w[model.yes] - w[model.no]).unsqueeze(1).contiguous())
        self.cls_b = nn.Parameter((b[model.yes] - b[model.no]).reshape(1).clone())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        p = torch.nn.functional.gelu(torch.matmul(h, self.pool_w) + self.pool_b)
        return (torch.matmul(p, self.cls_w) + self.cls_b).squeeze(1)

    def adapter_names(self) -> list[str]:
        return sorted(n for n, _ in self.named_parameters() if n.endswith((".A", ".B")) or n.startswith(("pool_", "cls_")))

    def adapter_tensors(self) -> dict[str, np.ndarray]:
        names = set(self.adapter_names())
        return {n: p.detach().cpu().numpy().astype(np.float32) for n, p in self.named_parameters() if n in names}
