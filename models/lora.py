"""LoRA for the linear layers of a line model, and per-writer adapter files (spec 027)."""
from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

TARGETS = ("attn.qkv", "attn.proj", "ffn1", "ffn2")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update ``(x A^T) B^T * alpha / rank``."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be at least 1")
        self.base = base.requires_grad_(False)
        self.rank, self.alpha, self.scale = rank, alpha, alpha / rank
        like = base.weight
        self.lora_a = nn.Parameter(like.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(like.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + nn.functional.linear(nn.functional.linear(x, self.lora_a), self.lora_b) * self.scale

    def merged(self) -> nn.Linear:
        out = copy.deepcopy(self.base)
        with torch.no_grad():
            out.weight += (self.lora_b @ self.lora_a) * self.scale
        return out.requires_grad_(True)


def _replace(model: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent), leaf, module)


def add_lora(model: nn.Module, rank: int = 8, alpha: float = 16,
             targets: Sequence[str] = TARGETS) -> list[str]:
    """Freeze ``model`` and wrap, in place, the linear layers whose dotted name holds one of ``targets``."""
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError("the model already has LoRA layers")
    names = [name for name, m in model.named_modules()
             if isinstance(m, nn.Linear) and any(f".{t}." in f".{name}." for t in targets)]
    if not names:
        raise ValueError(f"no linear layer matches {list(targets)}")
    model.requires_grad_(False)
    for name in names:
        _replace(model, name, LoRALinear(model.get_submodule(name), rank, alpha))
    return names


def merge_lora(model: nn.Module) -> nn.Module:
    """A copy of ``model`` with every LoRA update added into its linear layer."""
    out = copy.deepcopy(model)
    for name in [n for n, m in out.named_modules() if isinstance(m, LoRALinear)]:
        _replace(out, name, out.get_submodule(name).merged())
    return out.requires_grad_(True)


def file_sha256(path: Path | str) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def save_adapter(model: nn.Module, path: Path | str, base_sha256: str) -> None:
    """Write only the LoRA weights, their settings and the base checkpoint's hash."""
    layers = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    if not layers:
        raise ValueError("the model has no LoRA layers")
    first = next(iter(layers.values()))
    state = {f"{n}.{key}": getattr(m, key).detach().cpu().clone()
             for n, m in layers.items() for key in ("lora_a", "lora_b")}
    torch.save({"base_sha256": base_sha256, "rank": first.rank, "alpha": first.alpha,
                "layers": list(layers), "state": state}, path)


def load_adapter(model: nn.Module, path: Path | str, base_sha256: str) -> nn.Module:
    """Add the adapter of ``path`` to ``model``; ``base_sha256`` is the hash of the checkpoint it came from."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["base_sha256"] != base_sha256:
        raise ValueError("this adapter was trained on another base checkpoint")
    add_lora(model, data["rank"], data["alpha"], targets=data["layers"])
    with torch.no_grad():
        for name, value in data["state"].items():
            model.get_parameter(name).copy_(value)
    return model
