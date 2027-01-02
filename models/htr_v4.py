"""HTR v4 line reader: a Conformer-CTC whose output for a line does not depend on batch padding (Spec 014).

v3 normalised over whole feature maps (GroupNorm) and averaged over the full width (squeeze-excite), so the
grey padding of a batch changed every line in it. Here every layer sees either one position or valid
positions only. Intermediate CTC predictions are fed back into the encoder (self-conditioned CTC,
Nozaki & Komatsu 2021), in training and in the exported model alike.
"""
from __future__ import annotations

import copy
import math
import random
from collections.abc import Iterator, Sequence
from typing import Any

V4_ARCHITECTURE = "masked_conformer_ctc"
V4_VERSION = "4.1"  # 4.0 had a per-pixel LayerNorm in the ResNet stem and did not learn
V4_TARGET_HEIGHT = 64
V4_AUX_WEIGHT = 0.2  # for each of the two self-conditioning outputs
STEMS = ("resnet", "convnext")
STRIDE = 4


def build_v4_model_classes(v3_classes: tuple[Any, ...]) -> tuple[Any, Any]:
    """(model, ONNX wrapper). ``v3_classes`` is ``train_htr.build_v3_model_classes()``: attention, SpecAugment
    and stochastic depth are shared with v3."""
    import torch
    import torch.nn as nn

    spec_augment, drop_path_cls, _rope, attention = v3_classes[:4]

    class ChannelNorm(nn.Module):
        """LayerNorm over channels at each pixel of (B, C, H, W)."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    class MaskedGroupNorm2d(nn.Module):
        """GroupNorm of (B, C, H, W) whose mean and variance come from valid columns only.

        Unlike ``ChannelNorm`` it keeps how strong a pixel is compared with the rest of the line. In the ResNet
        stem that decides whether the model learns (SC-014-19).
        """

        def __init__(self, channels: int, groups: int = 8, eps: float = 1e-5) -> None:
            super().__init__()
            if channels % groups:
                raise ValueError(f"{channels} channels do not divide into {groups} groups")
            self.groups, self.eps = groups, eps
            self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            channels, height, per_group = x.shape[1], x.shape[2], x.shape[1] // self.groups
            x, valid = x.float(), valid.float()  # sums over a line do not fit in half precision
            count = (valid.sum(dim=(1, 2, 3)) * height * per_group).clamp(min=1.0).view(-1, 1, 1)

            def group_mean(values: torch.Tensor) -> torch.Tensor:
                total = values.sum(dim=(2, 3)).reshape(-1, self.groups, per_group).sum(dim=2, keepdim=True)
                return (total / count).expand(-1, -1, per_group).reshape(-1, channels, 1, 1)

            centred = (x - group_mean(x * valid)) * valid
            return (centred / torch.sqrt(group_mean(centred * centred) + self.eps) * self.weight + self.bias) * valid

    class MaskedSE(nn.Module):
        """Squeeze-and-excitation averaged over valid pixels."""

        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            hidden = max(8, channels // reduction)
            self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels), nn.Sigmoid())

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            mean = (x * valid).mean(dim=2).sum(dim=2) / valid.sum(dim=(1, 2, 3)).clamp(min=1.0).unsqueeze(1)
            return x * self.fc(mean).unsqueeze(2).unsqueeze(3)

    class MaskedResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, dropout2d: float) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
            self.norm1 = MaskedGroupNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.norm2 = MaskedGroupNorm2d(out_ch)
            self.se = MaskedSE(out_ch)
            self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
            self.norm_skip = MaskedGroupNorm2d(out_ch)
            self.act = nn.GELU()
            self.drop = nn.Dropout2d(dropout2d)

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            x = x * valid
            out = self.drop(self.act(self.norm1(self.conv1(x), valid)))
            out = self.se(self.norm2(self.conv2(out), valid), valid)
            return self.act(out + self.norm_skip(self.skip(x), valid)) * valid

    class MaskedStem(nn.Module):
        """(B, 1, 64, W) to (B, 128, 4, W / 4)."""

        def __init__(self, dropout2d: float) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 32, 3, padding=1, bias=False)
            self.norm = MaskedGroupNorm2d(32)
            self.act = nn.GELU()
            self.blocks = nn.ModuleList(
                [MaskedResBlock(a, b, dropout2d) for a, b in ((32, 64), (64, 96), (96, 128))]
            )
            self.pool = nn.MaxPool2d((2, 2))
            self.pool_height = nn.MaxPool2d((2, 1))

        @staticmethod
        def _widen(valid: torch.Tensor, times: int) -> torch.Tensor:
            """(B, 1, 1, T) mask at ``times`` the horizontal resolution."""
            b, t = valid.shape[0], valid.shape[3]
            return valid.reshape(b, 1, 1, t, 1).expand(b, 1, 1, t, times).reshape(b, 1, 1, t * times)

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            full, half = self._widen(valid, 4), self._widen(valid, 2)
            x = self.pool(self.act(self.norm(self.conv(x * full), full)))
            x = self.pool(self.blocks[0](x, half))
            x = self.pool_height(self.blocks[1](x, valid))
            return self.pool_height(self.blocks[2](x, valid))

    class MaskedConvNeXtBlock(nn.Module):
        def __init__(self, channels: int, dropout2d: float) -> None:
            super().__init__()
            self.dw = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
            self.norm = ChannelNorm(channels)
            self.widen = nn.Conv2d(channels, 4 * channels, 1)
            self.act = nn.GELU()
            self.narrow = nn.Conv2d(4 * channels, channels, 1)
            self.drop = nn.Dropout2d(dropout2d)

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            h = self.narrow(self.act(self.widen(self.norm(self.dw(x)))))
            return (x + self.drop(h)) * valid

    class MaskedConvNeXtStem(nn.Module):
        """(B, 1, 64, W) to (B, 128, 4, W / 4). Strides equal kernels, so no step mixes line and padding."""

        def __init__(self, dropout2d: float) -> None:
            super().__init__()
            steps = ((1, 64, (4, 2)), (64, 96, (2, 2)), (96, 128, (2, 1)))
            self.down = nn.ModuleList([nn.Conv2d(a, b, k, stride=k) for a, b, k in steps])
            self.norms = nn.ModuleList([ChannelNorm(b) for _, b, _ in steps])
            self.stages = nn.ModuleList(
                [nn.ModuleList([MaskedConvNeXtBlock(b, dropout2d) for _ in range(2)]) for _, b, _ in steps]
            )

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            x = x * MaskedStem._widen(valid, 4)
            for down, norm, blocks, mask in zip(
                self.down, self.norms, self.stages, (MaskedStem._widen(valid, 2), valid, valid), strict=True
            ):
                x = norm(down(x)) * mask
                for block in blocks:
                    x = block(x, mask)
            return x

    class MaskedConvModule(nn.Module):
        def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
            super().__init__()
            if kernel_size % 2 == 0:
                raise ValueError(f"kernel_size must be odd, got {kernel_size}")
            self.norm = nn.LayerNorm(d_model)
            self.pw1 = nn.Linear(d_model, 2 * d_model)
            self.glu = nn.GLU(dim=-1)
            self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
            self.norm_dw = nn.LayerNorm(d_model)
            self.act = nn.SiLU()
            self.pw2 = nn.Linear(d_model, d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            h = self.glu(self.pw1(self.norm(x))) * valid
            h = self.dw(h.transpose(1, 2)).transpose(1, 2)
            return self.drop(self.pw2(self.act(self.norm_dw(h))))

    class MaskedConformerBlock(nn.Module):
        def __init__(self, d_model: int, nhead: int, dim_feedforward: int, kernel_size: int, dropout: float,
                     drop_path: float, max_seq_len: int) -> None:
            super().__init__()

            def feed_forward() -> nn.Module:
                return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, dim_feedforward), nn.SiLU(),
                                     nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout))

            self.ffn1, self.ffn2 = feed_forward(), feed_forward()
            self.norm_attn = nn.LayerNorm(d_model)
            self.attn = attention(d_model=d_model, nhead=nhead, dropout=dropout, max_seq_len=max_seq_len)
            self.conv = MaskedConvModule(d_model, kernel_size, dropout)
            self.final_norm = nn.LayerNorm(d_model)
            self.drop_path = drop_path_cls(drop_path)

        def forward(self, x: torch.Tensor, valid: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
            x = x + 0.5 * self.drop_path(self.ffn1(x))
            x = x + self.drop_path(self.attn(self.norm_attn(x), key_padding_mask=padding))
            x = x + self.drop_path(self.conv(x, valid))
            x = x + 0.5 * self.drop_path(self.ffn2(x))
            return self.final_norm(x) * valid

    class MaskedConformerHTR(nn.Module):
        """(B, 1, 64, W) and a (B, W / 4) mask that is True on padding, to (T, B, classes) logits.

        With ``return_aux`` also the list of intermediate logits. The main output is the same either way.
        """

        takes_padding_mask = True
        has_aux_output = True
        line_mode = False  # set by to_line_mode

        def __init__(self, num_classes: int, d_model: int = 320, nhead: int = 8, num_layers: int = 6,
                     dim_feedforward: int = 1280, conv_kernel_size: int = 15, dropout: float = 0.15,
                     drop_path: float = 0.15, max_seq_len: int = 2048, self_condition: bool = True, stem: str = "resnet") -> None:
            """``self_condition=False`` keeps one auxiliary CTC output in the middle, as v3 has, and feeds nothing back."""
            super().__init__()
            if stem not in STEMS:
                raise ValueError(f"stem must be one of {STEMS}, got {stem!r}")
            # after layers 2 and 4 of 6, or after layer 3 without self-conditioning
            after = (num_layers // 3, 2 * num_layers // 3) if self_condition else (num_layers // 2,)
            self.aux_after = tuple(sorted({n for n in after if 0 < n < num_layers}))
            self.stem = (MaskedStem if stem == "resnet" else MaskedConvNeXtStem)(dropout * 0.5)
            self.proj = nn.Sequential(nn.Linear(128 * 4, d_model), nn.LayerNorm(d_model))
            self.spec_aug = spec_augment()
            self.blocks = nn.ModuleList([
                MaskedConformerBlock(d_model, nhead, dim_feedforward, conv_kernel_size, dropout,
                                     drop_path * i / max(1, num_layers - 1), max_seq_len)
                for i in range(num_layers)
            ])
            self.head = nn.Linear(d_model, num_classes)
            self.condition = nn.Linear(num_classes, d_model) if self_condition else None

        def set_onnx_export_mode(self, enabled: bool) -> None:
            for block in self.blocks:
                block.attn.onnx_export_mode = bool(enabled)
                block.attn.rope.onnx_export_mode = bool(enabled)

        def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None, return_aux: bool = False):
            if key_padding_mask is None:
                if self.training:
                    raise ValueError("v4 must be trained with a padding mask: use the line collate function")
                key_padding_mask = torch.zeros(x.shape[0], x.shape[3] // STRIDE, dtype=torch.bool, device=x.device)
            if not torch.jit.is_tracing() and x.shape[3] != key_padding_mask.shape[1] * STRIDE:
                raise ValueError(f"width {x.shape[3]} does not fit a mask of {key_padding_mask.shape[1]} steps of {STRIDE} pixels")
            padding = key_padding_mask.to(torch.bool)
            keep = (~padding).to(x.dtype)
            feat = self.stem(x, keep.unsqueeze(1).unsqueeze(1))
            b, c, h, t = feat.shape
            valid = keep.unsqueeze(2)
            seq = self.spec_aug(self.proj(feat.reshape(b, c * h, t).permute(0, 2, 1))) * valid

            if self.line_mode:
                padding = None  # nothing to hide from attention in a single line, and masking costs time

            aux: list[torch.Tensor] = []
            for i, block in enumerate(self.blocks, start=1):
                seq = block(seq, valid, padding)
                if i in self.aux_after:
                    logits = self.head(seq)
                    aux.append(logits.permute(1, 0, 2))
                    if self.condition is not None:
                        seq = seq + self.condition(torch.softmax(logits, dim=-1)) * valid
            out = self.head(seq).permute(1, 0, 2)
            return (out, aux) if return_aux else out

    class MaskedConformerForONNX(nn.Module):
        """Inputs ``input`` and ``key_padding_mask``; one output, temperature-scaled probabilities."""

        def __init__(self, core: MaskedConformerHTR, temperature: float = 1.0) -> None:
            super().__init__()
            self.core = core
            self.temperature = max(0.5, min(3.0, float(temperature)))
            core.set_onnx_export_mode(True)

        def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.core(x, key_padding_mask) / self.temperature, dim=-1)

    return MaskedConformerHTR, MaskedConformerForONNX


# --- line mode (Spec 022) ---------------------------------------------------------------------------


def to_line_mode(model: Any) -> Any:
    """A copy of a v4 model whose stem uses ``nn.GroupNorm``, for reading one line without padding.

    The copy also gives attention no padding mask. The weights are the same. A padded batch must not go through the copy: the norm would see the padding.
    """
    import torch.nn as nn

    class LineGroupNorm(nn.GroupNorm):
        def forward(self, x, valid=None):  # the blocks still pass a mask, which a single line does not need
            return super().forward(x.float())

    def replace(module: Any) -> None:
        for name, child in module.named_children():
            if type(child).__name__ != "MaskedGroupNorm2d":
                replace(child)
                continue
            norm = LineGroupNorm(child.groups, child.weight.numel(), eps=child.eps)
            norm.to(child.weight.device, child.weight.dtype).train(child.training)
            norm.weight.data.copy_(child.weight.detach().flatten())
            norm.bias.data.copy_(child.bias.detach().flatten())
            setattr(module, name, norm)

    line = copy.deepcopy(model)
    replace(line)
    line.line_mode = True
    return line


# --- dataset shares ---------------------------------------------------------------------------------


def parse_shares(text: str) -> dict[str, float]:
    """"iam=0.5,bentham=0.4,synthetic=0.1", which must add up to 1."""
    shares: dict[str, float] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, value = part.partition("=")
        if name.strip().lower() in shares:
            raise ValueError(f"dataset {name!r} is given twice")
        shares[name.strip().lower()] = float(value)
    if not shares or min(shares.values()) < 0 or abs(sum(shares.values()) - 1.0) > 1e-6:
        raise ValueError(f"dataset shares must be positive and add up to 1, got {text!r}")
    return {k: v for k, v in shares.items() if v > 0}


class ShareBatchSampler:
    """Batches with a fixed share of lines from each dataset and a fixed number of steps per epoch.

    An "epoch" is ``steps`` batches, not a pass over the data. Every dataset is walked through in its own
    shuffled order across epochs, so all its lines are used before any is repeated. Batches hold lines of
    similar width. The order depends only on the seed and the epoch, so a resumed run continues it.
    """

    def __init__(self, datasets: Sequence[str], widths: Sequence[float], shares: dict[str, float],
                 batch_size: int, steps: int, seed: int = 0) -> None:
        if len(datasets) != len(widths):
            raise ValueError("datasets and widths differ in length")
        if batch_size < 1 or steps < 1:
            raise ValueError("batch_size and steps must be at least 1")
        self.groups: dict[str, list[int]] = {name: [] for name in shares}
        for i, name in enumerate(datasets):
            if name not in self.groups:
                raise ValueError(f"dataset {name!r} was loaded but has no share")
            self.groups[name].append(i)
        empty = [name for name, rows in self.groups.items() if not rows]
        if empty:
            raise ValueError(f"no training lines for {empty}; their share would silently go to the others")
        self.widths = [float(w) for w in widths]
        self.batch_size, self.steps, self.seed, self.epoch = int(batch_size), int(steps), int(seed), 0
        total = self.batch_size * self.steps
        exact = {name: share * total for name, share in shares.items()}
        self.counts = {name: math.floor(v) for name, v in exact.items()}
        by_remainder = sorted(exact, key=lambda n: exact[n] - self.counts[n], reverse=True)
        for name in by_remainder[: total - sum(self.counts.values())]:
            self.counts[name] += 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps

    def _draw(self, name: str) -> list[int]:
        rows, need = self.groups[name], self.counts[name]
        start = self.epoch * need
        out: list[int] = []
        while len(out) < need:
            at = start + len(out)
            order = list(rows)
            random.Random(f"{self.seed}|{name}|{at // len(rows)}").shuffle(order)
            out += order[at % len(rows):][: need - len(out)]
        return out

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(f"{self.seed}|epoch|{self.epoch}")
        picked = [i for name in self.groups for i in self._draw(name)]
        spread = max(self.widths) - min(self.widths)
        picked.sort(key=lambda i: self.widths[i] + rng.uniform(-0.05, 0.05) * spread)
        batches = [picked[k:k + self.batch_size] for k in range(0, len(picked), self.batch_size)]
        rng.shuffle(batches)
        yield from batches
