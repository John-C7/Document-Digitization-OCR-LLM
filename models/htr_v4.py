"""HTR v4 line reader: a Conformer-CTC whose output for a line does not depend on batch padding (Spec 014).

v3 normalised over whole feature maps (GroupNorm) and averaged over the full width (squeeze-excite), so the
grey padding of a batch changed every line in it. Here every layer sees either one position or valid
positions only. Intermediate CTC predictions are fed back into the encoder (self-conditioned CTC,
Nozaki & Komatsu 2021), in training and in the exported model alike.
"""
from __future__ import annotations

import bisect
import copy
import itertools
import math
import random
from collections.abc import Iterator, Sequence
from typing import Any

V4_ARCHITECTURE = "masked_conformer_ctc"
V4_VERSION = "4.1"  # 4.0 had a per-pixel LayerNorm in the ResNet stem and did not learn
V4_TARGET_HEIGHT = 64
V4_AUX_WEIGHT = 0.2  # for each of the two self-conditioning outputs
STEMS = ("resnet", "convnext", "slim")
STEM_CHANNELS = (32, 64, 96, 128)  # first convolution, then the three blocks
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

    class MaskedBatchNorm2d(nn.Module):
        """Batch norm of (B, C, H, W) whose statistics come from valid columns only (Spec 025).

        It reads each position with the same numbers after training, so ``fuse_for_export`` can fold it into the
        convolution before it.
        """

        def __init__(self, channels: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
            super().__init__()
            self.eps, self.momentum = eps, momentum
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
            self.register_buffer("running_mean", torch.zeros(channels))
            self.register_buffer("running_var", torch.ones(channels))

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            x, valid = x.float(), valid.float()
            if self.training:
                count = (valid.sum() * x.shape[2]).clamp(min=2.0)
                mean = (x * valid).sum(dim=(0, 2, 3)) / count
                var = (((x - mean.view(1, -1, 1, 1)) * valid) ** 2).sum(dim=(0, 2, 3)) / count
                with torch.no_grad():
                    self.running_mean.lerp_(mean.detach(), self.momentum)
                    self.running_var.lerp_(var.detach() * count / (count - 1), self.momentum)
            else:
                mean, var = self.running_mean, self.running_var
            scale = self.weight / torch.sqrt(var + self.eps)
            return ((x - mean.view(1, -1, 1, 1)) * scale.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)) * valid

    class MaskedSE(nn.Module):
        """Squeeze-and-excitation averaged over valid pixels."""

        def __init__(self, channels: int, reduction: int = 8, act: type = nn.GELU) -> None:
            super().__init__()
            hidden = max(8, channels // reduction)
            self.fc = nn.Sequential(nn.Linear(channels, hidden), act(), nn.Linear(hidden, channels), nn.Sigmoid())

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            mean = (x * valid).mean(dim=2).sum(dim=2) / valid.sum(dim=(1, 2, 3)).clamp(min=1.0).unsqueeze(1)
            return x * self.fc(mean).unsqueeze(2).unsqueeze(3)

    class MaskedResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, dropout2d: float, slim: bool = False) -> None:
            super().__init__()
            norm, act = (MaskedBatchNorm2d, nn.ReLU) if slim else (MaskedGroupNorm2d, nn.GELU)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
            self.norm1 = norm(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.norm2 = norm(out_ch)
            self.se = MaskedSE(out_ch, act=act)
            self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
            self.norm_skip = norm(out_ch)
            self.act = act()
            self.drop = nn.Dropout2d(dropout2d)

        def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            x = x * valid
            out = self.drop(self.act(self.norm1(self.conv1(x), valid)))
            out = self.se(self.norm2(self.conv2(out), valid), valid)
            return self.act(out + self.norm_skip(self.skip(x), valid)) * valid

    class MaskedStem(nn.Module):
        """(B, 1, 64, W) to (B, channels[3], 4, W / 4). ``slim`` is ReLU and a foldable batch norm."""

        def __init__(self, dropout2d: float, channels: tuple[int, ...] = STEM_CHANNELS, slim: bool = False) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, channels[0], 3, padding=1, bias=False)
            self.norm = (MaskedBatchNorm2d if slim else MaskedGroupNorm2d)(channels[0])
            self.act = nn.ReLU() if slim else nn.GELU()
            self.blocks = nn.ModuleList(
                [MaskedResBlock(a, b, dropout2d, slim) for a, b in zip(channels[:-1], channels[1:])]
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
                     drop_path: float = 0.15, max_seq_len: int = 2048, self_condition: bool = True, stem: str = "resnet",
                     stem_channels: Sequence[int] | None = None, mid_stride: int = 1) -> None:
            """``self_condition=False`` keeps one auxiliary CTC output in the middle, as v3 has, and feeds nothing back."""
            super().__init__()
            if stem not in STEMS:
                raise ValueError(f"stem must be one of {STEMS}, got {stem!r}")
            channels = STEM_CHANNELS if stem_channels is None else tuple(int(c) for c in stem_channels)
            if len(channels) != 4 or min(channels) < 1:
                raise ValueError(f"stem_channels must be four positive numbers, got {channels}")
            if stem == "convnext" and channels != STEM_CHANNELS:
                raise ValueError("the convnext stem has fixed channels")
            if mid_stride not in (1, 2):
                raise ValueError(f"mid_stride must be 1 or 2, got {mid_stride}")
            if mid_stride == 2 and num_layers < 3:
                raise ValueError("mid_stride=2 needs at least three blocks: the first and the last run at full rate")
            self.mid_stride = mid_stride
            # the Spec 025 options this model differs in; empty for the model of Spec 014
            self.variant: dict[str, Any] = {}
            if stem == "slim":
                self.variant["stem"] = stem
            if channels != STEM_CHANNELS:
                self.variant["stem_channels"] = list(channels)
            if mid_stride != 1:
                self.variant["mid_stride"] = mid_stride
            # after layers 2 and 4 of 6, or after layer 3 without self-conditioning
            after = (num_layers // 3, 2 * num_layers // 3) if self_condition else (num_layers // 2,)
            self.aux_after = tuple(sorted({n for n in after if 0 < n < num_layers}))
            if stem == "convnext":
                self.stem = MaskedConvNeXtStem(dropout * 0.5)
            else:
                self.stem = MaskedStem(dropout * 0.5, channels, stem == "slim")
            self.proj = nn.Sequential(nn.Linear(channels[3] * 4, d_model), nn.LayerNorm(d_model))
            self.spec_aug = spec_augment()
            self.blocks = nn.ModuleList([
                MaskedConformerBlock(d_model, nhead, dim_feedforward, conv_kernel_size, dropout,
                                     drop_path * i / max(1, num_layers - 1), max_seq_len)
                for i in range(num_layers)
            ])
            self.head = nn.Linear(d_model, num_classes)
            self.condition = nn.Linear(num_classes, d_model) if self_condition else None

        @staticmethod
        def _halve(seq: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Means of neighbouring steps of (B, T, D), valid steps only, and the (B, ceil(T / 2), 1) valid mask."""
            steps = (seq.shape[1] + 1) // 2

            def pairs(values: torch.Tensor) -> torch.Tensor:
                values = nn.functional.pad(values, (0, 0, 0, 1))  # so that an odd last step has a partner
                return values[:, 0::2][:, :steps] + values[:, 1::2][:, :steps]

            count = pairs(valid)
            return pairs(seq * valid) / count.clamp(min=1.0), (count > 0).to(seq.dtype)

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
            full_valid, full_padding, full_seq = valid, padding, None
            for i, block in enumerate(self.blocks, start=1):
                if self.mid_stride == 2 and i == 2:
                    full_seq = seq
                    seq, valid = self._halve(seq, valid)
                    padding = None if padding is None else valid.squeeze(2) == 0
                if full_seq is not None and i == len(self.blocks):
                    seq = full_seq + torch.repeat_interleave(seq, 2, dim=1)[:, : full_seq.shape[1]]
                    valid, padding, full_seq = full_valid, full_padding, None
                    seq = seq * valid
                seq = block(seq, valid, padding)
                if i in self.aux_after:
                    logits = self.head(seq)
                    full_rate = logits if full_seq is None else torch.repeat_interleave(logits, 2, dim=1)[:, : full_seq.shape[1]]
                    aux.append(full_rate.permute(1, 0, 2))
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


def fuse_for_export(model: Any) -> Any:
    """A copy of a v4 model with every masked batch norm folded into the convolution before it (Spec 025).

    The copy is for export: it reads as the source does after training, and a model without batch norms comes
    back as a plain copy.
    """
    import torch
    import torch.nn as nn

    class Folded(nn.Module):
        def forward(self, x, valid):
            return x * valid

    fused = copy.deepcopy(model).eval()
    pairs = (("conv", "norm"), ("conv1", "norm1"), ("conv2", "norm2"), ("skip", "norm_skip"))
    with torch.no_grad():
        for module in list(fused.modules()):
            for conv_name, norm_name in pairs:
                norm = getattr(module, norm_name, None)
                if type(norm).__name__ != "MaskedBatchNorm2d":
                    continue
                conv = getattr(module, conv_name)
                scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
                conv.weight.mul_(scale.view(-1, 1, 1, 1))
                conv.bias = nn.Parameter(norm.bias - norm.running_mean * scale)
                setattr(module, norm_name, Folded())
    return fused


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

    ``weights`` (Spec 029) changes how often a line is drawn relative to the others of its dataset.
    """

    def __init__(self, datasets: Sequence[str], widths: Sequence[float], shares: dict[str, float],
                 batch_size: int, steps: int, seed: int = 0, weights: Sequence[float] | None = None) -> None:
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
        self.weights: dict[str, list[float]] = {}  # only datasets whose lines differ in weight
        if weights is not None:
            values = [float(w) for w in weights]
            if len(values) != len(datasets) or not all(math.isfinite(w) and w > 0 for w in values):
                raise ValueError("weights must be one finite positive number per line")
            for name, rows in self.groups.items():
                low = min(values[i] for i in rows)
                scaled = [values[i] / low for i in rows]  # the lightest line is drawn once per pass
                if max(scaled) > 1.0:
                    self.weights[name] = scaled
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
        if name in self.weights:
            return self._draw_weighted(name, start, need)
        out: list[int] = []
        while len(out) < need:
            at = start + len(out)
            order = list(rows)
            random.Random(f"{self.seed}|{name}|{at // len(rows)}").shuffle(order)
            out += order[at % len(rows):][: need - len(out)]
        return out

    def _draw_weighted(self, name: str, start: int, need: int) -> list[int]:
        """Draws ``start`` to ``start + need`` of a stream of passes, each as long as the summed weight.

        A pass lays the lines end to end, each as long as its weight, and takes one at every whole position.
        """
        rows, weights = self.groups[name], self.weights[name]
        total = math.fsum(weights)
        number = int(start // total)
        while start < math.ceil(number * total):
            number -= 1
        while start >= math.ceil((number + 1) * total):
            number += 1
        out: list[int] = []
        while len(out) < need:
            rng = random.Random(f"{self.seed}|{name}|{number}")
            order = list(range(len(rows)))
            rng.shuffle(order)
            ends = list(itertools.accumulate(weights[k] for k in order))
            first = math.ceil(number * total)
            drawn = [rows[order[min(bisect.bisect_right(ends, t - number * total), len(rows) - 1)]]
                     for t in range(first, math.ceil((number + 1) * total))]
            rng.shuffle(drawn)  # the copies of a heavy line are spread over the pass
            out += drawn[start + len(out) - first:][: need - len(out)]
            number += 1
        return out

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(f"{self.seed}|epoch|{self.epoch}")
        picked = [i for name in self.groups for i in self._draw(name)]
        spread = max(self.widths) - min(self.widths)
        picked.sort(key=lambda i: self.widths[i] + rng.uniform(-0.05, 0.05) * spread)
        batches = [picked[k:k + self.batch_size] for k in range(0, len(picked), self.batch_size)]
        rng.shuffle(batches)
        yield from batches
