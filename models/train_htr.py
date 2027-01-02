"""Modern Hybrid CNN + Transformer-CTC handwriting text recognition trainer & ONNX exporter.

Replaces the legacy fixed-width VGG+BiLSTM script (`rcnn_train.py`) with:
- Full printable ASCII vocabulary (95 chars: space, lowercase, uppercase, digits, punctuation)
- Aspect-ratio-preserving resize/padding matching `HTRPipeline/htr_pipeline/reader/__init__.py`
- Residual Conv2d stem + Squeeze-and-Excitation + Pre-Norm TransformerEncoder + CTC head
- Writer-disjoint splitting to avoid writer leakage across train/val/test
- Handwriting-safe augmentations (NumPy/OpenCV/PIL)
- AdamW, OneCycleLR, AMP (fp16/bf16 on CUDA), gradient clipping, EMA, checkpoint resume
- ONNX opset-17 export (dynamic batch & width) compatible with `HTRPipeline` CTC decoders,
  optional INT8 dynamic quantization, and versioned `reader.json` metadata export.

Pure-Python/NumPy helpers (`FULL_ASCII_CHARS`, `encode_text`, `decode_ctc_greedy`,
`compute_cer`, `compute_wer`, `writer_disjoint_split`, `aspect_preserving_resize`) can be
imported and tested without PyTorch installed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# 95 printable ASCII characters (0x20 space .. 0x7E tilde), sorted deterministically.
# Index 0 is reserved for the CTC blank token; indices 1..len(FULL_ASCII_CHARS) map here.
FULL_ASCII_CHARS: list[str] = [chr(code) for code in range(32, 127)]
CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(FULL_ASCII_CHARS)}
NUM_CLASSES: int = len(FULL_ASCII_CHARS) + 1

TARGET_HEIGHT: int = 48
DEFAULT_PADDING: int = 32
MAX_TRANSFORM_WIDTH: int = 2048
MODEL_ARCHITECTURE: str = "hybrid_cnn_transformer_ctc"
MODEL_VERSION: str = "2.0"

V3_TARGET_HEIGHT: int = 64
V3_MODEL_ARCHITECTURE: str = "conformer_ctc"
V3_MODEL_VERSION: str = "3.0"

V4_MODEL_ARCHITECTURE: str = "masked_conformer_ctc"
LINE_ARCHITECTURES: tuple[str, ...] = (V3_MODEL_ARCHITECTURE, V4_MODEL_ARCHITECTURE)

_IAM_FORM_RE = re.compile(r"^([a-zA-Z]\d{2}-\d{3}[a-zA-Z]?)")


def encode_text(text: str, char_to_idx: dict[str, int] | None = None) -> list[int]:
    """Encode a string into CTC label indices (dropping unsupported characters)."""
    mapping = char_to_idx if char_to_idx is not None else CHAR_TO_IDX
    return [mapping[ch] for ch in text if ch in mapping]


def decode_ctc_greedy(indices: Sequence[int], chars: Sequence[str] | None = None) -> str:
    """Collapse repeats and remove CTC blank token (index 0) via greedy best-path decoding."""
    vocab = chars if chars is not None else FULL_ASCII_CHARS
    out: list[str] = []
    prev = -1
    for raw_idx in indices:
        idx = int(raw_idx)
        if idx != prev and idx != 0:
            char_pos = idx - 1
            if 0 <= char_pos < len(vocab):
                out.append(vocab[char_pos])
        prev = idx
    return "".join(out)


def _levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Standard iterative Levenshtein edit distance (O(min(|a|, |b|)) memory)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], targets: Sequence[str]) -> float:
    """Compute corpus-level Character Error Rate (sum edit distances / sum target lengths)."""
    if len(preds) != len(targets):
        raise ValueError(f"preds ({len(preds)}) and targets ({len(targets)}) length mismatch")
    total_edits = 0
    total_chars = 0
    for pred, target in zip(preds, targets, strict=True):
        total_edits += _levenshtein(pred, target)
        total_chars += len(target)
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_chars


def compute_wer(preds: Sequence[str], targets: Sequence[str]) -> float:
    """Compute corpus-level Word Error Rate (whitespace-tokenized)."""
    if len(preds) != len(targets):
        raise ValueError(f"preds ({len(preds)}) and targets ({len(targets)}) length mismatch")
    total_edits = 0
    total_words = 0
    for pred, target in zip(preds, targets, strict=True):
        pred_words = pred.split()
        target_words = target.split()
        total_edits += _levenshtein(pred_words, target_words)
        total_words += len(target_words)
    if total_words == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_words


def _extract_writer_id(sample: Any) -> str:
    """Derive a stable writer/form identifier from a sample dict or tuple."""
    if isinstance(sample, dict):
        if sample.get("writer_id") is not None:
            return str(sample["writer_id"])
        sample_id = str(sample.get("id") or sample.get("sample_id") or sample.get("path") or "")
    elif isinstance(sample, (tuple, list)) and sample:
        sample_id = Path(str(sample[0])).stem
    else:
        sample_id = str(sample)
    name = Path(sample_id).stem
    match = _IAM_FORM_RE.match(name)
    if match:
        return match.group(1)
    if "-" in name:
        return name.split("-", 1)[0]
    return name or "unknown"


def writer_disjoint_split(
    samples: Sequence[Any],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Split samples into (train, val, test) grouped by writer ID with zero writer overlap."""
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")
    groups: dict[str, list[Any]] = {}
    for sample in samples:
        wid = _extract_writer_id(sample)
        groups.setdefault(wid, []).append(sample)

    writer_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(writer_ids)

    n_writers = len(writer_ids)
    n_test = int(round(n_writers * test_ratio))
    n_val = int(round(n_writers * val_ratio))
    if test_ratio > 0 and n_test == 0 and n_writers >= 3:
        n_test = 1
    if val_ratio > 0 and n_val == 0 and (n_writers - n_test) >= 2:
        n_val = 1
    if n_test + n_val >= n_writers and n_writers > 0:
        n_test = min(n_test, max(0, n_writers - 2))
        n_val = min(n_val, max(0, n_writers - n_test - 1))

    test_writers = set(writer_ids[:n_test])
    val_writers = set(writer_ids[n_test:n_test + n_val])

    train: list[Any] = []
    val: list[Any] = []
    test: list[Any] = []
    for wid in writer_ids:
        bucket = groups[wid]
        if wid in test_writers:
            test.extend(bucket)
        elif wid in val_writers:
            val.extend(bucket)
        else:
            train.extend(bucket)
    return train, val, test


def _resize_gray(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Resize a 2D uint8 grayscale image using OpenCV if available, else PIL."""
    try:
        import cv2

        return cv2.resize(img, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA if new_w < img.shape[1] else cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.uint8)


def _to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Convert an HxW or HxWxC image array to 2D uint8 grayscale."""
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] >= 3:
            rgb = arr[:, :, :3].astype(np.float32)
            arr = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def aspect_preserving_resize(
    img: np.ndarray,
    target_height: int = TARGET_HEIGHT,
    padding: int = DEFAULT_PADDING,
    max_width: int = MAX_TRANSFORM_WIDTH,
) -> np.ndarray:
    """Match `HTRPipeline/htr_pipeline/reader/__init__.py:transform()` exactly.

    Returns float32 array of shape (target_height, W) where W is divisible by 4,
    centered on a white background and normalized to [-0.5, +0.5].
    """
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim < 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        pad_w = padding + (4 - padding % 4) % 4
        return np.full((target_height, pad_w), 0.5, dtype=np.float32)

    gray = _to_gray_uint8(arr)
    fh = target_height / gray.shape[0]
    f = min(fh, 2.0)
    w_scaled = math.ceil(gray.shape[1] * f)
    if w_scaled > max_width:
        f = max(1e-6, max_width / gray.shape[1])
        w_scaled = max_width
    w = w_scaled + (4 - w_scaled % 4) % 4 + padding

    res = np.full((target_height, w), 255, dtype=np.uint8)
    new_h = max(1, min(target_height, int(round(gray.shape[0] * f))))
    new_w = max(1, min(w, int(round(gray.shape[1] * f))))
    resized = _resize_gray(gray, new_w, new_h)
    th = max(0, (target_height - resized.shape[0]) // 2)
    tw = max(0, (w - resized.shape[1]) // 2)
    res[th:th + resized.shape[0], tw:tw + resized.shape[1]] = resized
    return (res.astype(np.float32) / 255.0) - 0.5


def augment_handwriting(img: np.ndarray, rng: random.Random | None = None) -> np.ndarray:
    """Apply handwriting-safe geometric and photometric augmentations (uint8 grayscale)."""
    import cv2

    r = rng if rng is not None else random
    gray = _to_gray_uint8(img).copy()
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return gray

    # 1. Slight rotation (+-3.5 deg) & horizontal shear/slant
    if r.random() < 0.7:
        angle = r.uniform(-3.5, 3.5)
        shear = r.uniform(-0.18, 0.18)
        center = (w / 2.0, h / 2.0)
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot[0, 1] += shear
        rot[0, 2] -= shear * center[1]
        gray = cv2.warpAffine(
            gray,
            rot,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # 2. Mild perspective jitter
    if r.random() < 0.35:
        dx = max(1.0, min(6.0, w * 0.015))
        dy = max(1.0, min(4.0, h * 0.06))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = np.float32([
            [r.uniform(0, dx), r.uniform(0, dy)],
            [w - 1 - r.uniform(0, dx), r.uniform(0, dy)],
            [w - 1 - r.uniform(0, dx), h - 1 - r.uniform(0, dy)],
            [r.uniform(0, dx), h - 1 - r.uniform(0, dy)],
        ])
        mat = cv2.getPerspectiveTransform(src, dst)
        gray = cv2.warpPerspective(
            gray,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # 3. Random contrast / brightness / gamma
    if r.random() < 0.65:
        alpha = r.uniform(0.75, 1.25)
        beta = r.uniform(-18.0, 18.0)
        adjusted = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255)
        gamma = r.uniform(0.8, 1.25)
        adjusted = np.power(adjusted / 255.0, gamma) * 255.0
        gray = np.clip(adjusted, 0, 255).astype(np.uint8)

    # 4. Random morphological erode/dilate (ink thickness variation)
    if r.random() < 0.3:
        kernel = np.ones((2, 2), np.uint8)
        if r.random() < 0.5:
            gray = cv2.erode(gray, kernel, iterations=1)
        else:
            gray = cv2.dilate(gray, kernel, iterations=1)

    # 5. Slight Gaussian blur or additive noise
    if r.random() < 0.3:
        gray = cv2.GaussianBlur(gray, (3, 3), sigmaX=r.uniform(0.3, 0.9))
    if r.random() < 0.3:
        sigma = r.uniform(2.0, 8.0)
        noise = np.random.default_rng(r.randint(0, 2**31 - 1)).normal(0.0, sigma, gray.shape)
        gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return gray


class BucketBatchSampler:
    """Group variable-width samples into length-bucketed batches with per-epoch jitter.

    Pure-Python implementation usable without PyTorch installed. Reduces wasted padding
    in variable-width CTC training batches while shuffling batch order each epoch.
    """

    def __init__(
        self,
        widths: Sequence[int],
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.widths: list[float] = [float(w) for w in widths]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Advance the deterministic RNG seed offset for a new epoch."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.widths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.widths)
        if n == 0:
            return
        rng = random.Random(self.seed + self.epoch)
        min_w = min(self.widths)
        max_w = max(self.widths)
        spread = max(0.0, max_w - min_w)
        noise_scale = spread * 0.05 if spread > 0.0 else 1.0

        noisy_keys = [(w + rng.uniform(-noise_scale, noise_scale), idx) for idx, w in enumerate(self.widths)]
        noisy_keys.sort(key=lambda pair: pair[0])
        ordered = [idx for _, idx in noisy_keys]

        batches: list[list[int]] = []
        for start in range(0, n, self.batch_size):
            chunk = ordered[start:start + self.batch_size]
            if self.drop_last and len(chunk) < self.batch_size:
                continue
            batches.append(chunk)
        rng.shuffle(batches)
        yield from batches


def _import_htr_datasets():
    """Lazily import `htr_datasets` whether run as a script or package module."""
    try:
        from models import htr_datasets as mod
    except ImportError:
        import htr_datasets as mod
    return mod


def _import_htr_v4():
    try:
        from models import htr_v4 as mod
    except ImportError:
        import htr_v4 as mod
    return mod


def _import_distill():
    try:
        from models import distill_ctc as mod
    except ImportError:
        import distill_ctc as mod
    return mod


def _import_rl_ctc():
    try:
        from models import rl_ctc
    except ImportError:
        import rl_ctc
    return rl_ctc


def _load_pseudo(args: argparse.Namespace) -> list[Any]:
    """The lines of every ``--pseudo-labels`` manifest, after the frozen-set rules of SC-029-06."""
    if not args.pseudo_labels:
        return []
    ds_mod = _import_htr_datasets()
    known = ds_mod.frozen_manifests(args.frozen_manifest)
    if args.no_frozen_sets and known:
        raise ValueError(f"{known[0]} exists, so --no-frozen-sets is refused")
    if not args.no_frozen_sets and not known:
        raise ValueError("no frozen-set manifest to check pseudo-labels against; freeze the sets or name them with "
                         "--frozen-manifest, or pass --no-frozen-sets if there are none")
    records: list[Any] = []
    for manifest in args.pseudo_labels:
        part = ds_mod.load_pseudo_labels(manifest, args.min_agreement, args.frozen_manifest)
        print(f"Loaded pseudo-labels '{manifest}': train={len(part)}")
        records.extend(part)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("--pseudo-labels: the same line id appears twice")
    return records


def _sampling_record(args: argparse.Namespace) -> dict[str, Any]:
    """What the checkpoint says about Spec 029's options; empty when neither is used."""
    record: dict[str, Any] = {}
    if args.hard_weight is not None:
        record["hard_weight"] = args.hard_weight
    if args.pseudo_labels:
        record["pseudo_labels_sha256"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.pseudo_labels]
        record["min_agreement"] = args.min_agreement
    return record


def _checkpoint_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """The best and the last checkpoint of a run."""
    prefix = {V3_MODEL_ARCHITECTURE: "htr_v3", V4_MODEL_ARCHITECTURE: "htr_v4"}.get(args.arch, "htr_v2")
    return args.output_dir / f"best_{prefix}.pt", args.output_dir / f"last_{prefix}.pt"


def _refuse_overwrite(args: argparse.Namespace) -> None:
    """Post-training may not write over the weights it starts from (SC-026-20)."""
    if args.init_weights is None:
        return
    for path in _checkpoint_paths(args):
        for written in (path, path.with_name(path.name + ".tmp")):
            if written.exists() and os.path.samefile(written, args.init_weights):
                raise ValueError(f"this run would overwrite --init-weights {args.init_weights}; "
                                 "give another --output-dir")


def _check_variant(ckpt: dict[str, Any], model: Any) -> None:
    """Refuse a checkpoint of another Spec 025 variant: with ``--mid-stride`` its weights would load all the same."""
    want, have = ckpt.get("variant", {}), getattr(model, "variant", {})
    if want != have:
        raise ValueError(f"the checkpoint's variant is {want or 'the default'}, the command line builds {have or 'the default'}")


def _fallback_min_ctc_steps(text: str) -> int:
    """Minimum CTC timesteps needed to emit `text` (accounting for repeated consecutive labels)."""
    encoded = encode_text(text)
    if not encoded:
        return 0
    repeats = sum(1 for a, b in zip(encoded, encoded[1:]) if a == b)
    return len(encoded) + repeats


def _estimate_ctc_steps(img_w: int, img_h: int, target_height: int) -> int:
    """Estimate CTC output width (stride=4) after `aspect_preserving_resize`."""
    if img_h <= 0 or img_w <= 0:
        return 0
    f = min(target_height / img_h, 2.0)
    w_scaled = min(MAX_TRANSFORM_WIDTH, math.ceil(img_w * f))
    w = w_scaled + (4 - w_scaled % 4) % 4 + DEFAULT_PADDING
    return w // 4


def _is_record_ctc_feasible(text: str, width: int, height: int, target_height: int, min_steps_fn: Any = None, feasible_fn: Any = None) -> bool:
    """Check whether a line sample has enough CTC timesteps for its encoded text."""
    encoded = encode_text(text)
    if not encoded:
        return False
    steps = _estimate_ctc_steps(width, height, target_height)
    if feasible_fn is not None:
        return bool(feasible_fn(encoded, steps))
    if min_steps_fn is not None:
        return steps >= int(min_steps_fn(encoded))
    return steps >= _fallback_min_ctc_steps(text)


# ---------------------------------------------------------------------------
# PyTorch architecture, dataset, training loop, ONNX export & quantization
# ---------------------------------------------------------------------------

def _require_torch():
    import torch
    import torch.nn as nn

    return torch, nn


def _torch_load_checkpoint(path: Path, map_location: Any) -> Any:
    """Load a full training checkpoint safely across PyTorch versions."""
    import torch

    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def _save_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Write to a temporary file first, so an interrupted save never leaves half a checkpoint."""
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def build_model_classes():
    """Define PyTorch nn.Module classes lazily so pure-Python helpers work without torch."""
    torch, nn = _require_torch()
    import torch.nn.functional as F

    class SEBlock(nn.Module):
        """Squeeze-and-Excitation channel attention."""

        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            hidden = max(8, channels // reduction)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(channels, hidden, bias=False),
                nn.GELU(),
                nn.Linear(hidden, channels, bias=False),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, _, _ = x.shape
            scale = self.pool(x).view(b, c)
            scale = self.fc(scale).view(b, c, 1, 1)
            return x * scale

    class ResBlock(nn.Module):
        """Residual Conv2d block with BatchNorm, GELU, and Squeeze-and-Excitation."""

        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.act = nn.GELU()
            self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.se = SEBlock(out_ch)
            self.skip = (
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
                if in_ch != out_ch
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.act(self.bn1(self.conv1(x)))
            out = self.se(self.bn2(self.conv2(out)))
            return self.act(out + self.skip(x))

    class PositionalEncoding1D(nn.Module):
        """Fixed sinusoidal 1D positional encoding (ONNX-friendly for dynamic T)."""

        def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1) -> None:
            super().__init__()
            self.dropout = nn.Dropout(p=dropout)
            pe = torch.zeros(max_len, 1, d_model)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
            )
            pe[:, 0, 0::2] = torch.sin(position * div_term)
            pe[:, 0, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe, persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (T, B, D)
            return self.dropout(x + self.pe[: x.size(0)])

    class ModernHTRModel(nn.Module):
        """Hybrid Residual-CNN + SE + Pre-Norm Transformer-CTC recognizer.

        Input:  (B, 1, 48, W) where W is divisible by 4 (matching HTRPipeline stride=4)
        Output: (T, B, num_classes) raw logits where T = W // 4
        """

        def __init__(
            self,
            num_classes: int = NUM_CLASSES,
            d_model: int = 256,
            nhead: int = 8,
            num_layers: int = 4,
            dim_feedforward: int = 1024,
            dropout: float = 0.1,
            max_seq_len: int = 1024,
        ) -> None:
            super().__init__()
            self.num_classes = num_classes
            self.d_model = d_model

            # Height schedule: 48 -> 24 -> 12 -> 6 -> 3 -> 1
            # Width schedule:   W -> W/2 -> W/4 -> W/4 -> W/4 -> W/4
            self.backbone = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 2)),           # (32, 24, W/2)
                ResBlock(32, 64),
                nn.MaxPool2d(kernel_size=(2, 2)),           # (64, 12, W/4)
                ResBlock(64, 128),
                nn.MaxPool2d(kernel_size=(2, 1)),           # (128, 6, W/4)
                ResBlock(128, d_model),
                nn.MaxPool2d(kernel_size=(2, 1)),           # (d_model, 3, W/4)
                nn.Conv2d(d_model, d_model, kernel_size=(3, 1), padding=0, bias=False),
                nn.BatchNorm2d(d_model),
                nn.GELU(),                                  # (d_model, 1, W/4)
            )
            self.pos_enc = PositionalEncoding1D(d_model=d_model, max_len=max_seq_len, dropout=dropout)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=False,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers,
                enable_nested_tensor=False,
            )
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.backbone(x)          # (B, D, 1, T)
            feat = feat.squeeze(2)           # (B, D, T)
            feat = feat.permute(2, 0, 1)     # (T, B, D)
            seq = self.pos_enc(feat)
            seq = self.transformer(seq)
            seq = self.norm(seq)
            return self.head(seq)            # (T, B, num_classes)

    class ModernHTRForONNX(nn.Module):
        """ONNX export wrapper emitting softmax probabilities (T, B, C) for HTRPipeline CTC.

        Replaces nn.MultiheadAttention's internal view/unflatten path with explicit
        dynamic-shape QKV matmul attention using the exact same trained weights so
        opset-17 ONNX export supports arbitrary dynamic batch sizes and line widths.
        """

        def __init__(self, core: ModernHTRModel) -> None:
            super().__init__()
            self.core = core

        @staticmethod
        def _self_attn(sa: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
            t_len, bsz, d_model = x.shape
            nhead = sa.num_heads
            head_dim = d_model // nhead
            qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias)
            qkv = qkv.reshape(t_len, bsz, 3, nhead, head_dim)
            q = qkv[:, :, 0].permute(1, 2, 0, 3)  # (B, H, T, Dh)
            k = qkv[:, :, 1].permute(1, 2, 0, 3)
            v = qkv[:, :, 2].permute(1, 2, 0, 3)
            attn = torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5)
            attn = torch.softmax(attn, dim=-1)
            ctx = torch.matmul(attn, v).permute(2, 0, 1, 3).reshape(t_len, bsz, d_model)
            return sa.out_proj(ctx)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.core.backbone(x)          # (B, D, 1, T)
            feat = feat.squeeze(2).permute(2, 0, 1)  # (T, B, D)
            seq = self.core.pos_enc(feat)
            for layer in self.core.transformer.layers:
                sa = layer.self_attn
                if getattr(layer, "norm_first", True):
                    seq = seq + self._self_attn(sa, layer.norm1(seq))
                    seq = seq + layer.linear2(layer.activation(layer.linear1(layer.norm2(seq))))
                else:
                    seq = layer.norm1(seq + self._self_attn(sa, seq))
                    seq = layer.norm2(seq + layer.linear2(layer.activation(layer.linear1(seq))))
            if getattr(self.core.transformer, "norm", None) is not None:
                seq = self.core.transformer.norm(seq)
            seq = self.core.norm(seq)
            return torch.softmax(self.core.head(seq), dim=-1)

    return SEBlock, ResBlock, PositionalEncoding1D, ModernHTRModel, ModernHTRForONNX


def _get_model_classes():
    """Return (ModernHTRModel, ModernHTRForONNX) classes."""
    _, _, _, model_cls, onnx_cls = build_model_classes()
    return model_cls, onnx_cls


def build_v3_model_classes():
    """Define v3 Conformer-CTC PyTorch nn.Module classes lazily without requiring top-level torch."""
    torch, nn = _require_torch()
    import torch.nn.functional as F

    se_block_cls, _, _, _, _ = build_model_classes()

    class SpecAugment1D(nn.Module):
        """Train-only 1D time and feature masking on (B, T, D) sequences."""

        def __init__(
            self,
            time_mask_param: int = 16,
            num_time_masks: int = 2,
            freq_mask_param: int = 16,
            num_freq_masks: int = 2,
            p: float = 0.5,
        ) -> None:
            super().__init__()
            self.time_mask_param = int(time_mask_param)
            self.num_time_masks = int(num_time_masks)
            self.freq_mask_param = int(freq_mask_param)
            self.num_freq_masks = int(num_freq_masks)
            self.p = float(p)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.training or self.p <= 0.0 or x.numel() == 0:
                return x
            if float(torch.rand(1, device=x.device).item()) >= self.p:
                return x
            out = x.clone()
            _, t_len, d_dim = out.shape
            if self.time_mask_param > 0 and t_len > 1:
                max_t = min(self.time_mask_param, t_len)
                for _ in range(self.num_time_masks):
                    width = int(torch.randint(0, max_t + 1, (1,), device=out.device).item())
                    if width > 0 and width < t_len:
                        start = int(torch.randint(0, t_len - width + 1, (1,), device=out.device).item())
                        out[:, start:start + width, :] = 0.0
            if self.freq_mask_param > 0 and d_dim > 1:
                max_f = min(self.freq_mask_param, d_dim)
                for _ in range(self.num_freq_masks):
                    width = int(torch.randint(0, max_f + 1, (1,), device=out.device).item())
                    if width > 0 and width < d_dim:
                        start = int(torch.randint(0, d_dim - width + 1, (1,), device=out.device).item())
                        out[:, :, start:start + width] = 0.0
            return out

    class DropPath(nn.Module):
        """Stochastic depth per sample along the batch dimension."""

        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob <= 0.0 or not self.training:
                return x
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
            return x.div(keep_prob) * random_tensor

    class RotaryPositionalEmbedding(nn.Module):
        """Rotary Positional Embedding (RoPE) for (B, H, T, head_dim) queries/keys."""

        def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
            super().__init__()
            if dim % 2 != 0:
                raise ValueError(f"RoPE head_dim must be even, got {dim}")
            self.dim = int(dim)
            self.max_seq_len = int(max_seq_len)
            self.base = float(base)
            inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            cos, sin = self._build_cache(self.max_seq_len, device=inv_freq.device, dtype=torch.float32)
            self.register_buffer("cos_cached", cos, persistent=False)
            self.register_buffer("sin_cached", sin, persistent=False)
            self.onnx_export_mode: bool = False

        def _build_cache(
            self,
            seq_len: int,
            *,
            device: torch.device,
            dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            positions = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, T, dim)
            sin = emb.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
            return cos, sin

        @staticmethod
        def _rotate_half(x: torch.Tensor) -> torch.Tensor:
            half = x.shape[-1] // 2
            return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

        def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            seq_len = q.size(2)
            if self.onnx_export_mode:
                # Slice precomputed buffers directly for clean dynamic-width ONNX opset-17 export
                # (covers T <= max_seq_len=2048, i.e. W <= 8192).
                cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype)
                sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype)
            elif seq_len > self.cos_cached.size(2) or self.cos_cached.device != q.device:
                cos, sin = self._build_cache(seq_len, device=q.device, dtype=q.dtype)
            else:
                cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype)
                sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype)
            q_rot = (q * cos) + (self._rotate_half(q) * sin)
            k_rot = (k * cos) + (self._rotate_half(k) * sin)
            return q_rot, k_rot

    class RoPEMultiheadSelfAttention(nn.Module):
        """Multi-head self-attention with RoPE and SDPA / ONNX-safe fallback."""

        def __init__(
            self,
            d_model: int,
            nhead: int,
            dropout: float = 0.1,
            max_seq_len: int = 2048,
        ) -> None:
            super().__init__()
            if d_model % nhead != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
            self.d_model = int(d_model)
            self.nhead = int(nhead)
            self.head_dim = d_model // nhead
            if self.head_dim % 2 != 0:
                raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
            self.dropout = float(dropout)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.attn_dropout = nn.Dropout(dropout)
            self.proj_dropout = nn.Dropout(dropout)
            self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len=max_seq_len)
            self.onnx_export_mode: bool = False

        def forward(
            self,
            x: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q, k = self.rope(q, k)

            if not self.onnx_export_mode and hasattr(F, "scaled_dot_product_attention"):
                attn_mask = None
                if key_padding_mask is not None:
                    safe_keep = ~key_padding_mask.to(dtype=torch.bool)
                    all_masked = ~safe_keep.any(dim=1, keepdim=True)
                    safe_keep = safe_keep | all_masked
                    attn_mask = safe_keep[:, None, None, :]
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                )
            else:
                attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
                if key_padding_mask is not None:
                    mask = key_padding_mask[:, None, None, :].to(dtype=torch.bool)
                    neg_fill = -1e4 if attn.dtype == torch.float16 else -1e9
                    attn = attn.masked_fill(mask, neg_fill)
                attn = torch.softmax(attn, dim=-1)
                attn = self.attn_dropout(attn)
                out = torch.matmul(attn, v)

            out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
            return self.proj_dropout(self.proj(out))

    class ConformerConvModule(nn.Module):
        """Conformer depthwise-separable convolution module with GroupNorm and GLU gating."""

        def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
            super().__init__()
            if kernel_size % 2 == 0:
                raise ValueError(f"Conformer kernel_size must be odd, got {kernel_size}")
            groups = math.gcd(8, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
            self.glu = nn.GLU(dim=1)
            self.dw = nn.Conv1d(
                d_model,
                d_model,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=d_model,
                bias=False,
            )
            self.gn = nn.GroupNorm(groups, d_model)
            self.act = nn.SiLU()
            self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            x: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h = self.norm(x).transpose(1, 2)  # (B, D, T)
            valid: torch.Tensor | None = None
            if key_padding_mask is not None:
                valid = (~key_padding_mask.to(dtype=torch.bool)).to(dtype=h.dtype).unsqueeze(1)
                h = h * valid
            h = self.glu(self.pw1(h))
            if valid is not None:
                h = h * valid
            h = self.dw(h)
            if valid is not None:
                h = h * valid
            h = self.dropout(self.pw2(self.act(self.gn(h))))
            if valid is not None:
                h = h * valid
            return h.transpose(1, 2)

    class ConformerBlock(nn.Module):
        """Macaron-style Conformer block (FFN/2 + RoPE-MHSA + ConvModule + FFN/2 + LayerNorm)."""

        def __init__(
            self,
            d_model: int,
            nhead: int,
            dim_feedforward: int,
            kernel_size: int = 15,
            dropout: float = 0.1,
            drop_path: float = 0.0,
            max_seq_len: int = 2048,
        ) -> None:
            super().__init__()
            self.ln_ffn1 = nn.LayerNorm(d_model)
            self.ffn1 = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model),
                nn.Dropout(dropout),
            )
            self.ln_attn = nn.LayerNorm(d_model)
            self.attn = RoPEMultiheadSelfAttention(
                d_model=d_model,
                nhead=nhead,
                dropout=dropout,
                max_seq_len=max_seq_len,
            )
            self.conv_module = ConformerConvModule(d_model=d_model, kernel_size=kernel_size, dropout=dropout)
            self.ln_ffn2 = nn.LayerNorm(d_model)
            self.ffn2 = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model),
                nn.Dropout(dropout),
            )
            self.final_norm = nn.LayerNorm(d_model)
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        def set_onnx_export_mode(self, enabled: bool) -> None:
            flag = bool(enabled)
            self.attn.onnx_export_mode = flag
            self.attn.rope.onnx_export_mode = flag

        def forward(
            self,
            x: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x = x + 0.5 * self.drop_path(self.ffn1(self.ln_ffn1(x)))
            x = x + self.drop_path(self.attn(self.ln_attn(x), key_padding_mask=key_padding_mask))
            x = x + self.drop_path(self.conv_module(x, key_padding_mask=key_padding_mask))
            x = x + 0.5 * self.drop_path(self.ffn2(self.ln_ffn2(x)))
            return self.final_norm(x)

    class ConformerResBlock(nn.Module):
        """Residual Conv2d block using GroupNorm (no BatchNorm2d), GELU, SE, and Dropout2d."""

        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            num_groups: int = 8,
            dropout2d: float = 0.1,
        ) -> None:
            super().__init__()
            groups = math.gcd(num_groups, out_ch)
            self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(groups, out_ch)
            self.act = nn.GELU()
            self.drop = nn.Dropout2d(dropout2d) if dropout2d > 0.0 else nn.Identity()
            self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(groups, out_ch)
            self.se = se_block_cls(out_ch)
            self.skip = (
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(groups, out_ch),
                )
                if in_ch != out_ch
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.drop(self.act(self.gn1(self.conv1(x))))
            out = self.se(self.gn2(self.conv2(out)))
            return self.act(out + self.skip(x))

    class ConformerHTRModel(nn.Module):
        """GroupNorm-ResNet stem + Vertical-preserving projection + RoPE Conformer + InterCTC.

        Input:  (B, 1, target_height, W) where default target_height=64 and W is divisible by 4.
        Output: (T, B, num_classes) raw logits where T = W // 4.
                When return_aux=True, returns (logits, aux_logits).
        """

        takes_padding_mask = True
        has_aux_output = True

        def __init__(
            self,
            num_classes: int = NUM_CLASSES,
            d_model: int = 256,
            nhead: int = 8,
            num_layers: int = 6,
            dim_feedforward: int = 1024,
            conv_kernel_size: int = 15,
            dropout: float = 0.2,
            drop_path: float = 0.15,
            target_height: int = V3_TARGET_HEIGHT,
            max_seq_len: int = 2048,
            interctc_weight: float = 0.3,
        ) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.d_model = int(d_model)
            self.target_height = int(target_height)
            self.interctc_weight = float(interctc_weight)

            # Height schedule for target_height=64: 64 -> 32 -> 16 -> 8 -> 4
            # Width schedule: W -> W/2 -> W/4 -> W/4 -> W/4
            stem_drop = max(0.0, float(dropout) * 0.5)
            self.backbone = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(math.gcd(8, 32), 32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 2)),                                # (32, H/2, W/2)
                ConformerResBlock(32, 64, num_groups=8, dropout2d=stem_drop),
                nn.MaxPool2d(kernel_size=(2, 2)),                                # (64, H/4, W/4)
                ConformerResBlock(64, 96, num_groups=8, dropout2d=stem_drop),
                nn.MaxPool2d(kernel_size=(2, 1)),                                # (96, H/8, W/4)
                ConformerResBlock(96, 128, num_groups=8, dropout2d=stem_drop),
                nn.MaxPool2d(kernel_size=(2, 1)),                                # (128, H/16, W/4)
            )
            self.proj = nn.Sequential(
                nn.Linear(128 * 4, d_model),
                nn.LayerNorm(d_model),
            )
            self.spec_aug = SpecAugment1D(
                time_mask_param=16,
                num_time_masks=2,
                freq_mask_param=16,
                num_freq_masks=2,
                p=0.5,
            )
            dp_rates = (
                [0.0]
                if num_layers <= 1
                else [drop_path * i / (num_layers - 1) for i in range(num_layers)]
            )
            self.blocks = nn.ModuleList([
                ConformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    kernel_size=conv_kernel_size,
                    dropout=dropout,
                    drop_path=dp_rates[i],
                    max_seq_len=max_seq_len,
                )
                for i in range(num_layers)
            ])
            self.interctc_layer_idx = max(0, num_layers // 2 - 1)
            self.interctc_head = nn.Linear(d_model, num_classes)
            self.final_norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, num_classes)

        def set_onnx_export_mode(self, enabled: bool) -> None:
            for block in self.blocks:
                block.set_onnx_export_mode(enabled)

        def forward(
            self,
            x: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
            return_aux: bool = False,
        ):
            feat = self.backbone(x)  # (B, 128, H', T)
            if self.target_height != 64:
                feat = F.adaptive_avg_pool2d(feat, (4, feat.shape[3]))
            bsz, ch, ht, t_len = feat.shape
            seq = feat.reshape(bsz, ch * ht, t_len).permute(0, 2, 1)  # (B, T, 512)
            seq = self.proj(seq)                                      # (B, T, D)
            seq = self.spec_aug(seq)

            if key_padding_mask is not None and key_padding_mask.shape[1] != t_len:
                if key_padding_mask.shape[1] > t_len:
                    key_padding_mask = key_padding_mask[:, :t_len]
                else:
                    pad_extra = key_padding_mask.new_ones((bsz, t_len - key_padding_mask.shape[1]))
                    key_padding_mask = torch.cat((key_padding_mask, pad_extra), dim=1)

            aux_logits: torch.Tensor | None = None
            for idx, block in enumerate(self.blocks):
                seq = block(seq, key_padding_mask=key_padding_mask)
                if return_aux and idx == self.interctc_layer_idx:
                    aux_logits = self.interctc_head(seq).permute(1, 0, 2)

            if return_aux and aux_logits is None:
                aux_logits = self.interctc_head(seq).permute(1, 0, 2)

            logits = self.head(self.final_norm(seq)).permute(1, 0, 2)  # (T, B, num_classes)
            if return_aux:
                return logits, aux_logits
            return logits

    class ConformerHTRForONNX(nn.Module):
        """ONNX opset-17 export wrapper with temperature-scaled softmax probabilities."""

        def __init__(self, core: ConformerHTRModel, temperature: float = 1.0) -> None:
            super().__init__()
            self.core = core
            self.temperature = max(0.5, min(3.0, float(temperature)))
            self.core.set_onnx_export_mode(True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.core.set_onnx_export_mode(True)
            logits = self.core(x)
            return torch.softmax(logits / self.temperature, dim=-1)

    return (
        SpecAugment1D,
        DropPath,
        RotaryPositionalEmbedding,
        RoPEMultiheadSelfAttention,
        ConformerConvModule,
        ConformerBlock,
        ConformerResBlock,
        ConformerHTRModel,
        ConformerHTRForONNX,
    )


def _get_v3_model_classes():
    """Return (ConformerHTRModel, ConformerHTRForONNX) classes."""
    classes = build_v3_model_classes()
    return classes[7], classes[8]


def _get_v4_model_classes():
    """Return (MaskedConformerHTR, MaskedConformerForONNX) classes."""
    return _import_htr_v4().build_v4_model_classes(build_v3_model_classes())


class _EMA:
    """Exponential moving average of model weights with warmup-scaled decay."""

    def __init__(self, model: Any, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self._step: int = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    def update(self, model: Any) -> None:
        import torch

        self._step += 1
        decay = min(self.decay, (1.0 + self._step) / (10.0 + self._step))
        with torch.no_grad():
            for sp, mp in zip(self.shadow.parameters(), model.parameters(), strict=True):
                sp.mul_(decay).add_(mp.detach(), alpha=1.0 - decay)
            for sb, mb in zip(self.shadow.buffers(), model.buffers(), strict=True):
                sb.copy_(mb)


def _load_iam_local_samples(data_dir: Path) -> list[dict[str, str]]:
    """Load IAM line samples from a local directory (`ascii/lines.txt` + `lines/`)."""
    lines_txt = data_dir / "ascii" / "lines.txt"
    lines_dir = data_dir / "lines"
    if not lines_txt.is_file():
        raise FileNotFoundError(f"IAM lines manifest not found: {lines_txt}")
    samples: list[dict[str, str]] = []
    for raw in lines_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        parts = raw.split()
        if len(parts) < 9:
            continue
        if parts[1] != "ok":
            continue
        img_id = parts[0]
        text = " ".join(parts[8:]).replace("|", " ").strip()
        img_path = lines_dir / img_id[:3] / img_id[:7] / f"{img_id}.png"
        if text and img_path.is_file():
            samples.append({
                "id": img_id,
                "writer_id": _extract_writer_id(img_id),
                "path": str(img_path),
                "text": text,
            })
    return samples


def _load_hf_splits(dataset_name: str):
    """Load HuggingFace dataset splits (default `Teklia/IAM-line`)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name)
    train_split = ds["train"]
    val_split = ds["validation"] if "validation" in ds else ds["val"]
    test_split = ds["test"] if "test" in ds else val_split
    return train_split, val_split, test_split


def _extract_record_image_and_text(rec: Any, source: str) -> tuple[np.ndarray, str]:
    """Load grayscale uint8 image array and stripped text from a dataset record."""
    from PIL import Image

    if source == "huggingface":
        raw_img = rec["image"]
        if isinstance(raw_img, Image.Image):
            arr = np.asarray(raw_img.convert("L"), dtype=np.uint8)
        else:
            arr = _to_gray_uint8(np.asarray(raw_img))
        text = str(rec.get("text", "")).strip()
        return arr, text

    if isinstance(rec, dict) and "image" in rec:
        raw_img = rec["image"]
        if isinstance(raw_img, Image.Image):
            arr = np.asarray(raw_img.convert("L"), dtype=np.uint8)
        elif isinstance(raw_img, (str, Path)):
            with Image.open(raw_img) as im:
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
        else:
            arr = _to_gray_uint8(np.asarray(raw_img))
        text = str(rec.get("text", "")).strip()
        return arr, text

    with Image.open(rec["path"]) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    text = str(rec["text"]).strip()
    return arr, text


def _random_word_crop(img: np.ndarray, text: str, rng: random.Random) -> tuple[np.ndarray, str]:
    """Optionally crop a contiguous word span (approximate proportional slice) for CTC robustness."""
    words = text.split()
    if len(words) < 3 or img.shape[1] < 64:
        return img, text
    span_len = rng.randint(1, min(3, len(words) - 1))
    start_w = rng.randint(0, len(words) - span_len)
    sub_words = words[start_w:start_w + span_len]
    sub_text = " ".join(sub_words)
    total_chars = max(1, len(text))
    prefix_chars = len(" ".join(words[:start_w])) + (1 if start_w > 0 else 0)
    end_chars = prefix_chars + len(sub_text)
    x0 = max(0, int((prefix_chars / total_chars) * img.shape[1]) - 4)
    x1 = min(img.shape[1], int((end_chars / total_chars) * img.shape[1]) + 4)
    if x1 - x0 < 24:
        return img, text
    return img[:, x0:x1], sub_text


def _make_torch_dataset(
    records: Any,
    *,
    source: str,
    train: bool,
    augment: bool,
    target_height: int = TARGET_HEIGHT,
    augment_v3: bool = False,
    word_crop_prob: float = 0.0,
    seed: int | None = None,
):
    """With ``seed``, a line's augmentation depends only on the seed, ``dataset.epoch`` and the line, so runs
    with different models, and a resumed run, see the same images."""
    from torch.utils.data import Dataset

    aug_v3_fn: Any = None
    word_crop_fn: Any = None
    if train:
        if (augment and augment_v3) or word_crop_prob > 0.0:
            try:
                ds_mod = _import_htr_datasets()
                if augment and augment_v3:
                    aug_v3_fn = getattr(ds_mod, "augment_handwriting_v3", None)
                if word_crop_prob > 0.0:
                    word_crop_fn = getattr(ds_mod, "make_subline_word_crop", None)
            except Exception as exc:
                if augment and augment_v3:
                    print(f"Warning: augment_handwriting_v3 unavailable ({exc}); falling back to augment_handwriting.")

    class HTRLineDataset(Dataset):
        epoch = 0

        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int):
            rec = records[idx]
            arr, text = _extract_record_image_and_text(rec, source=source)
            rng: Any = random if seed is None else random.Random(f"{seed}|{self.epoch}|{idx}")

            if train and word_crop_prob > 0.0 and rng.random() < word_crop_prob:
                arr, text = (word_crop_fn or _random_word_crop)(arr, text, rng)

            if train and augment:
                if aug_v3_fn is not None:
                    arr = aug_v3_fn(arr, rng, target_height=target_height)
                else:
                    arr = augment_handwriting(arr, rng)
            tensor_np = aspect_preserving_resize(arr, target_height=target_height, padding=DEFAULT_PADDING)
            label = encode_text(text)
            return tensor_np, label, text

    return HTRLineDataset()


def _collate_ctc(batch):
    import torch

    tensors, labels, texts = zip(*batch, strict=True)
    max_w = max(t.shape[1] for t in tensors)
    if max_w % 4 != 0:
        max_w += 4 - (max_w % 4)
    padded = np.full((len(tensors), 1, TARGET_HEIGHT, max_w), 0.5, dtype=np.float32)
    input_lengths = []
    for i, t in enumerate(tensors):
        w = t.shape[1]
        padded[i, 0, :, :w] = t
        input_lengths.append(w // 4)

    flat_targets: list[int] = []
    target_lengths: list[int] = []
    for lab in labels:
        flat_targets.extend(lab)
        target_lengths.append(len(lab))

    return (
        torch.from_numpy(padded),
        torch.tensor(flat_targets, dtype=torch.long),
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
        list(texts),
    )


def _collate_ctc_v3(batch, target_height: int = V3_TARGET_HEIGHT):
    """Collate variable-width line tensors and return a boolean key_padding_mask (B, T)."""
    import torch

    tensors, labels, texts = zip(*batch, strict=True)
    max_w = max(t.shape[1] for t in tensors)
    if max_w % 4 != 0:
        max_w += 4 - (max_w % 4)
    max_t = max_w // 4
    bsz = len(tensors)
    padded = np.full((bsz, 1, target_height, max_w), 0.5, dtype=np.float32)
    key_padding_mask = np.ones((bsz, max_t), dtype=bool)
    input_lengths = []
    for i, t in enumerate(tensors):
        h_i, w_i = t.shape[0], t.shape[1]
        padded[i, 0, :h_i, :w_i] = t
        t_len = w_i // 4
        input_lengths.append(t_len)
        key_padding_mask[i, :t_len] = False

    flat_targets: list[int] = []
    target_lengths: list[int] = []
    for lab in labels:
        flat_targets.extend(lab)
        target_lengths.append(len(lab))

    return (
        torch.from_numpy(padded),
        torch.tensor(flat_targets, dtype=torch.long),
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
        list(texts),
        torch.from_numpy(key_padding_mask),
    )


def _unpack_batch(batch):
    """Unpack either a v2 5-tuple batch or v3 6-tuple batch with key_padding_mask."""
    if len(batch) == 6:
        return batch
    images, targets, input_lengths, target_lengths, texts = batch
    return images, targets, input_lengths, target_lengths, texts, None


def _forward_model(model: Any, images: Any, key_padding_mask: Any = None, *, return_aux: bool = False):
    """Invoke v2 or v3 model seamlessly, passing key_padding_mask/return_aux only when supported."""
    raw = getattr(model, "_orig_mod", model)
    if getattr(raw, "takes_padding_mask", False):
        return model(images, key_padding_mask=key_padding_mask, return_aux=return_aux)
    return model(images)


def calibrate_temperature(
    model: Any,
    val_loader: Any,
    device: Any,
    *,
    use_amp: bool = False,
    amp_dtype: Any = None,
    min_temp: float = 0.5,
    max_temp: float = 3.0,
) -> float:
    """Optimize scalar temperature T in [min_temp, max_temp] minimizing validation CTC NLL."""
    import torch
    import torch.nn as nn

    lo = float(min_temp)
    hi = float(max_temp)
    if lo >= hi:
        return float(max(0.5, min(3.0, lo)))

    model.eval()
    cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for batch in val_loader:
            images, targets, input_lengths, target_lengths, _, key_padding_mask = _unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            kpm = key_padding_mask.to(device, non_blocking=True) if key_padding_mask is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = _forward_model(model, images, key_padding_mask=kpm, return_aux=False)
            cached.append((
                logits.detach().float().cpu(),
                targets.detach().long().cpu(),
                input_lengths.detach().long().cpu(),
                target_lengths.detach().long().cpu(),
            ))

    if not cached:
        return 1.0

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    def _score_temp(temp: float) -> float:
        total_loss = 0.0
        total_items = 0
        inv_t = 1.0 / temp
        with torch.no_grad():
            for logits_cpu, targets_cpu, in_len_cpu, tgt_len_cpu in cached:
                log_probs = (logits_cpu * inv_t).log_softmax(dim=-1)
                loss = criterion(log_probs, targets_cpu, in_len_cpu, tgt_len_cpu)
                bsz = int(in_len_cpu.shape[0])
                total_loss += float(loss.item()) * bsz
                total_items += bsz
        return total_loss / max(1, total_items)

    # Coarse grid search followed by golden-section refinement.
    grid = np.linspace(lo, hi, 26)
    losses = [_score_temp(float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    left = float(grid[max(0, best_idx - 1)])
    right = float(grid[min(len(grid) - 1, best_idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(16):
        if right - left < 1e-3:
            break
        m1 = right - phi * (right - left)
        m2 = left + phi * (right - left)
        if _score_temp(m1) <= _score_temp(m2):
            right = m2
        else:
            left = m1

    best_temp = 0.5 * (left + right)
    return float(max(lo, min(hi, best_temp)))


def export_onnx_and_meta(
    model: Any,
    output_dir: Path,
    *,
    cer: float,
    wer: float,
    dataset_name: str,
    quantize: bool = False,
    target_height: int = TARGET_HEIGHT,
    architecture: str = MODEL_ARCHITECTURE,
    version: str = MODEL_VERSION,
    temperature: float | None = None,
    granularity: str | None = None,
    v4_data: bool = False,
    line_mode: bool = False,
) -> dict[str, Any]:
    """Export FP32 ONNX (+ optional INT8 dynamic quantization) and HTRPipeline `reader.json`."""
    import torch

    core_cpu = copy.deepcopy(getattr(model, "_orig_mod", model)).cpu().eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    variant = getattr(core_cpu, "variant", {})
    if variant.get("stem") == "slim":
        core_cpu = _import_htr_v4().fuse_for_export(core_cpu)

    masked = architecture == V4_MODEL_ARCHITECTURE
    v4_data = v4_data or masked
    if line_mode:
        if not masked:
            raise ValueError("line mode is an export of the v4 model")
        core_cpu = _import_htr_v4().to_line_mode(core_cpu)
    if architecture in LINE_ARCHITECTURES:
        _, onnx_cls = _get_v4_model_classes() if masked else _get_v3_model_classes()
        wrapped = onnx_cls(core_cpu, temperature=1.0 if temperature is None else float(temperature)).eval()
    else:
        _, onnx_cls = _get_model_classes()
        wrapped = onnx_cls(core_cpu).eval()

    onnx_path = output_dir / "reader.onnx"

    def example(shape: tuple[int, ...]) -> tuple[Any, ...]:
        """Random input; a masked model also gets a mask whose last line is a quarter padding (none in line mode)."""
        x = torch.randn(*shape, dtype=torch.float32)
        if not masked:
            return (x,)
        steps = shape[3] // 4
        mask = torch.zeros(shape[0], steps, dtype=torch.bool)
        if not line_mode:
            mask[-1, steps - steps // 4:] = True
        return x, mask

    input_names = ["input", "key_padding_mask"] if masked else ["input"]

    onnx_export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch", 3: "width"},
            "output": {0: "time", 1: "batch"},
            **({"key_padding_mask": {0: "batch", 1: "time"}} if masked else {}),
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_export_kwargs["dynamo"] = False

    torch.onnx.export(
        wrapped,
        example((2 if masked and not line_mode else 1, 1, int(target_height), 256)),
        str(onnx_path),
        **onnx_export_kwargs,
    )

    input_mode = "single_line" if line_mode else "masked_batch"
    if line_mode:  # stored in the file itself, so run_model can refuse a batch; quantization keeps it
        import onnx

        proto = onnx.load(str(onnx_path))
        onnx.helper.set_model_props(proto, {"input_mode": input_mode})
        onnx.save(proto, str(onnx_path))

    # Verify ONNX Runtime parity across multiple dynamic batch sizes and line widths.
    max_diff: float | None = None
    ort_mod: Any = None
    try:
        import onnxruntime as ort

        ort_mod = ort
    except ImportError as exc:
        print(f"Warning: ONNX Runtime parity check skipped (onnxruntime not installed): {exc}")

    if ort_mod is not None:
        h = int(target_height)
        test_shapes = [(1, 1, h, 256), (1, 1, h, 512), (1 if line_mode else 2, 1, h, 384)]
        sess = ort_mod.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        max_diff = 0.0
        for shape in test_shapes:
            test_in = example(shape)
            with torch.no_grad():
                pt_out = wrapped(*test_in).numpy()
            ort_out = sess.run(None, {n: v.numpy() for n, v in zip(input_names, test_in, strict=True)})[0]
            diff = float(np.max(np.abs(pt_out - ort_out)))
            max_diff = max(max_diff, diff)
            if diff > 1e-3:
                raise RuntimeError(
                    f"ONNX Runtime parity check failed for shape {shape}: max_abs_diff={diff:.6g} > 1e-3"
                )

    int8_path: str | None = None
    if quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q_out = output_dir / "reader_int8.onnx"
            # ONNX Runtime's integer convolutions are slower than its float ones on a CPU (SC-014-21)
            quantize_dynamic(str(onnx_path), str(q_out), weight_type=QuantType.QInt8, per_channel=True,
                             op_types_to_quantize=["MatMul", "Gemm"])
            int8_path = str(q_out)
        except Exception as exc:
            print(f"Warning: INT8 quantization skipped: {exc}")

    meta: dict[str, Any] = {
        "chars": list(FULL_ASCII_CHARS),
        "cer": float(cer),
        "wer": float(wer),
        "fake_rnn": False,
        "architecture": architecture,
        "version": version,
        "input_height": int(target_height),
        "case_aware": True,
        "dataset": dataset_name,
    }
    if masked:
        meta["input_mode"] = input_mode
    if variant:
        meta["variant"] = variant
    if temperature is not None:
        meta["temperature"] = float(max(0.5, min(3.0, temperature)))
    if granularity is not None:
        meta["granularity"] = str(granularity)
    if v4_data:
        meta["spaced_punctuation"] = False  # labels were joined by htr_datasets.join_label
        meta["metrics_split"] = "iam_validation_a"
    if max_diff is not None:
        meta["onnx_max_abs_diff"] = max_diff
    if int8_path is not None:
        meta["int8_model"] = Path(int8_path).name

    meta_path = output_dir / "reader.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _check_post_train_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refusals and defaults of --post-train (SC-026-12)."""
    if args.post_train is None:
        given = [flag for flag, value in (("--ctc-coef", args.ctc_coef), ("--kl-coef", args.kl_coef),
                                          ("--nbest", args.nbest), ("--min-differing-share", args.min_differing_share),
                                          ("--min-differing-after", args.min_differing_after)) if value is not None]
        if given:
            parser.error(f"{', '.join(given)}: only with --post-train")
        return
    if args.arch not in LINE_ARCHITECTURES:
        parser.error("--post-train needs a line model")
    if args.init_weights is None and args.resume is None:
        parser.error("--post-train needs --init-weights or --resume")
    if args.teacher_checkpoint is not None or args.export_only:
        parser.error("--post-train does not go with --teacher-checkpoint or --export-only")
    args.ctc_coef = 0.2 if args.ctc_coef is None else args.ctc_coef
    args.kl_coef = 0.05 if args.kl_coef is None else args.kl_coef
    args.nbest = 8 if args.nbest is None else args.nbest
    if not (args.ctc_coef >= 0 and args.kl_coef >= 0):
        parser.error("--ctc-coef and --kl-coef must not be negative")
    if args.nbest < 2:
        parser.error("--nbest needs at least 2 readings")
    if (args.min_differing_share is None) != (args.min_differing_after is None):
        parser.error("--min-differing-share and --min-differing-after go together")


def _check_sampling_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refusals of the sampling weight and pseudo-label flags (SC-029-08)."""
    if args.hard_weight is not None:
        if not args.dataset_shares:
            parser.error("--hard-weight needs --dataset-shares")
        if not (math.isfinite(args.hard_weight) and args.hard_weight > 0):
            parser.error("--hard-weight must be a positive number")
    if not args.pseudo_labels:
        if args.min_agreement is not None or args.frozen_manifest or args.no_frozen_sets:
            parser.error("--min-agreement, --frozen-manifest and --no-frozen-sets need --pseudo-labels")
        return
    if args.min_agreement is None:
        parser.error("--pseudo-labels needs --min-agreement")
    if not args.datasets.strip():
        parser.error("--pseudo-labels needs --datasets")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Modern Hybrid CNN+Transformer-CTC or Conformer-CTC HTR model.")
    parser.add_argument(
        "--arch",
        choices=(MODEL_ARCHITECTURE, *LINE_ARCHITECTURES),
        default=MODEL_ARCHITECTURE,
        help="Model architecture (default keeps v2 hybrid_cnn_transformer_ctc).",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=None,
        help="Input height (defaults to 64 for conformer_ctc, 48 for hybrid_cnn_transformer_ctc).",
    )
    parser.add_argument("--dataset", choices=("huggingface", "iam_local"), default="huggingface")
    parser.add_argument("--hf-name", default="Teklia/IAM-line")
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated dataset keys for multi-dataset training via htr_datasets.py (e.g. iam,gnhk,bentham,rimes).",
    )
    parser.add_argument("--synthetic-count", type=int, default=0, help="Number of synthetic line images to add to train.")
    parser.add_argument("--fonts-dir", type=Path, default=None, help="Directory of handwriting fonts for synthetic generation.")
    parser.add_argument("--synthetic-cache", type=Path, default=None,
                        help="Keep rendered synthetic lines here (a local disk), so later runs do not render them again.")
    parser.add_argument("--word-crop-prob", type=float, default=0.0, help="Probability of random word-span cropping in train.")
    parser.add_argument("--data-dir", type=Path, default=Path("iam_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_htr_v2"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--grad-accum",
        "--grad-accumulation-steps",
        dest="grad_accum",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate before each optimizer step.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--drop-path", type=float, default=0.15, help="Max stochastic depth rate for Conformer blocks.")
    parser.add_argument("--interctc-weight", type=float, default=None, help="Weight of each auxiliary CTC loss (default 0.3 for one; 0.2 for each of v4's two).")
    parser.add_argument("--conv-kernel-size", type=int, default=15, help="Depthwise conv kernel size in Conformer blocks.")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--scheduler", choices=("onecycle", "cosine"), default="onecycle")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--cooldown-epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="Cap samples per split (0 = unlimited).")
    parser.add_argument("--run-name", type=str, default="", help="Optional run identifier saved in metadata.")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA.")
    parser.add_argument("--augment-v3", action="store_true", help="Use augment_handwriting_v3 from htr_datasets.py.")
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentations.")
    parser.add_argument("--bucket-batching", action="store_true", help="Enable width-bucketed batching for variable-width CTC.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile() when supported.")
    parser.add_argument("--calibrate-temp", action="store_true", help="Calibrate softmax temperature on val set before export.")
    parser.add_argument("--quantize", action="store_true", help="Also export INT8 quantized ONNX.")
    parser.add_argument("--export-line-mode", action="store_true", help="v4 only: export a reader that takes one line at a time, with native GroupNorm (Spec 022).")
    parser.add_argument("--init-weights", type=Path, default=None, help="Load model/EMA weights only (no optimizer/scheduler).")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .pt path to resume.")
    parser.add_argument("--export-only", action="store_true", help="Only export checkpoint to ONNX.")
    parser.add_argument("--dataset-shares", type=str, default="", help="Share of training lines per dataset, e.g. iam=0.5,bentham=0.4,synthetic=0.1 (required for v4).")
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="Batches per epoch with --dataset-shares.")
    parser.add_argument("--v4-data", action="store_true", help="Train another line model on v4's data: joined labels, v4 synthetic text, validation half A, no test lines. Always on for v4.")
    parser.add_argument("--no-self-condition", action="store_true", help="v4 without feeding intermediate predictions back (ablation).")
    parser.add_argument("--stem", choices=("resnet", "convnext", "slim"), default="resnet", help="v4 image stem (slim: Spec 025).")
    parser.add_argument("--stem-channels", type=str, default=None, help="v4 resnet or slim stem channels, e.g. 16,48,80,128 (default 32,64,96,128).")
    parser.add_argument("--mid-stride", type=int, choices=(1, 2), default=1, help="v4: run all blocks but the first and last at half rate (Spec 025).")
    parser.add_argument("--teacher-checkpoint", type=Path, default=None, help="v4 only: distil from this v4 checkpoint, frame by frame (Spec 028).")
    parser.add_argument("--kd-coef", type=float, default=None, help="Weight of the distillation term (default 1.0).")
    parser.add_argument("--teacher-nhead", type=int, default=8, help="Attention heads of the teacher (a checkpoint does not record them).")
    parser.add_argument("--synth-bundle", type=Path, action="append", default=[], help="Synthetic bundle directory to add to the training split (repeatable; share name: bundle).")
    parser.add_argument("--hard-weight", type=float, default=None, help="Draw a bundle's hard examples this many times as often as other lines of their dataset (Spec 029).")
    parser.add_argument("--pseudo-labels", type=Path, action="append", default=[], help="Pseudo-label manifest to add to the training split only (repeatable; share name: pseudo).")
    parser.add_argument("--min-agreement", type=float, default=None, help="Lowest agreement of a pseudo-label that is used (required with --pseudo-labels).")
    parser.add_argument("--frozen-manifest", type=Path, action="append", default=[], help="Frozen-set manifest whose lines pseudo-labels may not contain, besides eval/data/real/ (repeatable).")
    parser.add_argument("--no-frozen-sets", action="store_true", help="There is no frozen real set to check pseudo-labels against.")
    parser.add_argument("--post-train", choices=("mwer", "scst"), default=None, help="Fine-tune the --init-weights model towards the error rate over N-best lists or samples (Spec 026).")
    parser.add_argument("--ctc-coef", type=float, default=None, help="--post-train: weight of the CTC term (default 0.2).")
    parser.add_argument("--kl-coef", type=float, default=None, help="--post-train: weight of the KL term to the start model (default 0.05).")
    parser.add_argument("--nbest", type=int, default=None, help="--post-train: readings per line (default 8).")
    parser.add_argument("--min-differing-share", type=float, default=None, help="--post-train: stop when fewer lines than this have readings with different risks.")
    parser.add_argument("--min-differing-after", type=int, default=None, help="--post-train: lines to see before --min-differing-share is applied.")
    parser.add_argument("--dry-run", action="store_true", help="Check the data path with one forward and backward pass; no training, nothing written.")
    args = parser.parse_args(argv)
    if args.dry_run and args.export_only:
        parser.error("--dry-run and --export-only do not go together")
    if args.dry_run:
        args.num_workers = 0  # one batch needs no worker processes, which Windows cannot start for these datasets
    bundles_only_check = args.dry_run and bool(args.synth_bundle) and not args.datasets.strip()
    is_v4 = args.arch == V4_MODEL_ARCHITECTURE
    if args.interctc_weight is None:
        args.interctc_weight = _import_htr_v4().V4_AUX_WEIGHT if is_v4 and not args.no_self_condition else 0.3
    if not is_v4 and (args.no_self_condition or args.stem != "resnet"):
        parser.error("--no-self-condition and --stem are options of the v4 model")
    if not is_v4 and (args.stem_channels is not None or args.mid_stride != 1):
        parser.error("--stem-channels and --mid-stride are options of the v4 model")
    if args.stem_channels is not None:
        parts = [p.strip() for p in args.stem_channels.split(",")]
        if len(parts) != 4 or not all(p.isdigit() and int(p) > 0 for p in parts):
            parser.error("--stem-channels needs four positive numbers")
        if args.stem == "convnext":
            parser.error("the convnext stem has fixed channels")
        args.stem_channels = tuple(int(p) for p in parts)
    if args.mid_stride == 2 and args.num_layers < 3:
        parser.error("--mid-stride 2 needs at least three layers")
    if args.teacher_checkpoint is None:
        if args.kd_coef is not None:
            parser.error("--kd-coef needs --teacher-checkpoint")
    else:
        if not is_v4 or args.export_only:
            parser.error("--teacher-checkpoint is an option of v4 training")
        args.kd_coef = 1.0 if args.kd_coef is None else args.kd_coef
        if not args.kd_coef >= 0:
            parser.error("--kd-coef must not be negative")
    if not is_v4 and args.export_line_mode:
        parser.error("--export-line-mode is an option of the v4 model")
    args.v4_data = args.v4_data or is_v4
    _check_post_train_args(parser, args)
    _check_sampling_args(parser, args)
    if bool(args.dataset_shares) != (args.steps_per_epoch > 0):
        parser.error("--dataset-shares and --steps-per-epoch go together")
    if args.v4_data and args.arch not in LINE_ARCHITECTURES:
        parser.error("--v4-data needs a line model")
    if args.v4_data and not args.export_only:
        if not bundles_only_check and (not args.dataset_shares or not args.datasets.strip()):
            parser.error("training on v4 data needs --datasets, --dataset-shares and --steps-per-epoch")
        if args.target_height not in (None, V3_TARGET_HEIGHT):
            parser.error(f"v4 reads lines at height {V3_TARGET_HEIGHT} only")
    return args


def _resolve_target_height(args: argparse.Namespace) -> int:
    if args.target_height is not None:
        return int(args.target_height)
    return V3_TARGET_HEIGHT if args.arch in LINE_ARCHITECTURES else TARGET_HEIGHT


def _cap_samples(records: Any, max_samples: int) -> Any:
    if max_samples <= 0 or len(records) <= max_samples:
        return records
    if hasattr(records, "select"):
        return records.select(range(max_samples))
    return list(records)[:max_samples]


def _estimate_record_width(rec: Any, source: str, target_height: int) -> int:
    """Estimate resized pixel width for BucketBatchSampler without decoding full tensors eagerly."""
    try:
        if isinstance(rec, dict) and rec.get("width") and rec.get("height"):
            f = min(target_height / float(rec["height"]), 2.0)
            return max(1, min(MAX_TRANSFORM_WIDTH, int(math.ceil(float(rec["width"]) * f))))
        if source == "huggingface" and isinstance(rec, dict) and "image" in rec:
            img = rec["image"]
            w, h = getattr(img, "size", (0, 0))
            if w > 0 and h > 0:
                f = min(target_height / float(h), 2.0)
                return max(1, min(MAX_TRANSFORM_WIDTH, int(math.ceil(float(w) * f))))
        if isinstance(rec, dict) and rec.get("path"):
            from PIL import Image

            with Image.open(rec["path"]) as im:
                w, h = im.size
            if w > 0 and h > 0:
                f = min(target_height / float(h), 2.0)
                return max(1, min(MAX_TRANSFORM_WIDTH, int(math.ceil(float(w) * f))))
    except Exception:
        pass
    text = str(rec.get("text", "")) if isinstance(rec, dict) else ""
    return max(32, len(text) * 12)


def _filter_ctc_feasible(records: Any, source: str, target_height: int) -> list[Any]:
    """Filter out samples whose text is empty or longer than the estimated CTC timestep budget."""
    min_steps_fn: Any = None
    feasible_fn: Any = None
    try:
        ds_mod = _import_htr_datasets()
        min_steps_fn = getattr(ds_mod, "min_ctc_steps", None)
        feasible_fn = getattr(ds_mod, "is_ctc_feasible", None)
    except Exception:
        pass

    kept: list[Any] = []
    dropped = 0
    for rec in records:
        text = str(rec.get("text", "")).strip() if isinstance(rec, dict) else ""
        if not encode_text(text):
            dropped += 1
            continue
        w, h = 0, 0
        if isinstance(rec, dict) and rec.get("width") and rec.get("height"):
            w, h = int(rec["width"]), int(rec["height"])
        elif source == "huggingface" and isinstance(rec, dict) and "image" in rec:
            img = rec["image"]
            w, h = getattr(img, "size", (0, 0))
        elif isinstance(rec, dict) and rec.get("path"):
            try:
                from PIL import Image

                with Image.open(rec["path"]) as im:
                    w, h = im.size
            except Exception:
                w, h = 0, 0
        if w > 0 and h > 0:
            if not _is_record_ctc_feasible(text, w, h, target_height, min_steps_fn=min_steps_fn, feasible_fn=feasible_fn):
                dropped += 1
                continue
        kept.append(rec)
    if dropped > 0:
        print(f"CTC feasibility filter: kept={len(kept)}, dropped={dropped}")
    return kept


def _render_once(synth_ds: Any, folder: Path | None) -> list[Any]:
    """All synthetic lines. With ``folder`` they are kept on disk, so runs with the same settings render them once."""
    if folder is None:
        return [synth_ds[i] for i in range(len(synth_ds))]
    settings = {k: v for k, v in vars(synth_ds).items() if k not in ("fonts", "fonts_dir")}
    fonts = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in synth_ds.fonts]
    key = hashlib.sha256(json.dumps([settings, fonts], sort_keys=True).encode()).hexdigest()[:16]
    file = Path(folder) / f"synthetic-{key}.pkl"
    if file.is_file():
        return pickle.loads(file.read_bytes())  # written by this function on this machine
    records = [synth_ds[i] for i in range(len(synth_ds))]
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(records, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, file)
    return records


def _load_multi_datasets(
    dataset_names: Sequence[str],
    *,
    synthetic_count: int = 0,
    fonts_dir: Path | None = None,
    target_height: int = V3_TARGET_HEIGHT,
    seed: int = 42,
    v4: bool = False,
    synthetic_cache: Path | None = None,
    discarded: list[Any] | None = None,
):
    """Load multiple datasets (and optional synthetic samples) lazily via `htr_datasets.py`.

    For v4, labels are joined the way they are written, only half A of IAM validation is used for
    validation, and no test line is returned. The rows v4 leaves out go into ``discarded``, if given.
    """
    ds_mod = _import_htr_datasets()
    names = [n.strip().lower() for n in dataset_names if n.strip()]
    loaders = {
        "iam": getattr(ds_mod, "load_iam_hf", None),
        "gnhk": getattr(ds_mod, "load_gnhk_hf", None),
        "bentham": getattr(ds_mod, "load_bentham_hf", None),
        "rimes": getattr(ds_mod, "load_rimes_hf", None),
    }

    train_list: list[Any] = []
    val_list: list[Any] = []
    test_list: list[Any] = []
    counts: dict[str, int] = {}

    for name in names:
        loader = loaders.get(name)
        if loader is None:
            print(f"Warning: unknown dataset key {name!r} (expected one of {sorted(loaders)}). Skipping.")
            continue
        if name == "iam":
            tr, va, te = loader()
        else:
            tr, va, te = loader(seed=seed)
        tr_l, va_l, te_l = list(tr), list(va), list(te)
        if v4:
            used = ds_mod.iam_validation_a(va_l) if name == "iam" else []
            if discarded is not None:
                ids = {r["id"] for r in used}
                discarded.extend([r for r in va_l if r["id"] not in ids] + te_l)
            va_l, te_l = used, []
            tr_l, va_l = ([{**r, "text": ds_mod.join_label(r["text"])} for r in part] for part in (tr_l, va_l))
        counts[name] = len(tr_l)
        print(f"Loaded dataset '{name}': train={len(tr_l)}, val={len(va_l)}, test={len(te_l)}")
        train_list.extend(tr_l)
        val_list.extend(va_l)
        test_list.extend(te_l)

    if synthetic_count > 0:
        synth_cls = getattr(ds_mod, "SyntheticHandwritingDataset", None)
        if synth_cls is None:
            print("Warning: SyntheticHandwritingDataset not found in htr_datasets.py; skipping synthetic samples.")
        else:
            synth_ds = synth_cls(
                size=synthetic_count,
                fonts_dir=fonts_dir,
                seed=seed,
                target_height=target_height,
                augment=False,
                **({"v4_text": True} if v4 else {}),
            )
            synth_records = _render_once(synth_ds, synthetic_cache)
            counts["synthetic"] = len(synth_records)
            print(f"Added {len(synth_records)} synthetic training samples.")
            train_list.extend(synth_records)

    weight_fn = getattr(ds_mod, "compute_dataset_sampling_weights", None)
    if weight_fn is not None and counts and not v4:
        print(f"Recommended dataset sampling weights (alpha=0.5): {weight_fn(counts, alpha=0.5)}")

    return train_list, val_list, test_list


def _load_synth_bundles(folders: Sequence[Path]) -> list[Any]:
    """The lines of every ``--synth-bundle``. A sample id may appear only once."""
    ds_mod = _import_htr_datasets()
    records: list[Any] = []
    for folder in folders:
        part = ds_mod.load_synth_bundle(folder)
        print(f"Loaded bundle '{folder}': train={len(part)}")
        records.extend(part)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("--synth-bundle: the same sample id appears twice (is a bundle listed twice?)")
    return records


def _ctc_batch_loss(model: Any, batch: Any, criterion: Any, device: Any, *, aux_weight: float, return_aux: bool,
                    use_amp: bool, amp_dtype: Any, teacher: Any = None, kd_coef: float = 0.0,
                    kd_log: list[float] | None = None) -> Any:
    """The training loss of one batch: CTC on the output, plus the weighted intermediate outputs.

    With a ``teacher`` also the weighted distillation term (Spec 028), whose value goes into ``kd_log``.
    """
    import torch

    images, targets, input_lengths, target_lengths, _, key_padding_mask = _unpack_batch(batch)
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    input_lengths = input_lengths.to(device, non_blocking=True)
    target_lengths = target_lengths.to(device, non_blocking=True)
    kpm = key_padding_mask.to(device, non_blocking=True) if key_padding_mask is not None else None
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = _forward_model(model, images, key_padding_mask=kpm, return_aux=return_aux)
    logits, aux = out if isinstance(out, tuple) else (out, [])
    loss = criterion(logits.float().log_softmax(dim=-1), targets, input_lengths, target_lengths)
    if aux_weight > 0.0:
        for aux_logits in aux if isinstance(aux, list) else [aux]:
            loss = loss + float(aux_weight) * criterion(
                aux_logits.float().log_softmax(dim=-1), targets, input_lengths, target_lengths
            )
    if teacher is not None:
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            teacher_logits = _forward_model(teacher, images, key_padding_mask=kpm)
        kd = _import_distill().frame_kd_loss(logits, teacher_logits, ~kpm)
        if kd_log is not None:
            kd_log.append(float(kd.detach()))
        loss = loss + float(kd_coef) * kd
    return loss


def _post_batch_loss(post: Any, model: Any, batch: Any, device: Any, *, use_amp: bool, amp_dtype: Any) -> Any:
    """The post-training loss of one batch (Spec 026), in place of ``_ctc_batch_loss``."""
    import torch

    images, _, input_lengths, _, texts, key_padding_mask = _unpack_batch(batch)
    texts = ["".join(c for c in text if c in CHAR_TO_IDX) for text in texts]  # as encode_text does for CTC
    kpm = key_padding_mask.to(device, non_blocking=True) if key_padding_mask is not None else None
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        loss, _ = post.loss(model, images.to(device, non_blocking=True), input_lengths.to(device), kpm, texts)
    return loss


def _build_cosine_scheduler(
    optimizer: Any,
    *,
    total_steps: int,
    warmup_steps: int,
    cooldown_steps: int = 0,
):
    """Build a linear-warmup + cosine-decay (+ optional linear cooldown) LambdaLR scheduler."""
    import torch

    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))
    cooldown_steps = max(0, min(int(cooldown_steps), max(0, total_steps - warmup_steps - 1)))
    cosine_steps = max(1, total_steps - warmup_steps - cooldown_steps)
    min_lr_ratio = 0.01

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-6, float(step + 1) / float(warmup_steps))
        if step < warmup_steps + cosine_steps:
            progress = float(step - warmup_steps) / float(max(1, cosine_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
        if cooldown_steps > 0:
            cd_progress = float(step - warmup_steps - cosine_steps) / float(max(1, cooldown_steps))
            return max(0.0, min_lr_ratio * (1.0 - cd_progress))
        return min_lr_ratio

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _evaluate(model: Any, loader: Any, criterion: Any, device: Any, *, use_amp: bool, amp_dtype: Any):
    import torch

    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: list[str] = []
    all_targets: list[str] = []
    with torch.no_grad():
        for batch in loader:
            images, targets, input_lengths, target_lengths, texts, key_padding_mask = _unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            input_lengths = input_lengths.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            kpm = key_padding_mask.to(device, non_blocking=True) if key_padding_mask is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = _forward_model(model, images, key_padding_mask=kpm, return_aux=False)
            log_probs = logits.float().log_softmax(dim=-1)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            total_loss += float(loss.item())
            n_batches += 1
            pred_indices = logits.argmax(dim=-1).cpu().numpy()  # (T, B)
            for b in range(pred_indices.shape[1]):
                t_len = int(input_lengths[b].item())
                all_preds.append(decode_ctc_greedy(pred_indices[:t_len, b], FULL_ASCII_CHARS))
                all_targets.append(texts[b])
    avg_loss = total_loss / max(1, n_batches)
    return avg_loss, compute_cer(all_preds, all_targets), compute_wer(all_preds, all_targets)


def _build_model_from_args(args: argparse.Namespace, target_height: int) -> tuple[Any, str, str]:
    """Instantiate either v2 ModernHTRModel or v3 ConformerHTRModel based on CLI args."""
    if args.arch == V4_MODEL_ARCHITECTURE:
        model_cls, _ = _get_v4_model_classes()
        model = model_cls(
            num_classes=NUM_CLASSES,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            conv_kernel_size=args.conv_kernel_size,
            dropout=args.dropout,
            drop_path=args.drop_path,
            self_condition=not args.no_self_condition,
            stem=args.stem,
            stem_channels=args.stem_channels,
            mid_stride=args.mid_stride,
        )
        return model, V4_MODEL_ARCHITECTURE, _import_htr_v4().V4_VERSION

    if args.arch == V3_MODEL_ARCHITECTURE:
        model_cls, _ = _get_v3_model_classes()
        model = model_cls(
            num_classes=NUM_CLASSES,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            conv_kernel_size=args.conv_kernel_size,
            dropout=args.dropout,
            drop_path=args.drop_path,
            target_height=target_height,
            interctc_weight=args.interctc_weight,
        )
        return model, V3_MODEL_ARCHITECTURE, V3_MODEL_VERSION

    model_cls, _ = _get_model_classes()
    model = model_cls(
        num_classes=NUM_CLASSES,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    )
    return model, MODEL_ARCHITECTURE, MODEL_VERSION


def main(argv: Sequence[str] | None = None) -> int:
    import functools

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    args = parse_args(argv)
    if args.grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")
    target_height = _resolve_target_height(args)
    is_line = args.arch in LINE_ARCHITECTURES

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(
        f"Using device: {device} | arch={args.arch} | target_height={target_height} "
        f"(amp={use_amp}, dtype={amp_dtype if use_amp else 'fp32'})"
    )

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    model, arch_name, arch_version = _build_model_from_args(args, target_height=target_height)
    model = model.to(device)

    dataset_label = (
        f"multi:{args.datasets}"
        if args.datasets.strip()
        else (args.hf_name if args.dataset == "huggingface" else f"iam_local:{args.data_dir}")
    )
    if args.synth_bundle:  # recorded in reader.json, so a bundle-trained model says so
        dataset_label += f"+bundle:{','.join(folder.name for folder in args.synth_bundle)}"
    if args.pseudo_labels:  # the count only: the folder names of real pages do not go into reader.json
        dataset_label += f"+pseudo:{len(args.pseudo_labels)}"

    if args.export_only:
        if not args.resume or not args.resume.is_file():
            raise FileNotFoundError("--export-only requires a valid --resume checkpoint path")
        ckpt = _torch_load_checkpoint(args.resume, map_location=device)
        _check_variant(ckpt, model)
        model.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
        export_temp = ckpt.get("temperature")
        meta = export_onnx_and_meta(
            model,
            args.output_dir,
            cer=float(ckpt.get("best_cer", 1.0)),
            wer=float(ckpt.get("best_wer", 1.0)),
            dataset_name=dataset_label,
            quantize=args.quantize,
            target_height=target_height,
            architecture=arch_name,
            version=arch_version,
            temperature=export_temp,
            granularity="line" if is_line else None,
            v4_data=args.v4_data,
            line_mode=args.export_line_mode,
        )
        print(f"Exported ONNX and metadata to {args.output_dir}: {meta}")
        return 0

    if args.post_train:  # a missing file must not silently start from random weights
        for flag, path in (("--init-weights", args.init_weights), ("--resume", args.resume)):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"--post-train: {flag} {path} does not exist")
        _refuse_overwrite(args)
    sampling = _sampling_record(args)
    bundle_records = _load_synth_bundles(args.synth_bundle)
    pseudo_records = _load_pseudo(args)
    discarded: list[Any] = []  # loaded rows that are not used, for the pseudo-label check
    if args.dry_run and bundle_records and not args.datasets.strip():
        train_raw, val_raw, test_raw = [], [], []  # check the bundles alone, without fetching anything
        data_source = "multi"
    elif args.datasets.strip():
        ds_names = [s.strip() for s in args.datasets.split(",") if s.strip()]
        train_raw, val_raw, test_raw = _load_multi_datasets(
            ds_names,
            synthetic_count=args.synthetic_count,
            fonts_dir=args.fonts_dir,
            target_height=target_height,
            seed=args.seed,
            v4=args.v4_data,
            synthetic_cache=None if args.dry_run else args.synthetic_cache,  # a dry run writes nothing
            discarded=discarded if pseudo_records else None,
        )
        data_source = "multi"
    elif args.dataset == "huggingface":
        train_raw, val_raw, test_raw = _load_hf_splits(args.hf_name)
        data_source = "huggingface"
    else:
        all_samples = _load_iam_local_samples(args.data_dir)
        train_raw, val_raw, test_raw = writer_disjoint_split(all_samples, val_ratio=0.1, test_ratio=0.1, seed=args.seed)
        data_source = "iam_local"

    if pseudo_records:  # before the cap: a row that is cut off is held out all the same
        ds_mod = _import_htr_datasets()
        held = ds_mod.pixel_digests([*val_raw, *test_raw, *discarded])
        if leaked := [r["id"] for r in pseudo_records if ds_mod.pixel_digests([r]) & held]:
            raise ValueError(f"pseudo-labels with the image of a validation or test line, e.g. {leaked[:3]}")
    train_raw = _cap_samples(train_raw, args.max_samples)
    val_raw = _cap_samples(val_raw, args.max_samples)
    test_raw = _cap_samples(test_raw, args.max_samples)
    if bundle_records:  # only then: list() would load a lazy Hugging Face split into memory
        train_raw = list(train_raw) + bundle_records  # after the cap, and never into validation or test
    if pseudo_records:
        train_raw = list(train_raw) + pseudo_records  # also after the cap, and only here

    if is_line or args.datasets.strip():
        train_raw = _filter_ctc_feasible(train_raw, data_source, target_height)
        val_raw = _filter_ctc_feasible(val_raw, data_source, target_height)
        test_raw = _filter_ctc_feasible(test_raw, data_source, target_height)
    if args.dry_run:
        kept = {r.get("id") for r in train_raw if isinstance(r, dict)}
        if lost := [r["id"] for r in bundle_records if r["id"] not in kept]:
            raise RuntimeError(f"{len(lost)} bundle lines would be dropped as CTC-infeasible, e.g. {lost[:3]}")

    print(f"Splits -> train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}")
    train_ds = _make_torch_dataset(
        train_raw,
        source=data_source,
        train=True,
        augment=not args.no_augment,
        target_height=target_height,
        augment_v3=args.augment_v3,
        word_crop_prob=args.word_crop_prob,
        seed=args.seed if args.v4_data else None,
    )
    val_ds = _make_torch_dataset(
        val_raw,
        source=data_source,
        train=False,
        augment=False,
        target_height=target_height,
    )
    test_ds = _make_torch_dataset(
        test_raw,
        source=data_source,
        train=False,
        augment=False,
        target_height=target_height,
    )

    collate_fn = functools.partial(_collate_ctc_v3, target_height=target_height) if is_line else _collate_ctc
    pin = device.type == "cuda"
    train_sampler: Any = None
    if args.bucket_batching or args.dataset_shares:
        widths = [_estimate_record_width(rec, data_source, target_height) for rec in train_raw]
        if args.dataset_shares:
            v4_mod = _import_htr_v4()
            weights = None
            if args.hard_weight is not None:
                hard = [bool(isinstance(rec, dict) and rec.get("is_hard_example")) for rec in train_raw]
                if not any(hard):
                    raise ValueError("--hard-weight: no training line is marked as a hard example")
                weights = [args.hard_weight if h else 1.0 for h in hard]
            train_sampler = v4_mod.ShareBatchSampler(
                [str(rec.get("dataset", "")) for rec in train_raw], widths, v4_mod.parse_shares(args.dataset_shares),
                batch_size=args.batch_size, steps=args.steps_per_epoch, seed=args.seed, weights=weights,
            )
            print(f"Lines per epoch: {train_sampler.counts} in {len(train_sampler)} batches")
        else:
            train_sampler = BucketBatchSampler(widths=widths, batch_size=args.batch_size, seed=args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=pin,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=pin,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
    )

    if args.init_weights and args.init_weights.is_file():
        init_ckpt = _torch_load_checkpoint(args.init_weights, map_location=device)
        if args.post_train:
            _check_variant(init_ckpt, model)
        init_state = init_ckpt.get("ema_state_dict", init_ckpt.get("model_state_dict", init_ckpt))
        model.load_state_dict(init_state)
        print(f"Loaded initial weights (without optimizer/scheduler) from {args.init_weights}")

    distil: dict[str, Any] = {}
    distil_record: dict[str, Any] = {}
    if args.teacher_checkpoint is not None:
        teacher = _import_distill().load_teacher(args.teacher_checkpoint, sys.modules[__name__],
                                                 nhead=args.teacher_nhead, device=device)
        distil = {"teacher": teacher, "kd_coef": args.kd_coef}
        distil_record = {"teacher_sha256": hashlib.sha256(args.teacher_checkpoint.read_bytes()).hexdigest(),
                         "kd_coef": args.kd_coef}

    post = None
    if args.post_train:  # built now: the model holds the start weights (a resume replaces them from its file)
        post = _import_rl_ctc().PostTrainer(
            model, sorted(CHAR_TO_IDX, key=CHAR_TO_IDX.__getitem__), mode=args.post_train, ctc_coef=args.ctc_coef,
            kl_coef=args.kl_coef, nbest_k=args.nbest, seed=args.seed,
        )
        print(f"Post-training ({args.post_train}): the CTC term covers the main output only, "
              "so the InterCTC weight does not apply")

    if args.dry_run:
        train_ds.epoch = 0
        checked = 0
        for index, rec in enumerate(train_raw):
            if isinstance(rec, dict) and rec.get("dataset") == "bundle":
                train_ds[index]  # the same resize, augmentation and label encoding that training uses
                checked += 1
        model.train()
        if post is not None:
            post.prepare(model)
            loss = _post_batch_loss(post, model, next(iter(train_loader)), device, use_amp=use_amp, amp_dtype=amp_dtype)
        else:
            loss = _ctc_batch_loss(
                model, next(iter(train_loader)), nn.CTCLoss(blank=0, zero_infinity=False), device,
                aux_weight=args.interctc_weight, return_aux=is_line, use_amp=use_amp, amp_dtype=amp_dtype, **distil,
            )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"dry run: loss or gradients are not finite (loss={float(loss):.4f})")
        print(f"Dry run passed: {checked} bundle lines, {len(train_raw)} training lines, loss={float(loss.detach()):.4f}")
        return 0

    ema = _EMA(model, decay=args.ema_decay)
    active_model = model
    if args.compile and hasattr(torch, "compile"):
        try:
            active_model = torch.compile(model)
            print("Enabled torch.compile() for training model.")
        except Exception as exc:
            print(f"Warning: torch.compile() skipped: {exc}")
            active_model = model

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.epochs * updates_per_epoch
    if args.scheduler == "cosine":
        scheduler = _build_cosine_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=int(round(total_steps * args.warmup_ratio)),
            cooldown_steps=args.cooldown_epochs * updates_per_epoch,
        )
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            epochs=args.epochs,
            steps_per_epoch=updates_per_epoch,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    start_epoch = 0
    best_cer = float("inf")
    best_wer = float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []
    ckpt_path, last_ckpt_path = _checkpoint_paths(args)

    if args.resume and args.resume.is_file():
        ckpt = _torch_load_checkpoint(args.resume, map_location=device)
        _check_variant(ckpt, model)
        if post is None and "post_train" in ckpt:
            raise ValueError(f"{args.resume} is a post-training run; resume it with --post-train")
        if post is not None and "post_train" not in ckpt:
            raise ValueError(f"{args.resume} has no post-training state; start one from it with --init-weights")
        if ckpt.get("sampling", {}) != sampling:
            print(f"Warning: sampling settings differ from the resumed run: {ckpt.get('sampling', {})} there, "
                  f"{sampling} here")
        model.load_state_dict(ckpt["model_state_dict"])
        if post is not None:
            post.load_state_dict(ckpt["post_train"])
        ema.shadow.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
        if "ema_step" in ckpt:
            ema._step = int(ckpt["ema_step"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):  # empty when no scaler is used
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_cer = float(ckpt.get("best_cer", float("inf")))
        best_wer = float(ckpt.get("best_wer", float("inf")))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        if ckpt_path.is_file():  # older `last` files were saved before their best score was updated
            on_disk = _torch_load_checkpoint(ckpt_path, map_location="cpu")
            if float(on_disk.get("best_cer", float("inf"))) < best_cer:
                best_cer, best_wer = float(on_disk["best_cer"]), float(on_disk.get("best_wer", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_cer={best_cer:.4f})")

    if distil:  # a teacher built with the wrong number of heads shows here
        _, teacher_cer, _ = _evaluate(distil["teacher"], val_loader, criterion, device, use_amp=use_amp, amp_dtype=amp_dtype)
        print(f"Teacher on validation: CER={teacher_cer:.4f}")

    def checkpoint_state(epoch: int) -> dict[str, Any]:
        state: dict[str, Any] = {
            "epoch": epoch,
            "arch": arch_name,
            "version": arch_version,
            "target_height": target_height,
            "run_name": args.run_name,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.shadow.state_dict(),
            "ema_step": ema._step,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_cer": best_cer,
            "best_wer": best_wer,
            "bad_epochs": bad_epochs,
            "history": history,
        }
        if getattr(model, "variant", {}):
            state["variant"] = model.variant
        if distil_record:
            state["distill"] = distil_record
        if post is not None:
            state["post_train"] = post.state_dict()
        if sampling:
            state["sampling"] = sampling
        return state

    if post is not None and not (args.resume and args.resume.is_file()):  # the score an epoch has to beat
        if not len(val_ds):
            raise ValueError("--post-train needs validation lines to score the start weights")
        _, best_cer, best_wer = _evaluate(ema.shadow, val_loader, criterion, device, use_amp=use_amp,
                                          amp_dtype=amp_dtype)
        print(f"Start weights on validation: CER={best_cer:.4f} | WER={best_wer:.4f}")
        _save_checkpoint(checkpoint_state(-1), ckpt_path)

    # A run resumed after it had already stopped early goes straight to calibration and export.
    epochs = range(start_epoch, args.epochs) if bad_epochs < args.patience else range(0)
    for epoch in epochs:
        t0 = time.perf_counter()
        if args.v4_data:  # dropout and SpecAugment are then the same after a resume
            torch.manual_seed(args.seed * 1000 + epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_ds.epoch = epoch  # workers start anew every epoch and copy it
        active_model.train()
        if post is not None:
            post.prepare(active_model)
            seen_before = (post.lines, post.differing)
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        n_batches = 0
        kd_log: list[float] = []
        for step, batch in enumerate(train_loader, start=1):
            if post is not None:
                loss = _post_batch_loss(post, active_model, batch, device, use_amp=use_amp, amp_dtype=amp_dtype)
                if args.min_differing_share is not None and post.should_stop(args.min_differing_share,
                                                                             args.min_differing_after):
                    print(f"Stopping: {post.differing_share:.3f} of {post.lines} lines had readings with different "
                          f"risks, below --min-differing-share {args.min_differing_share}")
                    return 3
            else:
                loss = _ctc_batch_loss(
                    active_model, batch, criterion, device, aux_weight=args.interctc_weight, return_aux=is_line,
                    use_amp=use_amp, amp_dtype=amp_dtype, **distil, kd_log=kd_log,
                )
            scaled_loss = loss / float(args.grad_accum)
            scaler.scale(scaled_loss).backward()
            train_loss += float(loss.item())
            n_batches += 1

            is_step = (step % args.grad_accum == 0) or (step == len(train_loader))
            if is_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                    scheduler.step()
                ema.update(model)

        avg_train_loss = train_loss / max(1, n_batches)
        train_seconds = time.perf_counter() - t0
        val_loss, val_cer, val_wer = _evaluate(
            ema.shadow, val_loader, criterion, device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        elapsed = time.perf_counter() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | lr={cur_lr:.2e} | train_loss={avg_train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_cer={val_cer:.4f} | val_wer={val_wer:.4f} "
            f"| {elapsed:.1f}s"
        )
        row = {
            "epoch": epoch + 1,
            "lr": cur_lr,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_cer": val_cer,
            "val_wer": val_wer,
            "train_seconds": round(train_seconds, 2),
            "val_seconds": round(elapsed - train_seconds, 2),
        }
        if kd_log:
            row["kd_loss"] = sum(kd_log) / len(kd_log)
        if post is not None:
            lines = post.lines - seen_before[0]
            row["differing_share"] = (post.differing - seen_before[1]) / max(1, lines)
            print(f"Post-training: {row['differing_share']:.3f} of {lines} lines with different risks")
        history.append(row)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        improved = val_cer < best_cer
        if improved:
            best_cer, best_wer, bad_epochs = val_cer, val_wer, 0
        else:
            bad_epochs += 1
        state = checkpoint_state(epoch)
        # Best first: if the run dies between the two, `last` still holds the previous epoch and the
        # epoch is repeated. The other way round, `last` would claim a best score no file has.
        if improved:
            _save_checkpoint(state, ckpt_path)
        _save_checkpoint(state, last_ckpt_path)
        if bad_epochs >= args.patience:
            print(f"Early stopping after {args.patience} epochs without val_cer improvement.")
            break

    best_ckpt: dict[str, Any] | None = None
    if ckpt_path.is_file():
        best_ckpt = _torch_load_checkpoint(ckpt_path, map_location=device)
        ema.shadow.load_state_dict(best_ckpt["ema_state_dict"])

    calibrated_temp: float | None = None
    if args.calibrate_temp:
        calibrated_temp = calibrate_temperature(
            ema.shadow, val_loader, device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        print(f"Calibrated softmax temperature on val set: T={calibrated_temp:.4f}")
        if best_ckpt is not None:  # so that --export-only bakes in the same temperature
            best_ckpt["temperature"] = calibrated_temp
            _save_checkpoint(best_ckpt, ckpt_path)

    if args.v4_data:  # runs are compared on validation; test lines are read once, by eval/score_reader.py
        test_cer, test_wer = best_cer, best_wer
        print(f"Best on IAM validation A -> CER={best_cer:.4f} | WER={best_wer:.4f} (test lines not read)")
    else:
        test_loss, test_cer, test_wer = _evaluate(
            ema.shadow, test_loader, criterion, device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        print(f"Held-out TEST -> loss={test_loss:.4f} | CER={test_cer:.4f} | WER={test_wer:.4f}")
    meta = export_onnx_and_meta(
        ema.shadow,
        args.output_dir,
        cer=test_cer,
        wer=test_wer,
        dataset_name=dataset_label,
        quantize=args.quantize,
        target_height=target_height,
        architecture=arch_name,
        version=arch_version,
        temperature=calibrated_temp,
        granularity="line" if is_line else None,
        v4_data=args.v4_data,
        line_mode=args.export_line_mode,
    )
    if args.run_name:
        meta["run_name"] = args.run_name
        (args.output_dir / "reader.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved ONNX & reader.json to {os.fspath(args.output_dir)} (arch={meta['architecture']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
