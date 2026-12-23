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
import inspect
import json
import math
import os
import random
import re
import time
from collections.abc import Sequence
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
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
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
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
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


def build_model_classes():
    """Define PyTorch nn.Module classes lazily so pure-Python helpers work without torch."""
    torch, nn = _require_torch()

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
        """ONNX export wrapper emitting softmax probabilities (T, B, C) for HTRPipeline CTC."""

        def __init__(self, core: ModernHTRModel) -> None:
            super().__init__()
            self.core = core

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.core(x), dim=-1)

    return SEBlock, ResBlock, PositionalEncoding1D, ModernHTRModel, ModernHTRForONNX


def _get_model_classes():
    """Return (ModernHTRModel, ModernHTRForONNX) classes."""
    _, _, _, model_cls, onnx_cls = build_model_classes()
    return model_cls, onnx_cls


class _EMA:
    """Simple exponential moving average of model weights."""

    def __init__(self, model: Any, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    def update(self, model: Any) -> None:
        import torch

        with torch.no_grad():
            for sp, mp in zip(self.shadow.parameters(), model.parameters(), strict=True):
                sp.mul_(self.decay).add_(mp.detach(), alpha=1.0 - self.decay)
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


def _make_torch_dataset(records: Any, *, source: str, train: bool, augment: bool):
    from PIL import Image
    from torch.utils.data import Dataset

    class HTRLineDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int):
            rec = records[idx]
            if source == "huggingface":
                raw_img = rec["image"]
                if isinstance(raw_img, Image.Image):
                    arr = np.asarray(raw_img.convert("L"), dtype=np.uint8)
                else:
                    arr = _to_gray_uint8(np.asarray(raw_img))
                text = str(rec.get("text", "")).strip()
            else:
                with Image.open(rec["path"]) as im:
                    arr = np.asarray(im.convert("L"), dtype=np.uint8)
                text = str(rec["text"]).strip()

            if train and augment:
                arr = augment_handwriting(arr)
            tensor_np = aspect_preserving_resize(arr, target_height=TARGET_HEIGHT, padding=DEFAULT_PADDING)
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


def export_onnx_and_meta(
    model: Any,
    output_dir: Path,
    *,
    cer: float,
    wer: float,
    dataset_name: str,
    quantize: bool = False,
) -> dict[str, Any]:
    """Export FP32 ONNX (+ optional INT8 dynamic quantization) and HTRPipeline `reader.json`."""
    import torch

    _, onnx_cls = _get_model_classes()
    output_dir.mkdir(parents=True, exist_ok=True)
    wrapped = onnx_cls(copy.deepcopy(model).cpu().eval()).eval()
    onnx_path = output_dir / "reader.onnx"
    dummy = torch.randn(1, 1, TARGET_HEIGHT, 256, dtype=torch.float32)

    onnx_export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch", 3: "width"},
            "output": {0: "time", 1: "batch"},
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_export_kwargs["dynamo"] = False

    torch.onnx.export(
        wrapped,
        dummy,
        str(onnx_path),
        **onnx_export_kwargs,
    )

    # Verify ONNX Runtime parity on the dummy input.
    max_diff: float | None = None
    try:
        import onnxruntime as ort

        with torch.no_grad():
            pt_out = wrapped(dummy).numpy()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
    except Exception as exc:
        print(f"Warning: ONNX Runtime parity check skipped: {exc}")

    int8_path: str | None = None
    if quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q_out = output_dir / "reader_int8.onnx"
            quantize_dynamic(str(onnx_path), str(q_out), weight_type=QuantType.QInt8)
            int8_path = str(q_out)
        except Exception as exc:
            print(f"Warning: INT8 quantization skipped: {exc}")

    meta: dict[str, Any] = {
        "chars": list(FULL_ASCII_CHARS),
        "cer": float(cer),
        "wer": float(wer),
        "fake_rnn": False,
        "architecture": MODEL_ARCHITECTURE,
        "version": MODEL_VERSION,
        "input_height": TARGET_HEIGHT,
        "case_aware": True,
        "dataset": dataset_name,
    }
    if max_diff is not None:
        meta["onnx_max_abs_diff"] = max_diff
    if int8_path is not None:
        meta["int8_model"] = Path(int8_path).name

    meta_path = output_dir / "reader.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Modern Hybrid CNN+Transformer-CTC HTR model.")
    parser.add_argument("--dataset", choices=("huggingface", "iam_local"), default="huggingface")
    parser.add_argument("--hf-name", default="Teklia/IAM-line")
    parser.add_argument("--data-dir", type=Path, default=Path("iam_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_htr_v2"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA.")
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentations.")
    parser.add_argument("--quantize", action="store_true", help="Also export INT8 quantized ONNX.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .pt path to resume.")
    parser.add_argument("--export-only", action="store_true", help="Only export checkpoint to ONNX.")
    return parser.parse_args(argv)


def _evaluate(model: Any, loader: Any, criterion: Any, device: Any, *, use_amp: bool, amp_dtype: Any):
    import torch

    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: list[str] = []
    all_targets: list[str] = []
    with torch.no_grad():
        for images, targets, input_lengths, target_lengths, texts in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            input_lengths = input_lengths.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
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


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Using device: {device} (amp={use_amp}, dtype={amp_dtype if use_amp else 'fp32'})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_cls, _ = _get_model_classes()
    model = model_cls(
        num_classes=NUM_CLASSES,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)

    dataset_label = args.hf_name if args.dataset == "huggingface" else f"iam_local:{args.data_dir}"

    if args.export_only:
        if not args.resume or not args.resume.is_file():
            raise FileNotFoundError("--export-only requires a valid --resume checkpoint path")
        ckpt = _torch_load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
        meta = export_onnx_and_meta(
            model,
            args.output_dir,
            cer=float(ckpt.get("best_cer", 1.0)),
            wer=float(ckpt.get("best_wer", 1.0)),
            dataset_name=dataset_label,
            quantize=args.quantize,
        )
        print(f"Exported ONNX and metadata to {args.output_dir}: {meta}")
        return 0

    if args.dataset == "huggingface":
        train_raw, val_raw, test_raw = _load_hf_splits(args.hf_name)
    else:
        all_samples = _load_iam_local_samples(args.data_dir)
        train_raw, val_raw, test_raw = writer_disjoint_split(all_samples, val_ratio=0.1, test_ratio=0.1, seed=args.seed)

    print(f"Splits -> train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}")
    train_ds = _make_torch_dataset(train_raw, source=args.dataset, train=True, augment=not args.no_augment)
    val_ds = _make_torch_dataset(val_raw, source=args.dataset, train=False, augment=False)
    test_ds = _make_torch_dataset(test_raw, source=args.dataset, train=False, augment=False)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=_collate_ctc, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=_collate_ctc, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=_collate_ctc, pin_memory=pin,
    )

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    ema = _EMA(model, decay=args.ema_decay)

    start_epoch = 0
    best_cer = float("inf")
    best_wer = float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []
    ckpt_path = args.output_dir / "best_htr_v2.pt"
    last_ckpt_path = args.output_dir / "last_htr_v2.pt"

    if args.resume and args.resume.is_file():
        ckpt = _torch_load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.shadow.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_cer = float(ckpt.get("best_cer", float("inf")))
        best_wer = float(ckpt.get("best_wer", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_cer={best_cer:.4f})")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        n_batches = 0
        for images, targets, input_lengths, target_lengths, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            input_lengths = input_lengths.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
            log_probs = logits.float().log_softmax(dim=-1)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                scheduler.step()
            ema.update(model)
            train_loss += float(loss.item())
            n_batches += 1

        avg_train_loss = train_loss / max(1, n_batches)
        val_loss, val_cer, val_wer = _evaluate(
            ema.shadow, val_loader, criterion, device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | train_loss={avg_train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_cer={val_cer:.4f} | val_wer={val_wer:.4f} "
            f"| {elapsed:.1f}s"
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_cer": val_cer,
            "val_wer": val_wer,
        }
        history.append(row)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.shadow.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_cer": best_cer,
            "best_wer": best_wer,
            "history": history,
        }
        torch.save(state, last_ckpt_path)

        if val_cer < best_cer:
            best_cer = val_cer
            best_wer = val_wer
            bad_epochs = 0
            state["best_cer"] = best_cer
            state["best_wer"] = best_wer
            torch.save(state, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without val_cer improvement.")
                break

    if ckpt_path.is_file():
        best_ckpt = _torch_load_checkpoint(ckpt_path, map_location=device)
        ema.shadow.load_state_dict(best_ckpt["ema_state_dict"])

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
    )
    print(f"Saved ONNX & reader.json to {os.fspath(args.output_dir)} (arch={meta['architecture']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
