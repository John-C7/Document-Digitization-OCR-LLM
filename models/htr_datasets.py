"""Multi-dataset adapters, v3 handwriting augmentations, synthetic generator, and data hygiene.

All pure-Python/NumPy helpers and `SyntheticHandwritingDataset` are importable without PyTorch
or HuggingFace `datasets` installed. Heavy libraries (`datasets`, `torch`) are lazy-imported
inside the functions that require them, and `cv2` / `PIL` are imported lazily inside image
functions.

Normalized record schema produced by all loaders and generators::

    {
        "id": str,
        "writer_id": str,
        "text": str,
        "dataset": str,
        "is_word_crop": bool,
        "image": PIL.Image.Image | np.ndarray,  # or "path": str
    }
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Aligned with models/train_htr.py (kept standalone to avoid circular imports).
FULL_ASCII_CHARS: list[str] = [chr(code) for code in range(32, 127)]
CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(FULL_ASCII_CHARS)}
NUM_CLASSES: int = len(FULL_ASCII_CHARS) + 1

_IAM_FORM_RE = re.compile(r"^([a-zA-Z]\d{2}-\d{3}[a-zA-Z]?)")
_SPACED_PUNCT_RE = re.compile(
    r"\s+[.,!?;:)\]]|[([]\s+|\s+'(?:[a-zA-Z]{1,2}\b|\s)|\s+n't\b|\s+['\"]\s+"
)
_PUNCT_SET = set(string.punctuation)
_INVALID_WRITER_IDS = frozenset({"", "unknown", "none", "null", "na", "n/a"})

_IMAGE_KEYS = ("image", "img", "pixel_values")
_TEXT_KEYS = ("text", "transcription", "label", "sentence", "ground_truth", "gt")
_WRITER_KEYS = ("writer_id", "page_id", "writer", "author", "form_id", "document_id", "doc_id")
_ID_KEYS = ("id", "sample_id", "filename", "file_name", "name", "image_id", "path")


def _to_gray_uint8(img: Any) -> np.ndarray:
    """Convert a PIL Image or HxW / HxWxC NumPy array to a 2D uint8 grayscale array."""
    arr = np.asarray(img)
    if arr.ndim == 0 or arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] >= 3:
            rgb = arr[:, :, :3].astype(np.float32)
            arr = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _extract_writer_id(sample: Any, fallback: str = "unknown") -> str:
    """Derive a stable writer/form identifier matching `models/train_htr.py` conventions."""
    if isinstance(sample, dict):
        for key in _WRITER_KEYS:
            val = sample.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
        sample_id = ""
        for key in _ID_KEYS:
            val = sample.get(key)
            if val is not None and str(val).strip() != "":
                sample_id = str(val).strip()
                break
    elif isinstance(sample, (tuple, list)) and sample:
        sample_id = Path(str(sample[0])).stem
    else:
        sample_id = str(sample)

    if not sample_id:
        return fallback
    name = Path(sample_id).stem
    match = _IAM_FORM_RE.match(name)
    if match:
        return match.group(1)
    if "-" in name:
        return name.split("-", 1)[0]
    return name or fallback


def writer_disjoint_split(
    samples: Sequence[Any],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Split samples into (train, val, test) grouped by writer ID with zero writer overlap."""
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")
    if not samples:
        return [], [], []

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
    val_writers = set(writer_ids[n_test : n_test + n_val])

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


# ---------------------------------------------------------------------------
# v3 Handwriting Augmentation Pipeline
# ---------------------------------------------------------------------------


def _add_paper_lines(gray: np.ndarray, r: random.Random) -> np.ndarray:
    """Overlay faint ruled or grid lines simulating notebook/form paper."""
    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return gray
    out = gray.astype(np.float32)
    is_grid = r.random() < 0.35
    line_strength = r.uniform(12.0, 38.0)

    # Ruled horizontal line(s), slightly skewed or near baseline.
    spacing_y = r.randint(max(10, int(h * 0.45)), max(12, int(h * 0.95)))
    y0 = r.randint(0, max(0, spacing_y - 1))
    thickness = 1 if h < 96 else r.choice((1, 2))
    for y in range(y0, h, spacing_y):
        y_end = min(h, y + thickness)
        out[y:y_end, :] -= line_strength

    if is_grid:
        spacing_x = r.randint(max(12, int(h * 0.35)), max(16, int(h * 0.85)))
        x0 = r.randint(0, max(0, spacing_x - 1))
        for x in range(x0, w, spacing_x):
            x_end = min(w, x + thickness)
            out[:, x:x_end] -= line_strength * 0.8

    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_illumination_gradient(gray: np.ndarray, r: random.Random) -> np.ndarray:
    """Apply a smooth linear or radial shadow illumination gradient."""
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return gray

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if r.random() < 0.6:
        # Smooth linear shadow ramp along a random orientation.
        angle = r.uniform(0.0, 2.0 * math.pi)
        nx = (xx / max(1, w - 1)) - 0.5
        ny = (yy / max(1, h - 1)) - 0.5
        proj = nx * math.cos(angle) + ny * math.sin(angle)
        pmin, pmax = float(proj.min()), float(proj.max())
        norm = (proj - pmin) / max(1e-6, pmax - pmin)
        lo = r.uniform(0.68, 0.92)
        hi = r.uniform(0.96, 1.08)
        field = lo + (hi - lo) * norm
    else:
        # Smooth radial illumination / corner shadow.
        cx = r.uniform(-0.2, 1.2) * w
        cy = r.uniform(-0.3, 1.3) * h
        max_dist = math.hypot(max(cx, w - cx), max(cy, h - cy)) + 1e-6
        dist = np.hypot(xx - cx, yy - cy) / max_dist
        strength = r.uniform(0.10, 0.30)
        if r.random() < 0.5:
            field = 1.0 - strength * (dist**1.6)
        else:
            field = (1.0 - strength) + strength * (dist**1.4)

    return np.clip(gray.astype(np.float32) * field, 0, 255).astype(np.uint8)


def _apply_elastic_distortion(
    gray: np.ndarray,
    r: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Apply smooth elastic/grid displacement using cv2.remap with BORDER_REPLICATE."""
    import cv2

    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return gray

    alpha = r.uniform(0.8, 3.2)
    sigma = r.uniform(max(2.5, h * 0.08), max(4.5, h * 0.22))
    ksize = int(max(3, round(sigma * 3) * 2 + 1))
    ksize = min(ksize, 31)

    dx = np_rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32)
    dy = np_rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32)
    dx = cv2.GaussianBlur(dx, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    dy = cv2.GaussianBlur(dy, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)

    dx_max = float(np.max(np.abs(dx)))
    dy_max = float(np.max(np.abs(dy)))
    if dx_max > 1e-6:
        dx = dx * (alpha / dx_max)
    if dy_max > 1e-6:
        dy = dy * (alpha * 0.8 / dy_max)

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    map_x = grid_x + dx
    map_y = grid_y + dy
    return cv2.remap(
        gray,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _add_paper_lines_v2(gray: np.ndarray, r: random.Random) -> np.ndarray:
    """Overlay realistic ruled (35%), grid (15%), or plain (50%) notebook/form paper lines.

    Varies line strength, thickness, gentle skew, occasional gaps/breaks, and lets rules cross
    descenders naturally.
    """
    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return gray
    roll = r.random()
    if roll >= 0.50:
        return gray  # 50% plain paper
    is_grid = roll >= 0.35  # 35% ruled, 15% grid

    out = gray.astype(np.float32)
    line_strength = r.uniform(10.0, 42.0)
    thickness = 1 if h < 96 else r.choice((1, 2))
    skew_dy = r.uniform(-2.0, 2.0)
    has_breaks = r.random() < 0.35

    spacing_y = r.randint(max(12, int(h * 0.42)), max(16, int(h * 0.90)))
    # Place at least one ruled line near typical baseline/descender zone.
    y0 = r.randint(max(0, int(h * 0.58)), max(1, int(h * 0.86))) if r.random() < 0.65 else r.randint(0, max(0, spacing_y - 1))
    xs = np.arange(w, dtype=np.float32)
    slope = skew_dy / max(1.0, float(w))
    base_ys = list(range(y0, h, spacing_y))
    if y0 - spacing_y >= 0:
        base_ys.insert(0, y0 - spacing_y)
    for by in base_ys:
        line_ys = np.round(by + slope * (xs - w * 0.5)).astype(np.int32)
        if has_breaks:
            gap_mask = np.ones(w, dtype=bool)
            for _ in range(r.randint(1, 3)):
                gx = r.randint(0, max(0, w - 1))
                gw = r.randint(4, max(5, w // 12))
                gap_mask[gx : min(w, gx + gw)] = False
        else:
            gap_mask = np.ones(w, dtype=bool)
        for t in range(thickness):
            ys = line_ys + t
            valid = gap_mask & (ys >= 0) & (ys < h)
            out[ys[valid], xs[valid].astype(np.int32)] -= line_strength

    if is_grid:
        spacing_x = r.randint(max(12, int(h * 0.35)), max(18, int(h * 0.85)))
        x0 = r.randint(0, max(0, spacing_x - 1))
        for x in range(x0, w, spacing_x):
            x_end = min(w, x + thickness)
            out[:, x:x_end] -= line_strength * 0.78

    return np.clip(out, 0, 255).astype(np.uint8)


def augment_handwriting_v3(
    img: np.ndarray,
    rng: random.Random | None = None,
    *,
    target_height: int | None = None,
) -> np.ndarray:
    """Apply realistic geometric and camera/paper augmentations to a handwriting line crop.

    When ``target_height`` is given (>= 16) and the input height exceeds ``1.25 * target_height``,
    pre-resizes proportionally with ``cv2.INTER_AREA`` before warping/blur/noise so full-resolution
    crops run ~4-6x faster in training data loaders.

    All geometric warps use ``cv2.BORDER_REPLICATE`` (never white-fill borders) so background
    paper textures, ruling lines, and lighting gradients remain continuous.

    Returns a 2D ``uint8`` grayscale array with non-empty dimensions.
    """
    import cv2

    r = rng if rng is not None else random.Random()
    np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))

    gray = _to_gray_uint8(img).copy()
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return gray

    # 0. Pre-resize oversized crops to target_height before heavy OpenCV warps/blurs.
    if target_height is not None and int(target_height) >= 16:
        th = int(target_height)
        if h > int(round(th * 1.25)):
            scale = th / float(h)
            nw = max(4, min(2048, int(round(w * scale))))
            gray = cv2.resize(gray, dsize=(nw, th), interpolation=cv2.INTER_AREA)
            h, w = gray.shape[:2]

    # 1. Optional faint ruled/grid paper background (applied before geometric warps so
    # lines tilt/distort together with ink, matching real photographs).
    if r.random() < 0.25:
        gray = _add_paper_lines(gray, r)

    # 2. Horizontal stretch (0.8x - 1.25x).
    if r.random() < 0.65:
        sx = r.uniform(0.8, 1.25)
        new_w = max(4, min(int(round(w * sx)), max(w * 2, 2048)))
        if new_w != w:
            interp = cv2.INTER_AREA if new_w < w else cv2.INTER_LINEAR
            gray = cv2.resize(gray, dsize=(new_w, h), interpolation=interp)
            h, w = gray.shape[:2]

    # 3. Rotation (+-3.5 deg) & horizontal slant/shear (+-0.18).
    if r.random() < 0.75:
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

    # 4. Smooth elastic/grid distortion.
    if r.random() < 0.45:
        gray = _apply_elastic_distortion(gray, r, np_rng)

    # 5. Mild perspective jitter.
    if r.random() < 0.35 and h >= 6 and w >= 6:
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

    # 6. Small crop-margin jitter.
    if r.random() < 0.4 and h >= 12 and w >= 16:
        top = r.randint(0, max(1, int(h * 0.05)))
        bottom = r.randint(0, max(1, int(h * 0.05)))
        left = r.randint(0, max(1, int(w * 0.025)))
        right = r.randint(0, max(1, int(w * 0.025)))
        y2 = h - bottom
        x2 = w - right
        if y2 - top >= 4 and x2 - left >= 4:
            gray = np.ascontiguousarray(gray[top:y2, left:x2])
            h, w = gray.shape[:2]

    # 7. Smooth linear/radial illumination shadow gradient.
    if r.random() < 0.45:
        gray = _apply_illumination_gradient(gray, r)

    # 8. Contrast / brightness / gamma jitter.
    if r.random() < 0.7:
        alpha = r.uniform(0.72, 1.28)
        beta = r.uniform(-20.0, 20.0)
        adjusted = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255)
        gamma = r.uniform(0.75, 1.30)
        adjusted = np.power(adjusted / 255.0, gamma) * 255.0
        gray = np.clip(adjusted, 0, 255).astype(np.uint8)

    # 9. Morphological ink thickness variation (erode = thicker dark ink, dilate = thinner).
    if r.random() < 0.35:
        kernel = np.ones((2, 2), np.uint8)
        if r.random() < 0.5:
            gray = cv2.erode(gray, kernel, iterations=1)
        else:
            gray = cv2.dilate(gray, kernel, iterations=1)

    # 10. Gaussian blur & additive Gaussian noise.
    if r.random() < 0.35:
        gray = cv2.GaussianBlur(gray, (3, 3), sigmaX=r.uniform(0.3, 1.0))
    if r.random() < 0.35:
        sigma = r.uniform(2.0, 9.0)
        noise = np_rng.normal(0.0, sigma, gray.shape)
        gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 11. Optional in-memory JPEG compression artifacts.
    if r.random() < 0.35:
        quality = r.randint(35, 88)
        ok, enc = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            decoded = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if decoded is not None and decoded.size > 0:
                gray = decoded

    if gray.ndim != 2 or gray.shape[0] < 1 or gray.shape[1] < 1:
        gray = _to_gray_uint8(img)
    return np.ascontiguousarray(gray, dtype=np.uint8)


# ---------------------------------------------------------------------------
# HuggingFace Dataset Adapters
# ---------------------------------------------------------------------------


def _first_present(row: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _fold_latin_text(text: str) -> str:
    """Fold Latin accents and common typographic punctuation to ASCII equivalents."""
    translated = text.translate(
        str.maketrans({
            "\u2019": "'",
            "\u2018": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u00ab": '"',
            "\u00bb": '"',
            "\u2013": "-",
            "\u2014": "-",
        })
    )
    decomposed = unicodedata.normalize("NFKD", translated)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


def _extract_image_and_text_from_row(row: dict[str, Any]) -> tuple[Any, str | None]:
    """Extract (image, text) from standard HF rows or FineVision-style conversation rows."""
    image = _first_present(row, _IMAGE_KEYS)
    if image is None and "images" in row and row["images"] is not None:
        imgs = row["images"]
        if isinstance(imgs, (list, tuple)) and imgs:
            image = imgs[0]
        elif not isinstance(imgs, (list, tuple)):
            image = imgs

    text_raw = _first_present(row, _TEXT_KEYS)
    text: str | None = None
    if text_raw is not None:
        text = str(text_raw)
    elif "texts" in row and row["texts"] is not None:
        texts = row["texts"]
        if isinstance(texts, (list, tuple)) and texts:
            first = texts[0]
            if isinstance(first, dict) and first.get("assistant") is not None:
                text = str(first["assistant"])
        elif isinstance(texts, dict) and texts.get("assistant") is not None:
            text = str(texts["assistant"])

    return image, text


def _is_full_page_image(image: Any) -> bool:
    """Return True if an image appears to be a full page rather than a single line/word crop."""
    w: int | None = None
    h: int | None = None
    size = getattr(image, "size", None)
    if isinstance(size, (tuple, list)) and len(size) == 2 and all(isinstance(v, (int, float)) for v in size):
        w, h = int(size[0]), int(size[1])
    else:
        shape = getattr(image, "shape", None)
        if isinstance(shape, (tuple, list)) and len(shape) >= 2 and all(isinstance(v, (int, float)) for v in shape[:2]):
            h, w = int(shape[0]), int(shape[1])
    if w is None or h is None or h <= 0:
        return False
    return h >= 600 and (w / max(1, h)) < 2.2


def _is_multiline_or_markup_text(text: str) -> bool:
    """Return True if text spans multiple lines or carries page-level markup tokens."""
    return "\n" in text or "\r" in text or "%math%" in text or "%SC%" in text


def _normalize_hf_split(
    ds_split: Any,
    *,
    dataset_name: str,
    split_name: str,
    use_iam_regex: bool = False,
    single_line_only: bool = True,
    fold_latin_accents: bool = False,
) -> list[dict[str, Any]]:
    """Convert a HuggingFace dataset split into normalized HTR record dicts."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for idx, row in enumerate(ds_split):
        if not isinstance(row, dict):
            continue
        image, text_raw = _extract_image_and_text_from_row(row)
        if image is None or text_raw is None:
            continue
        if single_line_only and (_is_multiline_or_markup_text(text_raw) or _is_full_page_image(image)):
            skipped += 1
            continue
        text = text_raw.strip()
        if fold_latin_accents:
            text = _fold_latin_text(text)
        if not text:
            continue

        raw_id = _first_present(row, _ID_KEYS)
        record_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"{dataset_name}_{split_name}_{idx:06d}"

        writer_raw = _first_present(row, _WRITER_KEYS)
        made_up = f"{dataset_name}_{split_name}_{idx:06d}"
        if writer_raw is not None and str(writer_raw).strip():
            writer_id = str(writer_raw).strip()
        elif use_iam_regex and raw_id is not None:
            name = Path(str(raw_id).strip()).stem
            match = _IAM_FORM_RE.match(name)
            writer_id = match.group(1) if match else made_up
        elif raw_id is not None and str(raw_id).strip():
            writer_id = _extract_writer_id({"id": str(raw_id).strip()}, fallback=made_up)
        else:
            writer_id = made_up

        records.append({
            "id": record_id,
            "writer_id": writer_id,
            "writer_id_known": writer_id != made_up,
            "text": text,
            "dataset": dataset_name,
            "is_word_crop": False,
            "image": image,
        })
    if skipped > 0:
        print(f"[htr_datasets] Filtered {skipped} multi-line/full-page records from {dataset_name} ({split_name})")
    return records


def _has_real_writer_overlap(
    train: Sequence[dict[str, Any]],
    val: Sequence[dict[str, Any]],
    test: Sequence[dict[str, Any]],
) -> bool:
    """Return True if any non-placeholder writer_id appears in more than one split."""
    def _wids(recs: Sequence[dict[str, Any]]) -> set[str]:
        out: set[str] = set()
        for rec in recs:
            wid = str(rec.get("writer_id") or "").strip()
            if wid and wid.lower() not in _INVALID_WRITER_IDS:
                out.add(wid)
        return out

    tw, vw, ew = _wids(train), _wids(val), _wids(test)
    return bool((tw & vw) or (tw & ew) or (vw & ew))


def load_iam_hf(
    hf_name: str = "Teklia/IAM-line",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load IAM-line from HuggingFace, preserving official train/validation/test splits."""
    from datasets import load_dataset

    ds = load_dataset(hf_name)
    val_key = "validation" if "validation" in ds else ("val" if "val" in ds else ("dev" if "dev" in ds else None))

    train = _normalize_hf_split(ds["train"], dataset_name="iam", split_name="train", use_iam_regex=True) if "train" in ds else []
    val = _normalize_hf_split(ds[val_key], dataset_name="iam", split_name="validation", use_iam_regex=True) if val_key else []
    test = _normalize_hf_split(ds["test"], dataset_name="iam", split_name="test", use_iam_regex=True) if "test" in ds else []
    return train, val, test


def _load_optional_hf_dataset(
    hf_name: str,
    *,
    hf_config: str | None = None,
    dataset_name: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    single_line_only: bool = True,
    fold_latin_accents: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load an optional HuggingFace handwriting dataset with writer-disjoint splitting."""
    from datasets import load_dataset

    try:
        ds = load_dataset(hf_name, hf_config) if hf_config is not None else load_dataset(hf_name)
    except Exception as exc:
        print(f"[htr_datasets] Warning: could not load {dataset_name} ({hf_name}): {exc}. Returning empty splits.")
        return [], [], []

    norm_kwargs = {
        "single_line_only": single_line_only,
        "fold_latin_accents": fold_latin_accents,
    }
    try:
        if hasattr(ds, "keys"):
            available = list(ds.keys())
            val_key = "validation" if "validation" in available else ("val" if "val" in available else ("dev" if "dev" in available else None))
            train = _normalize_hf_split(ds["train"], dataset_name=dataset_name, split_name="train", **norm_kwargs) if "train" in available else []
            val = _normalize_hf_split(ds[val_key], dataset_name=dataset_name, split_name="validation", **norm_kwargs) if val_key else []
            test = _normalize_hf_split(ds["test"], dataset_name=dataset_name, split_name="test", **norm_kwargs) if "test" in available else []

            # Preserve official splits if all three are populated and writer-disjoint.
            if train and val and test and not _has_real_writer_overlap(train, val, test):
                return train, val, test

            combined: list[dict[str, Any]] = train + val + test
            if not combined:
                for split_key in available:
                    combined.extend(_normalize_hf_split(ds[split_key], dataset_name=dataset_name, split_name=str(split_key), **norm_kwargs))
        else:
            combined = _normalize_hf_split(ds, dataset_name=dataset_name, split_name="train", **norm_kwargs)

        if not combined:
            print(f"[htr_datasets] Warning: {dataset_name} ({hf_name}) yielded 0 usable records.")
            return [], [], []
        return writer_disjoint_split(combined, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    except Exception as exc:
        print(f"[htr_datasets] Warning: failed to normalize {dataset_name} ({hf_name}): {exc}. Returning empty splits.")
        return [], [], []


def load_gnhk_hf(
    hf_name: str = "bhavya777/GNHK-dataset",
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load GNHK dataset from HuggingFace with single-line hygiene filtering."""
    return _load_optional_hf_dataset(
        hf_name,
        dataset_name="gnhk",
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        single_line_only=True,
    )


def load_bentham_hf(
    hf_name: str = "HuggingFaceM4/FineVision",
    hf_config: str | None = "bentham",
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load line-level Bentham handwriting from FineVision with accent/quote folding."""
    return _load_optional_hf_dataset(
        hf_name,
        hf_config=hf_config,
        dataset_name="bentham",
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        single_line_only=True,
        fold_latin_accents=True,
    )


def load_rimes_hf(
    hf_name: str = "Teklia/RIMES-2011-line",
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load RIMES-2011-line dataset from HuggingFace with Latin accent folding."""
    return _load_optional_hf_dataset(
        hf_name,
        dataset_name="rimes",
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        single_line_only=True,
        fold_latin_accents=True,
    )


def compute_dataset_sampling_weights(counts: dict[str, int], alpha: float = 0.5) -> dict[str, float]:
    """Compute power-balanced (default sqrt-N) dataset sampling probabilities summing to 1.0."""
    if not counts:
        return {}
    raw: dict[str, float] = {
        name: (float(count) ** alpha if count > 0 else 0.0)
        for name, count in counts.items()
    }
    total = sum(raw.values())
    if total <= 0.0:
        return {name: 0.0 for name in counts}
    return {name: val / total for name, val in raw.items()}


def make_subline_word_crop(
    img: np.ndarray,
    text: str,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, str]:
    """Crop a single word or short contiguous span of words from a line image.

    Uses vertical ink projection to locate inter-word whitespace valleys and falls back to
    character-proportional horizontal slicing when ink valleys are ambiguous.
    """
    r = rng if rng is not None else random.Random()
    gray = _to_gray_uint8(img)
    clean_text = text.strip()
    words = clean_text.split()
    h, w = gray.shape[:2]
    if len(words) < 2 or h < 2 or w < 8:
        return gray, clean_text

    # Select 1 word (~60%) or a short span of 2..min(3, len-1) words (~40%).
    if len(words) == 2 or r.random() < 0.6:
        span_len = 1
    else:
        span_len = r.randint(2, min(3, len(words) - 1))
    start_idx = r.randint(0, len(words) - span_len)
    end_idx = start_idx + span_len
    target_text = " ".join(words[start_idx:end_idx])

    # Compute 1D vertical ink density profile.
    paper_level = float(np.percentile(gray, 90))
    ink = np.maximum(0.0, paper_level - gray.astype(np.float32))
    proj = ink.sum(axis=0)
    win = max(3, min(11, w // 40 | 1))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth = np.convolve(proj, kernel, mode="same")

    # Trim outer blank margins to align proportional word estimates accurately.
    peak = float(smooth.max())
    if peak > 1e-3:
        active = np.flatnonzero(smooth > peak * 0.04)
        content_l = int(active[0]) if active.size > 0 else 0
        content_r = int(active[-1]) + 1 if active.size > 0 else w
    else:
        content_l, content_r = 0, w
    content_w = max(1, content_r - content_l)

    # Character-weighted cumulative boundaries (including 1 space unit between words).
    total_chars = sum(len(wd) for wd in words) + (len(words) - 1)
    cum_chars = [0]
    for i, wd in enumerate(words):
        cum_chars.append(cum_chars[-1] + len(wd) + (1 if i < len(words) - 1 else 0))

    # Detect genuine low-ink gap midpoints across the active line width.
    gap_centers: list[int] = []
    if peak > 1e-3:
        valley_thresh = peak * 0.08
        in_gap = False
        gap_start = 0
        min_gap_w = max(2, int(round(h * 0.10)))
        for x in range(content_l, content_r):
            if smooth[x] <= valley_thresh:
                if not in_gap:
                    in_gap = True
                    gap_start = x
            else:
                if in_gap:
                    if x - gap_start >= min_gap_w:
                        gap_centers.append((gap_start + x) // 2)
                    in_gap = False

    def _boundary_x(word_boundary: int) -> int:
        if word_boundary <= 0:
            return 0
        if word_boundary >= len(words):
            return w
        est = content_l + int(round(content_w * (cum_chars[word_boundary] / max(1, total_chars))))
        search_r = max(4, int(content_w / max(len(words) * 2, 4)))
        # Snap to detected valley if one lies close to the proportional estimate.
        if gap_centers:
            nearest_gap = min(gap_centers, key=lambda gx: abs(gx - est))
            if abs(nearest_gap - est) <= search_r:
                return nearest_gap
        # Otherwise snap to the local minimum of the smoothed ink projection.
        lo = max(0, est - search_r)
        hi = min(w, est + search_r + 1)
        if hi > lo:
            return lo + int(np.argmin(smooth[lo:hi]))
        return max(0, min(w, est))

    x1 = _boundary_x(start_idx)
    x2 = _boundary_x(end_idx)
    pad = max(2, min(8, int(round(h * 0.1))))
    x1 = max(0, x1 - pad)
    x2 = min(w, x2 + pad)

    if x2 - x1 < 4:
        return gray, clean_text
    crop = np.ascontiguousarray(gray[:, x1:x2], dtype=np.uint8)
    if crop.size == 0:
        return gray, clean_text
    return crop, target_text


# ---------------------------------------------------------------------------
# Synthetic Handwriting Generator & Hard-ASCII Stress Benchmark
# ---------------------------------------------------------------------------

_COMMON_WORDS = (
    "the", "and", "for", "with", "that", "from", "this", "have", "been", "were",
    "would", "could", "should", "about", "there", "their", "which", "other", "after",
    "before", "please", "thank", "review", "report", "notes", "office", "meeting",
    "schedule", "project", "budget", "invoice", "payment", "receipt", "account",
    "address", "number", "signed", "approved", "pending", "total", "balance", "order",
    "client", "vendor", "service", "delivery", "package", "monthly", "annual", "record",
    "document", "page", "section", "item", "summary", "check", "update", "confirm",
    "contact", "phone", "email", "street", "avenue", "north", "south", "east", "west",
    "morning", "afternoon", "evening", "today", "tomorrow", "week", "month", "year",
    "quick", "brown", "clear", "simple", "modern", "careful", "written", "signed",
    "verified", "complete", "received", "sent", "filed", "issued", "dated", "ready",
)

_DOMAINS = ("example.com", "acme.org", "docs.io", "mail.net", "clinic.org", "corp.co")
_NAMES = ("alice", "brian", "claire", "david", "elena", "frank", "grace", "henry", "iris", "john")
_CURRENCIES = ("$", "USD ", "EUR ", "GBP ")
_REF_PREFIXES = ("INV", "PO", "ORD", "REF", "DOC", "TXN", "CASE", "ID")
_HARD_PUNCT_SNIPPETS = (
    "(#1)", "[OK]", "{v2}", "A/B", "x+y=z", "100%", "a&b", "Q&A", "c@d", "n*2",
    "\"quoted\"", "'note'", "24/7", "w/o", "N/A", "re:", "p.4", "1st-3rd", "<tag>",
    "a_b", "foo~bar", "2^8", "a|b", "5+3=8", "9-4=5", "x>=0",
)


def _discover_fonts(fonts_dir: str | Path | None) -> list[Path]:
    """Recursively discover .ttf/.otf font files inside ``fonts_dir``."""
    if fonts_dir is None:
        return []
    root = Path(fonts_dir)
    if not root.exists() or not root.is_dir():
        return []
    fonts: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".ttf", ".otf"}:
            fonts.append(path)
    return fonts


def _sample_english_line(r: random.Random) -> tuple[str, bool]:
    """Generate a realistic English handwritten line or occasional word/phrase."""
    if r.random() < 0.12:
        word = r.choice(_COMMON_WORDS)
        if r.random() < 0.4:
            word = word.capitalize()
        return word, True

    n_words = r.randint(3, 8)
    words = [r.choice(_COMMON_WORDS) for _ in range(n_words)]
    if r.random() < 0.7:
        words[0] = words[0].capitalize()
    text = " ".join(words)
    tail = r.choice(("", "", ".", ",", "!", "?", ":"))
    return f"{text}{tail}", False


def _sample_hard_ascii_string(r: random.Random) -> str:
    """Generate dense hard-ASCII text covering dates, currency, codes, emails, and symbols."""
    pattern = r.randint(0, 9)
    if pattern == 0:
        # Dates (ISO, US, EU, dotted)
        y = r.randint(1998, 2030)
        m = r.randint(1, 12)
        d = r.randint(1, 28)
        fmt = r.choice((
            f"{y:04d}-{m:02d}-{d:02d}",
            f"{m:02d}/{d:02d}/{y:04d}",
            f"{d:02d}.{m:02d}.{y:04d}",
            f"Date: {y:04d}-{m:02d}-{d:02d}",
        ))
        return fmt
    if pattern == 1:
        # Currency & decimals
        sym = r.choice(_CURRENCIES)
        whole = r.randint(0, 99999)
        cents = r.randint(0, 99)
        label = r.choice(("Total:", "Amount", "Due", "Paid", "Balance"))
        amount = f"{sym}{whole:,}.{cents:02d}"
        return f"{label} {amount}" if r.random() < 0.65 else amount
    if pattern == 2:
        # Percentages & decimals
        val = r.uniform(0.1, 100.0)
        dec = r.choice((1, 2))
        delta = r.uniform(-15.0, 25.0)
        return r.choice((
            f"{val:.{dec}f}%",
            f"Rate: {val:.{dec}f}% ({delta:+.1f}%)",
            f"Avg={val:.2f} | Max=99.9%",
        ))
    if pattern == 3:
        # Email addresses
        name = r.choice(_NAMES)
        num = r.choice(("", str(r.randint(1, 99)), f".{r.choice(_NAMES)}"))
        dom = r.choice(_DOMAINS)
        email = f"{name}{num}@{dom}"
        return f"Email: {email}" if r.random() < 0.5 else email
    if pattern == 4:
        # Invoice / reference codes
        prefix = r.choice(_REF_PREFIXES)
        year = r.randint(2019, 2028)
        seq = r.randint(1, 99999)
        suffix = r.choice(("", f"-{r.choice('ABCDEFGH')}", f"/{r.randint(1, 9)}"))
        return f"{prefix}-{year}-{seq:04d}{suffix}"
    if pattern == 5:
        # Phone numbers / mixed numeric IDs
        return r.choice((
            f"({r.randint(200, 989)}) {r.randint(200, 999)}-{r.randint(1000, 9999)}",
            f"+1-{r.randint(200, 989)}-{r.randint(200, 999)}-{r.randint(1000, 9999)}",
            f"Tel: {r.randint(100, 999)}.{r.randint(100, 999)}.{r.randint(1000, 9999)}",
        ))
    if pattern == 6:
        # Parentheses, quotes, brackets & punctuation
        w1 = r.choice(_COMMON_WORDS).capitalize()
        w2 = r.choice(_COMMON_WORDS)
        snip = r.choice(_HARD_PUNCT_SNIPPETS)
        return r.choice((
            f"\"{w1}\" [{w2}] {snip}",
            f"({w1}: {r.randint(1, 50)}) & '{w2}' {snip}",
            f"{w1} / {w2} = {r.randint(1, 999)} {snip}",
        ))
    if pattern == 7:
        # Arithmetic / technical expressions & symbols
        a = r.randint(1, 99)
        b = r.randint(1, 99)
        op = r.choice(("+", "-", "*", "/"))
        return r.choice((
            f"{a} {op} {b} = {a + b if op == '+' else a - b}",
            f"item#{a}: ${b}.50 @ {r.randint(5, 25)}%",
            " ".join(r.sample(_HARD_PUNCT_SNIPPETS, k=3)),
        ))
    if pattern == 8:
        # Mixed-case alphanumeric codes
        chars = string.ascii_letters + string.digits
        tok1 = "".join(r.choice(chars) for _ in range(r.randint(4, 7)))
        tok2 = "".join(r.choice(chars) for _ in range(r.randint(3, 6)))
        sep = r.choice(("-", "_", "/", ":"))
        return f"Code: {tok1}{sep}{tok2}"
    # Pattern 9: Printable ASCII symbol sampler
    sym_chars = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    picked = "".join(r.choice(sym_chars) for _ in range(r.randint(3, 6)))
    word = r.choice(_COMMON_WORDS).capitalize()
    return f"{word} {picked} {r.randint(0, 999)}"


def _sample_document_string(r: random.Random) -> str:
    """Short pieces of everyday forms, letters and receipts: money, dates, times, quantities, codes."""
    words = _COMMON_WORDS
    amount = f"{r.choice(('$', '$', 'USD ', 'EUR ', 'GBP ', ''))}{r.choice((r.randint(1, 99), r.randint(100, 9999))):,}.{r.randint(0, 99):02d}"
    day, month, year = r.randint(1, 31), r.randint(1, 12), r.randint(1950, 2035)
    name = r.choice(("January", "February", "March", "April", "May", "June", "July", "August", "September",
                     "October", "November", "December"))
    suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    date = r.choice((f"{day} {name} {year}", f"{name} {day}, {year}", f"{day}{suffix} {name[:3]} {year}",
                     f"{day}/{month}/{year % 100:02d}", f"{month:02d}-{day:02d}-{year}"))
    clock = r.choice((f"{r.randint(1, 12)}:{r.randint(0, 59):02d} {r.choice(('am', 'pm'))}",
                      f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}"))
    code = "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(r.randint(1, 3))) + f"{r.choice(('', '-'))}{r.randint(10, 99999)}"
    a, b = r.choice(words), r.choice(words)
    return r.choice((
        f"{r.randint(1, 24)} x {a} @ {amount}", f"{a.capitalize()} {b} {amount}", f"Total {amount}",
        f"Received {amount} on {date}.", f"Dated {date}", date, f"{a.capitalize()} at {clock}, {date}",
        f"No. {code}", f"{a.capitalize()} no. {code}: {r.randint(1, 500)} {b}", f"Room {r.randint(1, 999)}, {clock}",
        f"{r.randint(1, 999)} {a.capitalize()} Street, {r.randint(10000, 99999)}", f"{r.randint(1, 100)}% of {amount}",
        f"\"{a.capitalize()} {b},\" he said.", f"It's {r.randint(2, 90)} {a}s, isn't it?",
    ))


HOLDOUT_TECH_TOKENS: frozenset[str] = frozenset({"AngularJS", "m/s"})
_GNHK_DROP_MARKERS = ("%math%", "%SC%", "%NA%")


def _poly_to_points(poly: Any) -> np.ndarray | None:
    if isinstance(poly, dict):
        # Support GNHK x0..x3 / y0..y3 dicts cleanly.
        if all(f"x{k}" in poly and f"y{k}" in poly for k in range(4)):
            pts = np.array([[poly[f"x{k}"], poly[f"y{k}"]] for k in range(4)], dtype=np.float32)
            return pts
        if "points" in poly:
            poly = poly["points"]
    if poly is None:
        return None
    arr = np.asarray(poly, dtype=np.float32)
    if arr.ndim == 1 and arr.size >= 8 and arr.size % 2 == 0:
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        return None
    return arr


def build_gnhk_line_crops(
    page_img: np.ndarray,
    word_annotations: Sequence[dict[str, Any]],
    *,
    page_id: str,
    pad_y_ratio: float = 0.12,
    pad_x_ratio: float = 0.06,
    max_angle_deg: float = 25.0,
) -> list[dict[str, Any]]:
    """Build baseline-rotated handwritten line crops from GNHK word-polygon annotations.

    Groups words by ``line_index``, sorts left-to-right by min-x, drops lines containing
    ``%math%``, ``%SC%``, ``%NA%``, newlines, or printed-only words (all ``type == "P"``),
    fits the line baseline angle (clamped to ``±max_angle_deg``), rotates the local ROI, and
    crops the polygon union with ``pad_y_ratio`` height padding.
    """
    import cv2

    gray = _to_gray_uint8(page_img)
    ph, pw = gray.shape[:2]
    if ph < 4 or pw < 4 or not word_annotations:
        return []

    by_line: dict[Any, list[tuple[float, np.ndarray, dict[str, Any]]]] = {}
    for wa in word_annotations:
        if not isinstance(wa, dict):
            continue
        li = wa.get("line_index", wa.get("line_idx"))
        if li is None:
            continue
        pts = _poly_to_points(wa.get("polygon", wa.get("poly", wa)))
        if pts is None:
            continue
        txt = str(wa.get("text", "") or "")
        by_line.setdefault(li, []).append((float(pts[:, 0].min()), pts, {**wa, "text": txt}))

    records: list[dict[str, Any]] = []
    for li in sorted(by_line, key=lambda v: (str(type(v)), str(v))):
        items = sorted(by_line[li], key=lambda t: t[0])
        texts = [it[2]["text"].strip() for it in items if it[2]["text"].strip()]
        if not texts:
            continue
        full_text = " ".join(texts)
        if "\n" in full_text or "\r" in full_text:
            continue
        if any(marker in full_text for marker in _GNHK_DROP_MARKERS):
            continue
        # Drop printed-only lines.
        types = [str(it[2].get("type", "") or "").upper() for it in items]
        if types and all(t == "P" for t in types):
            continue

        all_pts = np.concatenate([it[1] for it in items], axis=0)
        # Fit baseline angle from each word polygon's bottom-center.
        if len(items) >= 2:
            bcs = np.array(
                [[float(it[1][:, 0].mean()), float(it[1][:, 1].max())] for it in items],
                dtype=np.float32,
            )
            xs = bcs[:, 0] - bcs[:, 0].mean()
            denom = float(np.dot(xs, xs))
            if denom > 1e-4:
                slope = float(np.dot(xs, bcs[:, 1] - bcs[:, 1].mean()) / denom)
                angle = math.degrees(math.atan(slope))
            else:
                angle = 0.0
        else:
            pts0 = items[0][1]
            # Approximate baseline from bottom edge when >= 4 pts exist.
            if pts0.shape[0] >= 4:
                bottom = pts0[np.argsort(pts0[:, 1])[-2:]]
                bottom = bottom[np.argsort(bottom[:, 0])]
                angle = math.degrees(math.atan2(float(bottom[1, 1] - bottom[0, 1]), float(bottom[1, 0] - bottom[0, 0]) + 1e-6))
            else:
                angle = 0.0
        angle = max(-float(max_angle_deg), min(float(max_angle_deg), angle))

        # Local ROI around polygon union for fast rotation without rotating the whole page.
        raw_x0, raw_y0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
        raw_x1, raw_y1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
        raw_h = max(8.0, raw_y1 - raw_y0)
        margin = int(max(16.0, raw_h * 1.25))
        rx0 = max(0, int(math.floor(raw_x0)) - margin)
        ry0 = max(0, int(math.floor(raw_y0)) - margin)
        rx1 = min(pw, int(math.ceil(raw_x1)) + margin)
        ry1 = min(ph, int(math.ceil(raw_y1)) + margin)
        if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
            continue

        roi = gray[ry0:ry1, rx0:rx1]
        local_pts = all_pts.copy()
        local_pts[:, 0] -= rx0
        local_pts[:, 1] -= ry0
        cx, cy = float(local_pts[:, 0].mean()), float(local_pts[:, 1].mean())
        if abs(angle) >= 0.3:
            mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            rot_roi = cv2.warpAffine(
                roi, mat, (roi.shape[1], roi.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            ones = np.ones((local_pts.shape[0], 1), dtype=np.float32)
            rot_pts = (mat @ np.hstack([local_pts, ones]).T).T
        else:
            rot_roi = roi
            rot_pts = local_pts

        ux0, uy0 = float(rot_pts[:, 0].min()), float(rot_pts[:, 1].min())
        ux1, uy1 = float(rot_pts[:, 0].max()), float(rot_pts[:, 1].max())
        uh = max(6.0, uy1 - uy0)
        uw = max(6.0, ux1 - ux0)
        px = max(2, int(round(uh * pad_x_ratio)))
        py = max(2, int(round(uh * pad_y_ratio)))
        cx0 = max(0, int(math.floor(ux0)) - px)
        cy0 = max(0, int(math.floor(uy0)) - py)
        cx1 = min(rot_roi.shape[1], int(math.ceil(ux1)) + px)
        cy1 = min(rot_roi.shape[0], int(math.ceil(uy1)) + py)
        if cx1 - cx0 < 6 or cy1 - cy0 < 6 or uw < 4:
            continue

        crop = np.ascontiguousarray(rot_roi[cy0:cy1, cx0:cx1], dtype=np.uint8)
        records.append({
            "id": f"gnhk_{page_id}_l{li}",
            "writer_id": str(page_id),
            "writer_id_known": True,
            "text": full_text,
            "dataset": "gnhk",
            "is_word_crop": False,
            "image": crop,
        })
    return records


_TECH_PARTS_A = (
    "user", "auth", "token", "page", "cache", "line", "model", "data", "node", "file",
    "sync", "batch", "route", "index", "table", "query", "parse", "score", "image", "frame",
)
_TECH_PARTS_B = (
    "Id", "Map", "Set", "List", "Key", "Hash", "Crop", "Rate", "Norm", "Mask",
    "Loss", "Beam", "Cell", "Span", "Text", "Load", "Save", "Read", "Init", "Mode",
)
_TECH_SNAKE_B = (
    "id", "map", "path", "key", "hash", "crop", "rate", "norm", "mask", "loss",
    "beam", "cell", "span", "text", "size", "step", "time", "conf", "mode", "rank",
)
_UNITS = ("km/h", "mg/dL", "MB/s", "GB", "ms", "Hz", "kHz", "px", "cm", "mm", "kg", "deg", "mol/L", "W/m2")


def _sample_v42_tech_token(r: random.Random) -> str:
    kind = r.randint(0, 3)
    a = r.choice(_TECH_PARTS_A)
    if kind == 0:
        cand = f"{a}{r.choice(_TECH_PARTS_B)}"
    elif kind == 1:
        cand = f"{a}_{r.choice(_TECH_SNAKE_B)}"
    elif kind == 2:
        cand = f"{a.capitalize()}{r.choice(_TECH_PARTS_B)}"
    else:
        cand = f"{a}/{r.choice(_TECH_SNAKE_B)}"
    if cand in HOLDOUT_TECH_TOKENS:
        return f"{a}_val"
    return cand


def _sample_v42_unit_or_number(r: random.Random) -> str:
    unit = r.choice(_UNITS)
    if unit in HOLDOUT_TECH_TOKENS:
        unit = "km/h"
    val = f"{r.uniform(0.5, 999.0):.{r.choice((0, 1, 2))}f}"
    return r.choice((f"{val} {unit}", f"{val}{unit}", f"n={r.randint(1, 500)}, {val} {unit}"))


def _sample_v42_short_cell(r: random.Random) -> str:
    pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+-=%#$"
    n = r.randint(1, 3)
    return "".join(r.choice(pool) for _ in range(n))


def _render_text_line(
    text: str,
    font_path: Path | None,
    r: random.Random,
    target_height: int,
    *,
    paper_v2: bool = False,
    min_width_px: int = 0,
    cell_border: bool = False,
) -> np.ndarray:
    """Render a text string onto realistic textured/ruled/shaded grayscale paper."""
    from PIL import Image, ImageDraw, ImageFont

    font_size = max(18, int(round(target_height * r.uniform(0.50, 0.72))))
    if font_path is not None:
        try:
            font = ImageFont.truetype(str(font_path), size=font_size)
        except OSError:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()

    # Measure text bounding box accurately.
    probe = Image.new("L", (64, 64), 255)
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), text, font=font)
    tw = max(1, int(bbox[2] - bbox[0]))
    th = max(1, int(bbox[3] - bbox[1]))

    pad_x = max(8, r.randint(10, 24))
    pad_y = max(6, r.randint(8, 18))
    canvas_w = max(tw + 2 * pad_x, int(min_width_px))
    canvas_h = max(target_height, th + 2 * pad_y)

    # Paper base tone with subtle random grain.
    paper_base = r.randint(218, 250)
    np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
    paper = np.full((canvas_h, canvas_w), float(paper_base), dtype=np.float32)
    paper += np_rng.normal(0.0, r.uniform(1.0, 4.5), size=paper.shape)
    paper = np.clip(paper, 0, 255).astype(np.uint8)

    # Optional ruled or grid background before drawing ink.
    if paper_v2:
        paper = _add_paper_lines_v2(paper, r)
    elif r.random() < 0.35:
        paper = _add_paper_lines(paper, r)

    canvas = Image.fromarray(paper, mode="L")
    draw = ImageDraw.Draw(canvas)
    ink_tone = r.randint(12, 85)
    tx = (canvas_w - tw) // 2 - int(bbox[0]) if min_width_px > tw + 2 * pad_x else pad_x - int(bbox[0])
    ty = (canvas_h - th) // 2 - int(bbox[1]) + r.randint(-2, 2)
    draw.text((tx, ty), text, fill=ink_tone, font=font)

    if cell_border:
        border_tone = r.randint(95, 165)
        bw = r.choice((1, 2))
        if r.random() < 0.7:
            draw.line([(0, 0), (canvas_w - 1, 0)], fill=border_tone, width=bw)
        if r.random() < 0.7:
            draw.line([(0, canvas_h - 1), (canvas_w - 1, canvas_h - 1)], fill=border_tone, width=bw)
        if r.random() < 0.7:
            draw.line([(0, 0), (0, canvas_h - 1)], fill=border_tone, width=bw)
        if r.random() < 0.7:
            draw.line([(canvas_w - 1, 0), (canvas_w - 1, canvas_h - 1)], fill=border_tone, width=bw)

    arr = np.asarray(canvas, dtype=np.uint8)

    # Optional smooth illumination shading.
    if r.random() < 0.45:
        arr = _apply_illumination_gradient(arr, r)

    # Resize proportionally to exact target_height while keeping aspect ratio.
    ch, cw = arr.shape[:2]
    if ch != target_height and ch > 0:
        scale = target_height / float(ch)
        new_w = max(8, int(min_width_px) if min_width_px else 8, int(round(cw * scale)))
        arr = np.asarray(
            Image.fromarray(arr, mode="L").resize((new_w, target_height), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    return np.ascontiguousarray(arr, dtype=np.uint8)


class SyntheticHandwritingDataset:
    """Deterministic on-the-fly synthetic handwriting dataset matching the normalized schema."""

    def __init__(
        self,
        size: int = 1000,
        fonts_dir: str | Path | None = None,
        seed: int = 42,
        target_height: int = 64,
        hard_ascii_ratio: float = 0.35,
        augment: bool = False,
        v4_text: bool = False,
        v42_mix: bool = False,
        sentences: Sequence[str] | None = None,
    ) -> None:
        """``v4_text`` adds everyday document text. ``v42_mix`` enables the Wave B mix:
        60% sentences, 15% procedural technical tokens, 10% units/numbers, 10% CTC-padded short
        cells (1-3 chars), 5% dense symbols, enforcing ``HOLDOUT_TECH_TOKENS`` exclusions."""
        if size < 0:
            raise ValueError("size must be >= 0")
        if target_height < 8:
            raise ValueError("target_height must be >= 8")
        self.size = int(size)
        self.fonts_dir = Path(fonts_dir) if fonts_dir is not None else None
        self.seed = int(seed)
        self.target_height = int(target_height)
        self.hard_ascii_ratio = float(min(1.0, max(0.0, hard_ascii_ratio)))
        self.augment = bool(augment)
        self.v4_text = bool(v4_text)
        self.v42_mix = bool(v42_mix)
        self.sentences: tuple[str, ...] = tuple(
            s.strip()
            for s in (sentences or ())
            if s and s.strip() and not any(tok in s for tok in HOLDOUT_TECH_TOKENS)
        )
        self.fonts: list[Path] = _discover_fonts(self.fonts_dir)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += self.size
        if idx < 0 or idx >= self.size:
            raise IndexError(f"index {idx} out of range for size {self.size}")

        r = random.Random(
            f"htr-v42|{self.seed}|{idx}"
            if self.v42_mix
            else (f"htr-v4|{self.seed}|{idx}" if self.v4_text else self.seed + idx)
        )
        if self.fonts:
            font_path: Path | None = r.choice(self.fonts)
            font_name = font_path.stem
        else:
            font_path = None
            font_name = "default"

        min_width_px = 0
        cell_border = False
        if self.v42_mix:
            roll = r.random()
            if roll < 0.60:
                if self.sentences:
                    text = r.choice(self.sentences)
                    is_word_crop = False
                else:
                    text, is_word_crop = _sample_english_line(r)
            elif roll < 0.75:
                parts = [_sample_v42_tech_token(r) for _ in range(r.randint(1, 3))]
                text, is_word_crop = " ".join(parts), len(parts) == 1
            elif roll < 0.85:
                text, is_word_crop = _sample_v42_unit_or_number(r), False
            elif roll < 0.95:
                text, is_word_crop = _sample_v42_short_cell(r), True
                min_width_px = 4 * (2 * len(text) + 1)
                cell_border = r.random() < 0.55
            else:
                text, is_word_crop = _sample_hard_ascii_string(r), False
            # Final defensive holdout guard.
            for holdout in HOLDOUT_TECH_TOKENS:
                if holdout in text:
                    text = text.replace(holdout, "val")
        elif r.random() < self.hard_ascii_ratio:
            text = _sample_hard_ascii_string(r)
            is_word_crop = False
        elif self.v4_text and r.random() < 0.5:
            text, is_word_crop = _sample_document_string(r), False
        else:
            text, is_word_crop = _sample_english_line(r)

        img = _render_text_line(
            text,
            font_path,
            r,
            target_height=self.target_height,
            paper_v2=self.v42_mix,
            min_width_px=min_width_px,
            cell_border=cell_border,
        )
        if self.augment:
            try:
                img = augment_handwriting_v3(img, rng=r, target_height=self.target_height)
            except ImportError:
                pass

        return {
            "id": f"synth_{idx:06d}",
            "writer_id": f"synth_{font_name}",
            "text": text,
            "dataset": "synthetic",
            "is_word_crop": is_word_crop,
            "image": img,
        }


def generate_hard_ascii_benchmark(
    n: int = 200,
    seed: int = 12345,
    fonts_dir: str | Path | None = None,
    target_height: int = 64,
) -> list[dict[str, Any]]:
    """Generate a deterministic held-out stress-test set of hard-ASCII rendered samples."""
    if n < 0:
        raise ValueError("n must be >= 0")
    fonts = _discover_fonts(fonts_dir)
    records: list[dict[str, Any]] = []
    for idx in range(n):
        r = random.Random(seed + idx)
        if fonts:
            font_path: Path | None = fonts[idx % len(fonts)]
            font_name = font_path.stem
        else:
            font_path = None
            font_name = "default"

        text = _sample_hard_ascii_string(r)
        img = _render_text_line(text, font_path, r, target_height=target_height)
        records.append({
            "id": f"hard_ascii_{idx:04d}",
            "writer_id": f"bench_{font_name}",
            "text": text,
            "dataset": "hard_ascii_bench",
            "is_word_crop": False,
            "image": img,
        })
    return records


# ---------------------------------------------------------------------------
# Synthetic bundles from John-C7/HTR-Data-Pipeline (Spec 021)
# ---------------------------------------------------------------------------

SYNTH_BUNDLE_SCHEMA = "2.0.0"


def load_synth_bundle(folder: str | Path) -> list[dict[str, Any]]:
    """Training records of one bundle. Raises ``ValueError`` if it does not match its own description.

    Labels are returned as stored: the bundle's text is already spelled the way it is written on the image.
    """
    from PIL import Image

    root = Path(folder).resolve()
    try:  # samples are split on newlines only: splitlines() would also break inside JSON strings
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        lines = (root / "samples.jsonl").read_text(encoding="utf-8").split("\n")
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError) as err:
        raise ValueError(f"{root.name}: cannot read the bundle: {err}") from err
    expected = {"schema_version": SYNTH_BUNDLE_SCHEMA, "vocab_charset": "ascii_printable_95", "target_height": 64}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{root.name}: {key} is {manifest.get(key)!r}, this trainer reads {value!r}")
    if not rows or len(rows) != manifest.get("n_samples"):
        raise ValueError(f"{root.name}: manifest says {manifest.get('n_samples')} samples, found {len(rows)}")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, start=1):
        try:
            sample_id, text = str(row["id"]), str(row["text"])
            where = f"{root.name}: {sample_id}"
            if sample_id in seen:
                raise ValueError(f"{where}: repeated sample id")
            seen.add(sample_id)
            path = (root / str(row["image_path"])).resolve()
            if not path.is_relative_to(root) or ".." in Path(str(row["image_path"])).parts or not path.is_file():
                raise ValueError(f"{where}: image {row['image_path']!r} is missing or outside the bundle")
            with Image.open(path) as im:
                image = np.array(im)
            record = {"image": image}
            if (image.ndim != 2 or image.dtype != np.uint8 or image.shape != (64, row["width"]) or row["height"] != 64
                    or _record_image_sha256(record) != row["sha256"]):
                raise ValueError(f"{where}: image does not match its record")
            if not text.strip() or any(ch not in CHAR_TO_IDX for ch in text):
                raise ValueError(f"{where}: empty text or characters outside printable ASCII")
            if not is_ctc_feasible([CHAR_TO_IDX[ch] for ch in text], image.shape[1] // 4):
                raise ValueError(f"{where}: text is too long for an image {image.shape[1]} px wide")
            records.append({
                **record,
                "id": sample_id,
                "text": text,
                "writer_id": str(row["writer_id"]),
                "writer_id_known": True,
                "dataset": "bundle",
                "is_word_crop": False,
                "width": int(row["width"]),
                "height": 64,
                "generator": str(row["generator"]),
                "is_hard_example": bool(row.get("is_hard_example", False)),
            })
        except ValueError:
            raise
        except (KeyError, TypeError, OSError) as err:
            raise ValueError(f"{root.name}: sample {number} is unreadable: {err!r}") from err
    return records


# ---------------------------------------------------------------------------
# Text pseudo-labels and the frozen real sets (Spec 029)
# ---------------------------------------------------------------------------

FROZEN_DIR = Path(__file__).resolve().parents[1] / "eval" / "data" / "real"


def _freeze_tools() -> Any:
    """``eval/freeze_real_set.py``, so that frozen sets are matched with the hashes they were frozen with."""
    folder = str(Path(__file__).resolve().parents[1] / "eval")
    if folder not in sys.path:
        sys.path.append(folder)
    import freeze_real_set

    return freeze_real_set


def frozen_manifests(given: Sequence[str | Path] = ()) -> list[Path]:
    """The ``given`` manifests and those in ``FROZEN_DIR``, which are checked whether named or not."""
    names = _freeze_tools().REAL_SETS
    return [*(Path(p) for p in given), *(p for p in (FROZEN_DIR / f"{n}.json" for n in names) if p.is_file())]


def load_pseudo_labels(manifest: str | Path, min_agreement: float,
                       frozen: Sequence[str | Path] = ()) -> list[dict[str, Any]]:
    """Training records of the pseudo-labelled lines with enough agreement.

    Raises ``ValueError`` for a manifest that does not match its description, and for a kept line that is in a
    frozen real set (``frozen`` plus the manifests in ``FROZEN_DIR``).
    """
    frs = _freeze_tools()
    path = Path(manifest).resolve()
    if not 0.0 <= min_agreement <= 1.0:
        raise ValueError(f"min_agreement must be between 0 and 1, not {min_agreement}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"cannot read the pseudo-label manifest {path.name}: {err}") from err
    rows = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(data, dict) or data.get("name") != "pseudo_labels" or not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name} is not a pseudo_labels manifest with lines")

    held = []
    for held_path in frozen_manifests(frozen):
        content = json.loads(held_path.read_text(encoding="utf-8"))
        if not isinstance(content, dict) or content.get("name") not in frs.REAL_SETS or not content.get("lines"):
            raise ValueError(f"{held_path} is not a manifest of a frozen set ({', '.join(frs.REAL_SETS)}) with lines")
        lines = content["lines"]
        held.append((content["name"], {x["sha256"] for x in lines}, frs._near_bits(x["near"] for x in lines),
                     {(str(x["writer"]), str(x["page"])) for x in lines}))

    root = path.parent
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: line {number} is not an object")
        for key, types in (("id", (str, int)), ("image", (str,)), ("text", (str,)), ("writer", (str, int)),
                           ("page", (str, int)), ("agreement", (int, float))):
            value = row.get(key)
            if not isinstance(value, types) or isinstance(value, bool) or not str(value).strip():
                raise ValueError(f"{path.name}: line {number}: {key} is missing, empty or of the wrong type")
        line_id, text, agreement = str(row["id"]), row["text"], float(row["agreement"])
        if line_id in seen:
            raise ValueError(f"{line_id}: repeated id")
        seen.add(line_id)
        if not 0.0 <= agreement <= 1.0:
            raise ValueError(f"{line_id}: agreement must be between 0 and 1")
        if any(ch not in CHAR_TO_IDX for ch in text):
            raise ValueError(f"{line_id}: characters outside printable ASCII")
        image_path = (root / row["image"]).resolve()
        if not image_path.is_relative_to(root) or not image_path.is_file():
            raise ValueError(f"{line_id}: image is missing or outside the manifest's folder")
        if agreement < min_agreement:
            continue
        image = frs.read_image(image_path)
        exact, near = frs.exact_hash(image), frs.near_hash(image)
        bits = frs._near_bits([near]) if near else []
        page = (str(row["writer"]).strip(), str(row["page"]).strip())
        for name, hashes, near_bits, pages in held:
            if exact in hashes or page in pages or (bits and frs._is_near(bits[0], near_bits)):
                raise ValueError(f"{line_id}: this line or its page is in {name} and cannot be trained on")
        records.append({
            "id": line_id,
            "image": image,
            "text": text,
            "writer_id": page[0],
            "writer_id_known": True,
            "dataset": "pseudo",
            "is_word_crop": False,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
        })
    if not records:
        raise ValueError(f"{path.name}: no line has an agreement of {min_agreement} or more")
    return records


def pixel_digests(records: Sequence[dict[str, Any]]) -> set[str]:
    """Digests of the records' images as grayscale pixels, to compare with loaded pseudo-labels."""
    digests: set[str] = set()
    for rec in records:
        image = rec.get("image")
        if image is None and rec.get("path") is not None:
            image = _freeze_tools().read_image(Path(str(rec["path"])))
        if image is not None:
            image = np.asarray(image.convert("L") if hasattr(image, "convert") else image)
            digests.add(_record_image_sha256({"image": image}))
    return digests


# ---------------------------------------------------------------------------
# Data Hygiene & Anti-Leakage Utilities
# ---------------------------------------------------------------------------


def iam_validation_a(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The half of IAM validation that may choose checkpoints (SC-014-04). Needs the row number in the ID."""
    split = Path(__file__).resolve().parents[1] / "eval" / "iam_validation_split.json"
    rows = set(json.loads(split.read_text(encoding="utf-8"))["a"])
    numbered = [(re.fullmatch(r"iam_val(?:idation)?_(\d{6})", str(r["id"])), r) for r in records]
    if any(m is None for m, _ in numbered):
        raise ValueError("IAM validation records without a row number cannot be split into halves")
    return [r for m, r in numbered if int(m.group(1)) in rows]


def join_label(text: str) -> str:
    """Spaced dataset text as it is written on the page, by the app's own rules (SC-014-03)."""
    backend = str(Path(__file__).resolve().parents[1] / "backend")
    if backend not in sys.path:
        sys.path.append(backend)
    from docdigitize.detok import detokenize

    return detokenize(text)


def audit_typography(
    texts: Sequence[str],
    chars: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only typography, vocabulary coverage, and spaced-punctuation audit."""
    vocab = set(chars if chars is not None else FULL_ASCII_CHARS)
    num_samples = len(texts)
    total_chars = 0
    in_vocab_chars = 0
    out_of_vocab: set[str] = set()
    spaced_punct_count = 0
    spaced_punct_samples = 0

    buckets = {
        "lowercase": 0,
        "uppercase": 0,
        "digits": 0,
        "punctuation": 0,
        "space": 0,
        "other": 0,
    }

    for text in texts:
        matches = _SPACED_PUNCT_RE.findall(text)
        if matches:
            spaced_punct_count += len(matches)
            spaced_punct_samples += 1

        for ch in text:
            total_chars += 1
            if ch in vocab:
                in_vocab_chars += 1
            else:
                out_of_vocab.add(ch)

            if "a" <= ch <= "z":
                buckets["lowercase"] += 1
            elif "A" <= ch <= "Z":
                buckets["uppercase"] += 1
            elif "0" <= ch <= "9":
                buckets["digits"] += 1
            elif ch == " ":
                buckets["space"] += 1
            elif ch in _PUNCT_SET:
                buckets["punctuation"] += 1
            else:
                buckets["other"] += 1

    denom = total_chars if total_chars > 0 else 1
    char_distribution = {
        key: {"count": count, "rate": count / denom if total_chars > 0 else 0.0}
        for key, count in buckets.items()
    }

    return {
        "num_samples": num_samples,
        "total_chars": total_chars,
        "spaced_punctuation_count": spaced_punct_count,
        "spaced_punctuation_samples": spaced_punct_samples,
        "spaced_punctuation_rate": (spaced_punct_samples / num_samples) if num_samples > 0 else 0.0,
        "vocab_coverage": (in_vocab_chars / total_chars) if total_chars > 0 else 1.0,
        "out_of_vocab_chars": sorted(out_of_vocab),
        "char_distribution": char_distribution,
    }


def min_ctc_steps(encoded: Sequence[int]) -> int:
    """Minimum number of CTC time steps required to emit ``encoded`` (including repeat blanks)."""
    return len(encoded) + sum(1 for i in range(1, len(encoded)) if encoded[i] == encoded[i - 1])


def is_ctc_feasible(encoded: Sequence[int], time_steps: int) -> bool:
    """Return True if ``time_steps`` can validly align ``encoded`` under CTC loss."""
    return int(time_steps) >= min_ctc_steps(encoded)


def _record_image_sha256(record: dict[str, Any]) -> str | None:
    """Compute a deterministic SHA-256 digest of a record's image payload or file path."""
    image = record.get("image")
    if image is not None:
        arr = np.ascontiguousarray(np.asarray(image))
        hasher = hashlib.sha256()
        hasher.update(f"{arr.shape}|{arr.dtype}".encode("ascii"))
        hasher.update(arr.tobytes())
        return hasher.hexdigest()

    path_val = record.get("path")
    if path_val is not None:
        p = Path(str(path_val))
        if p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
    return None


def _writer_known(rec: dict[str, Any]) -> bool:
    """False when the record has no writer ID or one made up from its row number."""
    wid = str(rec.get("writer_id") or "").strip()
    return bool(rec.get("writer_id_known", True)) and bool(wid) and wid.lower() not in _INVALID_WRITER_IDS


def _collect_valid_writers(records: Sequence[dict[str, Any]]) -> set[str]:
    writers: set[str] = set()
    for rec in records:
        wid = rec.get("writer_id")
        if wid is None:
            continue
        s = str(wid).strip()
        if s and s.lower() not in _INVALID_WRITER_IDS:
            writers.add(s)
    return writers


def _collect_image_hashes(records: Sequence[dict[str, Any]]) -> tuple[set[str], int]:
    hashes: set[str] = set()
    hashed_count = 0
    for rec in records:
        digest = _record_image_sha256(rec)
        if digest is not None:
            hashes.add(digest)
            hashed_count += 1
    return hashes, hashed_count


def verify_zero_leakage(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    check_image_hash: bool = True,
) -> dict[str, Any]:
    """Verify zero writer-ID and (optionally) zero image SHA-256 leakage across splits.

    Raises ``ValueError`` if any real writer ID or image hash appears in more than one split.
    ``writer_check`` is "passed" only if every record names its writer. Otherwise it is "unverifiable"
    and ``ok`` is None: no overlap was found, but none could have been seen either (SC-014-02).
    """
    unknown = {
        name: sum(1 for r in recs if not _writer_known(r))
        for name, recs in (("train", train_records), ("val", val_records), ("test", test_records))
    }
    writers_known = not any(unknown.values())
    train_w = _collect_valid_writers(train_records)
    val_w = _collect_valid_writers(val_records)
    test_w = _collect_valid_writers(test_records)

    w_train_val = sorted(train_w & val_w)
    w_train_test = sorted(train_w & test_w)
    w_val_test = sorted(val_w & test_w)
    w_trainval_test = sorted((train_w | val_w) & test_w)

    if w_train_val or w_train_test or w_val_test:
        parts: list[str] = []
        if w_train_val:
            parts.append(f"train/val ({len(w_train_val)}): {w_train_val[:5]}")
        if w_train_test:
            parts.append(f"train/test ({len(w_train_test)}): {w_train_test[:5]}")
        if w_val_test:
            parts.append(f"val/test ({len(w_val_test)}): {w_val_test[:5]}")
        raise ValueError("Writer ID leakage detected across splits: " + "; ".join(parts))

    hash_overlap: dict[str, list[str]] = {
        "train_val": [],
        "train_test": [],
        "val_test": [],
        "trainval_test": [],
    }
    hashed_counts = {"train": 0, "val": 0, "test": 0}

    if check_image_hash:
        train_h, hashed_counts["train"] = _collect_image_hashes(train_records)
        val_h, hashed_counts["val"] = _collect_image_hashes(val_records)
        test_h, hashed_counts["test"] = _collect_image_hashes(test_records)

        h_train_val = sorted(train_h & val_h)
        h_train_test = sorted(train_h & test_h)
        h_val_test = sorted(val_h & test_h)
        h_trainval_test = sorted((train_h | val_h) & test_h)

        hash_overlap = {
            "train_val": h_train_val,
            "train_test": h_train_test,
            "val_test": h_val_test,
            "trainval_test": h_trainval_test,
        }
        if h_train_val or h_train_test or h_val_test:
            parts = []
            if h_train_val:
                parts.append(f"train/val ({len(h_train_val)}): {h_train_val[:3]}")
            if h_train_test:
                parts.append(f"train/test ({len(h_train_test)}): {h_train_test[:3]}")
            if h_val_test:
                parts.append(f"val/test ({len(h_val_test)}): {h_val_test[:3]}")
            raise ValueError("Image SHA-256 leakage detected across splits: " + "; ".join(parts))

    if not writers_known:
        print(f"[htr_datasets] Warning: writer overlap cannot be checked, records without a writer ID: {unknown}")
    return {
        "ok": True if writers_known else None,
        "writer_check": "passed" if writers_known else "unverifiable",
        "unknown_writers": unknown,
        "counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "writer_counts": {
            "train": len(train_w),
            "val": len(val_w),
            "test": len(test_w),
        },
        "writer_overlap": {
            "train_val": w_train_val,
            "train_test": w_train_test,
            "val_test": w_val_test,
            "trainval_test": w_trainval_test,
        },
        "hash_overlap": hash_overlap,
        "hashed_counts": hashed_counts,
    }


__all__ = [
    "CHAR_TO_IDX",
    "FULL_ASCII_CHARS",
    "HOLDOUT_TECH_TOKENS",
    "NUM_CLASSES",
    "SyntheticHandwritingDataset",
    "audit_typography",
    "augment_handwriting_v3",
    "build_gnhk_line_crops",
    "compute_dataset_sampling_weights",
    "generate_hard_ascii_benchmark",
    "is_ctc_feasible",
    "join_label",
    "load_bentham_hf",
    "load_gnhk_hf",
    "load_iam_hf",
    "load_rimes_hf",
    "load_synth_bundle",
    "make_subline_word_crop",
    "min_ctc_steps",
    "verify_zero_leakage",
    "writer_disjoint_split",
]
