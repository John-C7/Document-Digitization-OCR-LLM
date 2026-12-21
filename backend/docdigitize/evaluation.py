"""Trustworthy evaluation utilities for dataset hygiene, detection, reading order, and ablations."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import time
import tracemalloc
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Box = tuple[int, int, int, int]


@dataclass(slots=True)
class DatasetSample:
    """Single annotated sample with optional provenance and license metadata."""

    id: str
    split: str
    image_path: str | None = None
    image_sha256: str | None = None
    ground_truth: str | None = None
    category: str = "general"
    license: str | None = None
    provenance: str | None = None


@dataclass(slots=True)
class DatasetManifest:
    """Versioned dataset manifest containing samples and licensing metadata."""

    name: str
    version: str
    samples: list[DatasetSample] = field(default_factory=list)
    description: str = ""
    license: str | None = None


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_gt(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().casefold()


def validate_dataset_splits(samples: Sequence[DatasetSample]) -> dict[str, Any]:
    """Check dataset samples for duplicate IDs, hashes, texts, and cross-split leakage."""
    split_counts: Counter[str] = Counter()
    id_counts: Counter[str] = Counter()
    hash_counts: Counter[str] = Counter()
    text_counts: Counter[str] = Counter()

    id_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    text_splits: dict[str, set[str]] = defaultdict(set)

    for sample in samples:
        split = sample.split.strip().casefold()
        sample_id = sample.id.strip()
        split_counts[split] += 1

        id_counts[sample_id] += 1
        id_splits[sample_id].add(split)

        if sample.image_sha256:
            norm_hash = sample.image_sha256.strip().casefold()
            if norm_hash:
                hash_counts[norm_hash] += 1
                hash_splits[norm_hash].add(split)

        norm_text = _normalize_gt(sample.ground_truth)
        if norm_text:
            text_counts[norm_text] += 1
            text_splits[norm_text].add(split)

    duplicate_ids = sorted(key for key, count in id_counts.items() if count > 1)
    duplicate_hashes = sorted(key for key, count in hash_counts.items() if count > 1)
    duplicate_texts = sorted(key for key, count in text_counts.items() if count > 1)

    cross_split_leaks: list[dict[str, Any]] = []
    for kind, mapping in (
        ("id", id_splits),
        ("image_sha256", hash_splits),
        ("ground_truth", text_splits),
    ):
        for value in sorted(mapping):
            splits = sorted(mapping[value])
            if len(splits) > 1:
                cross_split_leaks.append({"kind": kind, "value": value, "splits": splits})

    ok = not (duplicate_ids or duplicate_hashes or duplicate_texts or cross_split_leaks)
    return {
        "ok": ok,
        "total_samples": len(samples),
        "splits": dict(sorted(split_counts.items())),
        "duplicate_ids": duplicate_ids,
        "duplicate_hashes": duplicate_hashes,
        "duplicate_texts": duplicate_texts,
        "cross_split_leaks": cross_split_leaks,
    }


def _box_area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _intersection_area(a: Box, b: Box) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def box_iou(a: Box, b: Box) -> float:
    """Compute Intersection-over-Union for two axis-aligned (x1, y1, x2, y2) boxes."""
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (*a, *b)):
        raise ValueError(f"Box coordinates must be finite numbers, got a={a!r}, b={b!r}")
    inter = _intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def detection_metrics(
    pred_boxes: Sequence[Box],
    gt_boxes: Sequence[Box],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate bounding-box detection with greedy 1-to-1 IoU matching, merge, and split counts."""
    if not math.isfinite(iou_threshold) or not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {iou_threshold!r}")

    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)

    if n_pred == 0 and n_gt == 0:
        return {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "missed_rate": 0.0,
            "merged_count": 0,
            "split_count": 0,
            "iou_threshold": round(iou_threshold, 4),
        }

    if n_pred == 0 or n_gt == 0:
        return {
            "tp": 0,
            "fp": n_pred,
            "fn": n_gt,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "missed_rate": 1.0 if n_gt > 0 else 0.0,
            "merged_count": 0,
            "split_count": 0,
            "iou_threshold": round(iou_threshold, 4),
        }

    candidates: list[tuple[float, int, int]] = []
    for p_idx, p_box in enumerate(pred_boxes):
        for g_idx, g_box in enumerate(gt_boxes):
            iou = box_iou(p_box, g_box)
            if iou >= iou_threshold:
                candidates.append((iou, p_idx, g_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    for _, p_idx, g_idx in candidates:
        if p_idx in matched_pred or g_idx in matched_gt:
            continue
        matched_pred.add(p_idx)
        matched_gt.add(g_idx)

    tp = len(matched_pred)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / n_pred
    recall = tp / n_gt
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    missed_rate = fn / n_gt

    pred_areas = [_box_area(box) for box in pred_boxes]
    gt_areas = [_box_area(box) for box in gt_boxes]

    merged_count = 0
    for p_box in pred_boxes:
        overlaps = 0
        for g_box, g_area in zip(gt_boxes, gt_areas, strict=True):
            if g_area > 0 and (_intersection_area(p_box, g_box) / g_area) >= 0.3:
                overlaps += 1
        if overlaps >= 2:
            merged_count += 1

    split_count = 0
    for g_box in gt_boxes:
        overlaps = 0
        for p_box, p_area in zip(pred_boxes, pred_areas, strict=True):
            if p_area > 0 and (_intersection_area(p_box, g_box) / p_area) >= 0.3:
                overlaps += 1
        if overlaps >= 2:
            split_count += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_rate": round(missed_rate, 4),
        "merged_count": merged_count,
        "split_count": split_count,
        "iou_threshold": round(iou_threshold, 4),
    }


def reading_order_accuracy(pred_ids: Sequence[Any], gt_ids: Sequence[Any]) -> dict[str, Any]:
    """Measure reading-order agreement via exact match, pairwise accuracy, and Kendall's tau."""
    if len(set(pred_ids)) != len(pred_ids):
        raise ValueError("pred_ids must not contain duplicate IDs")
    if len(set(gt_ids)) != len(gt_ids):
        raise ValueError("gt_ids must not contain duplicate IDs")

    exact_match = list(pred_ids) == list(gt_ids)
    pred_pos = {item: idx for idx, item in enumerate(pred_ids)}
    common = [item for item in gt_ids if item in pred_pos]
    matched_count = len(common)

    if matched_count == 0:
        both_empty = not pred_ids and not gt_ids
        return {
            "exact_match": exact_match,
            "matched_count": 0,
            "pairwise_accuracy": 1.0 if both_empty else 0.0,
            "kendall_tau": 1.0 if both_empty else 0.0,
        }

    if matched_count == 1:
        return {
            "exact_match": exact_match,
            "matched_count": 1,
            "pairwise_accuracy": 1.0,
            "kendall_tau": 1.0,
        }

    concordant = 0
    discordant = 0
    for i in range(matched_count):
        pos_i = pred_pos[common[i]]
        for j in range(i + 1, matched_count):
            if pos_i < pred_pos[common[j]]:
                concordant += 1
            else:
                discordant += 1

    total_pairs = concordant + discordant
    pairwise_accuracy = concordant / total_pairs
    kendall_tau = (concordant - discordant) / total_pairs

    return {
        "exact_match": exact_match,
        "matched_count": matched_count,
        "pairwise_accuracy": round(pairwise_accuracy, 4),
        "kendall_tau": round(kendall_tau, 4),
    }


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute a deterministic percentile bootstrap confidence interval using a local RNG."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")
    if not math.isfinite(ci) or not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0.0, 1.0), got {ci!r}")

    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"values must all be finite, got {value!r}")

    n = len(values)
    if n == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0, "ci": round(ci, 4)}

    mean = sum(values) / n
    rng = random.Random(seed)
    resample_means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))

    alpha = (1.0 - ci) / 2.0
    low_idx = max(0, min(n_resamples - 1, int(math.floor(alpha * (n_resamples - 1)))))
    high_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha) * (n_resamples - 1)))))

    return {
        "mean": round(mean, 4),
        "low": round(resample_means[low_idx], 4),
        "high": round(resample_means[high_idx], 4),
        "n": n,
        "ci": round(ci, 4),
    }


def config_hash(config: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest over canonical sorted JSON."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hardware_snapshot() -> dict[str, Any]:
    """Capture safe runtime and hardware metadata using stdlib only."""
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }


def run_controlled_ablation(
    configs: Sequence[dict[str, Any]],
    eval_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    dataset_name: str,
    dataset_version: str,
    split: str = "validation",
    seed: int = 42,
    allow_test_tuning: bool = False,
) -> dict[str, Any]:
    """Run controlled ablations with config hashing, timing, memory tracking, and split guard.

    `seed` is recorded as provenance metadata; `eval_fn` owns RNG seeding.
    When `tracemalloc` is already active, the caller's global peak watermark is
    left untouched and `peak_memory_kb` is reported as `None`.
    """
    if split.strip().lower() == "test" and not allow_test_tuning:
        raise ValueError("Refusing to run ablation on split='test' without allow_test_tuning=True")

    results: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        name = str(cfg.get("name", f"config_{idx}"))
        cfg_digest = config_hash(cfg)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        start = time.perf_counter()
        peak_kb: float | None = None
        try:
            metrics = eval_fn(cfg)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if not was_tracing:
                _, peak_bytes = tracemalloc.get_traced_memory()
                peak_kb = round(peak_bytes / 1024.0, 4)
        finally:
            if not was_tracing:
                tracemalloc.stop()

        results.append(
            {
                "name": name,
                "config_hash": cfg_digest,
                "latency_ms": round(elapsed_ms, 4),
                "peak_memory_kb": peak_kb,
                "metrics": metrics,
            }
        )

    return {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "split": split,
        "seed": seed,
        "hardware": hardware_snapshot(),
        "results": results,
    }
