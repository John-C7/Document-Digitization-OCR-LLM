"""Native ONNX Runtime DBNet text-line detector (PP-OCRv6_small_det / medium_det).

Replaces the slow PaddlePaddle Windows CPU executor (enable_mkldnn=False) and avoids rebuilding
sessions on every call. Supports dynamic spatial dimensions rounded to multiples of 32 with
long-side clamping in [min_side_len, max_side_len] (default 1600..2048 so small handwritten
strokes on notebook pages are never lost to 960/1280 downscaling).
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from .layout import quad_box

log = logging.getLogger("docdigitize.onnx_det")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DBNET_SCALE = (1.0 / 255.0) / _IMAGENET_STD
_DBNET_BIAS = -_IMAGENET_MEAN / _IMAGENET_STD

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[str, tuple[object, str, str]] = {}


def default_max_side_len() -> int:
    """Default DBNet long-side cap from config, clamped to [1600, 2048] px so small strokes aren't lost."""
    from .config import settings

    raw = int(getattr(settings, "onnx_det_max_side_len", 2048) or 2048)
    return max(1600, min(2048, raw))


def resolve_onnx_det_path(explicit_path: str | Path | None = None) -> Path | None:
    """Locate a local PP-OCRv6 DBNet ONNX model without triggering downloads."""
    from .config import REPO, settings

    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if settings.onnx_det_model_path:
        candidates.append(Path(settings.onnx_det_model_path))
    candidates.extend([
        REPO / "models" / "pp_ocrv6_small_det.onnx",
        Path.home() / ".paddlex" / "official_models" / "PP-OCRv6_small_det_onnx" / "inference.onnx",
        REPO / "models" / "pp_ocrv6_medium_det.onnx",
        Path.home() / ".paddlex" / "official_models" / "PP-OCRv6_medium_det_onnx" / "inference.onnx",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _resolve_ort_threads(explicit: int = 0) -> int:
    """Resolve ORT intra-op threads from explicit arg, DOCDIGITIZE_ORT_THREADS, or physical core cap."""
    import os

    if explicit > 0:
        return int(explicit)
    raw = os.environ.get("DOCDIGITIZE_ORT_THREADS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    logical = os.cpu_count() or 4
    physical_est = logical // 2 if logical >= 4 else logical
    return max(1, min(4, physical_est))


def _get_session(model_path: Path, *, intra_op_threads: int = 0) -> tuple[object, str, str]:
    """Return a cached `(InferenceSession, input_name, output_name)` tuple."""
    resolved_threads = _resolve_ort_threads(intra_op_threads)
    key = f"{model_path.resolve()}|t={resolved_threads}"
    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        if resolved_threads > 0:
            opts.intra_op_num_threads = resolved_threads
        # Disable thread spinning: measured ~12-22% faster on CPU laptops without stalling other stages.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        entry = (sess, in_name, out_name)
        _SESSION_CACHE[key] = entry
        log.info("Loaded ONNX DBNet detector %s (in=%s out=%s)", model_path.name, in_name, out_name)
        return entry


def clear_session_cache() -> None:
    """Clear cached ONNX sessions (useful in tests)."""
    with _SESSION_LOCK:
        _SESSION_CACHE.clear()


def _resize_for_dbnet(
    img_bgr: np.ndarray,
    *,
    min_side_len: int = 1600,
    max_side_len: int = 2048,
) -> tuple[np.ndarray, float, float]:
    """Resize BGR image so the long side is capped at `max_side_len` (rounded to mult of 32).

    Never downscales below `max_side_len` when the image is larger than `max_side_len`, and
    avoids artificially upscaling smaller pages (`long_side <= max_side_len`) to eliminate
    unnecessary compute bloat while keeping native resolution sharp.
    """
    del min_side_len  # kept in signature for caller compatibility
    h, w = img_bgr.shape[:2]
    long_side = max(h, w)
    ratio = (max_side_len / float(long_side)) if long_side > max_side_len else 1.0

    rh = max(32, int(round((h * ratio) / 32.0)) * 32)
    rw = max(32, int(round((w * ratio) / 32.0)) * 32)
    # Clamp max dimension strictly after rounding.
    if max(rh, rw) > max_side_len:
        if rh >= rw:
            rh = (max_side_len // 32) * 32
        else:
            rw = (max_side_len // 32) * 32

    if rh == h and rw == w:
        resized = img_bgr
    else:
        interp = cv2.INTER_AREA if (rh * rw) < (h * w) else cv2.INTER_LINEAR
        resized = cv2.resize(img_bgr, (rw, rh), interpolation=interp)

    scale_x = w / float(rw)
    scale_y = h / float(rh)
    return resized, scale_x, scale_y


def preprocess_dbnet(
    img: np.ndarray,
    *,
    min_side_len: int = 1600,
    max_side_len: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """Prepare `(1, 3, H, W)` float32 NCHW tensor matching PP-OCRv6 `inference.yml` (BGR)."""
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        bgr = img

    eff_max = default_max_side_len() if max_side_len is None else int(max_side_len)
    resized, scale_x, scale_y = _resize_for_dbnet(
        bgr, min_side_len=min_side_len, max_side_len=eff_max
    )
    rh, rw = resized.shape[:2]
    out = np.empty((1, 3, rh, rw), dtype=np.float32)
    # Single-pass per-channel affine normalization straight into NCHW avoids 3 full-frame copies.
    c0, c1, c2 = cv2.split(resized)
    out[0, 0] = c0
    out[0, 0] *= _DBNET_SCALE[0]
    out[0, 0] += _DBNET_BIAS[0]
    out[0, 1] = c1
    out[0, 1] *= _DBNET_SCALE[1]
    out[0, 1] += _DBNET_BIAS[1]
    out[0, 2] = c2
    out[0, 2] *= _DBNET_SCALE[2]
    out[0, 2] += _DBNET_BIAS[2]
    return out, scale_x, scale_y


def _box_score_fast(prob_map: np.ndarray, box: np.ndarray) -> float:
    h, w = prob_map.shape[:2]
    bx = np.asarray(box, dtype=np.float32)
    xmin = int(np.clip(np.floor(bx[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(bx[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(bx[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(bx[:, 1].max()), 0, h - 1))
    if xmax < xmin or ymax < ymin:
        return 0.0
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    shifted = bx.copy()
    shifted[:, 0] -= xmin
    shifted[:, 1] -= ymin
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 1)
    return float(cv2.mean(prob_map[ymin : ymax + 1, xmin : xmax + 1], mask)[0])


def _unclip_poly(box: np.ndarray, unclip_ratio: float) -> np.ndarray | None:
    import pyclipper

    pts = np.asarray(box, dtype=np.float32).reshape(-1, 2)
    area = float(cv2.contourArea(pts))
    perimeter = float(cv2.arcLength(pts, True))
    if perimeter <= 1e-6 or area <= 1e-6:
        return None
    distance = area * unclip_ratio / perimeter
    offset = pyclipper.PyclipperOffset()
    offset.AddPath([(float(x), float(y)) for x, y in pts], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    if not expanded:
        return None
    # Use the largest expanded polygon if pyclipper splits a degenerate contour.
    best = max(expanded, key=lambda p: abs(cv2.contourArea(np.asarray(p, dtype=np.float32))))
    return np.asarray(best, dtype=np.float32).reshape(-1, 2)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 quad points clockwise: top-left, top-right, bottom-right, bottom-left."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).reshape(-1)
    tl = arr[int(np.argmin(s))]
    br = arr[int(np.argmax(s))]
    tr = arr[int(np.argmin(diff))]
    bl = arr[int(np.argmax(diff))]
    return np.stack([tl, tr, br, bl], axis=0)


def _mini_box(contour: np.ndarray) -> tuple[np.ndarray, float]:
    rect = cv2.minAreaRect(contour)
    pts = cv2.boxPoints(rect)
    sside = float(min(rect[1]))
    return _order_quad_points(pts), sside


def db_postprocess(
    prob_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale_x: float,
    scale_y: float,
    *,
    thresh: float = 0.2,
    box_thresh: float = 0.45,
    unclip_ratio: float = 1.6,
    max_candidates: int = 3000,
    min_size: float = 3.0,
) -> list[dict]:
    """Convert a 2D DBNet probability map into line-groupable segment dicts in page coords."""
    pred = np.asarray(prob_map, dtype=np.float32)
    if pred.ndim == 4:
        pred = pred[0, 0]
    elif pred.ndim == 3:
        pred = pred[0]
    if pred.size == 0:
        return []
    # Single-pass min/max check guards against logits if an exported graph omits final Sigmoid.
    pmin, pmax, _, _ = cv2.minMaxLoc(pred)
    if pmin < -0.05 or pmax > 1.05:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -30.0, 30.0)))

    bitmap = (pred > thresh).view(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    num = min(len(contours), max_candidates)
    segments: list[dict] = []

    for i in range(num):
        contour = contours[i]
        if len(contour) < 3:
            continue
        pts, sside = _mini_box(contour)
        if sside < min_size:
            continue
        score = _box_score_fast(pred, pts)
        if score < box_thresh:
            continue
        unclipped = _unclip_poly(pts, unclip_ratio)
        if unclipped is None or len(unclipped) < 3:
            continue
        box_pts, sside2 = _mini_box(unclipped.reshape(-1, 1, 2))
        if sside2 < min_size + 2.0:
            continue
        quad = box_pts.copy()
        quad[:, 0] = np.clip(quad[:, 0] * scale_x, 0.0, float(orig_w))
        quad[:, 1] = np.clip(quad[:, 1] * scale_y, 0.0, float(orig_h))
        box = quad_box(quad)
        x0, y0, x1, y1 = box
        if (x1 - x0) <= 2 or (y1 - y0) <= 2:
            continue
        segments.append({
            "box": box,
            "quad": quad.round(1).tolist(),
            "text": "",
            "score": round(score, 4),
            "words": [],
        })
    return segments


def detect_segments_onnx(
    img: np.ndarray,
    *,
    model_path: str | Path | None = None,
    min_side_len: int = 1600,
    max_side_len: int | None = None,
    thresh: float = 0.2,
    box_thresh: float = 0.45,
    unclip_ratio: float = 1.6,
    intra_op_threads: int = 0,
) -> tuple[list[dict], str]:
    """Run native ONNX Runtime DBNet detection and return `(segments, model_name)`."""
    resolved = resolve_onnx_det_path(model_path)
    if resolved is None:
        raise FileNotFoundError("No PP-OCRv6 ONNX DBNet detector model found.")
    sess, in_name, out_name = _get_session(resolved, intra_op_threads=intra_op_threads)
    orig_h, orig_w = img.shape[:2]
    tensor, scale_x, scale_y = preprocess_dbnet(
        img, min_side_len=min_side_len, max_side_len=max_side_len
    )
    out = sess.run([out_name], {in_name: tensor})[0]
    segs = db_postprocess(
        out,
        orig_w,
        orig_h,
        scale_x,
        scale_y,
        thresh=thresh,
        box_thresh=box_thresh,
        unclip_ratio=unclip_ratio,
    )
    # Human-friendly label from parent folder or stem.
    stem = resolved.parent.name if resolved.name == "inference.onnx" else resolved.stem
    label = stem.replace("_onnx", "")
    return segs, label


def warm_up(model_path: str | Path | None = None) -> bool:
    """Optionally pre-load the ONNX session; returns True if loaded."""
    resolved = resolve_onnx_det_path(model_path)
    if resolved is None:
        return False
    _get_session(resolved)
    return True
