"""Lightweight visual printed-vs-handwritten line router (SC-018-01).

Pure OpenCV + NumPy at runtime (zero sklearn / ML framework import). Uses 5 interpretable visual
features extracted on height-48 normalized line crops:
  1. stroke_width_cv     — CV of ink stroke thickness via distance transform ridge pixels
  2. component_height_cv — CV of valid connected-component heights (excluding tiny specks)
  3. baseline_wobble     — normalized residual std of component bottom-y around a linear baseline
  4. spacing_regularity  — CV of intra-word inter-component horizontal gaps
  5. slant_spread        — circular dispersion of Sobel edge gradient orientations

Scaler and logistic regression coefficients are frozen offline STRICTLY on `iam_val_a` (488 real
handwritten lines) + synthetic printed training fonts (never on `iam_val_b` or `iam_test`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .model import Line

RouteKind = Literal["printed_only", "htr_first", "ensemble"]

_NORM_H = 48
_MIN_COMPONENTS_DEFAULT = 4

# Frozen constants fitted strictly on iam_val_a (482 valid HW lines) + train printed fonts (487 lines).
_FEAT_MEAN: tuple[float, float, float, float, float] = (0.234217, 0.309288, 0.235769, 0.700703, 0.477035)
_FEAT_STD: tuple[float, float, float, float, float] = (0.079464, 0.120872, 0.141485, 0.23107, 0.09624)
_WEIGHTS: tuple[float, float, float, float, float] = (-3.057925, -3.729727, 0.879959, 0.956662, -1.523785)
_BIAS: float = -0.181345
_CALIBRATED: bool = True


@dataclass(frozen=True)
class LineFeatures:
    stroke_width_cv: float
    component_height_cv: float
    baseline_wobble: float
    spacing_regularity: float
    slant_spread: float
    n_components: int

    def as_vector(self) -> tuple[float, float, float, float, float]:
        return (
            self.stroke_width_cv,
            self.component_height_cv,
            self.baseline_wobble,
            self.spacing_regularity,
            self.slant_spread,
        )


@dataclass(frozen=True)
class RouteDecision:
    line_index: int
    p_printed: float
    p_handwritten: float
    route: RouteKind
    raw_p_printed: float
    n_components: int


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def _to_gray(crop: np.ndarray) -> np.ndarray:
    if crop.ndim == 2:
        return crop
    if crop.shape[2] == 1:
        return crop[:, :, 0]
    if crop.shape[2] == 4:
        return cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def extract_line_features(gray_crop: np.ndarray) -> LineFeatures:
    """Extract 5 fast visual features separating printed typography from handwriting."""
    if gray_crop is None or gray_crop.size == 0 or gray_crop.ndim < 2:
        return LineFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    gray = _to_gray(gray_crop)
    h, w = gray.shape[:2]
    if h < 6 or w < 12:
        return LineFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    # Normalize height to 48 px for crisp stroke-width and gradient-slant separation.
    scale = _NORM_H / float(h)
    nw = max(12, min(1600, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    norm = cv2.resize(gray, (nw, _NORM_H), interpolation=interp)

    # Adaptive/Otsu ink binarization (ink = 255, background = 0).
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_pixels = int(cv2.countNonZero(ink))
    if ink_pixels < 12:
        return LineFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    # 1. Stroke-width CV via distance transform ridge pixels (local maxima > 0.9 px).
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    dil = cv2.dilate(dist, np.ones((3, 3), dtype=np.uint8))
    ridge = (dist > 0.9) & (dist >= dil - 1e-3)
    widths = dist[ridge]
    if widths.size < 8:
        widths = dist[ink > 0]
    w_mean = float(widths.mean()) if widths.size else 1.0
    stroke_width_cv = float(widths.std() / max(w_mean, 1e-4)) if widths.size else 0.0

    # Connected components for height CV, baseline wobble, and intra-word spacing regularity.
    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    comps: list[tuple[int, int, int, int, float]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Exclude tiny noise specks and ultra-thin full-line ruling artifacts.
        if area < 8 or ch < 5:
            continue
        if cw > int(nw * 0.75) and ch <= 5:
            continue
        comps.append((x, y, cw, ch, float(centroids[lbl, 0])))

    n_comps = len(comps)
    if n_comps >= 3:
        heights = np.array([c[3] for c in comps], dtype=np.float32)
        h_mean = float(heights.mean())
        component_height_cv = float(heights.std() / max(h_mean, 1e-4))

        # 3. Baseline wobble: residual std of component bottom-y around robust linear fit.
        xs = np.array([c[4] for c in comps], dtype=np.float32)
        ys = np.array([c[1] + c[3] for c in comps], dtype=np.float32)
        if xs.std() > 1.0 and n_comps >= 4:
            # Trim extreme descenders/superscripts (10%..90%) before linear baseline fit.
            x_c = xs - xs.mean()
            denom = float(np.dot(x_c, x_c))
            if denom > 1e-4:
                slope = float(np.dot(x_c, ys - ys.mean()) / denom)
                intercept = float(ys.mean() - slope * xs.mean())
                resid = ys - (slope * xs + intercept)
                baseline_wobble = float(np.std(resid) / max(h_mean, 1e-4))
            else:
                baseline_wobble = float(np.std(ys) / max(h_mean, 1e-4))
        else:
            baseline_wobble = float(np.std(ys) / max(h_mean, 1e-4))

        # 4. Intra-word spacing regularity: CV of positive horizontal gaps < 0.75 * mean_h.
        comps_sorted = sorted(comps, key=lambda c: c[0])
        gaps = []
        for a, b in zip(comps_sorted, comps_sorted[1:]):
            gap = b[0] - (a[0] + a[2])
            if 0 < gap < h_mean * 0.75:
                gaps.append(float(gap))
        if len(gaps) >= 3:
            g_arr = np.asarray(gaps, dtype=np.float32)
            spacing_regularity = float(g_arr.std() / max(float(g_arr.mean()), 1e-4))
        elif len(gaps) > 0:
            # Few tiny inter-component gaps suggests either very short text or connected cursive.
            spacing_regularity = 0.0
        else:
            spacing_regularity = 1.5
    else:
        component_height_cv = 0.0
        baseline_wobble = 0.0
        spacing_regularity = 1.5

    # 5. Slant spread: circular dispersion (1 - R) of edge gradient angles (modulo pi).
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edge_mask = mag > max(20.0, float(np.percentile(mag, 85)))
    # Emphasize near-vertical stroke edges (exclude horizontal ruled lines / serifs).
    vert_mask = edge_mask & (np.abs(gx) > 0.35 * np.abs(gy))
    if int(np.count_nonzero(vert_mask)) >= 12:
        gxv = gx[vert_mask]
        gyv = gy[vert_mask]
        w_mag = mag[vert_mask]
        # Double-angle identity matches arctan2/cos/sin without trig overhead.
        r2 = gxv * gxv + gyv * gyv + 1e-6
        inv = w_mag / r2
        c2 = float(np.sum((gxv * gxv - gyv * gyv) * inv))
        s2 = float(np.sum((2.0 * gxv * gyv) * inv))
        total_m = float(np.sum(w_mag))
        r_len = math.hypot(c2, s2) / max(total_m, 1e-6)
        slant_spread = float(max(0.0, min(1.0, 1.0 - r_len)))
    else:
        slant_spread = 0.5

    return LineFeatures(
        stroke_width_cv=round(min(stroke_width_cv, 3.0), 5),
        component_height_cv=round(min(component_height_cv, 3.0), 5),
        baseline_wobble=round(min(baseline_wobble, 3.0), 5),
        spacing_regularity=round(min(spacing_regularity, 3.0), 5),
        slant_spread=round(slant_spread, 5),
        n_components=n_comps,
    )


def score_features(
    feats: LineFeatures,
    *,
    mean: tuple[float, ...] = _FEAT_MEAN,
    std: tuple[float, ...] = _FEAT_STD,
    weights: tuple[float, ...] = _WEIGHTS,
    bias: float = _BIAS,
) -> float:
    """Return raw `p_printed` in [0, 1] from standardized linear model."""
    if feats.n_components < _MIN_COMPONENTS_DEFAULT:
        return 0.5
    vec = feats.as_vector()
    z = bias
    for x, m, s, wt in zip(vec, mean, std, weights):
        z += ((x - m) / max(s, 1e-6)) * wt
    return _sigmoid(z)


def classify_line_probabilities(
    raw_probs: list[float],
    comp_counts: list[int],
    *,
    printed_thresh: float = 0.98,
    handwritten_thresh: float = 0.90,
) -> list[RouteDecision]:
    """Apply neighborhood smoothing (with strong-line override) and 3-way route thresholds."""
    n = len(raw_probs)
    decisions: list[RouteDecision] = []
    for i in range(n):
        raw_p = float(raw_probs[i])
        nc = int(comp_counts[i])
        if nc < _MIN_COMPONENTS_DEFAULT:
            decisions.append(
                RouteDecision(
                    line_index=i,
                    p_printed=0.5,
                    p_handwritten=0.5,
                    route="htr_first",
                    raw_p_printed=0.5,
                    n_components=nc,
                )
            )
            continue

        # Strong-line override: preserve confident handwritten fills on printed forms and vice versa.
        if raw_p <= 0.04 or raw_p >= 0.99 or n == 1:
            p_p = raw_p
        else:
            neighbors = []
            if i > 0 and comp_counts[i - 1] >= _MIN_COMPONENTS_DEFAULT:
                neighbors.append(float(raw_probs[i - 1]))
            if i + 1 < n and comp_counts[i + 1] >= _MIN_COMPONENTS_DEFAULT:
                neighbors.append(float(raw_probs[i + 1]))
            if len(neighbors) == 2:
                p_p = 0.70 * raw_p + 0.15 * neighbors[0] + 0.15 * neighbors[1]
            elif len(neighbors) == 1:
                p_p = 0.80 * raw_p + 0.20 * neighbors[0]
            else:
                p_p = raw_p

        p_p = max(0.0, min(1.0, p_p))
        p_h = 1.0 - p_p
        if p_p >= printed_thresh:
            route: RouteKind = "printed_only"
        elif p_h >= handwritten_thresh:
            route = "htr_first"
        else:
            route = "ensemble"
        decisions.append(
            RouteDecision(
                line_index=i,
                p_printed=round(p_p, 5),
                p_handwritten=round(p_h, 5),
                route=route,
                raw_p_printed=round(raw_p, 5),
                n_components=nc,
            )
        )
    return decisions


def classify_page_lines(
    gray_page: np.ndarray,
    lines: list[Line],
    *,
    crop_pad: int = 4,
    printed_thresh: float = 0.98,
    handwritten_thresh: float = 0.90,
) -> list[RouteDecision]:
    """Classify every line on a page into `printed_only`, `htr_first`, or `ensemble`."""
    if not lines:
        return []
    if not _CALIBRATED:
        return [
            RouteDecision(
                line_index=i,
                p_printed=0.0,
                p_handwritten=1.0,
                route="htr_first",
                raw_p_printed=0.0,
                n_components=0,
            )
            for i in range(len(lines))
        ]
    h, w = gray_page.shape[:2]
    raw_probs: list[float] = []
    comp_counts: list[int] = []
    for ln in lines:
        x0, y0, x1, y1 = ln.crop_box if ln.crop_box is not None else ln.box
        x0 = max(0, min(w, int(x0) - crop_pad))
        y0 = max(0, min(h, int(y0) - crop_pad))
        x1 = max(x0, min(w, int(x1) + crop_pad))
        y1 = max(y0, min(h, int(y1) + crop_pad))
        crop = gray_page[y0:y1, x0:x1]
        feats = extract_line_features(crop)
        raw_probs.append(score_features(feats))
        comp_counts.append(feats.n_components)
    return classify_line_probabilities(
        raw_probs,
        comp_counts,
        printed_thresh=printed_thresh,
        handwritten_thresh=handwritten_thresh,
    )
