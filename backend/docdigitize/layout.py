"""Text-line layout: turn detector pieces into physical lines in reading order.

Why this matters: v2 aligned engines by *line index* ("line 3 of EasyOCR vs line 3 of Tesseract").
EasyOCR returns one box per word or phrase, so its line 3 was often another line's word and the
ensemble voted across unrelated text. Here one detector (PP-OCRv6_medium_det) finds the lines once,
and every engine reads the same crops, so ROVER only ever compares readings of the same ink.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from .model import Box, Line

if TYPE_CHECKING:
    from .imaging import Prepared


@dataclass
class DetectionIssue:
    """One diagnostic finding produced by validate_lines()."""

    kind: str  # "merged_line" | "missing_line" | "boundary_touch" | "rotated_line" | "extreme_height"
    severity: str  # "warning" | "info"
    message: str
    line_id: int | None = None
    box: Box | None = None


@dataclass
class DetectionReport:
    """Summary of line-detection quality checks for a single page."""

    line_count: int
    issues: list[DetectionIssue]
    median_height: float
    median_gap: float
    flagged_line_ids: list[int]
    suspicious_merged_count: int
    suspicious_missing_count: int
    boundary_touch_count: int
    rotated_count: int


class LineDetector(Protocol):
    """Protocol for pluggable text-line detectors operating on a Prepared page."""

    name: str

    def detect(self, prep: Prepared) -> list[Line]: ...


def quad_box(quad: np.ndarray) -> Box:
    arr = np.asarray(quad)
    xs, ys = arr[:, 0], arr[:, 1]
    return int(np.floor(xs.min())), int(np.floor(ys.min())), int(np.ceil(xs.max())), int(np.ceil(ys.max()))


def quad_angle_deg(quad: list[list[float]] | np.ndarray) -> float:
    """Return the signed deviation from horizontal (degrees in [-90, 90]) for a line quad.

    Uses the upper of the two longest edges so the result is invariant to cv2.boxPoints()
    vertex ordering and winding direction.
    """
    pts = np.asarray(quad, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2 or not np.all(np.isfinite(pts)):
        return 0.0
    n = pts.shape[0]
    if n == 2:
        p1, p2 = pts[0], pts[1]
    else:
        edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
        ranked = sorted(
            edges,
            key=lambda e: (
                float(np.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1])),
                -float((e[0][1] + e[1][1]) / 2.0),
            ),
            reverse=True,
        )
        # Pick the higher (smaller mean y) edge among the two longest edges.
        p1, p2 = min(ranked[:2], key=lambda e: float((e[0][1] + e[1][1]) / 2.0))
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    if dx == 0.0 and dy == 0.0:
        return 0.0
    if dx < 0.0:
        dx, dy = -dx, -dy
    return math.degrees(math.atan2(dy, dx))


def _v_overlap(a: Box, b: Box) -> float:
    inter = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, inter) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _core_v_overlap(a: Box, b: Box) -> float:
    """Vertical overlap between the trimmed inner 50% bands of two boxes."""
    ha = max(1, a[3] - a[1])
    hb = max(1, b[3] - b[1])
    ay0, ay1 = a[1] + 0.25 * ha, a[3] - 0.25 * ha
    by0, by1 = b[1] + 0.25 * hb, b[3] - 0.25 * hb
    inter = min(ay1, by1) - max(ay0, by0)
    min_core = max(0.5, min(ay1 - ay0, by1 - by0))
    return max(0.0, inter) / min_core


def _can_merge_vertical(a: Box, b: Box) -> bool:
    """Guard against merging closely spaced handwritten lines or mismatched heights."""
    ov = _v_overlap(a, b)
    if ov <= 0.5:
        return False
    ha = max(1, a[3] - a[1])
    hb = max(1, b[3] - b[1])
    wa = max(1, a[2] - a[0])
    wb = max(1, b[2] - b[0])
    min_h = min(ha, hb)
    max_h = max(ha, hb)
    small, large = (a, b) if ha <= hb else (b, a)
    small_w = wa if ha <= hb else wb
    # Allow compact inline punctuation (., , , quotes) contained vertically within a line box.
    if (
        ov >= 0.85
        and min_h <= 0.45 * max_h
        and small_w <= 1.2 * max(min_h, 8)
        and small[1] >= large[1] - 0.15 * max_h
        and small[3] <= large[3] + 0.15 * max_h
    ):
        return True
    cy_a = (a[1] + a[3]) / 2.0
    cy_b = (b[1] + b[3]) / 2.0
    # Allow compact x-height inline words aligned to the same baseline or capline.
    if (
        ov >= 0.95
        and (max_h / min_h) <= 2.5
        and min_h >= 0.4 * max_h
        and small_w <= 2.0 * max_h
        and abs(cy_a - cy_b) <= 0.65 * min_h
        and min(abs(a[3] - b[3]), abs(a[1] - b[1])) <= 0.1 * max_h
    ):
        return True
    core_ov = _core_v_overlap(a, b)
    center_ok = abs(cy_a - cy_b) <= 0.55 * min_h
    ratio_ok = (max_h / min_h) <= 2.5
    if center_ok and ratio_ok:
        return core_ov >= 0.35
    return core_ov >= 0.7


def group_lines(segments: list[dict], *, max_gap_heights: float = 4.0) -> list[Line]:
    """Merge segments that sit side by side on one baseline into a line.

    A segment joins a line when they overlap vertically by more than half the smaller height,
    pass baseline-center / height-ratio / core-band guards against merging closely spaced lines,
    and the horizontal gap is under `max_gap_heights` line heights (a wider gap is a column break).
    Lines come out top to bottom; segments inside a line left to right.
    """
    if not segments:
        return []
    pending = sorted(segments, key=lambda s: ((s["box"][1] + s["box"][3]) / 2, s["box"][0]))
    groups: list[list[dict]] = []
    for seg in pending:
        best, best_ov = None, 0.5
        height = max(1, seg["box"][3] - seg["box"][1])
        for g in groups:
            gap = min(max(s["box"][0] - seg["box"][2], seg["box"][0] - s["box"][2]) for s in g)
            ref_h = max(height, max(max(1, s["box"][3] - s["box"][1]) for s in g))
            if gap >= max_gap_heights * ref_h:
                continue
            ov = max(
                (_v_overlap(seg["box"], s["box"]) for s in g if _can_merge_vertical(seg["box"], s["box"])),
                default=0.0,
            )
            if ov > best_ov:
                best, best_ov = g, ov
        if best is None:
            groups.append([seg])
        else:
            best.append(seg)
    # Post-pass: merge line groups that ended up on the exact same baseline because an earlier
    # word sat across a wide gap (e.g. "and [applies] the following").
    if len(groups) >= 2:
        def _gbox(g: list[dict]) -> Box:
            return (
                min(s["box"][0] for s in g),
                min(s["box"][1] for s in g),
                max(s["box"][2] for s in g),
                max(s["box"][3] for s in g),
            )
        merged_any = True
        while merged_any and len(groups) >= 2:
            merged_any = False
            for i in range(len(groups)):
                bi = _gbox(groups[i])
                hi = max(1, bi[3] - bi[1])
                for j in range(i + 1, len(groups)):
                    bj = _gbox(groups[j])
                    hj = max(1, bj[3] - bj[1])
                    gap = max(bj[0] - bi[2], bi[0] - bj[2])
                    if gap < max_gap_heights * max(hi, hj) and _can_merge_vertical(bi, bj):
                        groups[i].extend(groups[j])
                        del groups[j]
                        merged_any = True
                        break
                if merged_any:
                    break
    lines = []
    for g in groups:
        g.sort(key=lambda s: s["box"][0])
        pts = np.concatenate([np.asarray(s["quad"], dtype=np.float32) for s in g])
        rect = cv2.boxPoints(cv2.minAreaRect(pts))
        lines.append((pts, rect, g))
    lines.sort(key=lambda t: (float(np.median(t[0][:, 1])), float(t[0][:, 0].min())))
    return [Line(id=i, box=quad_box(pts), quad=rect.round(1).tolist(), segments=g)
            for i, (pts, rect, g) in enumerate(lines)]


def segments_from_boxes(boxes: list[Box]) -> list[dict]:
    """Segments without text (for detectors that only give boxes, e.g. the HTR word detector)."""
    return [{"box": b, "quad": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], "text": "",
             "score": None, "words": []} for b in boxes]


def _smooth_1d(arr: np.ndarray) -> np.ndarray:
    if arr.size < 3:
        return arr.astype(np.float64, copy=True)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    return np.convolve(arr.astype(np.float64), kernel, mode="same")


def _split_band_at_valleys(
    row_raw: np.ndarray,
    row_smooth: np.ndarray,
    y0: int,
    y1: int,
    *,
    valley_ratio: float,
    min_sub_height: int,
) -> list[tuple[int, int]]:
    """Iteratively split a horizontal projection band at deep interior valleys."""
    del row_raw  # kept in signature for caller stability
    out: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [(y0, y1)]
    while stack:
        cy0, cy1 = stack.pop()
        length = cy1 - cy0
        if length < 2 * min_sub_height + 2:
            out.append((cy0, cy1))
            continue
        prof = row_smooth[cy0:cy1]
        lo = min_sub_height
        hi = length - min_sub_height
        if hi <= lo:
            out.append((cy0, cy1))
            continue
        window = prof[lo:hi]
        min_val = float(window.min())
        # Tie-break minima closest to the vertical center of the band.
        candidates = np.flatnonzero(window == min_val)
        mid_offset = (hi - lo) / 2.0
        rel = int(candidates[int(np.argmin(np.abs(candidates - mid_offset)))])
        idx = lo + rel
        left_peak = float(prof[:idx].max())
        right_peak = float(prof[idx + 1 :].max())
        min_peak = min(left_peak, right_peak)
        if min_peak > 0.0 and min_val <= valley_ratio * min_peak:
            split_y = cy0 + idx
            # Push right first so left is popped and emitted first (top-to-bottom order).
            stack.append((split_y + 1, cy1))
            stack.append((cy0, split_y))
        else:
            out.append((cy0, cy1))
    return out


def _trim_band_y(row_raw: np.ndarray, y0: int, y1: int) -> tuple[int, int] | None:
    sub = row_raw[y0:y1]
    nz = np.flatnonzero(sub > 0)
    if nz.size == 0:
        return None
    return y0 + int(nz[0]), y0 + int(nz[-1]) + 1


class ProjectionFallbackDetector:
    """Classical horizontal-projection + valley-splitting fallback line detector.

    Works on `prep.enhanced` (or `prep.binary` when `use_binary=True`) with no ML weights
    required. Produces Line objects with valid page-coordinate boxes, quads, and empty-text
    segments built via `segments_from_boxes`.
    """

    name = "projection_fallback"

    def __init__(
        self,
        *,
        use_binary: bool = False,
        min_line_height: int = 6,
        valley_ratio: float = 0.3,
        column_gap_heights: float = 4.0,
    ) -> None:
        self.use_binary = use_binary
        self.min_line_height = max(2, min_line_height)
        self.valley_ratio = valley_ratio
        self.column_gap_heights = column_gap_heights

    def detect(self, prep: Prepared) -> list[Line]:
        src = prep.binary if self.use_binary else prep.enhanced
        if src is None or src.size == 0:
            return []
        if src.ndim == 3:
            gray = src[:, :, 0] if src.shape[2] == 1 else cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        else:
            gray = src
        h, w = gray.shape[:2]
        if h == 0 or w == 0:
            return []

        if self.use_binary:
            ink = (gray < 128).astype(np.uint8)
        else:
            if float(gray.std()) < 2.0:
                return []
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ink = (mask > 0).astype(np.uint8)

        ink_frac = float(ink.mean())
        if ink_frac < 1e-4 or ink_frac > 0.95:
            return []

        row_raw = ink.sum(axis=1).astype(np.float64)
        row_max = float(row_raw.max())
        if row_max <= 0.0:
            return []
        row_smooth = _smooth_1d(row_raw)
        row_thresh = max(1.0, 0.002 * w)
        active = row_raw >= row_thresh

        runs: list[tuple[int, int]] = []
        start: int | None = None
        for y, on in enumerate(active):
            if on and start is None:
                start = y
            elif not on and start is not None:
                runs.append((start, y))
                start = None
        if start is not None:
            runs.append((start, h))

        # Merge only 1px breaks so dotted glyphs stay attached without fusing tight line gaps.
        merged_runs: list[tuple[int, int]] = []
        for y0, y1 in runs:
            if merged_runs and y0 - merged_runs[-1][1] <= 1:
                merged_runs[-1] = (merged_runs[-1][0], y1)
            else:
                merged_runs.append((y0, y1))

        bands: list[tuple[int, int]] = []
        for y0, y1 in merged_runs:
            split_bands = _split_band_at_valleys(
                row_raw,
                row_smooth,
                y0,
                y1,
                valley_ratio=self.valley_ratio,
                min_sub_height=self.min_line_height,
            )
            for sy0, sy1 in split_bands:
                trimmed = _trim_band_y(row_raw, sy0, sy1)
                if trimmed is None:
                    continue
                ty0, ty1 = trimmed
                if ty1 - ty0 < self.min_line_height:
                    continue
                if float(row_raw[ty0:ty1].sum()) < max(8.0, 0.005 * w):
                    continue
                bands.append((ty0, ty1))

        boxes: list[Box] = []
        for y0, y1 in bands:
            band_h = y1 - y0
            col_raw = ink[y0:y1, :].sum(axis=0)
            col_on = col_raw > 0
            x_spans: list[tuple[int, int]] = []
            xs: int | None = None
            for x, on in enumerate(col_on):
                if on and xs is None:
                    xs = x
                elif not on and xs is not None:
                    x_spans.append((xs, x))
                    xs = None
            if xs is not None:
                x_spans.append((xs, w))
            if not x_spans:
                continue

            max_gap = max(8, int(self.column_gap_heights * band_h))
            merged_x: list[tuple[int, int]] = []
            for sx0, sx1 in x_spans:
                if merged_x and sx0 - merged_x[-1][1] < max_gap:
                    merged_x[-1] = (merged_x[-1][0], sx1)
                else:
                    merged_x.append((sx0, sx1))
            for sx0, sx1 in merged_x:
                if sx1 - sx0 >= 3:
                    boxes.append((sx0, y0, sx1, y1))

        if not boxes:
            return []
        # Re-merge vertically adjacent thin slivers (e.g. split ascenders/descenders on short final lines)
        # when their combined height stays within a single normal line height.
        boxes.sort(key=lambda b: (b[1], b[0]))
        if len(boxes) >= 3:
            heights = sorted(max(1, b[3] - b[1]) for b in boxes)
            med_h = float(heights[len(heights) // 2])
            if med_h >= 24.0:
                remerged: list[Box] = []
                for b in boxes:
                    bh = b[3] - b[1]
                    if remerged:
                        prev = remerged[-1]
                        ph = prev[3] - prev[1]
                        gap_y = b[1] - prev[3]
                        comb_h = max(prev[3], b[3]) - min(prev[1], b[1])
                        h_overlap = min(prev[2], b[2]) - max(prev[0], b[0]) > 0 or (
                            min(abs(b[0] - prev[2]), abs(prev[0] - b[2])) <= med_h
                        )
                        if (
                            (bh < 0.55 * med_h or ph < 0.55 * med_h)
                            and gap_y <= 0.35 * med_h
                            and comb_h <= 1.25 * med_h
                            and h_overlap
                        ):
                            remerged[-1] = (
                                min(prev[0], b[0]),
                                min(prev[1], b[1]),
                                max(prev[2], b[2]),
                                max(prev[3], b[3]),
                            )
                            continue
                    remerged.append(b)
                boxes = remerged
        return group_lines(segments_from_boxes(boxes), max_gap_heights=self.column_gap_heights)


def _is_bimodal_crop(gray_crop: np.ndarray) -> bool:
    """True when a line crop's vertical ink projection has two peaks split by a deep valley."""
    if gray_crop.size == 0 or gray_crop.shape[0] < 24 or float(gray_crop.std()) < 5.0:
        return False
    _, mask = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (mask > 0).astype(np.uint8)
    if float(ink.mean()) < 0.005:
        return False
    prof = _smooth_1d(ink.sum(axis=1))
    h, w = gray_crop.shape[:2]
    pad = max(4, h // 8)
    if h <= 2 * pad + 1:
        return False
    window = prof[pad : h - pad]
    min_idx = pad + int(np.argmin(window))
    valley = float(prof[min_idx])
    left_peak = float(prof[:min_idx].max())
    right_peak = float(prof[min_idx + 1 :].max())
    min_peak = min(left_peak, right_peak)
    if min_peak < max(2.0, 0.01 * w):
        return False
    return valley < 0.3 * min_peak


def _gap_has_ink(gray: np.ndarray, page_bg: float, y0: int, y1: int) -> bool:
    gh, gw = gray.shape[:2]
    cy0, cy1 = max(0, y0), min(gh, y1)
    if cy1 - cy0 < 4 or gw == 0:
        return False
    crop = gray[cy0:cy1, :]
    if float(crop.std()) < 5.0:
        return False
    ink = crop < (page_bg - 40.0)
    return float(ink.mean()) > 0.005


def validate_lines(
    lines: list[Line],
    page_width: int,
    page_height: int,
    gray: np.ndarray | None = None,
    *,
    margin_px: int = 2,
    rotate_deg_threshold: float = 5.0,
) -> DetectionReport:
    """Inspect detected lines and return structured quality diagnostics."""
    if not lines:
        return DetectionReport(
            line_count=0,
            issues=[],
            median_height=0.0,
            median_gap=0.0,
            flagged_line_ids=[],
            suspicious_merged_count=0,
            suspicious_missing_count=0,
            boundary_touch_count=0,
            rotated_count=0,
        )

    ordered = sorted(lines, key=lambda ln: ((ln.box[1] + ln.box[3]) / 2.0, ln.box[0], ln.id))
    heights = [max(1, ln.box[3] - ln.box[1]) for ln in ordered]
    median_height = float(np.median(heights))

    gaps = [curr.box[1] - prev.box[3] for prev, curr in zip(ordered, ordered[1:])]
    pos_gaps = [g for g in gaps if g > 0]
    median_gap = float(np.median(pos_gaps)) if pos_gaps else 0.0

    gray_2d: np.ndarray | None = None
    page_bg = 255.0
    if gray is not None and gray.size > 0:
        if gray.ndim == 3:
            gray_2d = gray[:, :, 0] if gray.shape[2] == 1 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        else:
            gray_2d = gray
        page_bg = float(np.percentile(gray_2d, 90))

    issues: list[DetectionIssue] = []
    suspicious_merged_count = 0
    suspicious_missing_count = 0
    boundary_touch_count = 0
    rotated_count = 0

    for ln, h in zip(ordered, heights):
        x0, y0, x1, y1 = ln.box

        # Merged-line check (tall height relative to page median and/or bimodal ink projection).
        tall_merged = len(ordered) >= 3 and h > 2.2 * median_height
        bimodal = False
        if gray_2d is not None and h >= 24:
            gh, gw = gray_2d.shape[:2]
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(gw, x1), min(gh, y1)
            if cx1 > cx0 and cy1 > cy0:
                bimodal = _is_bimodal_crop(gray_2d[cy0:cy1, cx0:cx1])
        if tall_merged or bimodal:
            reasons = []
            if tall_merged:
                reasons.append(f"height {h}px > 2.2x median ({median_height:.1f}px)")
            if bimodal:
                reasons.append("bimodal vertical ink projection")
            issues.append(
                DetectionIssue(
                    kind="merged_line",
                    severity="warning",
                    message=f"Line {ln.id} may be merged ({', '.join(reasons)})",
                    line_id=ln.id,
                    box=ln.box,
                )
            )
            suspicious_merged_count += 1

        # Boundary-touch check.
        if x0 <= margin_px or y0 <= margin_px or x1 >= page_width - margin_px or y1 >= page_height - margin_px:
            issues.append(
                DetectionIssue(
                    kind="boundary_touch",
                    severity="warning",
                    message=f"Line {ln.id} touches or lies within {margin_px}px of a page edge",
                    line_id=ln.id,
                    box=ln.box,
                )
            )
            boundary_touch_count += 1

        # Rotated-line check.
        if ln.quad and len(ln.quad) >= 2:
            angle = quad_angle_deg(ln.quad)
            if abs(angle) > rotate_deg_threshold:
                issues.append(
                    DetectionIssue(
                        kind="rotated_line",
                        severity="warning",
                        message=f"Line {ln.id} is rotated {angle:.1f} deg (threshold {rotate_deg_threshold:.1f} deg)",
                        line_id=ln.id,
                        box=ln.box,
                    )
                )
                rotated_count += 1

        # Extreme-height check.
        if len(ordered) >= 3 and (h > 2.5 * median_height or h < 0.4 * median_height):
            kind_desc = "unusually large" if h > 2.5 * median_height else "unusually small"
            issues.append(
                DetectionIssue(
                    kind="extreme_height",
                    severity="info",
                    message=f"Line {ln.id} has {kind_desc} height ({h}px vs median {median_height:.1f}px)",
                    line_id=ln.id,
                    box=ln.box,
                )
            )

    # Missing-line check in top margin (0 .. first line).
    if ordered[0].box[1] > 2.0 * median_height and gray_2d is not None:
        top_gap = ordered[0].box[1]
        if _gap_has_ink(gray_2d, page_bg, 0, top_gap):
            issues.append(
                DetectionIssue(
                    kind="missing_line",
                    severity="warning",
                    message=f"Possible missing line in top margin ({top_gap}px > 2.0x median height ({median_height:.1f}px) contains ink)",
                    line_id=None,
                    box=(0, 0, page_width, top_gap),
                )
            )
            suspicious_missing_count += 1

    # Missing-line check across consecutive sorted lines.
    for prev, curr, gap in zip(ordered, ordered[1:], gaps):
        if gap <= 0:
            continue
        if len(ordered) == 2:
            is_large = gap > 2.0 * median_height
            is_very_large = gap > 3.5 * median_height
            ref_desc = f"2.0x median height ({median_height:.1f}px)"
            vref_desc = f"3.5x median height ({median_height:.1f}px)"
        elif median_gap > 0.0:
            eff_gap = max(median_gap, 0.25 * median_height)
            is_large = gap > 2.5 * eff_gap
            is_very_large = gap > 3.5 * eff_gap
            ref_desc = f"2.5x reference gap ({eff_gap:.1f}px)"
            vref_desc = f"3.5x reference gap ({eff_gap:.1f}px)"
        else:
            is_large = gap > 2.0 * median_height
            is_very_large = gap > 3.5 * median_height
            ref_desc = f"2.0x median height ({median_height:.1f}px)"
            vref_desc = f"3.5x median height ({median_height:.1f}px)"

        if not is_large:
            continue
        flagged = False
        if gray_2d is not None:
            if _gap_has_ink(gray_2d, page_bg, prev.box[3], curr.box[1]):
                flagged = True
                reason = f"gap {gap}px > {ref_desc} contains ink"
        elif is_very_large:
            flagged = True
            reason = f"gap {gap}px > {vref_desc}"
        if flagged:
            gap_box: Box = (
                max(0, min(prev.box[0], curr.box[0])),
                max(0, prev.box[3]),
                min(page_width, max(prev.box[2], curr.box[2])),
                min(page_height, curr.box[1]),
            )
            issues.append(
                DetectionIssue(
                    kind="missing_line",
                    severity="warning",
                    message=f"Possible missing line between {prev.id} and {curr.id} ({reason})",
                    line_id=None,
                    box=gap_box,
                )
            )
            suspicious_missing_count += 1

    # Missing-line check in bottom margin (last line .. page_height).
    bottom_start = max(ln.box[3] for ln in ordered)
    bottom_gap = page_height - bottom_start
    if bottom_gap > 2.0 * median_height and gray_2d is not None:
        if _gap_has_ink(gray_2d, page_bg, bottom_start, page_height):
            issues.append(
                DetectionIssue(
                    kind="missing_line",
                    severity="warning",
                    message=f"Possible missing line in bottom margin ({bottom_gap}px > 2.0x median height ({median_height:.1f}px) contains ink)",
                    line_id=None,
                    box=(0, max(0, bottom_start), page_width, page_height),
                )
            )
            suspicious_missing_count += 1

    flagged_line_ids = sorted({issue.line_id for issue in issues if issue.line_id is not None})
    return DetectionReport(
        line_count=len(ordered),
        issues=issues,
        median_height=round(median_height, 2),
        median_gap=round(median_gap, 2),
        flagged_line_ids=flagged_line_ids,
        suspicious_merged_count=suspicious_merged_count,
        suspicious_missing_count=suspicious_missing_count,
        boundary_touch_count=boundary_touch_count,
        rotated_count=rotated_count,
    )


def _count_horizontal_bands(ink_slice: np.ndarray, *, min_band_px: int = 4, min_gap_px: int = 6) -> int:
    """Count distinct horizontal ink bands inside a binary ink slice."""
    if ink_slice.size == 0:
        return 0
    h, w = ink_slice.shape[:2]
    row_sum = ink_slice.sum(axis=1)
    row_thresh = max(1, int(0.005 * w))
    active = row_sum >= row_thresh
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y, on in enumerate(active):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if y - start >= min_band_px:
                if bands and start - bands[-1][1] < min_gap_px:
                    bands[-1] = (bands[-1][0], y)
                else:
                    bands.append((start, y))
            start = None
    if start is not None and h - start >= min_band_px:
        if bands and start - bands[-1][1] < min_gap_px:
            bands[-1] = (bands[-1][0], h)
        else:
            bands.append((start, h))
    return len(bands)


def is_single_line_strip(
    prep: Prepared,
    *,
    min_aspect: float = 3.5,
    max_height: int = 240,
    min_ink_frac: float = 0.001,
) -> bool:
    """Return True only when the page is clearly a single cropped text line.

    Checks aspect ratio, height bound, and **multi-slice** horizontal ink projection
    (full width + left/mid/right thirds) so skewed 2-line banners whose global projection
    smears into one band are rejected and sent to the 2D detector.
    """
    gray = prep.gray
    if gray is None or gray.size == 0 or gray.ndim != 2:
        return False
    h, w = gray.shape[:2]
    if h <= 4 or w <= 4 or h > max_height:
        return False
    if (w / float(h)) < min_aspect:
        return False
    if float(gray.std()) < 2.0:
        return False
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (mask > 0).astype(np.uint8)
    if float(ink.mean()) < min_ink_frac:
        return False
    if _count_horizontal_bands(ink) != 1:
        return False
    t1 = w // 3
    t2 = (2 * w) // 3
    slices = (ink[:, :t1], ink[:, t1:t2], ink[:, t2:])
    inked_slices = 0
    for sl in slices:
        if sl.size == 0 or float(sl.mean()) < min_ink_frac * 0.5:
            continue
        inked_slices += 1
        if _count_horizontal_bands(sl) > 1:
            return False
    return inked_slices >= 1


def validate_lines_fallback_reason(
    lines: list[Line],
    page_w: int,
    page_h: int,
    gray: np.ndarray | None = None,
    *,
    min_ink_coverage: float = 0.55,
) -> str | None:
    """Return a fallback reason if fast-detector lines look unreliable, else None."""
    if not lines:
        if gray is not None and gray.size > 0 and float(gray.std()) >= 2.0:
            _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if float(mask.mean()) >= 0.002:
                return "empty_detection_with_ink"
        return None
    report = validate_lines(lines, page_w, page_h, gray)
    if report.suspicious_merged_count > 0:
        # Ignore false bimodal-projection warnings on a single short/normal-height line
        # (e.g. a 2-word line with ascenders + descenders like "you see?" at ~1.0x median height).
        tall_or_multi_merged = (
            report.suspicious_merged_count >= 2
            or len(lines) <= 2
            or any(
                iss.kind == "merged_line"
                and iss.box is not None
                and report.median_height > 0
                and (iss.box[3] - iss.box[1]) > 1.35 * report.median_height
                for iss in report.issues
            )
        )
        if tall_or_multi_merged:
            return f"merged_line:{report.suspicious_merged_count}"
    if report.rotated_count > 0:
        return f"rotated_line:{report.rotated_count}"
    # extreme_height is severity="info" (e.g. short punctuation/titles); check ink coverage below instead.
    if gray is not None and gray.size > 0 and gray.ndim == 2 and float(gray.std()) >= 2.0:
        _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        total_ink = float(mask.sum())
        if total_ink >= max(20.0, 0.001 * page_w * page_h):
            covered = np.zeros_like(mask, dtype=np.uint8)
            for ln in lines:
                x0, y0, x1, y1 = ln.box
                cx0, cy0 = max(0, x0), max(0, y0)
                cx1, cy1 = min(page_w, x1), min(page_h, y1)
                if cx1 > cx0 and cy1 > cy0:
                    covered[cy0:cy1, cx0:cx1] = 1
            cov_ink = float((mask & covered).sum())
            if (cov_ink / total_ink) < min_ink_coverage:
                return f"low_ink_coverage:{cov_ink / total_ink:.2f}"
    return None


def safe_crop_box(
    box: Box,
    all_boxes: list[Box],
    page_w: int,
    page_h: int,
    pad: int = 4,
    *,
    pad_x: int | None = None,
    pad_y: int | None = None,
) -> Box:
    """Expand `box` by `pad` (or `pad_x`/`pad_y`) px while clamping to page bounds and neighbor midpoints.

    Never shrinks the core `box` itself (except to fit within `[0, page_w]` / `[0, page_h]`).
    """
    bx0, by0, bx1, by1 = box
    if bx0 > bx1:
        bx0, bx1 = bx1, bx0
    if by0 > by1:
        by0, by1 = by1, by0
    px = max(0, int(pad if pad_x is None else pad_x))
    py = max(0, int(pad if pad_y is None else pad_y))
    cx0 = max(0, min(page_w, bx0))
    cy0 = max(0, min(page_h, by0))
    cx1 = max(0, min(page_w, bx1))
    cy1 = max(0, min(page_h, by1))

    x0 = max(0, cx0 - px)
    y0 = max(0, cy0 - py)
    x1 = min(page_w, cx1 + px)
    y1 = min(page_h, cy1 + py)

    for other in all_boxes:
        if other == box:
            continue
        ox0, oy0, ox1, oy1 = other
        # Horizontally overlapping neighbors limit vertical padding at the midpoint.
        if ox0 < bx1 and ox1 > bx0:
            if oy1 <= by0:
                limit_y0 = (oy1 + by0 + 1) // 2
                y0 = max(y0, min(cy0, limit_y0))
            elif oy0 >= by1:
                limit_y1 = (by1 + oy0) // 2
                y1 = min(y1, max(cy1, limit_y1))
        # Vertically overlapping neighbors limit horizontal padding at the midpoint.
        if oy0 < by1 and oy1 > by0:
            if ox1 <= bx0:
                limit_x0 = (ox1 + bx0 + 1) // 2
                x0 = max(x0, min(cx0, limit_x0))
            elif ox0 >= bx1:
                limit_x1 = (bx1 + ox0) // 2
                x1 = min(x1, max(cx1, limit_x1))

    if page_w > 0 and x1 <= x0:
        if x0 < page_w:
            x1 = x0 + 1
        else:
            x0, x1 = page_w - 1, page_w
    if page_h > 0 and y1 <= y0:
        if y0 < page_h:
            y1 = y0 + 1
        else:
            y0, y1 = page_h - 1, page_h
    return int(x0), int(y0), int(x1), int(y1)


def _axis_quad(box: Box) -> list[list[float]]:
    x0, y0, x1, y1 = box
    return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]


def _clamp_box(raw_box, page_w: int | None, page_h: int | None) -> Box:
    x0, y0, x1, y1 = (int(round(v)) for v in raw_box)
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    if page_w is not None:
        x0 = max(0, min(page_w, x0))
        x1 = max(0, min(page_w, x1))
        if page_w > 0 and x1 <= x0:
            if x0 < page_w:
                x1 = x0 + 1
            else:
                x0, x1 = page_w - 1, page_w
    if page_h is not None:
        y0 = max(0, min(page_h, y0))
        y1 = max(0, min(page_h, y1))
        if page_h > 0 and y1 <= y0:
            if y0 < page_h:
                y1 = y0 + 1
            else:
                y0, y1 = page_h - 1, page_h
    return x0, y0, x1, y1


def _clamp_quad(raw_quad, page_w: int | None, page_h: int | None) -> list[list[float]]:
    out: list[list[float]] = []
    for pt in raw_quad:
        px, py = float(pt[0]), float(pt[1])
        if page_w is not None:
            px = max(0.0, min(float(page_w), px))
        if page_h is not None:
            py = max(0.0, min(float(page_h), py))
        out.append([px, py])
    return out


def apply_manual_line_overrides(
    lines: list[Line],
    overrides: list[dict],
    *,
    page_w: int | None = None,
    page_h: int | None = None,
) -> list[Line]:
    """Apply user line-boundary edits (update / add / delete) while preserving IDs and reading order."""
    by_id: dict[int, Line] = {
        ln.id: Line(id=ln.id, box=ln.box, quad=[list(pt) for pt in ln.quad], segments=list(ln.segments))
        for ln in lines
    }
    next_id = max(by_id, default=-1) + 1

    for ov in overrides:
        action = ov.get("action")
        if action == "delete":
            if ov.get("id") is None:
                raise ValueError("Line override 'delete' requires non-null 'id'.")
            by_id.pop(int(ov["id"]), None)
        elif action == "update":
            if ov.get("id") is None:
                raise ValueError("Line override 'update' requires non-null 'id'.")
            line_id = int(ov["id"])
            if line_id not in by_id:
                continue
            existing = by_id[line_id]
            has_box = ov.get("box") is not None
            has_quad = ov.get("quad") is not None
            if has_quad:
                quad = _clamp_quad(ov["quad"], page_w, page_h)
            elif has_box:
                quad = _axis_quad(_clamp_box(ov["box"], page_w, page_h))
            else:
                quad = existing.quad
            if has_box:
                box = _clamp_box(ov["box"], page_w, page_h)
            elif has_quad:
                box = _clamp_box(quad_box(np.asarray(quad, dtype=np.float32)), page_w, page_h)
            else:
                box = existing.box
            segments = list(ov["segments"]) if "segments" in ov and ov["segments"] is not None else existing.segments
            by_id[line_id] = Line(id=line_id, box=box, quad=quad, segments=segments)
        elif action == "add":
            if ov.get("box") is None:
                raise ValueError("Line override 'add' requires non-null 'box'.")
            box = _clamp_box(ov["box"], page_w, page_h)
            if ov.get("quad") is not None:
                quad = _clamp_quad(ov["quad"], page_w, page_h)
            else:
                quad = _axis_quad(box)
            segments = list(ov["segments"]) if ov.get("segments") is not None else []
            if ov.get("id") is not None:
                line_id = int(ov["id"])
                if line_id in by_id:
                    raise ValueError(f"Line override 'add' id {line_id} already exists.")
                next_id = max(next_id, line_id + 1)
            else:
                line_id = next_id
                next_id += 1
            by_id[line_id] = Line(id=line_id, box=box, quad=quad, segments=segments)
        else:
            raise ValueError(f"Unknown line override action: {action!r}")

    return sorted(by_id.values(), key=lambda ln: ((ln.box[1] + ln.box[3]) / 2.0, ln.box[0], ln.id))


def _vertical_rule_mask(gray: np.ndarray) -> np.ndarray:
    """Detect long vertical margin/border lines so they don't trigger Sobel-x stroke energy."""
    h, w = gray.shape[:2]
    if h < 40 or w < 20 or float(gray.std()) < 2.0:
        return np.zeros((h, w), dtype=np.uint8)
    inv = 255 - gray
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    v_len = max(35, min(h // 12 if h >= 420 else h // 2, 120))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_rules = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kern)
    return cv2.dilate(v_rules, np.ones((3, 7), np.uint8))


def _split_tall_band_ruling_blind(
    edge_ink: np.ndarray,
    row_prof: np.ndarray,
    smooth: np.ndarray,
    y0: int,
    y1: int,
    ref_h: float,
    min_line_h: int,
) -> list[tuple[int, int]]:
    """Split a tall band at valleys, using central-50% projection when full width is smeared."""
    min_sub = max(min_line_h, int(round(0.45 * min(ref_h, 72.0))))
    h, w = edge_ink.shape[:2]
    cx0, cx1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center_prof = edge_ink[:, cx0:cx1].sum(axis=1).astype(np.float64)
    c_win = np.hanning(11)
    c_win /= c_win.sum()
    center_smooth = np.convolve(center_prof, c_win, mode="same") if h >= 11 else center_prof

    # Check both full-width and central-50% valleys whenever a band could contain >= 2 lines.
    split_floor = min(1.45 * ref_h, 96.0)
    if (y1 - y0) <= split_floor:
        return [(y0, y1)]
    parts = _split_band_at_valleys(row_prof, smooth, y0, y1, valley_ratio=0.45, min_sub_height=min_sub)

    out: list[tuple[int, int]] = []
    stack = list(reversed(parts))
    while stack:
        sy0, sy1 = stack.pop()
        bh = sy1 - sy0
        if bh <= split_floor or bh < 2 * min_sub + 2:
            out.append((sy0, sy1))
            continue
        sub = _split_band_at_valleys(
            center_prof, center_smooth, sy0, sy1, valley_ratio=0.42 if bh <= 1.65 * ref_h else 0.72, min_sub_height=min_sub
        )
        if len(sub) > 1:
            for item in reversed(sub):
                stack.append(item)
        elif bh >= 1.8 * ref_h:
            lo = sy0 + min_sub
            hi = sy1 - min_sub
            if hi > lo:
                window = center_smooth[lo:hi]
                rel = int(np.argmin(window))
                mid = lo + rel
                stack.append((mid + 1, sy1))
                stack.append((sy0, mid))
            else:
                out.append((sy0, sy1))
        else:
            out.append((sy0, sy1))
    return sorted(out)


def detect_ruling_blind_bands(
    gray: np.ndarray,
    *,
    y_min: int = 0,
    y_max: int | None = None,
    min_line_h: int = 16,
    ref_line_h: float | None = None,
    page_bg: float | None = None,
    v_rule_mask: np.ndarray | None = None,
) -> list[Box]:
    """Find handwritten/printed text bands using |Sobel_x| gated by dark foreground ink.

    Horizontal ruled notebook lines produce near-zero horizontal gradient (|dI/dx|), and faint
    reverse-side bleed-through fails the dark foreground gate relative to `page_bg`.
    """
    if gray is None or gray.size == 0:
        return []
    if gray.ndim == 3:
        gray_2d = gray[:, :, 0] if gray.shape[2] == 1 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray_2d = gray
    h, w = gray_2d.shape[:2]
    if w < 30 or h < min_line_h:
        return []
    ry0 = max(0, int(y_min))
    ry1 = h if y_max is None else min(h, int(y_max))
    if ry1 - ry0 < min_line_h:
        return []

    sub = gray_2d[ry0:ry1, :]
    h_s = sub.shape[0]
    bg = float(page_bg) if page_bg is not None else float(np.percentile(gray_2d, 90))

    gx = np.abs(cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3))
    if v_rule_mask is not None and v_rule_mask.shape == (h, w):
        v_sub = v_rule_mask[ry0:ry1, :]
    else:
        v_sub = _vertical_rule_mask(sub)
    gx[v_sub > 0] = 0.0

    # Suppress outer page edges (notebook spine / photo border).
    edge_m = max(4, int(0.008 * w))
    if edge_m * 2 < w:
        gx[:, :edge_m] = 0.0
        gx[:, w - edge_m :] = 0.0

    # Gate by dark foreground ink so faint bleed-through and pale ruled lines are ignored.
    fg_raw = (sub.astype(np.float32) < (bg - 35.0)).astype(np.uint8)
    fg_ink = cv2.dilate(fg_raw, np.ones((3, 3), np.uint8))
    edge_ink = ((gx > 35.0) & (fg_ink > 0)).astype(np.uint8)

    if int(edge_ink.sum()) < max(30, int(0.015 * w)):
        return []

    row_prof = edge_ink.sum(axis=1).astype(np.float64)
    if h_s >= 15:
        win = np.hanning(15)
        win /= win.sum()
        smooth = np.convolve(row_prof, win, mode="same")
    else:
        smooth = _smooth_1d(row_prof)

    thresh = max(12.0, 0.16 * max(float(np.percentile(smooth, 95)), 1.0))
    on = smooth >= thresh
    raw_bands: list[tuple[int, int]] = []
    start: int | None = None
    for y, active in enumerate(on):
        if active and start is None:
            start = y
        elif not active and start is not None:
            if y - start >= max(10, min_line_h - 4):
                raw_bands.append((start, y))
            start = None
    if start is not None and h_s - start >= max(10, min_line_h - 4):
        raw_bands.append((start, h_s))

    if not raw_bands:
        return []

    ref_h = float(ref_line_h) if ref_line_h is not None and ref_line_h > 0 else 56.0
    min_w = max(24, int(0.05 * w))
    boxes: list[Box] = []
    for by0, by1 in raw_bands:
        sub_bands = _split_tall_band_ruling_blind(edge_ink, row_prof, smooth, by0, by1, ref_h, min_line_h)
        for sy0, sy1 in sub_bands:
            if sy1 - sy0 < min_line_h:
                continue
            band_mask = edge_ink[sy0:sy1, :]
            col_prof = band_mask.sum(axis=0)
            xs = np.flatnonzero(col_prof >= 2)
            if xs.size < 6:
                continue
            bx0 = max(0, int(xs[0]) - 6)
            bx1 = min(w, int(xs[-1]) + 7)
            bw = bx1 - bx0
            if bw < min_w:
                continue
            stroke_sum = int(band_mask[:, bx0:bx1].sum())
            if stroke_sum < max(30, int(0.4 * bw)):
                continue
            # Also confirm real foreground dark pixel density inside the trimmed box.
            fg_band = fg_raw[sy0:sy1, bx0:bx1]
            if float(fg_band.mean()) < 0.008:
                continue
            # Trim empty vertical edges using dark edge pixels, then pad modestly.
            nz_y = np.flatnonzero(band_mask[:, bx0:bx1].sum(axis=1) >= 2)
            if nz_y.size > 0:
                ty0 = sy0 + int(nz_y[0])
                ty1 = sy0 + int(nz_y[-1]) + 1
            else:
                ty0, ty1 = sy0, sy1
            if ty1 - ty0 < min_line_h - 4:
                continue
            gy0 = max(ry0, ry0 + ty0 - 4)
            gy1 = min(ry1, ry0 + ty1 + 4)
            boxes.append((bx0, gy0, bx1, gy1))
    return boxes


def _overlaps_any_box(cand: Box, existing: list[Box], *, v_thresh: float = 0.45) -> bool:
    cx = (cand[0] + cand[2]) / 2.0
    cy = (cand[1] + cand[3]) / 2.0
    ch = max(1, cand[3] - cand[1])
    for ex in existing:
        if ex[0] <= cx <= ex[2] and ex[1] <= cy <= ex[3]:
            return True
        h_ov = min(cand[2], ex[2]) - max(cand[0], ex[0])
        if h_ov <= 0:
            continue
        v_ov = min(cand[3], ex[3]) - max(cand[1], ex[1])
        if v_ov <= 0:
            continue
        eh = max(1, ex[3] - ex[1])
        if (v_ov / min(ch, eh)) > v_thresh:
            return True
    return False


def reject_edge_marks(
    items: list,
    gray: np.ndarray | None,
    *,
    height_ratio: float = 0.35,
    max_ink_frac: float = 0.03,
    border_px: int = 3,
) -> tuple[list, int]:
    """Reject tiny border-touching artifacts ONLY when all three conditions hold:
      1. touches the image border (within `border_px`),
      2. height < `height_ratio` * median line/box height,
      3. dark foreground ink < `max_ink_frac` of total page foreground ink.

    Works on either `Line` objects (with `.box`) or segment dicts (with `["box"]`).
    Never rejects on size alone, so `i`, `-`, `1`, and page numbers are preserved.
    """
    if not items or gray is None or gray.size == 0:
        return list(items), 0
    if gray.ndim == 3:
        gray_2d = gray[:, :, 0] if gray.shape[2] == 1 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray_2d = gray
    h, w = gray_2d.shape[:2]
    if h <= 4 or w <= 4 or float(gray_2d.std()) < 2.0:
        return list(items), 0

    def _get_box(obj) -> Box:
        return obj["box"] if isinstance(obj, dict) else obj.box

    heights = [max(1, _get_box(it)[3] - _get_box(it)[1]) for it in items]
    med_h = float(np.median(heights)) if heights else 0.0
    if med_h <= 0.0:
        return list(items), 0

    _, ink_bin = cv2.threshold(gray_2d, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    total_ink = float(ink_bin.sum())
    if total_ink <= 0.0:
        return list(items), 0

    kept: list = []
    rejected = 0
    h_lim = height_ratio * med_h
    for it in items:
        x0, y0, x1, y1 = _get_box(it)
        bw_h = max(1, y1 - y0)
        touches_border = (
            x0 <= border_px
            or y0 <= border_px
            or x1 >= w - border_px
            or y1 >= h - border_px
        )
        if touches_border and bw_h < h_lim:
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(w, x1), min(h, y1)
            box_ink = float(ink_bin[cy0:cy1, cx0:cx1].sum()) if (cx1 > cx0 and cy1 > cy0) else 0.0
            if (box_ink / total_ink) < max_ink_frac:
                rejected += 1
                continue
        kept.append(it)
    return kept, rejected


def rescue_missing_lines(
    lines: list[Line],
    prep: Prepared,
    *,
    table_boxes: list[Box] | None = None,
    max_box_coverage: float = 0.30,
) -> tuple[list[Line], int]:
    """Recover text lines missed by primary detection in top/bottom margins and interior gaps.

    Restricts rescue to ink bands with less than `max_box_coverage` (default 30%) coverage by
    existing boxes, runs `reject_edge_marks()` on rescued lines, and skips single-line strips.
    """
    gray = prep.normalized if prep.normalized is not None and prep.normalized.size > 0 else prep.gray
    if gray is None or gray.size == 0:
        return lines, 0
    if gray.ndim == 3:
        gray_2d = gray[:, :, 0] if gray.shape[2] == 1 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray_2d = gray
    h, w = gray_2d.shape[:2]
    if h < 250 or is_single_line_strip(prep):
        return lines, 0
    if float(gray_2d.std()) < 3.0:
        return lines, 0

    if lines:
        heights = [max(1, ln.box[3] - ln.box[1]) for ln in lines]
        med_h = float(min(140.0, max(24.0, float(np.median(heights)))))
    else:
        med_h = 56.0

    min_margin_gap = max(36, int(round(0.85 * med_h)))
    min_inner_gap = max(32, int(round(0.85 * med_h)))

    zones: list[tuple[int, int]] = []
    if not lines:
        zones.append((0, h))
    else:
        ordered = sorted(lines, key=lambda ln: (ln.box[1], ln.box[0]))
        first_y0 = max(0, ordered[0].box[1])
        if first_y0 >= min_margin_gap:
            zones.append((0, first_y0))
        running_y1 = ordered[0].box[3]
        for ln in ordered[1:]:
            if ln.box[1] - running_y1 >= min_inner_gap:
                zones.append((running_y1, ln.box[1]))
            if ln.box[3] > running_y1:
                running_y1 = ln.box[3]
        if h - running_y1 >= min_margin_gap:
            zones.append((running_y1, h))

    if not zones:
        return lines, 0

    page_bg = float(np.percentile(gray_2d, 90))
    excl_boxes: list[Box] = [ln.box for ln in lines] + list(table_boxes or [])
    covered_mask: np.ndarray | None = None
    min_zone_dark = max(30, int(0.015 * w))
    dark_thresh = page_bg - 35.0

    rescued_boxes: list[Box] = []
    min_line_h = max(16, int(round(0.32 * med_h)))
    for z0, z1 in zones:
        zone_gray = gray_2d[z0:z1, :]
        # Fast-skip blank margin/gap zones before computing vertical rules or Sobel edges.
        zone_fg = zone_gray < dark_thresh
        if int(zone_fg.sum()) < min_zone_dark:
            continue
        zone_v_mask = _vertical_rule_mask(zone_gray)
        cands_local = detect_ruling_blind_bands(
            zone_gray,
            y_min=0,
            y_max=zone_gray.shape[0],
            min_line_h=min_line_h,
            ref_line_h=med_h,
            page_bg=page_bg,
            v_rule_mask=zone_v_mask,
        )
        if not cands_local:
            continue
        if covered_mask is None:
            covered_mask = np.zeros((h, w), dtype=np.uint8)
            for ex in excl_boxes:
                ex0, ey0, ex1, ey1 = max(0, ex[0]), max(0, ex[1]), min(w, ex[2]), min(h, ex[3])
                if ex1 > ex0 and ey1 > ey0:
                    covered_mask[ey0:ey1, ex0:ex1] = 1
        for lx0, ly0, lx1, ly1 in cands_local:
            box = (lx0, z0 + ly0, lx1, z0 + ly1)
            bx0, by0, bx1, by1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
            fg_band = zone_fg[by0 - z0 : by1 - z0, bx0:bx1]
            fg_count = int(fg_band.sum())
            if fg_count > 0:
                cov_count = int((fg_band & (covered_mask[by0:by1, bx0:bx1] > 0)).sum())
                if (cov_count / float(fg_count)) >= max_box_coverage:
                    continue
            if not _overlaps_any_box(box, excl_boxes) and not _overlaps_any_box(box, rescued_boxes):
                rescued_boxes.append(box)

    if not rescued_boxes:
        return lines, 0

    rescued_lines = [
        Line(
            id=-1,
            box=b,
            quad=_axis_quad(b),
            segments=[seg],
        )
        for b, seg in zip(rescued_boxes, segments_from_boxes(rescued_boxes))
    ]
    rescued_lines, _ = reject_edge_marks(rescued_lines, gray_2d)
    if not rescued_lines:
        return lines, 0

    merged = list(lines) + rescued_lines
    merged.sort(key=lambda ln: ((ln.box[1] + ln.box[3]) / 2.0, ln.box[0]))
    renumbered = [
        Line(
            id=idx,
            box=ln.box,
            quad=ln.quad,
            segments=ln.segments,
            crop_box=ln.crop_box,
            flags=list(ln.flags),
        )
        for idx, ln in enumerate(merged)
    ]
    return renumbered, len(rescued_lines)
