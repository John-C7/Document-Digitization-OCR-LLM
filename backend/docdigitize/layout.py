"""Text-line layout: turn detector pieces into physical lines in reading order.

Why this matters: v2 aligned engines by *line index* ("line 3 of EasyOCR vs line 3 of Tesseract").
EasyOCR returns one box per word or phrase, so its line 3 was often another line's word and the
ensemble voted across unrelated text. Here one detector (PP-OCRv6_medium_det) finds the lines once,
and every engine reads the same crops, so ROVER only ever compares readings of the same ink.
"""
from __future__ import annotations

import cv2
import numpy as np

from .model import Box, Line


def quad_box(quad: np.ndarray) -> Box:
    xs, ys = quad[:, 0], quad[:, 1]
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _v_overlap(a: Box, b: Box) -> float:
    inter = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, inter) / max(1, min(a[3] - a[1], b[3] - b[1]))


def group_lines(segments: list[dict], *, max_gap_heights: float = 4.0) -> list[Line]:
    """Merge segments that sit side by side on one baseline into a line.

    A segment joins a line when they overlap vertically by more than half the smaller height and the
    horizontal gap is under `max_gap_heights` line heights (a wider gap is a column break).
    Lines come out top to bottom; segments inside a line left to right.
    """
    pending = sorted(segments, key=lambda s: ((s["box"][1] + s["box"][3]) / 2, s["box"][0]))
    groups: list[list[dict]] = []
    for seg in pending:
        best, best_ov = None, 0.5
        for g in groups:
            ov = max(_v_overlap(seg["box"], s["box"]) for s in g)
            height = max(1, seg["box"][3] - seg["box"][1])
            gap = min(max(s["box"][0] - seg["box"][2], seg["box"][0] - s["box"][2]) for s in g)
            if ov > best_ov and gap < max_gap_heights * height:
                best, best_ov = g, ov
        if best is None:
            groups.append([seg])
        else:
            best.append(seg)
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
