"""Table detection, line/word association, manual overrides, and exporters."""
from __future__ import annotations

import copy
import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .model import Box


@dataclass
class TableCell:
    id: str
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    box: Box = (0, 0, 0, 0)
    text: str = ""
    conf: float | None = None
    line_ids: list[int] = field(default_factory=list)
    manual_edit: bool = False
    correction_history: list[dict] = field(default_factory=list)


@dataclass
class Table:
    id: str
    box: Box
    rows: int
    cols: int
    cells: list[TableCell]
    kind: str = "bordered"
    confidence: float = 0.0
    supported: bool = True
    warnings: list[str] = field(default_factory=list)
    reading_order: int | None = None


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _to_gray(image: np.ndarray | None) -> np.ndarray | None:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            return None
    else:
        return None

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _as_box(raw: Any) -> Box | None:
    if raw is None:
        return None
    if isinstance(raw, (tuple, list)) and len(raw) == 4:
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        x0, y0, x1, y1 = (int(round(v)) for v in vals)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)
    return None


def _quad_to_box(quad: Any) -> Box | None:
    if not isinstance(quad, (list, tuple)) or len(quad) < 3:
        return None
    try:
        xs = [float(pt[0]) for pt in quad]
        ys = [float(pt[1]) for pt in quad]
    except (TypeError, ValueError, IndexError):
        return None
    if not (all(math.isfinite(v) for v in xs) and all(math.isfinite(v) for v in ys)):
        return None
    x0, x1 = int(round(min(xs))), int(round(max(xs)))
    y0, y1 = int(round(min(ys))), int(round(max(ys)))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _box_iou(a: Box, b: Box) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _cluster_positions(positions: list[int], tol: int) -> list[int]:
    if not positions:
        return []
    ordered = sorted(positions)
    clusters: list[list[int]] = [[ordered[0]]]
    for pos in ordered[1:]:
        if pos - clusters[-1][-1] <= tol:
            clusters[-1].append(pos)
        else:
            clusters.append([pos])
    return [int(round(sum(c) / len(c))) for c in clusters]


def _collapse_narrow_bands(coords: list[int], min_span: int) -> list[int]:
    if len(coords) < 2:
        return coords
    merged = [coords[0]]
    for c in coords[1:]:
        if c - merged[-1] < min_span:
            merged[-1] = int(round((merged[-1] + c) / 2))
        else:
            merged.append(c)
    return merged


def _segment_coverage(
    mask: np.ndarray,
    is_horizontal: bool,
    coord: int,
    start: int,
    end: int,
    band: int = 3,
) -> float:
    h, w = mask.shape[:2]
    seg_len = end - start
    if seg_len <= 2:
        return 0.0
    pad = min(5, max(1, seg_len // 6))
    s = start + pad
    e = end - pad
    if e <= s:
        s, e = start, end

    if is_horizontal:
        y0 = max(0, coord - band)
        y1 = min(h, coord + band + 1)
        x0 = max(0, s)
        x1 = min(w, e)
        if y1 <= y0 or x1 <= x0:
            return 0.0
        strip = mask[y0:y1, x0:x1]
        active = np.any(strip > 0, axis=0)
    else:
        x0 = max(0, coord - band)
        x1 = min(w, coord + band + 1)
        y0 = max(0, s)
        y1 = min(h, e)
        if y1 <= y0 or x1 <= x0:
            return 0.0
        strip = mask[y0:y1, x0:x1]
        active = np.any(strip > 0, axis=1)

    return float(np.mean(active)) if active.size > 0 else 0.0


def _extract_line_coords(mask: np.ndarray, is_horizontal: bool, min_span: int, tol: int) -> list[int]:
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    positions: list[int] = []
    for lbl in range(1, num_labels):
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        span = w if is_horizontal else h
        if span >= min_span:
            coord = int(round(centroids[lbl][1] if is_horizontal else centroids[lbl][0]))
            positions.append(coord)
    clustered = _cluster_positions(positions, tol)
    return _collapse_narrow_bands(clustered, max(6, tol))


def _reindex_tables(tables: list[Table]) -> list[Table]:
    ordered = sorted(tables, key=lambda t: (t.box[1], t.box[0]))
    out: list[Table] = []
    for idx, t in enumerate(ordered):
        tid = f"t{idx}"
        new_cells = [
            TableCell(
                id=f"{tid}_r{c.row}_c{c.col}",
                row=c.row,
                col=c.col,
                row_span=c.row_span,
                col_span=c.col_span,
                box=c.box,
                text=c.text,
                conf=c.conf,
                line_ids=list(c.line_ids),
                manual_edit=c.manual_edit,
                correction_history=copy.deepcopy(c.correction_history),
            )
            for c in sorted(t.cells, key=lambda c: (c.row, c.col))
        ]
        out.append(
            Table(
                id=tid,
                box=t.box,
                rows=t.rows,
                cols=t.cols,
                cells=new_cells,
                kind=t.kind,
                confidence=t.confidence,
                supported=t.supported,
                warnings=list(t.warnings),
                reading_order=t.reading_order,
            )
        )
    return out


def _copy_table(table: Table) -> Table:
    return Table(
        id=table.id,
        box=table.box,
        rows=table.rows,
        cols=table.cols,
        cells=[
            TableCell(
                id=c.id,
                row=c.row,
                col=c.col,
                row_span=c.row_span,
                col_span=c.col_span,
                box=c.box,
                text=c.text,
                conf=c.conf,
                line_ids=list(c.line_ids),
                manual_edit=c.manual_edit,
                correction_history=copy.deepcopy(c.correction_history),
            )
            for c in table.cells
        ],
        kind=table.kind,
        confidence=table.confidence,
        supported=table.supported,
        warnings=list(table.warnings),
        reading_order=table.reading_order,
    )


def detect_bordered_tables(gray: np.ndarray) -> list[Table]:
    """Detect bordered tables via morphological line extraction and merge analysis."""
    img = _to_gray(gray)
    if img is None:
        return []
    h, w = img.shape
    if h < 30 or w < 30:
        return []
    if float(np.std(img)) < 1.0:
        return []

    block_size = min(31, max(15, (min(h, w) // 20) | 1))
    if block_size % 2 == 0:
        block_size += 1
    block_size = min(block_size, min(h, w) - (1 if min(h, w) % 2 == 0 else 0))
    if block_size < 3:
        return []

    bw = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        15,
    )
    if cv2.countNonZero(bw) == 0:
        return []

    h_len = max(15, min(w // 30, 80))
    v_len = max(15, min(h // 30, 80))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)

    # Small dilation bridges 1-2 px gaps in scanned rules without shifting centres significantly.
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    h_mask_d = cv2.dilate(h_mask, bridge_kernel, iterations=1)
    v_mask_d = cv2.dilate(v_mask, bridge_kernel, iterations=1)
    grid_mask = cv2.bitwise_or(h_mask_d, v_mask_d)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(grid_mask, connectivity=8)
    tables: list[Table] = []

    for lbl in range(1, num_labels):
        ox = int(stats[lbl, cv2.CC_STAT_LEFT])
        oy = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if cw < 40 or ch < 30:
            continue

        comp_mask = (labels[oy : oy + ch, ox : ox + cw] == lbl).astype(np.uint8)
        h_roi = cv2.bitwise_and(h_mask_d[oy : oy + ch, ox : ox + cw], comp_mask * 255)
        v_roi = cv2.bitwise_and(v_mask_d[oy : oy + ch, ox : ox + cw], comp_mask * 255)

        min_h_span = max(15, int(round(0.15 * cw)))
        min_v_span = max(15, int(round(0.15 * ch)))
        tol_y = max(4, min(12, int(round(0.02 * ch))))
        tol_x = max(4, min(12, int(round(0.02 * cw))))

        ys = _extract_line_coords(h_roi, True, min_h_span, tol_y)
        xs = _extract_line_coords(v_roi, False, min_v_span, tol_x)

        if len(ys) < 3 or len(xs) < 3:
            continue

        n_rows = len(ys) - 1
        n_cols = len(xs) - 1
        if n_rows < 2 or n_cols < 2:
            continue

        # Validate that the outer border forms a genuine table frame.
        outer_covs: list[float] = []
        for c in range(n_cols):
            outer_covs.append(_segment_coverage(h_roi, True, ys[0], xs[c], xs[c + 1]))
            outer_covs.append(_segment_coverage(h_roi, True, ys[-1], xs[c], xs[c + 1]))
        for r in range(n_rows):
            outer_covs.append(_segment_coverage(v_roi, False, xs[0], ys[r], ys[r + 1]))
            outer_covs.append(_segment_coverage(v_roi, False, xs[-1], ys[r], ys[r + 1]))

        outer_cov = float(np.mean(outer_covs)) if outer_covs else 0.0
        if outer_cov < 0.5:
            continue

        # Check interior segments to detect merged cells across missing dividers.
        present_thresh = 0.45
        uf = _UnionFind(n_rows * n_cols)
        seg_strengths: list[float] = list(outer_covs)

        def _idx(r: int, c: int, ncols: int = n_cols) -> int:
            return r * ncols + c

        for r in range(n_rows - 1):
            for c in range(n_cols):
                cov = _segment_coverage(h_roi, True, ys[r + 1], xs[c], xs[c + 1])
                if cov >= present_thresh:
                    seg_strengths.append(cov)
                else:
                    uf.union(_idx(r, c), _idx(r + 1, c))

        for r in range(n_rows):
            for c in range(n_cols - 1):
                cov = _segment_coverage(v_roi, False, xs[c + 1], ys[r], ys[r + 1])
                if cov >= present_thresh:
                    seg_strengths.append(cov)
                else:
                    uf.union(_idx(r, c), _idx(r, c + 1))

        groups: dict[int, list[tuple[int, int]]] = {}
        for r in range(n_rows):
            for c in range(n_cols):
                root = uf.find(_idx(r, c))
                groups.setdefault(root, []).append((r, c))

        # Ignore an empty rectangle with no surviving internal structure.
        if len(groups) < 2:
            continue

        cells: list[TableCell] = []
        warnings: list[str] = []
        supported = True

        for members in groups.values():
            r_min = min(r for r, _ in members)
            r_max = max(r for r, _ in members)
            c_min = min(c for _, c in members)
            c_max = max(c for _, c in members)
            expected = (r_max - r_min + 1) * (c_max - c_min + 1)

            if len(members) != expected:
                supported = False
                warnings.append(
                    f"Irregular non-rectangular merged region spanning rows {r_min}-{r_max}, "
                    f"cols {c_min}-{c_max} ({len(members)}/{expected} grid slots)."
                )
                # Keep non-overlapping atomic grid slots so downstream exporters stay consistent.
                for r, c in sorted(members):
                    cells.append(
                        TableCell(
                            id="",
                            row=r,
                            col=c,
                            row_span=1,
                            col_span=1,
                            box=(ox + xs[c], oy + ys[r], ox + xs[c + 1], oy + ys[r + 1]),
                        )
                    )
            else:
                cells.append(
                    TableCell(
                        id="",
                        row=r_min,
                        col=c_min,
                        row_span=r_max - r_min + 1,
                        col_span=c_max - c_min + 1,
                        box=(ox + xs[c_min], oy + ys[r_min], ox + xs[c_max + 1], oy + ys[r_max + 1]),
                    )
                )

        cells.sort(key=lambda c: (c.row, c.col))
        line_strength = float(np.mean(seg_strengths)) if seg_strengths else outer_cov
        confidence = max(0.0, min(1.0, 0.45 * outer_cov + 0.35 * line_strength + (0.20 if supported else 0.05)))
        table_box: Box = (ox + xs[0], oy + ys[0], ox + xs[-1], oy + ys[-1])
        tables.append(
            Table(
                id="",
                box=table_box,
                rows=n_rows,
                cols=n_cols,
                cells=cells,
                kind="bordered",
                confidence=round(confidence, 4),
                supported=supported,
                warnings=warnings,
            )
        )

    return _reindex_tables([t for t in tables if not _writing_ignores_grid(img, t)])


def _writing_ignores_grid(gray: np.ndarray, table: Table) -> bool:
    """True for squared (graph) paper: the writing runs across the vertical dividers, not between them.

    Counts, over the dividers with ink next to them, how many a stroke crosses. Rows beside a
    horizontal rule are skipped, since the rule itself crosses every divider. On faint paper the
    dividers under the writing go undetected; what is left is a mass of blank squares.
    """
    if len(table.cells) < 12:
        return False
    bg = float(np.percentile(gray, 90))
    tx0, ty0, tx1, ty1 = table.box
    rules = gray[ty0:ty1, tx0:tx1]
    row_median = np.median(rules, axis=1)
    rule_rows = cv2.dilate((row_median < bg - 12.0).astype(np.uint8).reshape(-1, 1), np.ones((7, 1), np.uint8)).ravel() > 0
    if len(table.cells) >= 100:
        aspect = float(np.median([(c.box[2] - c.box[0]) / max(1, c.box[3] - c.box[1]) for c in table.cells]))
        if 0.7 <= aspect <= 1.4:
            blank = 0
            for cell in table.cells:
                ix0, iy0, ix1, iy1 = inset_cell_box(cell.box, gray.shape[1], gray.shape[0])
                blank += float((gray[iy0:iy1, ix0:ix1] < bg - 60.0).mean()) <= 0.002
            if blank >= 0.8 * len(table.cells):
                return True
    used = crossed = 0
    for cell in table.cells:
        x0, y0, x1, y1 = cell.box
        if x1 >= tx1 - 2 or x1 - x0 < 14:  # outer border, or no room beside the divider
            continue
        band = gray[y0:y1, max(0, x1 - 7) : x1 + 8].astype(np.float32)
        if band.shape[1] < 15:
            continue
        # A stroke is darker than the divider it crosses, or, on dark rules, than half the paper.
        dark = band < min(bg - 60.0, bg * 0.62)
        dark[rule_rows[y0 - ty0 : y1 - ty0]] = False
        left, right = dark[:, 1:4].any(axis=1), dark[:, 11:14].any(axis=1)
        if not (left.any() or right.any()):
            continue
        used += 1
        near_right = cv2.dilate(right.astype(np.uint8).reshape(-1, 1), np.ones((5, 1), np.uint8)).ravel() > 0
        crossed += bool((left & near_right).any())
    return used >= 8 and crossed >= 0.5 * used


def _runs(on: np.ndarray) -> list[list[int]]:
    """`[start, end)` of each run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


def _merge_short(bands: list[list[int]], share: float) -> list[list[int]]:
    """Join each band shorter than `share` of the tallest (or 8 px) to its nearest neighbour."""
    bands = [list(b) for b in bands]
    while len(bands) > 1:
        tallest = max(b - a for a, b in bands)
        i = min(range(len(bands)), key=lambda k: bands[k][1] - bands[k][0])
        if bands[i][1] - bands[i][0] >= max(8, share * tallest):
            break
        above = bands[i][0] - bands[i - 1][1] if i > 0 else math.inf
        below = bands[i + 1][0] - bands[i][1] if i + 1 < len(bands) else math.inf
        j = i - 1 if above <= below else i
        bands[j : j + 2] = [[bands[j][0], bands[j + 1][1]]]
    return bands


def cell_text_rows(ink: np.ndarray) -> list[tuple[int, int]]:
    """Split a cell's ink mask into text rows `(y0, y1)`, top to bottom.

    The readers take one line at a time. Rows part at blank paper; a very short piece (an i-dot)
    joins its nearest neighbour. Where the tails of one row touch the next, they part where the ink
    thins out, unless the thin side is only the stems of "d" and "h" or the tails of "p" and "g".
    """
    prof = ink.sum(axis=1).astype(np.float64)
    rows: list[list[int]] = []
    for top, bottom in _merge_short(_runs(prof > 0), 0.3):
        part = prof[top:bottom]
        bands = _runs(part > 0.08 * float(np.percentile(part[part > 0], 90)))
        i = 0
        while i + 1 < len(bands):
            (a0, b0), (a1, b1) = bands[i], bands[i + 1]
            low, high = sorted((float(part[a0:b0].mean()), float(part[a1:b1].mean())))
            if low < 0.4 * high:
                bands[i : i + 2] = [[a0, b1]]
                i = max(0, i - 1)
            else:
                i += 1
        bands = _merge_short(bands, 0.5)
        cuts = [top] + [top + (b[1] + n[0]) // 2 for b, n in zip(bands, bands[1:])] + [bottom]
        rows += [[a, b] for a, b in zip(cuts, cuts[1:])]
    out: list[tuple[int, int]] = []
    for i, (a, b) in enumerate(rows):
        lo = rows[i - 1][1] if i else 0
        hi = rows[i + 1][0] if i + 1 < len(rows) else ink.shape[0]
        out.append((max(lo, a - 2), min(hi, b + 2)))
    return out


def sync_cells_with_lines(page_tables: list[dict], lines: list[dict], final_line_texts: list[str]) -> None:
    """Give each cell whose text comes from whole lines the final (reviewed) text of those lines."""
    by_id = {ln.get("id"): (_as_box(ln.get("box")), txt) for ln, txt in zip(lines, final_line_texts)}
    for tbl in page_tables:
        for cell in tbl.get("cells") or []:
            ids = cell.get("line_ids") or []
            cbox = _as_box(cell.get("box"))
            if not ids or cbox is None or cell.get("manual_edit") or any(i not in by_id for i in ids):
                continue
            boxes = [by_id[i][0] for i in ids]
            # A line wider than the cell (a borderless row) holds other cells' words as well.
            if all(b and b[0] >= cbox[0] and b[1] >= cbox[1] and b[2] <= cbox[2] and b[3] <= cbox[3] for b in boxes):
                cell["text"] = "\n".join(by_id[i][1] for i in ids if by_id[i][1])


def _extract_item_box(item: Any) -> Box | None:
    if isinstance(item, dict):
        box = _as_box(item.get("box"))
        if box is not None:
            return box
        return _quad_to_box(item.get("quad"))
    return _as_box(getattr(item, "box", None))


def _extract_item_text(item: Any) -> str:
    if isinstance(item, dict):
        val = item.get("text")
        return str(val) if val is not None else ""
    val = getattr(item, "text", None)
    return str(val) if val is not None else ""


def _extract_item_conf(item: Any) -> float | None:
    if isinstance(item, dict):
        val = item.get("conf")
    else:
        val = getattr(item, "conf", None)
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _line_attr(line: Any, name: str) -> Any:
    if isinstance(line, dict):
        return line.get(name)
    return getattr(line, name, None)


def _line_sub_boxes(line: Any) -> list[Box]:
    """Return word/segment boxes for a line, or the line box itself if none are available."""
    words = _line_attr(line, "words")
    if words:
        wboxes = [b for b in (_extract_item_box(w) for w in words) if b is not None]
        if wboxes:
            return sorted(wboxes, key=lambda b: (b[0], b[1]))

    segments = _line_attr(line, "segments")
    if segments:
        sboxes = [b for b in (_extract_item_box(s) for s in segments) if b is not None]
        if sboxes:
            return sorted(sboxes, key=lambda b: (b[0], b[1]))

    lbox = _extract_item_box(line)
    return [lbox] if lbox is not None else []


def _split_boxes_into_runs(boxes: list[Box], gap_thresh: float) -> list[Box]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b[0], b[1]))
    runs: list[list[int]] = [[ordered[0][0], ordered[0][1], ordered[0][2], ordered[0][3]]]
    for b in ordered[1:]:
        cur = runs[-1]
        if b[0] - cur[2] >= gap_thresh:
            runs.append([b[0], b[1], b[2], b[3]])
        else:
            cur[0] = min(cur[0], b[0])
            cur[1] = min(cur[1], b[1])
            cur[2] = max(cur[2], b[2])
            cur[3] = max(cur[3], b[3])
    return [(r[0], r[1], r[2], r[3]) for r in runs]


def _group_runs_into_rows(runs: list[Box]) -> list[list[Box]]:
    if not runs:
        return []
    ordered = sorted(runs, key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    rows: list[list[Box]] = []
    row_centers: list[float] = []
    row_heights: list[float] = []

    for r in ordered:
        cy = (r[1] + r[3]) / 2.0
        rh = float(r[3] - r[1])
        placed = False
        if rows:
            prev_cy = row_centers[-1]
            prev_h = row_heights[-1]
            # Check vertical overlap or close centres.
            row_y0 = min(b[1] for b in rows[-1])
            row_y1 = max(b[3] for b in rows[-1])
            overlap = max(0, min(row_y1, r[3]) - max(row_y0, r[1]))
            min_h = max(1.0, min(row_y1 - row_y0, rh))
            if abs(cy - prev_cy) <= 0.5 * max(prev_h, rh) or overlap >= 0.4 * min_h:
                rows[-1].append(r)
                n = len(rows[-1])
                row_centers[-1] = (prev_cy * (n - 1) + cy) / n
                row_heights[-1] = (prev_h * (n - 1) + rh) / n
                placed = True
        if not placed:
            rows.append([r])
            row_centers.append(cy)
            row_heights.append(rh)

    return [sorted(row, key=lambda b: b[0]) for row in rows]


def _build_borderless_candidate(
    cand_rows: list[list[Box]],
    med_h: float,
    page_w: int,
    *,
    gutter_clear_ratio: float = 0.70,
) -> Table | None:
    if len(cand_rows) < 3:
        return None

    all_runs = [b for row in cand_rows for b in row]
    min_x = min(b[0] for b in all_runs)
    max_x = max(b[2] for b in all_runs)
    span = max_x - min_x
    if span <= 4:
        return None

    n_rows = len(cand_rows)
    min_gutter = max(8.0, 0.8 * med_h) if page_w >= 200 else 4.0

    # SC-017-03: Row-voting whitespace-occupancy projection so a wide spanning cell
    # crossing a column gutter never collapses two distinct columns into one.
    bin_w = 2 if span > 1600 else 1
    n_bins = max(1, (span + bin_w - 1) // bin_w)
    row_occ = np.zeros((n_rows, n_bins), dtype=np.uint8)
    for ri, row in enumerate(cand_rows):
        for b in row:
            i0 = max(0, (b[0] - min_x) // bin_w)
            i1 = min(n_bins, (b[2] - min_x + bin_w - 1) // bin_w)
            if i1 > i0:
                row_occ[ri, i0:i1] = 1

    clear_frac = 1.0 - row_occ.mean(axis=0)
    is_clear = clear_frac >= gutter_clear_ratio

    gutters: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(is_clear):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            gx0 = min_x + start * bin_w
            gx1 = min_x + idx * bin_w
            # Skip outer empty margins; only keep interior gutters.
            if start > 0 and idx < n_bins and (gx1 - gx0) >= min_gutter:
                gutters.append((gx0, gx1))
            start = None

    if not gutters:
        return None

    # Derive column boundaries from midpoints of accepted gutters.
    col_bounds: list[tuple[int, int]] = []
    prev_edge = min_x
    for gx0, gx1 in gutters:
        mid = (gx0 + gx1) // 2
        col_bounds.append((prev_edge, mid))
        prev_edge = mid
    col_bounds.append((prev_edge, max_x))

    # Map each run box to the column(s) it covers; keep narrow single-column runs separate
    # from spanning runs that cover >= 30% of two or more adjacent columns.
    raw_col_count = len(col_bounds)
    col_members: list[list[Box]] = [[] for _ in range(raw_col_count)]
    row_assignments: list[list[tuple[int, int, Box]]] = []
    for row in cand_rows:
        r_assign: list[tuple[int, int, Box]] = []
        for b in row:
            covered: list[int] = []
            for ci, (cx0, cx1) in enumerate(col_bounds):
                cw = max(1, cx1 - cx0)
                ov = max(0, min(b[2], cx1) - max(b[0], cx0))
                if ov >= 0.30 * cw:
                    covered.append(ci)
            if not covered:
                cx = (b[0] + b[2]) / 2.0
                best_c = min(range(raw_col_count), key=lambda ci: abs(cx - (col_bounds[ci][0] + col_bounds[ci][1]) / 2.0))
                covered = [best_c]
            c_start, c_end = covered[0], covered[-1]
            r_assign.append((c_start, c_end, b))
            if c_start == c_end:
                col_members[c_start].append(b)
        row_assignments.append(r_assign)

    # Filter out spurious columns with fewer than 2 non-spanning cell hits.
    valid_col_idxs = [ci for ci, mem in enumerate(col_members) if len(mem) >= 2]
    if len(valid_col_idxs) < 2:
        return None
    # Re-index column bounds if any empty margin slice was dropped.
    if len(valid_col_idxs) != raw_col_count:
        remap = {old: new for new, old in enumerate(valid_col_idxs)}
        col_bounds = [col_bounds[ci] for ci in valid_col_idxs]
        col_members = [col_members[ci] for ci in valid_col_idxs]
        new_row_assign: list[list[tuple[int, int, Box]]] = []
        for r_assign in row_assignments:
            nr: list[tuple[int, int, Box]] = []
            for cs, ce, b in r_assign:
                mapped = [remap[c] for c in range(cs, ce + 1) if c in remap]
                if mapped:
                    nr.append((min(mapped), max(mapped), b))
            new_row_assign.append(nr)
        row_assignments = new_row_assign

    n_cols = len(col_bounds)
    if n_cols < 2:
        return None

    col_gutters = [gx1 - gx0 for gx0, gx1 in gutters]
    if not col_gutters or float(np.median(col_gutters)) < min_gutter:
        return None

    # Check column alignment consistency (left, right, or centre aligned).
    align_tol = max(20.0, 2.5 * med_h)
    jitters: list[float] = []
    for members in col_members:
        x0s = np.array([b[0] for b in members], dtype=float)
        x1s = np.array([b[2] for b in members], dtype=float)
        mids = (x0s + x1s) / 2.0
        jitter = min(float(np.std(x0s)), float(np.std(x1s)), float(np.std(mids)))
        jitters.append(jitter)
    if float(np.mean(jitters)) > align_tol:
        return None

    populated = 0
    rows_with_multi_col = 0
    row_y_bounds: list[tuple[int, int]] = []
    for row, r_assign in zip(cand_rows, row_assignments):
        row_y_bounds.append((min(b[1] for b in row), max(b[3] for b in row)))
        cols_hit: set[int] = set()
        for cs, ce, _b in r_assign:
            for ci in range(cs, ce + 1):
                cols_hit.add(ci)
        if len(cols_hit) >= 2:
            rows_with_multi_col += 1
        populated += len(cols_hit)

    if rows_with_multi_col < 3:
        return None
    fill_ratio = populated / float(n_rows * n_cols)
    if fill_ratio < 0.5:
        return None

    table_x0 = min(b[0] for b in all_runs)
    table_x1 = max(b[2] for b in all_runs)
    table_y0 = row_y_bounds[0][0]
    table_y1 = row_y_bounds[-1][1]

    cells: list[TableCell] = []
    for r_idx, r_assign in enumerate(row_assignments):
        ry0, ry1 = row_y_bounds[r_idx]
        # Track spanning boxes explicitly so crossed gutters emit col_span > 1.
        claimed: set[int] = set()
        span_boxes: list[tuple[int, int]] = []
        for cs, ce, _b in sorted(r_assign, key=lambda it: (it[0], -(it[1] - it[0]))):
            if ce > cs and not any(c in claimed for c in range(cs, ce + 1)):
                span_boxes.append((cs, ce))
                for c in range(cs, ce + 1):
                    claimed.add(c)
        for cs, ce in span_boxes:
            cells.append(
                TableCell(
                    id="",
                    row=r_idx,
                    col=cs,
                    row_span=1,
                    col_span=ce - cs + 1,
                    box=(col_bounds[cs][0], ry0, col_bounds[ce][1], ry1),
                )
            )
        for c_idx in range(n_cols):
            if c_idx in claimed:
                continue
            cx0, cx1 = col_bounds[c_idx]
            cells.append(
                TableCell(
                    id="",
                    row=r_idx,
                    col=c_idx,
                    row_span=1,
                    col_span=1,
                    box=(cx0, ry0, cx1, ry1),
                )
            )
    cells.sort(key=lambda c: (c.row, c.col))

    gutter_score = min(1.0, float(np.median(col_gutters)) / max(1.0, 2.0 * min_gutter)) if col_gutters else 0.5
    align_score = max(0.0, 1.0 - float(np.mean(jitters)) / max(1.0, align_tol))
    confidence = max(0.35, min(0.92, 0.40 * fill_ratio + 0.35 * align_score + 0.25 * gutter_score))

    return Table(
        id="",
        box=(table_x0, table_y0, table_x1, table_y1),
        rows=n_rows,
        cols=n_cols,
        cells=cells,
        kind="borderless",
        confidence=round(confidence, 4),
        supported=True,
        warnings=[],
    )


def detect_borderless_tables(lines: list, page_w: int, page_h: int) -> list[Table]:
    """Detect borderless tables (>= 3 rows, >= 2 aligned columns) from line/segment/word boxes."""
    if not lines or page_w <= 0 or page_h <= 0:
        return []

    per_line_boxes = [boxes for boxes in (_line_sub_boxes(line) for line in lines) if boxes]
    if not per_line_boxes:
        return []

    all_heights = [float(b[3] - b[1]) for boxes in per_line_boxes for b in boxes if b[3] > b[1]]
    if not all_heights:
        return []
    med_h = float(np.median(all_heights))

    # Estimate typical intra-cell word gap from small gaps so table-only pages still split properly.
    small_gaps: list[float] = []
    for boxes in per_line_boxes:
        for prev, cur in zip(boxes, boxes[1:]):
            gap = float(cur[0] - prev[2])
            if 0 < gap <= 1.2 * med_h:
                small_gaps.append(gap)

    if small_gaps:
        typical_word_gap = min(float(np.median(small_gaps)), 0.7 * med_h)
    else:
        typical_word_gap = 0.35 * med_h

    gap_thresh = max(2.5 * typical_word_gap, 1.0 * med_h)
    if page_w >= 200:
        gap_thresh = max(gap_thresh, 12.0)

    all_runs: list[Box] = []
    for boxes in per_line_boxes:
        all_runs.extend(_split_boxes_into_runs(boxes, gap_thresh))

    rows = _group_runs_into_rows(all_runs)
    if len(rows) < 3:
        return []

    row_heights = [max(b[3] for b in row) - min(b[1] for b in row) for row in rows]
    med_row_h = float(np.median(row_heights)) if row_heights else med_h
    max_row_gap = max(20.0, 4.0 * med_row_h)

    # Collect maximal contiguous runs of multi-column rows.
    tables: list[Table] = []
    current_group: list[list[Box]] = []
    for row in rows:
        if len(row) >= 2:
            if current_group:
                prev_y1 = max(b[3] for b in current_group[-1])
                cur_y0 = min(b[1] for b in row)
                if cur_y0 - prev_y1 > max_row_gap:
                    cand = _build_borderless_candidate(current_group, med_h, page_w)
                    if cand is not None:
                        tables.append(cand)
                    current_group = [row]
                else:
                    current_group.append(row)
            else:
                current_group = [row]
        else:
            if current_group:
                cand = _build_borderless_candidate(current_group, med_h, page_w)
                if cand is not None:
                    tables.append(cand)
                current_group = []

    if current_group:
        cand = _build_borderless_candidate(current_group, med_h, page_w)
        if cand is not None:
            tables.append(cand)

    return _reindex_tables(tables)


def detect_tables(
    gray: np.ndarray | None,
    lines: list | None = None,
    page_w: int | None = None,
    page_h: int | None = None,
) -> list[Table]:
    """Detect bordered and borderless tables, deduplicating overlaps (preferring bordered)."""
    kept: list[Table] = []
    img = _to_gray(gray)
    if img is not None:
        h, w = img.shape
        if page_h is None:
            page_h = h
        if page_w is None:
            page_w = w
        kept.extend(detect_bordered_tables(img))

    if lines:
        if page_w is None or page_h is None:
            all_boxes = [b for line in lines for b in _line_sub_boxes(line)]
            if all_boxes:
                if page_w is None:
                    page_w = max(b[2] for b in all_boxes)
                if page_h is None:
                    page_h = max(b[3] for b in all_boxes)
        if page_w and page_h:
            for bt in detect_borderless_tables(lines, page_w, page_h):
                if not any(_box_iou(bt.box, existing.box) > 0.3 for existing in kept):
                    kept.append(bt)

    return _reindex_tables(kept)


def _line_atomic_units(line: Any) -> list[tuple[Box, str, float | None, int | None]]:
    """Extract (box, text, conf, line_id) items from a ConsensusLine, Line, or dict via duck typing."""
    lid_raw = _line_attr(line, "id")
    lid = int(lid_raw) if isinstance(lid_raw, int) and not isinstance(lid_raw, bool) else None

    words = _line_attr(line, "words")
    if words:
        units: list[tuple[Box, str, float | None, int | None]] = []
        for w in words:
            wbox = _extract_item_box(w)
            if wbox is not None:
                units.append((wbox, _extract_item_text(w), _extract_item_conf(w), lid))
        if units:
            return units

    segments = _line_attr(line, "segments")
    if segments:
        units = []
        for seg in segments:
            sbox = _extract_item_box(seg)
            if sbox is not None:
                units.append((sbox, _extract_item_text(seg), _extract_item_conf(seg), lid))
        if units:
            return units

    lbox = _extract_item_box(line)
    if lbox is not None:
        return [(lbox, _extract_item_text(line), _extract_item_conf(line), lid)]
    return []


def _format_cell_units(units: list[tuple[Box, str, float | None, int | None]]) -> tuple[str, float | None, list[int]]:
    if not units:
        return "", None, []

    ordered = sorted(units, key=lambda u: ((u[0][1] + u[0][3]) / 2.0, u[0][0]))
    visual_lines: list[list[tuple[Box, str, float | None, int | None]]] = []
    line_centers: list[float] = []
    line_heights: list[float] = []

    for u in ordered:
        b = u[0]
        cy = (b[1] + b[3]) / 2.0
        bh = float(b[3] - b[1])
        if visual_lines and abs(cy - line_centers[-1]) <= 0.5 * max(line_heights[-1], bh):
            visual_lines[-1].append(u)
            n = len(visual_lines[-1])
            line_centers[-1] = (line_centers[-1] * (n - 1) + cy) / n
            line_heights[-1] = (line_heights[-1] * (n - 1) + bh) / n
        else:
            visual_lines.append([u])
            line_centers.append(cy)
            line_heights.append(bh)

    text_lines: list[str] = []
    confs: list[float] = []
    line_ids: list[int] = []
    seen_ids: set[int] = set()

    for vline in visual_lines:
        vline_sorted = sorted(vline, key=lambda u: u[0][0])
        tokens: list[str] = []
        for _, txt, conf, lid in vline_sorted:
            clean = txt.strip()
            if clean:
                tokens.append(clean)
            if conf is not None:
                confs.append(conf)
            if lid is not None and lid not in seen_ids:
                seen_ids.add(lid)
                line_ids.append(lid)
        if tokens:
            text_lines.append(" ".join(tokens))

    merged_text = "\n".join(text_lines)
    mean_conf = (sum(confs) / len(confs)) if confs else None
    return merged_text, mean_conf, line_ids


def associate_lines_to_tables(tables: list[Table], lines: list) -> list[Table]:
    """Return new Table copies populated with text, conf, and line_ids from matching lines/words."""
    new_tables = [_copy_table(t) for t in tables]
    if not new_tables or not lines:
        return new_tables

    all_cells: list[tuple[int, int, TableCell]] = []
    for ti, table in enumerate(new_tables):
        for ci, cell in enumerate(table.cells):
            all_cells.append((ti, ci, cell))

    buckets: dict[tuple[int, int], list[tuple[Box, str, float | None, int | None]]] = {}

    for line in lines:
        for unit in _line_atomic_units(line):
            ubox = unit[0]
            cx = (ubox[0] + ubox[2]) / 2.0
            cy = (ubox[1] + ubox[3]) / 2.0

            # Primary match: cell containing unit centre (smallest area if nested/overlapping).
            contained: list[tuple[int, int, int]] = []
            for ti, ci, cell in all_cells:
                x0, y0, x1, y1 = cell.box
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    area = max(0, x1 - x0) * max(0, y1 - y0)
                    contained.append((area, ti, ci))

            target: tuple[int, int] | None = None
            if contained:
                contained.sort(key=lambda item: item[0])
                target = (contained[0][1], contained[0][2])
            else:
                # Fallback: max IoU overlap >= 0.3.
                best_iou = 0.0
                for ti, ci, cell in all_cells:
                    iou = _box_iou(ubox, cell.box)
                    if iou >= 0.3 and iou > best_iou:
                        best_iou = iou
                        target = (ti, ci)

            if target is not None:
                buckets.setdefault(target, []).append(unit)

    for (ti, ci), units in buckets.items():
        cell = new_tables[ti].cells[ci]
        if cell.manual_edit:
            continue
        text, conf, line_ids = _format_cell_units(units)
        cell.text = text
        cell.conf = conf
        cell.line_ids = line_ids

    return new_tables


def apply_cell_override(table: Table, row: int, col: int, text: str) -> Table:
    """Return a new Table with a manual override applied to the cell covering (row, col)."""
    new_table = _copy_table(table)
    for cell in new_table.cells:
        if cell.row <= row < cell.row + cell.row_span and cell.col <= col < cell.col + cell.col_span:
            old_text = cell.text
            cell.text = text
            cell.manual_edit = True
            cell.correction_history.append({"old": old_text, "new": text, "source": "manual"})
            return new_table
    raise ValueError(f"No cell covering ({row}, {col}) in table {table.id}")


def _build_grid(table: Table) -> list[list[str]]:
    grid = [["" for _ in range(table.cols)] for _ in range(table.rows)]
    for cell in table.cells:
        if 0 <= cell.row < table.rows and 0 <= cell.col < table.cols:
            grid[cell.row][cell.col] = cell.text
    return grid


def table_to_csv(table: Table) -> str:
    """Export table to CSV with proper quoting; merged cell text sits at its top-left slot."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in _build_grid(table):
        writer.writerow(row)
    return buf.getvalue()


def _escape_md_cell(text: str) -> str:
    collapsed = re.sub(r"[\r\n]+", " ", text).strip()
    return collapsed.replace("\\", r"\\").replace("|", r"\|")


def table_to_markdown(table: Table) -> str:
    """Export table to GFM Markdown, escaping pipes and annotating unsupported structures."""
    lines: list[str] = []
    if not table.supported:
        reason = "; ".join(table.warnings) if table.warnings else "irregular table structure"
        safe_reason = reason.replace("-->", "-- >")
        lines.append(f"<!-- unsupported table structure: {safe_reason} -->")

    if table.rows <= 0 or table.cols <= 0:
        return "\n".join(lines)

    grid = _build_grid(table)
    header = [_escape_md_cell(v) for v in grid[0]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * table.cols) + " |")
    for row in grid[1:]:
        escaped = [_escape_md_cell(v) for v in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return "\n".join(lines)


def inset_cell_box(box: Box, page_w: int, page_h: int) -> Box:
    """Inset a bordered table cell box slightly to exclude grid lines before cell-level OCR."""
    x0, y0, x1, y1 = box
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    dx = max(4, min(10, cw // 10))
    dy = max(4, min(10, ch // 12))
    ix0 = x0 + dx
    ix1 = x1 - dx
    iy0 = y0 + dy
    iy1 = y1 - dy
    if ix1 - ix0 < 4:
        ix0, ix1 = x0 + 1, x1 - 1
    if iy1 - iy0 < 4:
        iy0, iy1 = y0 + 1, y1 - 1
    ix0 = max(0, min(max(0, page_w - 1), ix0))
    iy0 = max(0, min(max(0, page_h - 1), iy0))
    ix1 = max(ix0 + 1, min(page_w, ix1)) if page_w > 0 else max(ix0 + 1, ix1)
    iy1 = max(iy0 + 1, min(page_h, iy1)) if page_h > 0 else max(iy0 + 1, iy1)
    return (ix0, iy0, ix1, iy1)


def line_overlaps_table(line_box: Box, table_box: Box, min_frac: float = 0.5) -> bool:
    """True when a line's center lies inside `table_box` or at least `min_frac` of its area overlaps."""
    lx0, ly0, lx1, ly1 = line_box
    tx0, ty0, tx1, ty1 = table_box
    cx = (lx0 + lx1) / 2.0
    cy = (ly0 + ly1) / 2.0
    if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
        return True
    ix0 = max(lx0, tx0)
    iy0 = max(ly0, ty0)
    ix1 = min(lx1, tx1)
    iy1 = min(ly1, ty1)
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return False
    line_area = max(1, max(0, lx1 - lx0) * max(0, ly1 - ly0))
    return (inter / line_area) >= min_frac


def interleave_lines_and_tables(
    lines: list[dict],
    final_line_texts: list[str],
    page_tables: list[dict],
) -> list[dict]:
    """Emit prose lines and valid tables in vertical reading order, suppressing lines inside tables."""
    valid_tables = [
        t for t in (page_tables or [])
        if isinstance(t, dict) and int(t.get("rows") or 0) > 0 and int(t.get("cols") or 0) > 0
    ]
    if not valid_tables:
        blocks: list[dict] = []
        for idx, (ln, txt) in enumerate(zip(lines, final_line_texts)):
            if not txt:
                continue
            box = ln.get("box") or [0, idx, 0, idx]
            blocks.append({"kind": "line", "y0": float(box[1]), "order": idx, "box": box, "text": txt, "line": ln})
        return blocks

    table_line_ids: set[int] = set()
    table_boxes: list[Box] = []
    for tbl in valid_tables:
        tb = _as_box(tbl.get("box"))
        if tb is not None:
            table_boxes.append(tb)
        for cell in tbl.get("cells") or []:
            for lid in cell.get("line_ids") or []:
                if isinstance(lid, int) and not isinstance(lid, bool):
                    table_line_ids.add(lid)

    blocks = []
    for idx, (ln, txt) in enumerate(zip(lines, final_line_texts)):
        if not txt:
            continue
        lid = ln.get("id")
        if isinstance(lid, int) and lid in table_line_ids:
            continue
        lbox = _as_box(ln.get("box"))
        if lbox is not None and any(line_overlaps_table(lbox, tb) for tb in table_boxes):
            continue
        y0 = float(lbox[1]) if lbox is not None else float(idx)
        blocks.append({"kind": "line", "y0": y0, "order": idx, "box": ln.get("box"), "text": txt, "line": ln})

    base_order = len(lines)
    for tidx, tbl in enumerate(valid_tables):
        tb = _as_box(tbl.get("box"))
        y0 = float(tb[1]) if tb is not None else float(base_order + tidx)
        blocks.append({"kind": "table", "y0": y0, "order": base_order + tidx, "table": tbl})

    blocks.sort(key=lambda b: (b["y0"], b["order"]))
    return blocks


def table_to_dict(table: Table) -> dict:
    """Export table to a JSON-serializable dictionary with boxes represented as lists."""
    safe_conf = table.confidence if (isinstance(table.confidence, (int, float)) and not isinstance(table.confidence, bool) and math.isfinite(table.confidence)) else 0.0
    return {
        "id": table.id,
        "box": list(table.box),
        "rows": table.rows,
        "cols": table.cols,
        "kind": table.kind,
        "confidence": float(safe_conf),
        "supported": table.supported,
        "warnings": list(table.warnings),
        "reading_order": table.reading_order,
        "cells": [
            {
                "id": c.id,
                "row": c.row,
                "col": c.col,
                "row_span": c.row_span,
                "col_span": c.col_span,
                "box": list(c.box),
                "text": c.text,
                "conf": c.conf if (c.conf is not None and not isinstance(c.conf, bool) and math.isfinite(c.conf)) else None,
                "line_ids": list(c.line_ids),
                "manual_edit": c.manual_edit,
                "correction_history": copy.deepcopy(c.correction_history),
            }
            for c in table.cells
        ],
    }
