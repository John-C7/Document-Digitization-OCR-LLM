"""Multi-column reading order and hierarchical document structure analysis.

Converts flat detected text lines into columns, spanning headings, footnotes,
marginal notes, and paragraphs with stable page-scoped identifiers, non-mutating
manual reading-order overrides, and JSON-serializable round-trip helpers.
"""
from __future__ import annotations

import copy
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .model import Box, Line

VALID_REGION_TYPES = frozenset({
    "heading",
    "column",
    "paragraph",
    "footnote",
    "marginal",
    "spanning",
    "table",
})


@dataclass
class Paragraph:
    """A contiguous block of lines within a region."""

    id: str
    region_id: str
    box: Box
    line_ids: list[int]
    reading_order: int
    confidence: float | None = None
    source_engine: str | None = None
    correction_history: list[dict] = field(default_factory=list)


@dataclass
class Region:
    """A semantic layout region containing ordered lines and paragraphs."""

    id: str
    parent_id: str | None
    region_type: str
    box: Box
    line_ids: list[int]
    paragraphs: list[Paragraph] = field(default_factory=list)
    reading_order: int = 0
    column_index: int | None = None
    confidence: float | None = None
    source_engine: str | None = None
    correction_history: list[dict] = field(default_factory=list)


@dataclass
class ReadingOrderEntry:
    """One position in a page's region reading order."""

    region_id: str
    index: int


@dataclass
class PageStructure:
    """Complete reading-order and hierarchy description for one page."""

    page_index: int
    width: int
    height: int
    columns: int
    regions: list[Region]
    reading_order: list[ReadingOrderEntry]
    line_order: list[int]
    line_regions: dict[int, str]
    manual_override: bool = False


@dataclass
class _RegionSpec:
    region_type: str
    lines: list[Line]
    column_index: int | None = None


def _normalize_box(box: Box) -> Box | None:
    """Return canonical (x0, y0, x1, y1) with finite integer coords and x0<=x1, y0<=y1, else None."""
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return None
    vals = []
    for v in box:
        if isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        vals.append(int(round(fv)))
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _line_height(ln: Line) -> int:
    b = _normalize_box(ln.box)
    return max(1, b[3] - b[1]) if b is not None else 1


def _line_width(ln: Line) -> int:
    b = _normalize_box(ln.box)
    return max(1, b[2] - b[0]) if b is not None else 1


def _line_cy(ln: Line) -> float:
    return (ln.box[1] + ln.box[3]) / 2.0


def _union_box(lines: list[Line]) -> Box:
    norm = [b for b in (_normalize_box(ln.box) for ln in lines) if b is not None]
    if not norm:
        return (0, 0, 0, 0)
    return (
        min(b[0] for b in norm),
        min(b[1] for b in norm),
        max(b[2] for b in norm),
        max(b[3] for b in norm),
    )


def _sort_top_to_bottom(lines: list[Line]) -> list[Line]:
    return sorted(lines, key=lambda ln: (_line_cy(ln), ln.box[1], ln.box[0], ln.id))


def _copy_line(ln: Line) -> Line:
    box: Box = (ln.box[0], ln.box[1], ln.box[2], ln.box[3])
    crop_box: Box | None = (
        (ln.crop_box[0], ln.crop_box[1], ln.crop_box[2], ln.crop_box[3])
        if ln.crop_box is not None
        else None
    )
    return Line(
        id=ln.id,
        box=box,
        quad=[list(pt) for pt in ln.quad],
        segments=[copy.deepcopy(seg) for seg in ln.segments],
        crop_box=crop_box,
        flags=list(ln.flags),
    )


def _effective_dims(lines: list[Line], page_w: int, page_h: int) -> tuple[int, int]:
    eff_w = page_w if page_w > 0 else max((ln.box[2] for ln in lines), default=0)
    eff_h = page_h if page_h > 0 else max((ln.box[3] for ln in lines), default=0)
    return eff_w, eff_h


def _split_spanning(lines: list[Line], eff_w: int) -> tuple[list[Line], list[Line]]:
    """Split lines into (non_spanning, spanning) using horizontal coverage thresholds."""
    if not lines:
        return [], []
    content_x0 = min(ln.box[0] for ln in lines)
    content_x1 = max(ln.box[2] for ln in lines)
    content_w = max(1, content_x1 - content_x0)
    page_ref = max(eff_w, content_x1)

    non_spanning: list[Line] = []
    spanning: list[Line] = []
    for ln in lines:
        w = _line_width(ln)
        if w >= 0.65 * page_ref or w >= 0.72 * content_w:
            spanning.append(ln)
        else:
            non_spanning.append(ln)
    return non_spanning, spanning


def _x_clusters(lines: list[Line], min_gap: float) -> list[tuple[list[Line], list[float]]]:
    """Partition lines into left-to-right clusters separated by empty x-gutters >= min_gap.

    Uses an O(n log n) interval-merge sweep so huge or floating-point coordinates
    cannot trigger unbounded allocations.
    Returns (clusters, gutter_widths) where len(gutter_widths) == max(0, len(clusters) - 1).
    """
    if not lines:
        return [], []
    intervals: list[tuple[float, float]] = []
    for ln in lines:
        nb = _normalize_box(ln.box)
        if nb is not None:
            x0, _, x1, _ = nb
            intervals.append((float(x0), float(max(x1, x0))))
    if not intervals:
        return [_sort_top_to_bottom(lines)], []
    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    if intervals[-1][1] - intervals[0][0] <= 1:
        return [_sort_top_to_bottom(lines)], []

    # Merge overlapping/touching x-intervals and record interior empty gaps >= min_gap.
    merged: list[tuple[float, float]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    gutters: list[tuple[float, float]] = [
        (merged[i][1], merged[i + 1][0])
        for i in range(len(merged) - 1)
        if (merged[i + 1][0] - merged[i][1]) >= min_gap
    ]

    if not gutters:
        return [_sort_top_to_bottom(lines)], []

    cuts = [(g0 + g1) / 2.0 for g0, g1 in gutters]
    gutter_widths = [float(g1 - g0) for g0, g1 in gutters]
    buckets: list[list[Line]] = [[] for _ in range(len(cuts) + 1)]
    for ln in lines:
        nb = _normalize_box(ln.box)
        cx = (nb[0] + nb[2]) / 2.0 if nb is not None else 0.0
        bucket_idx = 0
        for cut in cuts:
            if cx > cut:
                bucket_idx += 1
            else:
                break
        buckets[bucket_idx].append(ln)

    clusters = [_sort_top_to_bottom(b) for b in buckets if b]
    return clusters, gutter_widths


def _clusters_vertically_overlap(a: list[Line], b: list[Line], med_h: float) -> bool:
    """True when two horizontal line clusters sit side-by-side rather than stacked vertically."""
    if not a or not b:
        return False
    # Direct line-pair vertical overlap (or closely aligned baselines).
    for la in a:
        for lb in b:
            inter = min(la.box[3], lb.box[3]) - max(la.box[1], lb.box[1])
            if inter > 0:
                return True
            if abs(_line_cy(la) - _line_cy(lb)) <= 0.75 * med_h:
                return True

    # Overall cluster vertical-span overlap (handles staggered handwritten columns).
    ay0, ay1 = min(ln.box[1] for ln in a), max(ln.box[3] for ln in a)
    by0, by1 = min(ln.box[1] for ln in b), max(ln.box[3] for ln in b)
    inter = min(ay1, by1) - max(ay0, by0)
    if inter <= 0:
        return False
    min_span = max(1, min(ay1 - ay0, by1 - by0))
    return (inter / min_span) >= 0.25


def _merge_unvalidated_clusters(
    clusters: list[list[Line]],
    eff_w: int,
    med_h: float,
) -> list[list[Line]]:
    """Merge adjacent clusters that do not form genuine side-by-side columns."""
    if len(clusters) <= 1:
        return clusters

    merged: list[list[Line]] = [list(clusters[0])]
    for nxt in clusters[1:]:
        prev = merged[-1]
        if _is_valid_column_pair(prev, nxt, eff_w, med_h):
            merged.append(list(nxt))
        else:
            merged[-1] = _sort_top_to_bottom(prev + nxt)
    return merged


def _is_valid_column_pair(a: list[Line], b: list[Line], eff_w: int, med_h: float) -> bool:
    """Verify two x-separated clusters represent true side-by-side columns."""
    if not _clusters_vertically_overlap(a, b, med_h):
        return False

    # Guard against treating a single narrow side note / date / bullet as a column.
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    if len(small) == 1 and len(large) >= 3:
        small_w = max(_line_width(ln) for ln in small)
        large_w = max(_line_width(ln) for ln in large)
        if small_w < 0.22 * eff_w and small_w < 0.5 * large_w:
            return False

    # Guard against a pair of ultra-tiny specks splitting a page.
    max_wa = max(_line_width(ln) for ln in a)
    max_wb = max(_line_width(ln) for ln in b)
    if min(max_wa, max_wb) < 0.05 * eff_w and min(len(a), len(b)) < 2:
        return False

    return True


def _detect_column_groups(
    lines: list[Line],
    eff_w: int,
    eff_h: int,
) -> tuple[list[list[Line]], list[Line]]:
    """Internal helper returning (column_groups, spanning_lines)."""
    del eff_h  # reserved for future aspect-aware heuristics
    if not lines:
        return [], []
    if len(lines) < 2 or eff_w <= 0:
        return [_sort_top_to_bottom(lines)], []

    med_h = float(statistics.median(_line_height(ln) for ln in lines))
    non_spanning, spanning = _split_spanning(lines, eff_w)

    # If the vast majority of lines are full-width, it is a single-column page
    # with a few short lines (e.g. left heading + right date or short bullets).
    if len(non_spanning) < 2 or (len(non_spanning) < 4 and len(non_spanning) < 0.4 * len(lines)):
        return [_sort_top_to_bottom(lines)], []

    min_gutter_w = max(8.0, 0.015 * eff_w, 0.7 * med_h)
    clusters, _ = _x_clusters(non_spanning, min_gutter_w)
    if len(clusters) <= 1:
        return [_sort_top_to_bottom(lines)], []

    validated = _merge_unvalidated_clusters(clusters, eff_w, med_h)
    if len(validated) <= 1:
        return [_sort_top_to_bottom(lines)], []

    # Guard: if we only ended up with 1 line in each column alongside multiple spanning
    # body lines, those spanning lines are almost certainly the main single-column body.
    if len(spanning) >= 2 and all(len(c) == 1 for c in validated):
        return [_sort_top_to_bottom(lines)], []

    return validated, _sort_top_to_bottom(spanning)


def detect_columns(lines: list[Line], page_w: int, page_h: int) -> list[list[Line]]:
    """Group non-spanning lines into left-to-right columns using vertical whitespace gutters.

    Single-column pages (including short bullet lines, indented text, and ragged-right
    paragraphs) are never falsely split and are returned as a single top-to-bottom group.
    """
    if not lines:
        return []
    eff_lines: list[Line] = []
    for ln in lines:
        nb = _normalize_box(ln.box)
        if nb is None:
            continue
        if nb != tuple(ln.box):
            cp = _copy_line(ln)
            cp.box = nb
            eff_lines.append(cp)
        else:
            eff_lines.append(ln)
    if not eff_lines:
        return []
    lines = eff_lines
    eff_w, eff_h = _effective_dims(lines, page_w, page_h)
    col_groups, _ = _detect_column_groups(lines, eff_w, eff_h)
    return col_groups


def _extract_marginals(
    lines: list[Line],
    eff_w: int,
    med_h: float,
) -> tuple[list[Line], list[list[Line]]]:
    """Separate narrow marginal-note clusters sitting outside the main column span.

    Returns (remaining_lines, marginal_clusters).
    """
    if len(lines) < 3 or eff_w <= 0:
        return lines, []

    content_x0 = min(ln.box[0] for ln in lines)
    content_x1 = max(ln.box[2] for ln in lines)
    content_w = max(1, content_x1 - content_x0)
    # Exclude only truly full-span lines so a wide single-column body sitting
    # beside a narrow marginal note stays in the clustering pass.
    span_thresh = 0.85 * content_w
    non_spanning = [ln for ln in lines if _line_width(ln) < span_thresh]
    spanning = [ln for ln in lines if _line_width(ln) >= span_thresh]
    if len(non_spanning) < 2:
        return lines, []

    margin_gap = max(12.0, 0.02 * eff_w, 0.75 * med_h)
    clusters, _ = _x_clusters(non_spanning, margin_gap)
    if len(clusters) < 2:
        return lines, []

    marginals: list[list[Line]] = []
    remaining_clusters = list(clusters)

    def _is_marginal_candidate(cand: list[Line], rest_lines: list[Line]) -> bool:
        if not cand or len(rest_lines) < 2 or len(cand) >= len(rest_lines):
            return False
        cand_max_w = max(_line_width(ln) for ln in cand)
        if cand_max_w > 0.22 * eff_w:
            return False
        cand_med_w = float(statistics.median(_line_width(ln) for ln in cand))
        rest_med_w = float(statistics.median(_line_width(ln) for ln in rest_lines))
        if rest_med_w <= 0 or cand_med_w > 0.55 * rest_med_w:
            return False
        # Must sit vertically alongside the main body (not floating above as a header
        # or below as a narrow footnote).
        cy0, cy1 = min(ln.box[1] for ln in cand), max(ln.box[3] for ln in cand)
        ry0, ry1 = min(ln.box[1] for ln in rest_lines), max(ln.box[3] for ln in rest_lines)
        return min(cy1, ry1) > max(cy0, ry0)

    # Check extreme left and right clusters iteratively.
    changed = True
    while changed and len(remaining_clusters) >= 2:
        changed = False
        # Check right edge first.
        rest_right = [ln for c in remaining_clusters[:-1] for ln in c]
        if _is_marginal_candidate(remaining_clusters[-1], rest_right):
            marginals.append(remaining_clusters.pop())
            changed = True
            continue
        # Check left edge.
        rest_left = [ln for c in remaining_clusters[1:] for ln in c]
        if _is_marginal_candidate(remaining_clusters[0], rest_left):
            marginals.append(remaining_clusters.pop(0))
            changed = True

    if not marginals:
        return lines, []

    marginals.sort(key=lambda c: (min(ln.box[1] for ln in c), min(ln.box[0] for ln in c)))
    remaining = _sort_top_to_bottom(
        [ln for c in remaining_clusters for ln in c] + spanning
    )
    return remaining, marginals


def _group_row_bands(lines: list[Line]) -> list[list[Line]]:
    """Group lines with overlapping vertical ranges into top-to-bottom horizontal bands."""
    ordered = _sort_top_to_bottom(lines)
    bands: list[list[Line]] = []
    for ln in ordered:
        if not bands:
            bands.append([ln])
            continue
        band_y1 = max(b.box[3] for b in bands[-1])
        band_y0 = min(b.box[1] for b in bands[-1])
        inter = min(ln.box[3], band_y1) - max(ln.box[1], band_y0)
        if inter > 0:
            bands[-1].append(ln)
        else:
            bands.append([ln])
    return bands


def _extract_footnotes(
    lines: list[Line],
    eff_h: int,
) -> tuple[list[Line], list[Line]]:
    """Separate bottom footnote lines clearly detached below the main body.

    Returns (body_lines, footnote_lines).
    """
    if len(lines) < 3:
        return lines, []

    bands = _group_row_bands(lines)
    if len(bands) < 2:
        return lines, []

    body_med_h = float(statistics.median(_line_height(ln) for ln in lines))
    content_y0 = min(ln.box[1] for ln in lines)
    content_y1 = max(ln.box[3] for ln in lines)
    content_h = max(1, content_y1 - content_y0)

    band_gaps: list[float] = []
    for prev_b, curr_b in zip(bands, bands[1:]):
        gap = min(ln.box[1] for ln in curr_b) - max(ln.box[3] for ln in prev_b)
        if gap > 0:
            band_gaps.append(float(gap))
    med_band_gap = float(statistics.median(band_gaps)) if band_gaps else 0.5 * body_med_h

    # Search from the bottom upward for the first clear footnote boundary.
    split_idx: int | None = None
    for idx in range(len(bands) - 1, 0, -1):
        lower_lines = [ln for b in bands[idx:] for ln in b]
        upper_lines = [ln for b in bands[:idx] for ln in b]
        if not upper_lines:
            break

        prev_y1 = max(ln.box[3] for ln in bands[idx - 1])
        curr_y0 = min(ln.box[1] for ln in bands[idx])
        gap_above = float(curr_y0 - prev_y1)
        if gap_above <= 0:
            continue

        lower_med_h = float(statistics.median(_line_height(ln) for ln in lower_lines))
        is_smaller = lower_med_h <= 0.85 * body_med_h

        # Safety cap: footnotes should not eat most of the page unless clearly smaller text.
        if len(lower_lines) > 0.4 * len(lines) and not is_smaller:
            break

        in_lower_half = curr_y0 >= content_y0 + 0.5 * content_h
        in_bottom_area = curr_y0 >= content_y0 + 0.6 * content_h and (
            eff_h <= 0 or curr_y0 >= 0.55 * eff_h
        )

        # Case A: smaller-height text separated below main content.
        smaller_sep = (
            is_smaller
            and in_lower_half
            and gap_above >= max(1.1 * med_band_gap, 0.7 * body_med_h)
        )
        # Case B: strongly separated bottom band even at similar height.
        large_sep = (
            in_bottom_area
            and gap_above >= max(2.8 * med_band_gap, 2.2 * body_med_h)
        )
        if smaller_sep or large_sep:
            split_idx = idx
            break

    if split_idx is None:
        return lines, []

    body_lines = _sort_top_to_bottom([ln for b in bands[:split_idx] for ln in b])
    footnote_lines = _sort_top_to_bottom([ln for b in bands[split_idx:] for ln in b])
    return body_lines, footnote_lines


def _group_paragraphs(
    lines: list[Line],
    region_id: str,
    *,
    ref_line_gap: float | None = None,
) -> list[Paragraph]:
    """Group ordered lines within a region into Paragraphs by vertical gap and indentation."""
    if not lines:
        return []
    ordered = _sort_top_to_bottom(lines)
    if len(ordered) == 1:
        ln = ordered[0]
        return [
            Paragraph(
                id=f"{region_id}_p0",
                region_id=region_id,
                box=_union_box([ln]),
                line_ids=[ln.id],
                reading_order=0,
            )
        ]

    heights = [_line_height(ln) for ln in ordered]
    med_h = float(statistics.median(heights))
    gaps = [curr.box[1] - prev.box[3] for prev, curr in zip(ordered, ordered[1:])]
    pos_gaps = [float(g) for g in gaps if g > 0]

    if len(pos_gaps) >= 2:
        med_gap = float(statistics.median(pos_gaps))
        gap_thresh = max(1.4 * med_gap, 0.7 * med_h)
    elif ref_line_gap is not None and ref_line_gap > 0:
        gap_thresh = max(1.4 * ref_line_gap, 0.7 * med_h)
    else:
        gap_thresh = 0.7 * med_h

    sorted_x0 = sorted(float(ln.box[0]) for ln in ordered)
    base_left = sorted_x0[max(0, int(len(sorted_x0) * 0.2))]
    indent_thresh = max(12.0, 0.8 * med_h)

    groups: list[list[Line]] = [[ordered[0]]]
    for prev, curr, gap in zip(ordered, ordered[1:], gaps):
        is_gap_break = gap > gap_thresh
        curr_indented = (curr.box[0] - base_left) >= indent_thresh
        prev_indented = (prev.box[0] - base_left) >= indent_thresh
        is_indent_break = curr_indented and not prev_indented

        if is_gap_break or is_indent_break:
            groups.append([curr])
        else:
            groups[-1].append(curr)

    return [
        Paragraph(
            id=f"{region_id}_p{j}",
            region_id=region_id,
            box=_union_box(group),
            line_ids=[ln.id for ln in group],
            reading_order=j,
        )
        for j, group in enumerate(groups)
    ]


def _classify_spanning_group(group: list[Line], col_med_h: float, *, position: str) -> str:
    if position == "top":
        group_med_h = float(statistics.median(_line_height(ln) for ln in group))
        return "heading" if group_med_h >= 0.95 * col_med_h else "spanning"
    return "spanning"


def _split_consecutive_by_gap(lines: list[Line], med_h: float) -> list[list[Line]]:
    """Split top/bottom spanning lines into separate regions when widely separated."""
    if not lines:
        return []
    ordered = _sort_top_to_bottom(lines)
    groups: list[list[Line]] = [[ordered[0]]]
    for prev, curr in zip(ordered, ordered[1:]):
        if (curr.box[1] - prev.box[3]) > 1.2 * med_h:
            groups.append([curr])
        else:
            groups[-1].append(curr)
    return groups


def _build_body_region_specs(
    body_lines: list[Line],
    eff_w: int,
    eff_h: int,
) -> tuple[int, list[_RegionSpec]]:
    """Classify body lines into spanning headings, columns, and mid/bottom spanning regions."""
    if not body_lines:
        return 0, []

    col_groups, spanning = _detect_column_groups(body_lines, eff_w, eff_h)

    if len(col_groups) <= 1:
        # Single-column document: preserve exact top-to-bottom line order.
        ordered = _sort_top_to_bottom(body_lines)
        specs: list[_RegionSpec] = []
        if len(ordered) >= 2:
            heights = [_line_height(ln) for ln in ordered]
            med_h = float(statistics.median(heights))
            # Promote a clearly taller top title line(s) to a heading region while
            # keeping the exact top-to-bottom sequence intact.
            heading_end = 0
            for ln in ordered:
                if _line_height(ln) >= 1.35 * med_h:
                    heading_end += 1
                else:
                    break
            if 0 < heading_end < len(ordered):
                specs.append(_RegionSpec(region_type="heading", lines=ordered[:heading_end]))
                specs.append(_RegionSpec(region_type="column", lines=ordered[heading_end:], column_index=0))
                return 1, specs
        specs.append(_RegionSpec(region_type="column", lines=ordered, column_index=0))
        return 1, specs

    # Multi-column layout.
    num_cols = len(col_groups)
    all_col_lines = [ln for c in col_groups for ln in c]
    col_med_h = float(statistics.median(_line_height(ln) for ln in all_col_lines))
    cols_y0 = min(ln.box[1] for ln in all_col_lines)
    cols_y1 = max(ln.box[3] for ln in all_col_lines)

    top_span: list[Line] = []
    mid_span: list[Line] = []
    bottom_span: list[Line] = []
    for ln in spanning:
        cy = _line_cy(ln)
        if cy < cols_y0 or ln.box[3] <= cols_y0 + 0.25 * col_med_h:
            top_span.append(ln)
        elif cy > cols_y1 or ln.box[1] >= cols_y1 - 0.25 * col_med_h:
            bottom_span.append(ln)
        else:
            mid_span.append(ln)

    specs = []
    for grp in _split_consecutive_by_gap(top_span, col_med_h):
        specs.append(_RegionSpec(
            region_type=_classify_spanning_group(grp, col_med_h, position="top"),
            lines=grp,
        ))

    if mid_span:
        # Handle mid-page spanning dividers by partitioning strictly by divider center
        # so every column line is emitted exactly once even if dividers overlap.
        mid_ordered = _sort_top_to_bottom(mid_span)
        emitted_ids: set[int] = set()
        for divider in mid_ordered:
            cut_y = _line_cy(divider)
            upper_cols = [
                [ln for ln in col if ln.id not in emitted_ids and _line_cy(ln) < cut_y]
                for col in col_groups
            ]
            for c_idx, u_lines in enumerate(upper_cols):
                if u_lines:
                    for ln in u_lines:
                        emitted_ids.add(ln.id)
                    specs.append(_RegionSpec(
                        region_type="column",
                        lines=_sort_top_to_bottom(u_lines),
                        column_index=c_idx,
                    ))
            specs.append(_RegionSpec(region_type="spanning", lines=[divider]))
        lower_cols = [
            [ln for ln in col if ln.id not in emitted_ids]
            for col in col_groups
        ]
        for c_idx, l_lines in enumerate(lower_cols):
            if l_lines:
                for ln in l_lines:
                    emitted_ids.add(ln.id)
                specs.append(_RegionSpec(
                    region_type="column",
                    lines=_sort_top_to_bottom(l_lines),
                    column_index=c_idx,
                ))
    else:
        for c_idx, col in enumerate(col_groups):
            specs.append(_RegionSpec(
                region_type="column",
                lines=_sort_top_to_bottom(col),
                column_index=c_idx,
            ))

    for grp in _split_consecutive_by_gap(bottom_span, col_med_h):
        specs.append(_RegionSpec(region_type="spanning", lines=grp))

    return num_cols, specs


def analyze_page_structure(
    lines: list[Line],
    page_w: int,
    page_h: int,
    *,
    page_index: int = 0,
) -> PageStructure:
    """Analyze a page's detected lines into hierarchical regions, paragraphs, and reading order."""
    if not lines:
        return PageStructure(
            page_index=page_index,
            width=page_w,
            height=page_h,
            columns=0,
            regions=[],
            reading_order=[],
            line_order=[],
            line_regions={},
            manual_override=False,
        )

    eff_lines: list[Line] = []
    for ln in lines:
        nb = _normalize_box(ln.box)
        if nb is None:
            continue
        if nb != tuple(ln.box):
            cp = _copy_line(ln)
            cp.box = nb
            eff_lines.append(cp)
        else:
            eff_lines.append(ln)
    if not eff_lines:
        return PageStructure(
            page_index=page_index,
            width=page_w,
            height=page_h,
            columns=0,
            regions=[],
            reading_order=[],
            line_order=[],
            line_regions={},
            manual_override=False,
        )
    lines = eff_lines
    eff_w, eff_h = _effective_dims(lines, page_w, page_h)
    med_h = float(statistics.median(_line_height(ln) for ln in lines))

    # 1. Separate narrow marginal notes sitting outside the main column span.
    remaining, marginal_clusters = _extract_marginals(lines, eff_w, med_h)

    # 2. Separate bottom footnotes clearly detached below the main body.
    body_lines, footnote_lines = _extract_footnotes(remaining, eff_h)

    # 3. Detect columns and spanning headings/dividers within the body.
    num_cols, specs = _build_body_region_specs(body_lines, eff_w, eff_h)

    # 4. Append bottom footnotes, then marginal notes last for consistent reading order.
    if footnote_lines:
        specs.append(_RegionSpec(region_type="footnote", lines=footnote_lines))
    for m_cluster in marginal_clusters:
        specs.append(_RegionSpec(region_type="marginal", lines=m_cluster))

    # Estimate a page-level intra-region line gap for 2-line regions.
    all_col_gaps: list[float] = []
    for spec in specs:
        if spec.region_type == "column" and len(spec.lines) >= 2:
            for prev, curr in zip(spec.lines, spec.lines[1:]):
                g = curr.box[1] - prev.box[3]
                if g > 0:
                    all_col_gaps.append(float(g))
    ref_line_gap = float(statistics.median(all_col_gaps)) if all_col_gaps else None

    # 5. Materialize Regions, Paragraphs, stable IDs, and index maps.
    regions: list[Region] = []
    reading_order: list[ReadingOrderEntry] = []
    line_order: list[int] = []
    line_regions: dict[int, str] = {}

    for i, spec in enumerate(specs):
        region_id = f"p{page_index}_r{i}"
        ordered_lines = _sort_top_to_bottom(spec.lines)
        line_ids = [ln.id for ln in ordered_lines]
        paragraphs = _group_paragraphs(ordered_lines, region_id, ref_line_gap=ref_line_gap)
        region = Region(
            id=region_id,
            parent_id=None,
            region_type=spec.region_type,
            box=_union_box(ordered_lines),
            line_ids=line_ids,
            paragraphs=paragraphs,
            reading_order=i,
            column_index=spec.column_index,
        )
        regions.append(region)
        reading_order.append(ReadingOrderEntry(region_id=region_id, index=i))
        line_order.extend(line_ids)
        for lid in line_ids:
            line_regions[lid] = region_id

    return PageStructure(
        page_index=page_index,
        width=page_w,
        height=page_h,
        columns=num_cols,
        regions=regions,
        reading_order=reading_order,
        line_order=line_order,
        line_regions=line_regions,
        manual_override=False,
    )


def order_lines(
    lines: list[Line],
    page_w: int,
    page_h: int,
    *,
    page_index: int = 0,
) -> tuple[list[Line], PageStructure]:
    """Return new copied Line objects sorted into reading order alongside their PageStructure."""
    structure = analyze_page_structure(lines, page_w, page_h, page_index=page_index)
    by_id = {ln.id: ln for ln in lines}
    ordered = [_copy_line(by_id[lid]) for lid in structure.line_order]
    return ordered, structure


def _clone_paragraph(p: Paragraph) -> Paragraph:
    return Paragraph(
        id=p.id,
        region_id=p.region_id,
        box=(p.box[0], p.box[1], p.box[2], p.box[3]),
        line_ids=list(p.line_ids),
        reading_order=p.reading_order,
        confidence=p.confidence,
        source_engine=p.source_engine,
        correction_history=copy.deepcopy(p.correction_history),
    )


def _clone_region(r: Region) -> Region:
    return Region(
        id=r.id,
        parent_id=r.parent_id,
        region_type=r.region_type,
        box=(r.box[0], r.box[1], r.box[2], r.box[3]),
        line_ids=list(r.line_ids),
        paragraphs=[_clone_paragraph(p) for p in r.paragraphs],
        reading_order=r.reading_order,
        column_index=r.column_index,
        confidence=r.confidence,
        source_engine=r.source_engine,
        correction_history=copy.deepcopy(r.correction_history),
    )


def apply_reading_order_override(
    structure: PageStructure,
    ordered_region_ids: list[str],
) -> PageStructure:
    """Return a new PageStructure with regions reordered per ordered_region_ids.

    Does not mutate `structure`. Raises ValueError if `ordered_region_ids` contains
    duplicates, unknown IDs, or omits any existing region ID.
    """
    existing_by_id = {r.id: r for r in structure.regions}
    seen: set[str] = set()
    duplicates: list[str] = []
    unknown: list[str] = []
    for rid in ordered_region_ids:
        if rid in seen:
            duplicates.append(rid)
        seen.add(rid)
        if rid not in existing_by_id:
            unknown.append(rid)

    if duplicates:
        raise ValueError(f"Duplicate region IDs in reading order override: {duplicates}")
    if unknown:
        raise ValueError(f"Unknown region IDs in reading order override: {unknown}")
    missing = [r.id for r in structure.regions if r.id not in seen]
    if missing:
        raise ValueError(f"Missing region IDs in reading order override: {missing}")

    old_index_by_id = {entry.region_id: entry.index for entry in structure.reading_order}
    timestamp = datetime.now(timezone.utc).isoformat()

    new_regions: list[Region] = []
    new_reading_order: list[ReadingOrderEntry] = []
    new_line_order: list[int] = []

    for new_idx, rid in enumerate(ordered_region_ids):
        region = _clone_region(existing_by_id[rid])
        old_idx = old_index_by_id.get(rid, region.reading_order)
        region.reading_order = new_idx
        if new_idx != old_idx:
            region.correction_history.append({
                "action": "reading_order_override",
                "from_index": old_idx,
                "to_index": new_idx,
                "timestamp": timestamp,
            })
        new_regions.append(region)
        new_reading_order.append(ReadingOrderEntry(region_id=rid, index=new_idx))
        new_line_order.extend(region.line_ids)

    return PageStructure(
        page_index=structure.page_index,
        width=structure.width,
        height=structure.height,
        columns=structure.columns,
        regions=new_regions,
        reading_order=new_reading_order,
        line_order=new_line_order,
        line_regions=dict(structure.line_regions),
        manual_override=True,
    )


def _finite_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    fv = float(val)  # type: ignore[arg-type]
    return fv if math.isfinite(fv) else None


def _to_box(raw: object) -> Box:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"Expected 4-element box, got {raw!r}")
    vals: list[int] = []
    for v in raw:
        if isinstance(v, bool):
            raise ValueError(f"Invalid boolean coordinate in box: {raw!r}")
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid coordinate in box: {raw!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite coordinate in box: {raw!r}")
        vals.append(int(round(fv)))
    x0, y0, x1, y1 = vals
    if x1 < x0 or y1 < y0:
        raise ValueError(f"Inverted box coordinates: {raw!r}")
    return (x0, y0, x1, y1)


def structure_to_dict(structure: PageStructure) -> dict:
    """Serialize a PageStructure to a JSON-compatible dictionary."""
    return {
        "page_index": int(structure.page_index),
        "width": int(structure.width),
        "height": int(structure.height),
        "columns": int(structure.columns),
        "manual_override": bool(structure.manual_override),
        "regions": [
            {
                "id": r.id,
                "parent_id": r.parent_id,
                "region_type": r.region_type,
                "box": [int(v) for v in r.box],
                "line_ids": [int(lid) for lid in r.line_ids],
                "reading_order": int(r.reading_order),
                "column_index": int(r.column_index) if r.column_index is not None else None,
                "confidence": _finite_float(r.confidence),
                "source_engine": r.source_engine,
                "correction_history": copy.deepcopy(r.correction_history),
                "paragraphs": [
                    {
                        "id": p.id,
                        "region_id": p.region_id,
                        "box": [int(v) for v in p.box],
                        "line_ids": [int(lid) for lid in p.line_ids],
                        "reading_order": int(p.reading_order),
                        "confidence": _finite_float(p.confidence),
                        "source_engine": p.source_engine,
                        "correction_history": copy.deepcopy(p.correction_history),
                    }
                    for p in r.paragraphs
                ],
            }
            for r in structure.regions
        ],
        "reading_order": [
            {"region_id": entry.region_id, "index": int(entry.index)}
            for entry in structure.reading_order
        ],
        "line_order": [int(lid) for lid in structure.line_order],
        "line_regions": {str(lid): rid for lid, rid in structure.line_regions.items()},
    }


def structure_from_dict(data: dict) -> PageStructure:
    """Deserialize a PageStructure produced by structure_to_dict()."""
    regions: list[Region] = []
    for raw_r in data.get("regions", []):
        region_type = str(raw_r["region_type"])
        if region_type not in VALID_REGION_TYPES:
            raise ValueError(f"Invalid region_type: {region_type!r}")
        paragraphs = [
            Paragraph(
                id=str(raw_p["id"]),
                region_id=str(raw_p["region_id"]),
                box=_to_box(raw_p["box"]),
                line_ids=[int(lid) for lid in raw_p.get("line_ids", [])],
                reading_order=int(raw_p["reading_order"]),
                confidence=float(raw_p["confidence"]) if raw_p.get("confidence") is not None else None,
                source_engine=raw_p.get("source_engine"),
                correction_history=copy.deepcopy(raw_p.get("correction_history", [])),
            )
            for raw_p in raw_r.get("paragraphs", [])
        ]
        regions.append(
            Region(
                id=str(raw_r["id"]),
                parent_id=raw_r.get("parent_id"),
                region_type=region_type,
                box=_to_box(raw_r["box"]),
                line_ids=[int(lid) for lid in raw_r.get("line_ids", [])],
                paragraphs=paragraphs,
                reading_order=int(raw_r.get("reading_order", 0)),
                column_index=int(raw_r["column_index"]) if raw_r.get("column_index") is not None else None,
                confidence=float(raw_r["confidence"]) if raw_r.get("confidence") is not None else None,
                source_engine=raw_r.get("source_engine"),
                correction_history=copy.deepcopy(raw_r.get("correction_history", [])),
            )
        )

    reading_order = [
        ReadingOrderEntry(region_id=str(entry["region_id"]), index=int(entry["index"]))
        for entry in data.get("reading_order", [])
    ]
    return PageStructure(
        page_index=int(data["page_index"]),
        width=int(data["width"]),
        height=int(data["height"]),
        columns=int(data["columns"]),
        regions=regions,
        reading_order=reading_order,
        line_order=[int(lid) for lid in data.get("line_order", [])],
        line_regions={int(k): str(v) for k, v in data.get("line_regions", {}).items()},
        manual_override=bool(data.get("manual_override", False)),
    )
