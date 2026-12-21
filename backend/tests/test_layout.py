import cv2
import numpy as np
import pytest

from docdigitize.imaging import Prepared
from docdigitize.layout import (
    ProjectionFallbackDetector,
    apply_manual_line_overrides,
    group_lines,
    quad_angle_deg,
    quad_box,
    safe_crop_box,
    validate_lines,
)
from docdigitize.model import Line


def seg(x0, y0, x1, y1, text=""):
    return {"box": (x0, y0, x1, y1), "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": text,
            "score": 0.9, "words": []}


def make_line(line_id: int, x0: int, y0: int, x1: int, y1: int, quad=None) -> Line:
    if quad is None:
        quad = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
    return Line(id=line_id, box=(x0, y0, x1, y1), quad=quad, segments=[seg(x0, y0, x1, y1)])


def make_prep(gray: np.ndarray, binary: np.ndarray | None = None) -> Prepared:
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if binary is None:
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return Prepared(original=color, color=color, gray=gray, normalized=gray, enhanced=gray, binary=binary)


def test_SC_001_02_side_by_side_pieces_on_one_baseline_become_one_line():
    lines = group_lines([seg(400, 105, 900, 160, "emerger from the"), seg(0, 100, 380, 158, "to the next red-eyed"),
                         seg(0, 10, 800, 70, "The doorman turned")])
    assert [[s["text"] for s in line.segments] for line in lines] == [
        ["The doorman turned"], ["to the next red-eyed", "emerger from the"]]
    assert lines[1].box == (0, 100, 900, 160)


def test_SC_001_02_a_wide_gap_is_a_column_break():
    lines = group_lines([seg(0, 0, 200, 40, "left"), seg(1000, 0, 1200, 40, "right")])
    assert len(lines) == 2


def test_SC_001_02_reading_order_is_top_to_bottom():
    lines = group_lines([seg(0, 300, 100, 340, "c"), seg(0, 0, 100, 40, "a"), seg(0, 150, 100, 190, "b")])
    assert [line.segments[0]["text"] for line in lines] == ["a", "b", "c"]
    assert [line.id for line in lines] == [0, 1, 2]


def test_group_lines_empty_returns_empty():
    assert group_lines([]) == []


def test_group_lines_does_not_merge_closely_spaced_overlapping_ascenders():
    # Two 60px-tall handwritten lines whose boxes overlap by 34px (56.7%),
    # but whose inner core bands barely touch (core overlap = 13.3%).
    top = seg(0, 0, 200, 60, "line one")
    bottom = seg(210, 26, 410, 86, "line two")
    lines = group_lines([top, bottom])
    assert len(lines) == 2
    assert [ln.segments[0]["text"] for ln in lines] == ["line one", "line two"]


def test_group_lines_center_shift_guard_prevents_merge():
    # High bbox overlap (90% of smaller height), but centers differ by 24px > 0.55 * 40px = 22px
    # and core overlap is only 30%.
    tall = seg(0, 0, 200, 80, "upper")
    shifted = seg(210, 44, 410, 84, "lower")
    lines = group_lines([tall, shifted])
    assert len(lines) == 2


def test_group_lines_height_ratio_guard():
    # Extreme height ratio (100 / 30 = 3.33x) and off-center (core overlap = 0.50 < 0.70): no merge.
    merged_box = seg(0, 0, 200, 100, "double")
    off_center = seg(210, 10, 350, 40, "single")
    assert len(group_lines([merged_box, off_center])) == 2

    # Tiny punctuation/word centered on the same baseline (core overlap = 1.0 >= 0.70): merges.
    normal = seg(0, 100, 200, 145, "hello")
    tiny = seg(210, 115, 240, 130, "-")
    lines = group_lines([normal, tiny])
    assert len(lines) == 1
    assert [s["text"] for s in lines[0].segments] == ["hello", "-"]

    # Baseline-aligned period and short x-height word stay on the same line.
    word_box = seg(10, 100, 100, 145, "help")
    period = seg(105, 135, 113, 145, ".")
    assert len(group_lines([word_box, period])) == 1
    short_word = seg(105, 125, 125, 145, "we")
    assert len(group_lines([word_box, short_word])) == 1


def test_group_lines_preserves_coords_and_quad_box_encloses_floats():
    fquad = np.array([[10.2, 20.4], [110.8, 20.4], [110.8, 50.7], [10.2, 50.7]], dtype=np.float32)
    assert quad_box(fquad) == (10, 20, 111, 51)
    s1 = {"box": (10, 20, 110, 50), "quad": fquad.tolist(), "text": "alpha", "score": 0.9, "words": []}
    s2 = seg(120, 22, 220, 52, "beta")
    lines = group_lines([s2, s1])
    assert len(lines) == 1
    assert lines[0].box == (10, 20, 220, 52)
    assert len(lines[0].quad) == 4
    assert [s["text"] for s in lines[0].segments] == ["alpha", "beta"]


def test_projection_fallback_blank_and_sparse_noise():
    det = ProjectionFallbackDetector()
    blank = np.full((300, 500), 255, dtype=np.uint8)
    assert det.detect(make_prep(blank)) == []

    # Tiny 2x2 dust speck on white background
    speck = blank.copy()
    speck[100:102, 200:202] = 0
    assert det.detect(make_prep(speck)) == []


def test_projection_fallback_multiline_and_valley_split():
    det = ProjectionFallbackDetector()
    img = np.full((260, 400), 255, dtype=np.uint8)
    # Two closely spaced thick horizontal text bands bridged by thin vertical ascenders/descenders.
    img[30:52, 40:340] = 0
    img[60:82, 40:340] = 0
    img[52:60, 100:103] = 0  # thin bridge mimicking overlapping ascender/descender
    img[52:60, 220:223] = 0
    # A third line well separated below.
    img[150:176, 50:320] = 0
    # A small line and a tall line (conservative handling).
    img[200:210, 60:200] = 0
    img[220:250, 60:300] = 0

    lines = det.detect(make_prep(img))
    assert len(lines) == 5
    # Top-to-bottom order and valid empty-text segments.
    centers = [(ln.box[1] + ln.box[3]) / 2 for ln in lines]
    assert centers == sorted(centers)
    for ln in lines:
        assert ln.box[2] > ln.box[0] and ln.box[3] > ln.box[1]
        assert len(ln.quad) == 4
        assert all(s["text"] == "" for s in ln.segments)
    # Valley split separated the first two bands cleanly.
    assert lines[0].box[3] <= 60
    assert lines[1].box[1] >= 52


def test_projection_fallback_use_binary_and_two_columns():
    det = ProjectionFallbackDetector(use_binary=True)
    binary = np.full((120, 800), 255, dtype=np.uint8)
    binary[30:50, 20:140] = 0
    binary[30:50, 620:760] = 0  # gap = 480 > 4 * 20 = 80
    lines = det.detect(make_prep(np.full((120, 800), 255, dtype=np.uint8), binary=binary))
    assert len(lines) == 2
    assert lines[0].box[0] < 100
    assert lines[1].box[0] > 600


def test_quad_angle_deg_invariance():
    axis = [[0, 10], [200, 10], [200, 50], [0, 50]]
    assert quad_angle_deg(axis) == pytest.approx(0.0, abs=1e-6)
    # Permuted vertex ordering (as cv2.boxPoints can emit)
    permuted = [[0, 50], [0, 10], [200, 10], [200, 50]]
    assert quad_angle_deg(permuted) == pytest.approx(0.0, abs=1e-6)

    # Tilted +10 degrees
    dy = 200 * np.tan(np.deg2rad(10.0))
    tilted = [[0, 0], [200, dy], [200, dy + 30], [0, 30]]
    assert quad_angle_deg(tilted) == pytest.approx(10.0, abs=0.1)
    # Reversed order gives the exact same signed angle
    assert quad_angle_deg(list(reversed(tilted))) == pytest.approx(10.0, abs=0.1)

    # Vertical 90-degree quad
    vertical = [[10, 0], [40, 0], [40, 200], [10, 200]]
    assert abs(quad_angle_deg(vertical)) == pytest.approx(90.0, abs=1e-6)


def test_validate_lines_empty():
    rep = validate_lines([], 500, 700)
    assert rep.line_count == 0
    assert rep.issues == []
    assert rep.median_height == 0.0
    assert rep.median_gap == 0.0
    assert rep.flagged_line_ids == []
    assert rep.suspicious_merged_count == 0
    assert rep.suspicious_missing_count == 0
    assert rep.boundary_touch_count == 0
    assert rep.rotated_count == 0


def test_validate_lines_merged_by_height_and_bimodal_ink():
    # Height-based merged detection (line 2 is 80px vs median 30px -> 2.67x > 2.2x)
    lines = [
        make_line(0, 20, 20, 300, 50),
        make_line(1, 20, 70, 300, 100),
        make_line(2, 20, 120, 300, 200),
    ]
    rep = validate_lines(lines, 400, 300)
    merged = [i for i in rep.issues if i.kind == "merged_line"]
    assert len(merged) == 1
    assert merged[0].line_id == 2
    assert rep.suspicious_merged_count == 1
    extreme = [i for i in rep.issues if i.kind == "extreme_height"]
    assert len(extreme) == 1
    assert extreme[0].line_id == 2
    assert extreme[0].severity == "info"

    # Bimodal ink projection inside a single box (even with only 1 line on the page)
    gray = np.full((120, 300), 255, dtype=np.uint8)
    gray[20:40, 30:270] = 0
    gray[60:80, 30:270] = 0
    rep_bi = validate_lines([make_line(0, 20, 10, 280, 90)], 300, 120, gray=gray)
    assert rep_bi.suspicious_merged_count == 1
    assert any(i.kind == "merged_line" and "bimodal" in i.message for i in rep_bi.issues)

    # Single unimodal band should NOT trigger bimodal merged warning
    gray_uni = np.full((120, 300), 255, dtype=np.uint8)
    gray_uni[35:65, 30:270] = 0
    rep_uni = validate_lines([make_line(0, 20, 20, 280, 80)], 300, 120, gray=gray_uni)
    assert rep_uni.suspicious_merged_count == 0


def test_validate_lines_missing_line_with_and_without_ink():
    # Gaps: 20, 20, 120 (median gap = 20; 120 > 2.5 * 20 and > 3.5 * 20)
    lines = [
        make_line(0, 20, 20, 300, 50),
        make_line(1, 20, 70, 300, 100),
        make_line(2, 20, 120, 300, 150),
        make_line(3, 20, 270, 300, 300),
    ]
    # Blank gap -> should NOT flag when gray is provided
    blank_gray = np.full((350, 400), 255, dtype=np.uint8)
    rep_blank = validate_lines(lines, 400, 350, gray=blank_gray)
    assert rep_blank.suspicious_missing_count == 0

    # Ink inside the gap -> SHOULD flag
    ink_gray = blank_gray.copy()
    ink_gray[195:220, 40:280] = 20
    rep_ink = validate_lines(lines, 400, 350, gray=ink_gray)
    assert rep_ink.suspicious_missing_count == 1
    assert any(i.kind == "missing_line" for i in rep_ink.issues)

    # No gray image -> large gap (> 3.5x median gap) flagged conservatively
    rep_none = validate_lines(lines, 400, 350, gray=None)
    assert rep_none.suspicious_missing_count == 1

    # Two lines with gap > 2.0 * median_height (gap=120 vs height=30) containing ink
    two = [make_line(0, 20, 20, 300, 50), make_line(1, 20, 170, 300, 200)]
    ink_two = np.full((250, 400), 255, dtype=np.uint8)
    ink_two[95:125, 40:280] = 10
    rep_two = validate_lines(two, 400, 250, gray=ink_two)
    assert rep_two.suspicious_missing_count == 1


def test_validate_lines_boundary_rotated_and_small_height():
    dy = 200 * np.tan(np.deg2rad(12.0))
    rot_quad = [[50, 100], [250, 100 + dy], [250, 130 + dy], [50, 130]]
    lines = [
        make_line(0, 1, 20, 200, 50),          # touches left edge (x0=1 <= 2)
        make_line(1, 50, 70, 250, 100),        # normal
        make_line(2, 50, 120, 250, 150, quad=rot_quad),  # rotated 12 deg
        make_line(3, 50, 180, 250, 188),       # small height 8px < 0.4 * 30 = 12px
    ]
    rep = validate_lines(lines, 400, 300, margin_px=2, rotate_deg_threshold=5.0)
    assert rep.boundary_touch_count == 1
    assert rep.rotated_count == 1
    assert any(i.kind == "extreme_height" and i.line_id == 3 and "small" in i.message for i in rep.issues)
    assert rep.flagged_line_ids == [0, 2, 3]


def test_safe_crop_box_page_bounds_and_neighbor_midpoints():
    # Touches top-left corner -> clamped to 0, 0
    assert safe_crop_box((1, 2, 50, 30), [(1, 2, 50, 30)], 100, 100, pad=6) == (0, 0, 56, 36)

    # Vertical neighbors: above ends at 46, target starts at 50 (gap=4, mid=48),
    # target ends at 80, below starts at 85 (gap=5, mid=82).
    target = (20, 50, 200, 80)
    above = (20, 10, 200, 46)
    below = (20, 85, 200, 120)
    crop = safe_crop_box(target, [above, target, below], 300, 200, pad=10)
    assert crop[0] == 10
    assert crop[2] == 210
    assert crop[1] == 48  # does not cross midpoint upward
    assert crop[3] == 82  # does not cross midpoint downward

    # Side-by-side horizontal neighbors
    left = (10, 50, 46, 80)
    mid = (50, 50, 150, 80)
    right = (154, 50, 200, 80)
    hcrop = safe_crop_box(mid, [left, mid, right], 300, 200, pad=10)
    assert hcrop == (48, 40, 152, 90)

    # Immediately touching neighbor: must NOT shrink core box
    touching_above = (20, 20, 200, 50)
    tcrop = safe_crop_box(target, [touching_above, target], 300, 200, pad=8)
    assert tcrop[1] == 50
    assert tcrop[3] == 88


def test_apply_manual_line_overrides_update_delete_add_and_ordering():
    original = [
        make_line(0, 10, 20, 200, 50),
        make_line(1, 10, 80, 200, 110),
        make_line(2, 10, 140, 200, 170),
    ]
    overrides = [
        {"action": "delete", "id": 2},
        {"action": "update", "id": 1, "box": (-5, 75, 500, 115)},  # clamped to page 300x200
        {"action": "add", "box": (10, 0, 180, 18)},  # should sort first and get id=3 (not deleted id=2)
    ]
    result = apply_manual_line_overrides(original, overrides, page_w=300, page_h=200)
    # Input not mutated
    assert len(original) == 3
    assert original[1].box == (10, 80, 200, 110)

    # Output order: added line (id=3) at y=0..18, line 0 at y=20..50, updated line 1 at y=75..115
    assert [ln.id for ln in result] == [3, 0, 1]
    assert result[0].box == (10, 0, 180, 18)
    assert result[0].quad == [[10.0, 0.0], [180.0, 0.0], [180.0, 18.0], [10.0, 18.0]]
    assert result[2].box == (0, 75, 300, 115)
    assert result[2].quad == [[0.0, 75.0], [300.0, 75.0], [300.0, 115.0], [0.0, 115.0]]


def test_apply_manual_line_overrides_errors():
    lines = [make_line(0, 10, 20, 100, 50)]
    with pytest.raises(ValueError, match="Unknown"):
        apply_manual_line_overrides(lines, [{"action": "bogus"}])
    with pytest.raises(ValueError, match="id"):
        apply_manual_line_overrides(lines, [{"action": "delete"}])
    with pytest.raises(ValueError, match="id"):
        apply_manual_line_overrides(lines, [{"action": "update", "box": (0, 0, 10, 10)}])
    with pytest.raises(ValueError, match="box"):
        apply_manual_line_overrides(lines, [{"action": "add"}])
    with pytest.raises(ValueError, match="id"):
        apply_manual_line_overrides(lines, [{"action": "delete", "id": None}])
    with pytest.raises(ValueError, match="id"):
        apply_manual_line_overrides(lines, [{"action": "update", "id": None, "box": (0, 0, 10, 10)}])
    with pytest.raises(ValueError, match="box"):
        apply_manual_line_overrides(lines, [{"action": "add", "box": None}])
    with pytest.raises(ValueError, match="already exists"):
        apply_manual_line_overrides(lines, [{"action": "add", "id": 0, "box": (0, 0, 10, 10)}])
    # Updating quad without box keeps box in sync.
    quad = [[20.0, 30.0], [120.0, 30.0], [120.0, 60.0], [20.0, 60.0]]
    synced = apply_manual_line_overrides(lines, [{"action": "update", "id": 0, "quad": quad}], page_w=300, page_h=200)
    assert synced[0].box == (20, 30, 120, 60)
