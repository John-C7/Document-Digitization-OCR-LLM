"""Unit tests for multi-column reading order and document structure analysis."""
from __future__ import annotations

import json

import pytest

from docdigitize.model import Line
from docdigitize.structure import (
    VALID_REGION_TYPES,
    PageStructure,
    Paragraph,
    ReadingOrderEntry,
    Region,
    analyze_page_structure,
    apply_reading_order_override,
    detect_columns,
    order_lines,
    structure_from_dict,
    structure_to_dict,
)


def _line(lid: int, x0: int, y0: int, x1: int, y1: int) -> Line:
    return Line(
        id=lid,
        box=(x0, y0, x1, y1),
        quad=[[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]],
    )


def test_empty_page() -> None:
    assert detect_columns([], 1000, 1400) == []

    st = analyze_page_structure([], 1000, 1400, page_index=2)
    assert st.page_index == 2
    assert st.width == 1000
    assert st.height == 1400
    assert st.columns == 0
    assert st.regions == []
    assert st.reading_order == []
    assert st.line_order == []
    assert st.line_regions == {}
    assert st.manual_override is False

    ordered, st2 = order_lines([], 1000, 1400)
    assert ordered == []
    assert st2.columns == 0


def test_single_column_preserves_top_to_bottom_order() -> None:
    # Provide lines in scrambled order to ensure exact top-to-bottom sorting.
    lines = [
        _line(3, 80, 220, 820, 244),
        _line(0, 80, 100, 810, 124),
        _line(2, 80, 180, 790, 204),
        _line(1, 80, 140, 830, 164),
    ]
    cols = detect_columns(lines, 1000, 1000)
    assert len(cols) == 1
    assert [ln.id for ln in cols[0]] == [0, 1, 2, 3]

    ordered, st = order_lines(lines, 1000, 1000, page_index=0)
    assert st.columns == 1
    assert st.line_order == [0, 1, 2, 3]
    assert [ln.id for ln in ordered] == [0, 1, 2, 3]
    assert len(st.regions) == 1
    assert st.regions[0].id == "p0_r0"
    assert st.regions[0].region_type == "column"
    assert st.regions[0].column_index == 0
    assert all(st.line_regions[lid] == "p0_r0" for lid in [0, 1, 2, 3])


def test_single_column_short_bullets_and_ragged_right_not_split() -> None:
    lines = [
        _line(0, 80, 80, 860, 104),
        _line(1, 80, 114, 240, 138),   # short bullet
        _line(2, 80, 148, 210, 172),   # short bullet
        _line(3, 110, 182, 310, 206),  # indented short bullet
        _line(4, 110, 216, 260, 240),  # indented short bullet
        _line(5, 80, 250, 780, 274),   # full ragged line
        _line(6, 80, 284, 340, 308),   # ragged short line
    ]
    cols = detect_columns(lines, 1000, 1000)
    assert len(cols) == 1
    assert [ln.id for ln in cols[0]] == list(range(7))

    st = analyze_page_structure(lines, 1000, 1000)
    assert st.columns == 1
    assert st.line_order == list(range(7))


def test_single_column_vertical_header_date_and_signature_not_split() -> None:
    # Full-width body lines with a short left heading and right-aligned date/signature
    # stacked at separate vertical positions must stay single-column.
    lines = [
        _line(0, 80, 60, 260, 84),
        _line(1, 740, 60, 910, 84),
        _line(2, 80, 130, 890, 154),
        _line(3, 80, 166, 880, 190),
        _line(4, 80, 202, 870, 226),
        _line(5, 80, 238, 860, 262),
        _line(6, 80, 274, 890, 298),
        _line(7, 80, 310, 875, 334),
        _line(8, 680, 390, 900, 414),
    ]
    cols = detect_columns(lines, 1000, 1000)
    assert len(cols) == 1

    st = analyze_page_structure(lines, 1000, 1000)
    assert st.columns == 1
    assert st.line_order == list(range(9))


def test_two_column_reading_order() -> None:
    # Row-interleaved input across two columns.
    lines = [
        _line(10, 60, 100, 450, 124),
        _line(20, 540, 100, 930, 124),
        _line(11, 60, 136, 440, 160),
        _line(21, 540, 136, 920, 160),
        _line(12, 60, 172, 455, 196),
        _line(22, 540, 172, 935, 196),
        _line(13, 60, 208, 430, 232),
        _line(23, 540, 208, 910, 232),
    ]
    cols = detect_columns(lines, 1000, 800)
    assert len(cols) == 2
    assert [ln.id for ln in cols[0]] == [10, 11, 12, 13]
    assert [ln.id for ln in cols[1]] == [20, 21, 22, 23]

    ordered, st = order_lines(lines, 1000, 800, page_index=1)
    assert st.columns == 2
    assert st.line_order == [10, 11, 12, 13, 20, 21, 22, 23]
    assert [ln.id for ln in ordered] == st.line_order
    assert [r.id for r in st.regions] == ["p1_r0", "p1_r1"]
    assert [r.column_index for r in st.regions] == [0, 1]
    assert all(st.line_regions[lid] == "p1_r0" for lid in [10, 11, 12, 13])
    assert all(st.line_regions[lid] == "p1_r1" for lid in [20, 21, 22, 23])


def test_three_column_reading_order() -> None:
    lines = [
        _line(101, 40, 100, 300, 124),
        _line(201, 360, 100, 620, 124),
        _line(301, 680, 100, 940, 124),
        _line(102, 40, 136, 290, 160),
        _line(202, 360, 136, 610, 160),
        _line(302, 680, 136, 930, 160),
        _line(103, 40, 172, 305, 196),
        _line(203, 360, 172, 625, 196),
        _line(303, 680, 172, 945, 196),
    ]
    cols = detect_columns(lines, 1000, 800)
    assert len(cols) == 3
    assert [ln.id for ln in cols[0]] == [101, 102, 103]
    assert [ln.id for ln in cols[1]] == [201, 202, 203]
    assert [ln.id for ln in cols[2]] == [301, 302, 303]

    st = analyze_page_structure(lines, 1000, 800)
    assert st.columns == 3
    assert st.line_order == [101, 102, 103, 201, 202, 203, 301, 302, 303]
    assert [r.column_index for r in st.regions] == [0, 1, 2]


def test_heading_above_two_columns() -> None:
    lines = [
        _line(0, 60, 40, 940, 82),     # full-width taller heading
        _line(1, 60, 120, 450, 144),
        _line(2, 60, 156, 445, 180),
        _line(3, 60, 192, 440, 216),
        _line(4, 540, 120, 930, 144),
        _line(5, 540, 156, 925, 180),
        _line(6, 540, 192, 920, 216),
    ]
    cols = detect_columns(lines, 1000, 800)
    assert len(cols) == 2
    assert [ln.id for ln in cols[0]] == [1, 2, 3]
    assert [ln.id for ln in cols[1]] == [4, 5, 6]

    st = analyze_page_structure(lines, 1000, 800)
    assert st.columns == 2
    assert [r.region_type for r in st.regions] == ["heading", "column", "column"]
    assert st.line_order == [0, 1, 2, 3, 4, 5, 6]
    assert st.line_regions[0] == st.regions[0].id


def test_mid_spanning_divider_between_columns() -> None:
    lines = [
        _line(0, 60, 100, 450, 124),
        _line(1, 540, 100, 930, 124),
        _line(2, 60, 136, 450, 160),
        _line(3, 540, 136, 930, 160),
        _line(4, 60, 220, 930, 248),   # mid-page spanning banner
        _line(5, 60, 300, 450, 324),
        _line(6, 540, 300, 930, 324),
        _line(7, 60, 336, 450, 360),
        _line(8, 540, 336, 930, 360),
    ]
    st = analyze_page_structure(lines, 1000, 800)
    assert st.columns == 2
    assert st.line_order == [0, 2, 1, 3, 4, 5, 7, 6, 8]
    assert any(r.region_type == "spanning" and r.line_ids == [4] for r in st.regions)


def test_footnote_below_two_columns() -> None:
    lines = [
        _line(0, 60, 100, 450, 124),
        _line(1, 60, 136, 450, 160),
        _line(2, 60, 172, 450, 196),
        _line(3, 60, 208, 450, 232),
        _line(4, 540, 100, 930, 124),
        _line(5, 540, 136, 930, 160),
        _line(6, 540, 172, 930, 196),
        _line(7, 540, 208, 930, 232),
        _line(8, 60, 420, 440, 436),   # half-width smaller-height footnote far below
    ]
    st = analyze_page_structure(lines, 1000, 600)
    assert st.columns == 2
    assert [r.region_type for r in st.regions] == ["column", "column", "footnote"]
    assert st.line_order == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert st.regions[-1].line_ids == [8]


def test_normal_bottom_paragraph_not_tagged_as_footnote() -> None:
    lines = [
        _line(0, 80, 100, 820, 120),
        _line(1, 80, 130, 820, 150),
        _line(2, 80, 160, 820, 180),
        _line(3, 80, 205, 820, 225),   # normal paragraph gap (25px), same height (20px)
        _line(4, 80, 235, 820, 255),
    ]
    st = analyze_page_structure(lines, 1000, 400)
    assert st.columns == 1
    assert [r.region_type for r in st.regions] == ["column"]
    assert len(st.regions[0].paragraphs) == 2


def test_marginal_note_single_column_and_two_column() -> None:
    # Single-column page with a narrow right marginal note beside the body.
    single_lines = [
        _line(0, 80, 100, 700, 124),
        _line(1, 80, 136, 700, 160),
        _line(2, 80, 172, 700, 196),
        _line(3, 80, 208, 700, 232),
        _line(4, 80, 244, 700, 268),
        _line(9, 780, 160, 930, 182),  # narrow marginal note
    ]
    st_single = analyze_page_structure(single_lines, 1000, 600)
    assert st_single.columns == 1
    assert [r.region_type for r in st_single.regions] == ["column", "marginal"]
    assert st_single.line_order == [0, 1, 2, 3, 4, 9]

    # Two-column page with a narrow left marginal note beside the columns.
    two_col_lines = [
        _line(99, 20, 140, 130, 160),  # left marginal note
        _line(0, 190, 100, 520, 124),
        _line(1, 190, 136, 520, 160),
        _line(2, 190, 172, 520, 196),
        _line(3, 190, 208, 520, 232),
        _line(4, 580, 100, 910, 124),
        _line(5, 580, 136, 910, 160),
        _line(6, 580, 172, 910, 196),
        _line(7, 580, 208, 910, 232),
    ]
    st_two = analyze_page_structure(two_col_lines, 1000, 600)
    assert st_two.columns == 2
    assert [r.region_type for r in st_two.regions] == ["column", "column", "marginal"]
    assert st_two.line_order == [0, 1, 2, 3, 4, 5, 6, 7, 99]


def test_paragraph_grouping_gap_and_indentation() -> None:
    lines = [
        # Paragraph 0: uniform spacing (gap 8px, height 20px)
        _line(0, 80, 100, 800, 120),
        _line(1, 80, 128, 790, 148),
        _line(2, 80, 156, 650, 176),
        # Paragraph 1: vertical gap break (gap 28px > 1.4*8 and > 0.7*20)
        _line(3, 80, 204, 800, 224),
        _line(4, 80, 232, 780, 252),
        # Paragraph 2: indentation break (normal gap 8px, x0 indented 44px >= 0.8*20)
        _line(5, 124, 260, 800, 280),
        _line(6, 80, 288, 795, 308),
    ]
    st = analyze_page_structure(lines, 1000, 500, page_index=3)
    assert len(st.regions) == 1
    region = st.regions[0]
    assert region.id == "p3_r0"
    assert [p.id for p in region.paragraphs] == ["p3_r0_p0", "p3_r0_p1", "p3_r0_p2"]
    assert [p.line_ids for p in region.paragraphs] == [[0, 1, 2], [3, 4], [5, 6]]
    assert [p.reading_order for p in region.paragraphs] == [0, 1, 2]
    assert all(p.region_id == "p3_r0" for p in region.paragraphs)


def test_paragraph_grouping_double_spaced_lines_stay_together() -> None:
    lines = [
        _line(0, 80, 100, 800, 120),
        _line(1, 80, 140, 800, 160),  # gap 20px = 1.0 * height (double-spaced)
        _line(2, 80, 180, 800, 200),
        _line(3, 80, 220, 800, 240),
    ]
    st = analyze_page_structure(lines, 1000, 400)
    assert len(st.regions[0].paragraphs) == 1
    assert st.regions[0].paragraphs[0].line_ids == [0, 1, 2, 3]


def test_order_lines_does_not_mutate_inputs() -> None:
    orig = [
        _line(1, 540, 100, 920, 124),
        _line(0, 60, 100, 440, 124),
        _line(2, 60, 136, 440, 160),
        _line(3, 540, 136, 920, 160),
    ]
    snapshot_ids = [ln.id for ln in orig]
    ordered, st = order_lines(orig, 1000, 600)

    assert [ln.id for ln in orig] == snapshot_ids
    assert [ln.id for ln in ordered] == [0, 2, 1, 3]
    assert st.line_order == [0, 2, 1, 3]
    assert all(o is not src for o in ordered for src in orig)

    ordered[0].flags.append("mutated")
    assert orig[1].flags == []


def test_manual_reading_order_override_and_validation() -> None:
    lines = [
        _line(0, 60, 40, 940, 80),     # heading -> p0_r0
        _line(1, 60, 120, 450, 144),   # col 0   -> p0_r1
        _line(2, 60, 156, 450, 180),
        _line(3, 540, 120, 930, 144),  # col 1   -> p0_r2
        _line(4, 540, 156, 930, 180),
    ]
    original = analyze_page_structure(lines, 1000, 600)
    assert [r.id for r in original.regions] == ["p0_r0", "p0_r1", "p0_r2"]

    # Swap col 0 and col 1 while keeping heading at index 0.
    updated = apply_reading_order_override(original, ["p0_r0", "p0_r2", "p0_r1"])

    # Non-mutating check.
    assert original.manual_override is False
    assert [e.region_id for e in original.reading_order] == ["p0_r0", "p0_r1", "p0_r2"]
    assert original.line_order == [0, 1, 2, 3, 4]
    assert all(r.correction_history == [] for r in original.regions)

    # Updated state check.
    assert updated.manual_override is True
    assert [r.id for r in updated.regions] == ["p0_r0", "p0_r2", "p0_r1"]
    assert [r.reading_order for r in updated.regions] == [0, 1, 2]
    assert [(e.region_id, e.index) for e in updated.reading_order] == [
        ("p0_r0", 0),
        ("p0_r2", 1),
        ("p0_r1", 2),
    ]
    assert updated.line_order == [0, 3, 4, 1, 2]

    # Audit history recorded only for moved regions.
    assert updated.regions[0].correction_history == []
    assert len(updated.regions[1].correction_history) == 1
    assert updated.regions[1].correction_history[0]["action"] == "reading_order_override"
    assert updated.regions[1].correction_history[0]["from_index"] == 2
    assert updated.regions[1].correction_history[0]["to_index"] == 1
    assert len(updated.regions[2].correction_history) == 1
    assert updated.regions[2].correction_history[0]["from_index"] == 1
    assert updated.regions[2].correction_history[0]["to_index"] == 2

    # Validation errors.
    with pytest.raises(ValueError, match="Duplicate"):
        apply_reading_order_override(original, ["p0_r0", "p0_r1", "p0_r1"])
    with pytest.raises(ValueError, match="Unknown"):
        apply_reading_order_override(original, ["p0_r0", "p0_r1", "p0_r99"])
    with pytest.raises(ValueError, match="Missing"):
        apply_reading_order_override(original, ["p0_r0", "p0_r1"])


def test_structure_json_round_trip() -> None:
    para = Paragraph(
        id="p0_r0_p0",
        region_id="p0_r0",
        box=(60, 120, 450, 180),
        line_ids=[1, 2],
        reading_order=0,
        confidence=0.95,
        source_engine="paddle",
        correction_history=[{"action": "note", "value": "ok"}],
    )
    region = Region(
        id="p0_r0",
        parent_id=None,
        region_type="column",
        box=(60, 120, 450, 180),
        line_ids=[1, 2],
        paragraphs=[para],
        reading_order=0,
        column_index=0,
        confidence=0.94,
        source_engine="paddle",
        correction_history=[{"action": "reading_order_override", "from_index": 1, "to_index": 0}],
    )
    st = PageStructure(
        page_index=0,
        width=1000,
        height=1400,
        columns=2,
        regions=[region],
        reading_order=[ReadingOrderEntry(region_id="p0_r0", index=0)],
        line_order=[1, 2],
        line_regions={1: "p0_r0", 2: "p0_r0"},
        manual_override=True,
    )
    assert region.region_type in VALID_REGION_TYPES

    payload = structure_to_dict(st)
    assert isinstance(payload["regions"][0]["box"], list)
    assert isinstance(payload["regions"][0]["paragraphs"][0]["box"], list)

    raw_json = json.dumps(payload)
    decoded = json.loads(raw_json)
    restored = structure_from_dict(decoded)

    assert restored == st
    assert isinstance(restored.regions[0].box, tuple)
    assert isinstance(restored.regions[0].paragraphs[0].box, tuple)
    assert all(isinstance(k, int) for k in restored.line_regions)

    bad = json.loads(raw_json)
    bad["regions"][0]["region_type"] = "bogus_type"
    with pytest.raises(ValueError, match="Invalid region_type"):
        structure_from_dict(bad)


def test_structure_review_regression_guards() -> None:
    import math

    # Overlapping mid-page spanning dividers and a line inside divider y-span
    # must preserve every line exactly once.
    lines = [
        _line(0, 60, 100, 440, 124),
        _line(1, 560, 100, 940, 124),
        _line(2, 60, 136, 440, 160),
        _line(3, 560, 136, 940, 160),
        _line(10, 60, 165, 940, 215),  # tall spanning divider 1
        _line(11, 60, 185, 940, 235),  # overlapping spanning divider 2
        _line(4, 60, 180, 440, 204),   # cy inside divider y-span
        _line(5, 560, 180, 940, 204),  # cy inside divider y-span
        _line(6, 60, 260, 440, 284),
        _line(7, 560, 260, 940, 284),
    ]
    st = analyze_page_structure(lines, 1000, 400)
    assert sorted(st.line_order) == sorted(ln.id for ln in lines)
    assert len(st.line_order) == len(lines)

    # Huge coordinate span must not trigger unbounded array allocation.
    huge = [
        _line(0, 0, 100, 1000, 124),
        _line(1, 0, 136, 1000, 160),
        _line(2, 10_000_000, 100, 10_001_000, 124),
        _line(3, 10_000_000, 136, 10_001_000, 160),
    ]
    st_huge = analyze_page_structure(huge, 0, 0)
    assert sorted(st_huge.line_order) == [0, 1, 2, 3]
    assert st_huge.columns == 2

    # Non-finite box is skipped safely; inverted box is normalized.
    mixed = [
        Line(id=99, box=(0, 0, math.inf, 20), quad=[]),  # type: ignore[arg-type]
        _line(0, 440, 124, 60, 100),  # inverted
    ]
    st_mixed = analyze_page_structure(mixed, 800, 600)
    assert st_mixed.line_order == [0]
    assert st_mixed.regions[0].box == (60, 100, 440, 124)

    # structure_to_dict sanitizes non-finite confidence and structure_from_dict validates boxes.
    bad_box = structure_to_dict(st_mixed)
    bad_box["regions"][0]["confidence"] = math.nan
    st_nan = PageStructure(
        page_index=0,
        width=800,
        height=600,
        columns=1,
        regions=[
            Region(
                id="p0_r0",
                parent_id=None,
                region_type="column",
                box=(0, 0, 10, 10),
                line_ids=[0],
                confidence=math.nan,
            )
        ],
        reading_order=[],
        line_order=[0],
        line_regions={0: "p0_r0"},
    )
    assert structure_to_dict(st_nan)["regions"][0]["confidence"] is None
    bad_box["regions"][0]["box"] = [100, 100, 10, 10]
    with pytest.raises(ValueError, match="Inverted box"):
        structure_from_dict(bad_box)
    bad_box["regions"][0]["box"] = [True, 0, 10, 10]
    with pytest.raises(ValueError, match="boolean"):
        structure_from_dict(bad_box)
    bad_box["regions"][0]["box"] = [0, 0, math.inf, 10]
    with pytest.raises(ValueError, match="Non-finite"):
        structure_from_dict(bad_box)
