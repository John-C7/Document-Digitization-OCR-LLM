"""Unit tests for docdigitize.tables."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from docdigitize.model import ConsensusLine, Hypothesis, Line, Word
from docdigitize.tables import (
    Table,
    TableCell,
    apply_cell_override,
    associate_lines_to_tables,
    detect_bordered_tables,
    detect_borderless_tables,
    detect_tables,
    table_to_csv,
    table_to_dict,
    table_to_markdown,
)


def _draw_grid(
    h: int,
    w: int,
    xs: list[int],
    ys: list[int],
    skip_h: set[tuple[int, int]] | None = None,
    skip_v: set[tuple[int, int]] | None = None,
    thickness: int = 2,
    channels: int = 1,
) -> np.ndarray:
    """Draw a bordered table image.

    skip_h contains (r, c) where the horizontal divider between row r and r+1 in col c is omitted.
    skip_v contains (r, c) where the vertical divider between col c and c+1 in row r is omitted.
    """
    if channels == 1:
        img = np.full((h, w), 255, dtype=np.uint8)
        color: int | tuple[int, ...] = 0
    elif channels == 3:
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        color = (0, 0, 0)
    else:
        img = np.full((h, w, 4), 255, dtype=np.uint8)
        color = (0, 0, 0, 255)

    skip_h = skip_h or set()
    skip_v = skip_v or set()
    n_rows = len(ys) - 1
    n_cols = len(xs) - 1

    for r in range(len(ys)):
        for c in range(n_cols):
            if 0 < r < n_rows and (r - 1, c) in skip_h:
                continue
            cv2.line(img, (xs[c], ys[r]), (xs[c + 1], ys[r]), color, thickness)

    for c in range(len(xs)):
        for r in range(n_rows):
            if 0 < c < n_cols and (r, c - 1) in skip_v:
                continue
            cv2.line(img, (xs[c], ys[r]), (xs[c], ys[r + 1]), color, thickness)

    return img


def _make_word(text: str, box: tuple[int, int, int, int], conf: float = 0.9) -> Word:
    return Word(text=text, conf=conf, votes={"paddle": text}, support=["paddle"], box=box)


def _make_consensus_line(
    line_id: int,
    words: list[Word],
    text: str | None = None,
    conf: float = 0.9,
) -> ConsensusLine:
    x0 = min(w.box[0] for w in words if w.box is not None)
    y0 = min(w.box[1] for w in words if w.box is not None)
    x1 = max(w.box[2] for w in words if w.box is not None)
    y1 = max(w.box[3] for w in words if w.box is not None)
    joined = text if text is not None else " ".join(w.text for w in words)
    hyp = Hypothesis(engine="paddle", text=joined, conf=conf)
    return ConsensusLine(
        id=line_id,
        box=(x0, y0, x1, y1),
        quad=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        hypotheses={"paddle": hyp},
        words=words,
        text=joined,
        conf=conf,
    )


def _make_raw_line(line_id: int, segments: list[dict]) -> Line:
    x0 = min(s["box"][0] for s in segments)
    y0 = min(s["box"][1] for s in segments)
    x1 = max(s["box"][2] for s in segments)
    y1 = max(s["box"][3] for s in segments)
    return Line(
        id=line_id,
        box=(x0, y0, x1, y1),
        quad=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        segments=segments,
    )


def test_blank_and_empty_images_return_no_tables() -> None:
    assert detect_bordered_tables(np.full((400, 500), 255, dtype=np.uint8)) == []
    assert detect_bordered_tables(np.empty((0, 0), dtype=np.uint8)) == []
    assert detect_bordered_tables(np.full((400, 500, 1), 255, dtype=np.uint8)) == []
    assert detect_bordered_tables(np.full((400, 500, 3), 255, dtype=np.uint8)) == []
    assert detect_bordered_tables(np.full((400, 500, 4), 255, dtype=np.uint8)) == []
    assert detect_tables(None, None) == []


def test_plain_prose_returns_no_tables() -> None:
    # Single-column prose with normal word gaps (6-8 px) on 20 px tall lines.
    lines = []
    for i in range(6):
        y0 = 40 + i * 32
        y1 = y0 + 20
        words = [
            _make_word("The", (40, y0, 80, y1)),
            _make_word("quick", (88, y0, 145, y1)),
            _make_word("brown", (152, y0, 215, y1)),
            _make_word("fox", (223, y0, 260, y1)),
            _make_word("jumps", (267, y0, 330, y1)),
            _make_word("over", (337, y0, 382, y1)),
        ]
        lines.append(_make_consensus_line(i, words))

    assert detect_borderless_tables(lines, 600, 400) == []


def test_bordered_3x3_table_detection_and_channel_variants() -> None:
    xs = [50, 190, 330, 470]
    ys = [40, 110, 180, 250]

    for ch in (1, 3, 4):
        img = _draw_grid(320, 550, xs, ys, channels=ch)
        tables = detect_bordered_tables(img)
        assert len(tables) == 1
        t = tables[0]
        assert t.id == "t0"
        assert t.kind == "bordered"
        assert t.supported is True
        assert t.warnings == []
        assert t.rows == 3
        assert t.cols == 3
        assert len(t.cells) == 9
        assert {c.id for c in t.cells} == {f"t0_r{r}_c{c}" for r in range(3) for c in range(3)}
        assert t.confidence >= 0.8

    # Also verify (H, W, 1) input works cleanly.
    mono_3d = _draw_grid(320, 550, xs, ys, channels=1)[:, :, None]
    assert len(detect_bordered_tables(mono_3d)) == 1


def test_bordered_horizontal_and_vertical_merged_cells() -> None:
    # 3x3 grid where row 0 merges cols 0-1 (col_span=2) and col 2 merges rows 1-2 (row_span=2).
    xs = [50, 190, 330, 470]
    ys = [40, 110, 180, 250]
    img = _draw_grid(
        320,
        550,
        xs,
        ys,
        skip_v={(0, 0)},
        skip_h={(1, 2)},
    )
    tables = detect_bordered_tables(img)
    assert len(tables) == 1
    t = tables[0]
    assert t.supported is True
    assert t.rows == 3
    assert t.cols == 3
    assert len(t.cells) == 7

    by_rc = {(c.row, c.col): c for c in t.cells}
    assert by_rc[(0, 0)].col_span == 2
    assert by_rc[(0, 0)].row_span == 1
    assert (0, 1) not in by_rc

    assert by_rc[(1, 2)].row_span == 2
    assert by_rc[(1, 2)].col_span == 1
    assert (2, 2) not in by_rc


def test_irregular_non_rectangular_merge_flagged_unsupported() -> None:
    # L-shaped merge covering (0,0), (0,1), (1,0) while (1,1) remains separate.
    xs = [50, 200, 350, 500]
    ys = [40, 120, 200, 280]
    img = _draw_grid(
        340,
        560,
        xs,
        ys,
        skip_v={(0, 0)},
        skip_h={(0, 0)},
    )
    tables = detect_bordered_tables(img)
    assert len(tables) == 1
    t = tables[0]
    assert t.supported is False
    assert len(t.warnings) >= 1
    assert "non-rectangular" in t.warnings[0].lower() or "irregular" in t.warnings[0].lower()

    md = table_to_markdown(t)
    assert md.startswith("<!-- unsupported table structure:")


def test_borderless_table_detection_and_dedup() -> None:
    # 4 rows x 3 aligned columns with wide gutters and multi-word cells.
    rows_data = [
        [("Item", 40, 90), ("Name", 98, 155), ("Qty", 260, 300), ("Price", 400, 460)],
        [("Apple", 40, 100), ("Red", 107, 145), ("3", 260, 280), ("$1.50", 400, 460)],
        [("Banana", 40, 118), ("Yellow", 125, 190), ("5", 260, 280), ("$2.00", 400, 460)],
        [("Cherry", 40, 115), ("Sweet", 123, 185), ("2", 260, 280), ("$4.25", 400, 460)],
    ]
    lines = []
    for r, items in enumerate(rows_data):
        y0 = 50 + r * 36
        y1 = y0 + 20
        words = [_make_word(txt, (x0, y0, x1, y1)) for txt, x0, x1 in items]
        lines.append(_make_consensus_line(r, words))

    tables = detect_borderless_tables(lines, 600, 300)
    assert len(tables) == 1
    t = tables[0]
    assert t.kind == "borderless"
    assert t.rows == 4
    assert t.cols == 3
    assert t.id == "t0"

    # When a bordered table overlaps the same region, detect_tables prefers bordered and deduplicates.
    xs = [30, 220, 350, 490]
    ys = [35, 80, 116, 152, 195]
    img = _draw_grid(300, 600, xs, ys)
    combined = detect_tables(img, lines)
    assert len(combined) == 1
    assert combined[0].kind == "bordered"
    assert combined[0].id == "t0"


def test_associate_lines_with_consensus_and_raw_lines() -> None:
    cells = [
        TableCell(id="t0_r0_c0", row=0, col=0, box=(0, 0, 100, 50)),
        TableCell(id="t0_r0_c1", row=0, col=1, box=(100, 0, 200, 50)),
        TableCell(id="t0_r1_c0", row=1, col=0, box=(0, 50, 100, 100)),
        TableCell(id="t0_r1_c1", row=1, col=1, box=(100, 50, 200, 100)),
    ]
    table = Table(id="t0", box=(0, 0, 200, 100), rows=2, cols=2, cells=cells)

    # Row 0: ConsensusLine spanning both cells with word boxes (top-to-bottom, left-to-right ordering check).
    c_line = _make_consensus_line(
        10,
        [
            _make_word("Item", (10, 15, 50, 35), conf=0.8),
            _make_word("Name", (55, 15, 92, 35), conf=1.0),
            _make_word("Cost", (120, 15, 175, 35), conf=0.9),
        ],
    )
    # Row 1: raw Line (no .text attribute) with segment dicts (including one without text).
    r_line = _make_raw_line(
        20,
        [
            {"box": (10, 65, 80, 85), "text": "Widget", "conf": 0.75},
            {"box": (120, 65, 180, 85), "text": "$9.99", "conf": 0.95},
        ],
    )
    # Ensure raw Line with no text on segments still does not crash.
    bare_line = _make_raw_line(30, [{"box": (15, 86, 55, 96)}])

    result = associate_lines_to_tables([table], [c_line, r_line, bare_line])
    # Input table must remain unmutated.
    assert all(c.text == "" and c.line_ids == [] for c in table.cells)

    by_rc = {(c.row, c.col): c for c in result[0].cells}
    assert by_rc[(0, 0)].text == "Item Name"
    assert by_rc[(0, 0)].conf == pytest.approx(0.9)
    assert by_rc[(0, 0)].line_ids == [10]

    assert by_rc[(0, 1)].text == "Cost"
    assert by_rc[(0, 1)].conf == pytest.approx(0.9)
    assert by_rc[(0, 1)].line_ids == [10]

    assert by_rc[(1, 0)].text == "Widget"
    assert by_rc[(1, 0)].conf == pytest.approx(0.75)
    assert by_rc[(1, 0)].line_ids == [20, 30]

    assert by_rc[(1, 1)].text == "$9.99"
    assert by_rc[(1, 1)].conf == pytest.approx(0.95)
    assert by_rc[(1, 1)].line_ids == [20]


def test_apply_cell_override_merged_history_and_errors() -> None:
    cells = [
        TableCell(id="t0_r0_c0", row=0, col=0, row_span=1, col_span=2, box=(0, 0, 200, 50), text="Orig Header"),
        TableCell(id="t0_r1_c0", row=1, col=0, box=(0, 50, 100, 100), text="A"),
        TableCell(id="t0_r1_c1", row=1, col=1, box=(100, 50, 200, 100), text="B"),
    ]
    table = Table(id="t0", box=(0, 0, 200, 100), rows=2, cols=2, cells=cells)

    # Override via covered coordinate (0, 1) hits merged cell at (0, 0).
    updated = apply_cell_override(table, 0, 1, "Fixed Header")
    assert table.cells[0].text == "Orig Header"
    assert table.cells[0].manual_edit is False
    assert table.cells[0].correction_history == []

    assert updated.cells[0].text == "Fixed Header"
    assert updated.cells[0].manual_edit is True
    assert updated.cells[0].correction_history == [
        {"old": "Orig Header", "new": "Fixed Header", "source": "manual"}
    ]

    with pytest.raises(ValueError):
        apply_cell_override(table, 5, 5, "Nope")


def test_exporters_csv_markdown_and_dict_roundtrip() -> None:
    cells = [
        TableCell(id="t0_r0_c0", row=0, col=0, col_span=2, box=(0, 0, 200, 40), text='Header, "A|B"'),
        TableCell(id="t0_r1_c0", row=1, col=0, box=(0, 40, 100, 80), text="Line1\nLine2"),
        TableCell(id="t0_r1_c1", row=1, col=1, box=(100, 40, 200, 80), text="x|y"),
    ]
    table = Table(
        id="t0",
        box=(0, 0, 200, 80),
        rows=2,
        cols=2,
        cells=cells,
        kind="bordered",
        confidence=0.95,
        supported=False,
        warnings=["irregular span"],
        reading_order=0,
    )

    csv_out = table_to_csv(table)
    assert '"Header, ""A|B""",' in csv_out
    assert '"Line1\nLine2",x|y' in csv_out

    md_out = table_to_markdown(table)
    assert md_out.startswith("<!-- unsupported table structure: irregular span -->\n")
    assert r'| Header, "A\|B" |  |' in md_out
    assert "| --- | --- |" in md_out
    assert r"| Line1 Line2 | x\|y |" in md_out

    as_dict = table_to_dict(table)
    assert isinstance(as_dict["box"], list)
    assert isinstance(as_dict["cells"][0]["box"], list)
    round_tripped = json.loads(json.dumps(as_dict))
    assert round_tripped == as_dict
    assert round_tripped["id"] == "t0"
    assert round_tripped["cells"][0]["col_span"] == 2


def test_tables_review_regression_guards() -> None:
    import math

    from docdigitize.tables import _as_box, _extract_item_conf, _quad_to_box

    assert _as_box((0, 0, math.inf, 10)) is None
    assert _as_box((math.nan, 0, 10, 10)) is None
    assert _quad_to_box([[0, 0], [math.inf, 0], [10, 10], [0, 10]]) is None
    assert _extract_item_conf({"conf": math.nan}) is None
    assert _extract_item_conf({"conf": math.inf}) is None
    assert _extract_item_conf({"conf": True}) is None

    # Dict-based lines retain id/words and nested correction_history stays isolated.
    nested = [{"old": "a", "new": "b", "meta": {"note": "orig"}}]
    table = Table(
        id="t0",
        box=(0, 0, 200, 60),
        rows=1,
        cols=2,
        cells=[
            TableCell(id="t0_r0_c0", row=0, col=0, box=(0, 0, 100, 60), correction_history=nested),
            TableCell(id="t0_r0_c1", row=0, col=1, box=(100, 0, 200, 60)),
        ],
    )
    dict_line = {
        "id": 7,
        "box": [10, 10, 180, 40],
        "words": [
            {"box": [10, 10, 80, 40], "text": "Alpha", "conf": 0.9},
            {"box": [120, 10, 180, 40], "text": "Beta", "conf": math.nan},
        ],
    }
    res = associate_lines_to_tables([table], [dict_line])
    res[0].cells[0].correction_history[0]["meta"]["note"] = "changed"
    assert table.cells[0].correction_history[0]["meta"]["note"] == "orig"
    assert res[0].cells[0].text == "Alpha"
    assert res[0].cells[0].line_ids == [7]
    assert res[0].cells[1].text == "Beta"
    assert res[0].cells[1].conf is None
