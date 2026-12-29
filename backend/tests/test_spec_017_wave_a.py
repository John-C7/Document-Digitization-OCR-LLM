"""Tests for Spec 017: Native ONNX DBNet detector, edge-mark rejection, beam near-tie lexicon,
borderless table row-voting gutters, and ORT CPU profiling.
"""
from __future__ import annotations

import numpy as np

from docdigitize import onnx_det, tables
from docdigitize.imaging import PreprocessOptions, preprocess
from docdigitize.layout import reject_edge_marks, rescue_missing_lines
from docdigitize.model import Line
from htr_pipeline.reader.ctc import (
    ctc_prefix_beam_search_raw_top_k,
    rescore_beams_near_tie_lexicon,
)


def _line(line_id: int, box: tuple[int, int, int, int]) -> Line:
    x0, y0, x1, y1 = box
    return Line(
        id=line_id,
        box=box,
        quad=[[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]],
        segments=[{"box": box, "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": "", "score": None, "words": []}],
    )


def test_SC_017_01_onnx_det_preprocess_postprocess_and_edge_marks():
    # Preprocess keeps long side in [1600, 2048] rounded to multiples of 32 and never shrinks to 960/1280.
    img = np.full((2400, 1800, 3), 255, dtype=np.uint8)
    tensor, sx, sy = onnx_det.preprocess_dbnet(img, min_side_len=1600, max_side_len=2048)
    assert tensor.ndim == 4 and tensor.shape[0] == 1 and tensor.shape[1] == 3
    assert tensor.shape[2] == 2048 and tensor.shape[3] % 32 == 0
    assert sx > 0 and sy > 0

    # Postprocess extracts a valid quad from a synthetic probability map.
    prob = np.zeros((256, 512), dtype=np.float32)
    prob[80:110, 60:420] = 0.92
    segs = onnx_det.db_postprocess(prob, 1024, 512, 2.0, 2.0, thresh=0.2, box_thresh=0.45, unclip_ratio=1.6)
    assert len(segs) == 1
    x0, y0, x1, y1 = segs[0]["box"]
    assert x0 < 120 and x1 > 840 and y0 < 160 and y1 > 220

    # Edge-mark rejection: reject ONLY when border-touching AND < 35% median height AND < 3% ink.
    gray = np.full((400, 600), 255, dtype=np.uint8)
    # Main body line (height 50, lots of ink)
    gray[100:150, 50:550] = 20
    gray[200:250, 50:550] = 20
    # Tiny border-touching speck (height 10 < 0.35*50, touches y=0, tiny ink < 3%)
    gray[0:10, 300:315] = 20
    # Small interior glyph like "i" or "-" (height 10 < 0.35*50, does NOT touch border)
    gray[165:175, 290:305] = 20
    # Short border-touching page number? Here height 30 >= 0.35*50 -> preserved!
    gray[368:398, 280:320] = 20

    kept, rejected = reject_edge_marks(
        [
            _line(0, (50, 100, 550, 150)),
            _line(1, (50, 200, 550, 250)),
            _line(2, (300, 0, 315, 10)),       # rejected
            _line(3, (290, 165, 305, 175)),   # kept (interior)
            _line(4, (280, 368, 320, 398)),   # kept (height >= 35%)
        ],
        gray,
    )
    assert rejected == 1
    assert [ln.id for ln in kept] == [0, 1, 3, 4]

    # Sobel rescue respects the < 30% coverage gate and doesn't duplicate already covered lines.
    page = np.full((600, 700, 3), 255, dtype=np.uint8)
    for y in (100, 220, 340):
        for x in range(80, 620, 16):
            page[y : y + 36, x : x + 7] = 15
    prep = preprocess(page, PreprocessOptions(deskew=False))
    existing = [_line(0, (70, 96, 630, 140)), _line(1, (70, 336, 630, 380))]
    merged, rescued = rescue_missing_lines(existing, prep, max_box_coverage=0.30)
    assert rescued == 1
    assert len(merged) == 3


def test_SC_017_02_beam_near_tie_lexicon_rescorer():
    # Build tiny synthetic logits for ["a", "b", "c", " "] -> blank=0.
    chars = ["a", "b", "c", " "]
    # Force timestep probs so "ab" and "ac" are close (raw_lp gap < 3.0) while "bc" is far (> 3.0).
    probs = np.array(
        [
            [[0.05, 0.90, 0.04, 0.01, 0.00]],
            [[0.05, 0.01, 0.50, 0.43, 0.01]],
        ],
        dtype=np.float32,
    )
    raw = ctc_prefix_beam_search_raw_top_k(probs, chars, beam_width=10, top_k=10)[0]
    assert len(raw) >= 2
    assert raw[0][0] == "ab"
    assert raw[1][0] == "ac"
    # Verify raw_lp is strictly unnormalized (< norm_lp for length >= 2 when lp < 0).
    assert raw[0][1] < raw[0][2]

    # When only "ac" is in lexicon and margin=3.0, penalty=5.0 -> "ac" wins.
    rescored = rescore_beams_near_tie_lexicon(raw, frozenset({"ac"}), margin=3.0, oov_penalty=5.0)
    assert rescored[0][0] == "ac"
    # Acoustic norm_lp is preserved on the winning entry.
    orig_ac = next(b for b in raw if b[0] == "ac")
    assert rescored[0][1] == orig_ac[1] and rescored[0][2] == orig_ac[2]

    # Protected tokens (digits, /, _, @, ALL-CAPS acronyms, inner capitals like AngularJS) are never penalized.
    tech_beams = [
        ("AngularJS m/s API v2 user_id", -1.0, -0.04),
        ("angularis mis api v2 user_id", -1.5, -0.06),
    ]
    rescored_tech = rescore_beams_near_tie_lexicon(
        tech_beams, frozenset({"angularis", "mis", "api"}), margin=3.0, oov_penalty=5.0
    )
    assert rescored_tech[0][0] == "AngularJS m/s API v2 user_id"

    # Outside margin (> 3.0 nats) never flips even if acoustic winner is OOV.
    far_beams = [("xyzzy", -1.0, -0.2), ("hello", -4.5, -0.9)]
    rescored_far = rescore_beams_near_tie_lexicon(
        far_beams, frozenset({"hello"}), margin=3.0, oov_penalty=5.0
    )
    assert rescored_far[0][0] == "xyzzy"

    # Anti-evasion guard: never flip a normal OOV name/word to bogus inner-caps or trailing hyphen.
    evasion_beams = [
        ("to the Klondykes and Pahmud", -1.0, -0.04),
        ("to the KIondykes and PahmuD", -1.2, -0.05),
        ("to the Klondykes and Pahmu-", -1.3, -0.05),
    ]
    rescored_ev = rescore_beams_near_tie_lexicon(
        evasion_beams, frozenset({"to", "the", "and"}), margin=4.0, oov_penalty=5.0
    )
    assert rescored_ev[0][0] == "to the Klondykes and Pahmud"


def test_SC_017_03_borderless_table_row_voting_spanning_cell():
    # 4-row, 3-column borderless table where row 2 has a wide cell spanning cols 1 and 2.
    # Old union-of-intervals clustering collapsed cols 1 & 2 into one wide column.
    raw_rows = [
        [(20, 40, 120, 60), (200, 40, 300, 60), (380, 40, 480, 60)],
        [(20, 80, 120, 100), (200, 80, 300, 100), (380, 80, 480, 100)],
        [(20, 120, 120, 140), (200, 120, 480, 140)],  # spans cols 1 and 2 across the gutter!
        [(20, 160, 120, 180), (200, 160, 300, 180), (380, 160, 480, 180)],
    ]
    lines = [
        Line(
            id=ri,
            box=(row[0][0], row[0][1], row[-1][2], row[-1][3]),
            quad=[[row[0][0], row[0][1]], [row[-1][2], row[0][1]], [row[-1][2], row[-1][3]], [row[0][0], row[-1][3]]],
            segments=[{"box": b, "quad": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], "text": "", "score": None, "words": []} for b in row],
        )
        for ri, row in enumerate(raw_rows)
    ]
    found = tables.detect_borderless_tables(lines, page_w=600, page_h=300)
    assert len(found) == 1
    tb = found[0]
    assert tb.rows == 4 and tb.cols == 3
    spans = [c for c in tb.cells if c.row == 2 and c.col_span == 2]
    assert len(spans) == 1 and spans[0].col == 1

    # Ordinary prose lines (single full-width block per row) must never trigger a false table.
    prose_lines = [
        _line(i, (30, 40 + i * 35, 520, 62 + i * 35))
        for i in range(5)
    ]
    assert tables.detect_borderless_tables(prose_lines, page_w=600, page_h=300) == []


def test_SC_017_04_ort_profiling_config():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.enable_profiling = True
    assert opts.enable_profiling is True
