"""Tests for Spec 016: Digitized PDF, ruling-blind line rescue, table cell OCR, coherence fix & dictionary post-processing."""
from __future__ import annotations

import cv2
import numpy as np
import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from docdigitize import coherence, export, imaging, layout, lexicon_post, pipeline, runs, tables
from docdigitize.api import app
from docdigitize.model import ConsensusLine, Hypothesis, Line, Token, Word


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        chunks = []
        for i in range(len(pdf)):
            page = pdf[i]
            tp = page.get_textpage()
            chunks.append(tp.get_text_range())
            tp.close()
            page.close()
        return "\n".join(chunks)
    finally:
        pdf.close()


def test_SC_016_01_digitized_pdf_export(client, monkeypatch):
    """Default /export/pdf emits a clean typeset digitized PDF (no embedded page image), while ?mode=searchable embeds the scan."""
    run_id = "abcdef012345"
    run = {
        "id": run_id,
        "version": "3.1.0",
        "created_at": "2026-12-29T12:00:00",
        "source": {"name": "notes.jpg", "kind": "upload", "sample_id": None, "pages": 1},
        "options": {},
        "engines_used": ["paddle", "crnn"],
        "pages": [{
            "index": 0,
            "width": 1000,
            "height": 1000,
            "skew_deg": 0.0,
            "detector": "test",
            "timings_ms": {},
            "images": {},
            "lines": [
                {
                    "id": 0,
                    "box": [40, 40, 600, 80],
                    "quad": [[40, 40], [600, 40], [600, 80], [40, 80]],
                    "text": "1.2. Angular JS History",
                    "conf": 0.98,
                    "hypotheses": {},
                    "words": [
                        {"text": "1.2.", "conf": 0.98, "votes": {}, "support": [], "box": [40, 40, 90, 80], "flagged": False},
                        {"text": "Angular", "conf": 0.98, "votes": {}, "support": [], "box": [95, 40, 210, 80], "flagged": False},
                        {"text": "JS", "conf": 0.98, "votes": {}, "support": [], "box": [215, 40, 260, 80], "flagged": False},
                        {"text": "History", "conf": 0.98, "votes": {}, "support": [], "box": [265, 40, 380, 80], "flagged": False},
                    ],
                },
                {
                    "id": 1,
                    "box": [40, 120, 600, 160],
                    "quad": [[40, 120], [600, 120], [600, 160], [40, 160]],
                    "text": "Original OCR line",
                    "conf": 0.92,
                    "hypotheses": {},
                    "words": [
                        {"text": "Original", "conf": 0.92, "votes": {}, "support": [], "box": [40, 120, 140, 160], "flagged": False},
                        {"text": "OCR", "conf": 0.92, "votes": {}, "support": [], "box": [150, 120, 210, 160], "flagged": False},
                        {"text": "line", "conf": 0.92, "votes": {}, "support": [], "box": [220, 120, 290, 160], "flagged": False},
                    ],
                },
                {
                    "id": 2,
                    "box": [50, 220, 400, 260],
                    "quad": [[50, 220], [400, 220], [400, 260], [50, 260]],
                    "text": "duplicate inside table",
                    "conf": 0.80,
                    "hypotheses": {},
                    "words": [],
                },
            ],
            "tables": [{
                "id": "t0",
                "box": [40, 200, 500, 320],
                "rows": 2,
                "cols": 2,
                "kind": "bordered",
                "confidence": 0.99,
                "supported": True,
                "warnings": [],
                "cells": [
                    {"id": "c00", "row": 0, "col": 0, "row_span": 1, "col_span": 1, "box": [40, 200, 270, 260], "text": "t (s)", "conf": 0.99, "line_ids": []},
                    {"id": "c01", "row": 0, "col": 1, "row_span": 1, "col_span": 1, "box": [270, 200, 500, 260], "text": "0", "conf": 0.99, "line_ids": []},
                    {"id": "c10", "row": 1, "col": 0, "row_span": 1, "col_span": 1, "box": [40, 260, 270, 320], "text": "v (m/s)", "conf": 0.99, "line_ids": []},
                    {"id": "c11", "row": 1, "col": 1, "row_span": 1, "col_span": 1, "box": [270, 260, 500, 320], "text": "10", "conf": 0.99, "line_ids": []},
                ],
            }],
        }],
        "summary": {"lines": 3, "words": 4, "flagged": 0, "mean_conf": 0.95, "seconds": 0.5},
        "text": "",
        "correction": None,
        "review": {
            "decisions": {"0:1:1": {"action": "edit", "text": "Digitized", "at": "2026-12-29T12:01:00"}},
            "summary": {"decided": 1, "changed": 1, "flagged": 0, "flagged_decided": 0},
            "updated_at": "2026-12-29T12:01:00",
        },
        "ground_truth": None,
        "metrics": None,
    }
    runs.save(run)

    called_page_image = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called_page_image
        called_page_image = True
        raise AssertionError("digitized PDF must not read scanned stage images")

    monkeypatch.setattr(runs, "page_image", fail_if_called)
    r = client.get(f"/api/runs/{run_id}/export/pdf")
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF")
    assert not called_page_image

    pdf_text = _extract_pdf_text(r.content)
    assert "1.2. Angular JS History" in pdf_text
    assert "Digitized" in pdf_text
    assert "t (s)" in pdf_text
    assert "v (m/s)" in pdf_text
    assert "duplicate inside table" not in pdf_text

    # Invalid mode rejected cleanly with 422.
    r_bad = client.get(f"/api/runs/{run_id}/export/pdf?mode=invalid")
    assert r_bad.status_code == 422

    # Plain text and Markdown also interleave tables cleanly without duplicating lines inside the table.
    txt = export.to_text(run)
    assert "t (s)" in txt and "v (m/s)" in txt and "duplicate inside table" not in txt
    md = export.to_markdown(run)
    assert "| t (s) | 0 |" in md and "duplicate inside table" not in md


def test_SC_016_02_ruling_blind_line_rescue():
    """Ruling-blind rescue recovers missed top/middle/bottom lines on ruled paper while ignoring faint bleed-through and single-line strips."""
    h, w = 900, 1000
    img = np.full((h, w), 248, dtype=np.uint8)
    # Draw horizontal notebook ruling lines every 60 px and a vertical margin rule.
    for y in range(40, h, 60):
        cv2.line(img, (0, y), (w, y), 185, 1)
    cv2.line(img, (90, 0), (90, h), 175, 2)
    # Draw faint reverse-side bleed-through that should be rejected by the foreground ink gate.
    cv2.putText(img, "faint bleed through", (160, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 224, 2)
    # Draw 4 dark real handwritten-like text lines.
    ys_real = [95, 275, 515, 815]
    for idx, yb in enumerate(ys_real):
        cv2.putText(img, f"Real line number {idx} text", (130, yb), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 25, 3)

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    prep = imaging.preprocess(bgr, imaging.PreprocessOptions(deskew=False, normalize_illumination=False))

    # Simulate primary detector only returning the 2nd line (missing top, middle, and bottom).
    existing = [
        Line(id=0, box=(125, 240, 620, 290), quad=[[125, 240], [620, 240], [620, 290], [125, 290]], segments=[])
    ]
    rescued_lines, count = layout.rescue_missing_lines(existing, prep)
    assert count >= 3
    centers = sorted((ln.box[1] + ln.box[3]) / 2.0 for ln in rescued_lines)
    # Verify all 4 real lines are covered and faint bleed-through around y=140 is NOT rescued.
    for yb in ys_real:
        assert any(abs(c - (yb - 12)) < 35 for c in centers), f"Missed line near y={yb}, centers={centers}"
    assert not any(120 <= c <= 165 for c in centers), f"Bleed-through wrongly rescued: {centers}"

    # validate_lines flags top/bottom margin ink gaps when lines omit them.
    report = layout.validate_lines(existing, w, h, prep.gray)
    assert report.suspicious_missing_count >= 2

    # Single-line strip is never touched by rescue_missing_lines.
    strip = np.full((80, 900, 3), 255, dtype=np.uint8)
    cv2.putText(strip, "single line strip", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    strip_prep = imaging.preprocess(strip, imaging.PreprocessOptions(deskew=False, normalize_illumination=False))
    s_lines = [Line(id=0, box=(0, 0, 900, 80), quad=[[0, 0], [900, 0], [900, 80], [0, 80]], segments=[])]
    out_s, s_count = layout.rescue_missing_lines(s_lines, strip_prep)
    assert s_count == 0 and len(out_s) == 1


def test_SC_016_03_bordered_table_cell_ocr_and_preservation(monkeypatch):
    """Bordered tables are detected before line OCR, prose lines inside tables are excluded, and cells are read cleanly."""
    h, w = 520, 760
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Header line above", (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    xs = [60, 260, 460, 660]
    ys = [150, 230, 310]
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), (0, 0, 0), 2)
    for x in xs:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (0, 0, 0), 2)
    labels = [["t (s)", "0", "1"], ["v (m/s)", "10", "14"]]
    for r in range(2):
        for c in range(3):
            cv2.putText(img, labels[r][c], (xs[c] + 25, ys[r] + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.putText(img, "Footer line below", (60, 430), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    class FakeEng:
        name = "crnn"
        version = "4.1"
        model = "fake"
        model_hash = "fakehash"
        case_aware = True
        granularity = "line"
        decoder = "greedy"
        beam_width = 1
        input_height = 64
        top_k_beams = 1
        supports_cancel = False

        def ensure_loaded(self):
            return True

        def language_model_summary(self):
            return None

        def read(self, prep, lines, **_kw):
            # Return synthetic label by crop height/width or position.
            out = []
            for ln in lines:
                y0 = ln.box[1]
                if prep.gray.shape[0] < 130:
                    # Cell crop
                    out.append(Hypothesis("crnn", "cell", 0.95, [Token("cell", 0.95, ln.box)]))
                elif y0 < 120:
                    out.append(Hypothesis("crnn", "Header line above", 0.95, [Token("Header", 0.95)]))
                else:
                    out.append(Hypothesis("crnn", "Footer line below", 0.95, [Token("Footer", 0.95)]))
            return out

    fake_crnn = FakeEng()
    monkeypatch.setattr(pipeline.engines, "get", lambda name: fake_crnn if name == "crnn" else None)
    monkeypatch.setattr(
        pipeline,
        "detect_lines",
        lambda prep, **_kw: (
            [
                Line(id=0, box=(55, 40, 400, 85), quad=[[55, 40], [400, 40], [400, 85], [55, 85]], segments=[]),
                Line(id=1, box=(80, 170, 620, 215), quad=[[80, 170], [620, 170], [620, 215], [80, 215]], segments=[]),
                Line(id=2, box=(55, 400, 400, 445), quad=[[55, 400], [400, 400], [400, 445], [55, 445]], segments=[]),
            ],
            "fake_det",
        ),
    )

    opts = pipeline.RunOptions(
        engines=["crnn"],
        weights={"crnn": 1.0},
        detect_tables=True,
        bypass_cache=True,
    )
    res = pipeline.run_page(0, img, opts)
    # Table-overlapping raw line id=1 was filtered out of prose lines.
    assert len(res.lines) == 2
    assert len(res.tables) == 1
    assert res.tables[0]["rows"] == 2 and res.tables[0]["cols"] == 3
    assert all(c["text"] == "cell" for c in res.tables[0]["cells"])
    assert res.tables[0]["reading_order"] == 1
    assert tables.inset_cell_box((60, 150, 260, 230), w, h) == (70, 156, 250, 224)


def test_SC_016_04_coherence_score_scale_and_technical_protection():
    """Losing engine raw_conf never blindly overturns ROVER winner; technical/unit tokens stay protected."""
    assert coherence.is_protected_technical_token("m/s")
    assert coherence.is_protected_technical_token("km/h")
    assert coherence.is_protected_technical_token("TypeScript")
    assert coherence.is_protected_technical_token("ngOnInit")
    assert coherence.is_protected_technical_token("snake_case")
    assert coherence.is_protected_technical_token("CodeWithCurious.com")
    assert coherence.is_protected_technical_token("JS")
    assert coherence.is_protected_technical_token("m")
    assert not coherence.is_protected_technical_token("moving")
    assert not coherence.is_protected_technical_token("bus")

    # Simulate ROVER winner 'bus' (conf=0.70) vs losing Paddle vote 'Sus' with raw_conf=0.98.
    words = [
        Word(text="a", conf=0.99, votes={"crnn": "a", "paddle": "a"}, support=["crnn", "paddle"]),
        Word(
            text="bus",
            conf=0.70,
            votes={"crnn": "bus", "paddle": "Sus"},
            support=["crnn"],
            flagged=True,
            flag_reasons=["engine_disagreement"],
            raw_confs={"crnn": 0.85, "paddle": 0.98},
        ),
        Word(
            text="m/s",
            conf=0.60,
            votes={"crnn": "m/s", "paddle": "s"},
            support=["crnn"],
            flagged=True,
            flag_reasons=["engine_disagreement"],
            raw_confs={"crnn": 0.80, "paddle": 0.99},
        ),
    ]
    line = ConsensusLine(id=0, box=(0, 0, 100, 30), quad=[[0, 0], [100, 0], [100, 30], [0, 30]], hypotheses={}, words=words, text="a bus m/s", conf=0.76)
    out_lines, edits = coherence.rescore_lines([line], lexicon=frozenset({"a", "bus"}))
    assert out_lines[0].words[1].text == "bus", f"Wrongly flipped bus: {edits}"
    assert out_lines[0].words[2].text == "m/s", f"Wrongly altered unit m/s: {edits}"


def test_SC_016_05_dictionary_postprocess_uncertain_and_all_modes():
    """Dictionary post-processor fixes handwriting slips while protecting proper nouns, tech tokens, numbers, and repeated terms."""
    words = [
        Word(text="Their", conf=0.99, votes={}, support=[]),
        Word(text="bodies", conf=0.99, votes={}, support=[]),
        Word(text="keep", conf=0.99, votes={}, support=[]),
        Word(text="moring", conf=0.92, votes={}, support=[], flagged=False),  # high-conf OOV typo
        Word(text="because", conf=0.99, votes={}, support=[]),
        Word(text="of", conf=0.99, votes={}, support=[]),
        Word(text="grarity", conf=0.55, votes={}, support=[], flagged=True),   # low-conf OOV typo
        Word(text="inestia,", conf=0.91, votes={}, support=[], flagged=False), # high-conf OOV w/ punct
        Word(text="TypeScript", conf=0.50, votes={}, support=[], flagged=True),
        Word(text="CodeWithCurious.com", conf=0.50, votes={}, support=[], flagged=True),
        Word(text="m/s", conf=0.50, votes={}, support=[], flagged=True),
        Word(text="Misko", conf=0.50, votes={}, support=[], flagged=True),
    ]
    line = ConsensusLine(
        id=0,
        box=(0, 0, 500, 40),
        quad=[[0, 0], [500, 0], [500, 40], [0, 40]],
        hypotheses={},
        words=words,
        text=" ".join(w.text for w in words),
        conf=0.80,
    )
    out_all, edits_all = lexicon_post.correct_lines_dictionary([line], scope="all")
    tokens = [w.text for w in out_all[0].words]
    assert tokens[3] == "moving"
    assert tokens[6] == "gravity"
    assert tokens[7] == "inertia,"
    assert tokens[8] == "TypeScript"
    assert tokens[9] == "CodeWithCurious.com"
    assert tokens[10] == "m/s"
    assert tokens[11] == "Misko"
    assert all(e.backend == "dictionary" for e in edits_all)

    # Uncertain mode also catches OOV words and ignores valid common words.
    out_unc, _ = lexicon_post.correct_lines_dictionary([line], scope="uncertain")
    assert out_unc[0].words[6].text == "gravity"
    assert out_unc[0].words[0].text == "Their"

    # Rare non-core word ('hes' in words_alpha) fixed to 'his' when competing vote or context supports it.
    rare_words = [
        Word(text="get", conf=0.99, votes={}, support=[]),
        Word(text="hes", conf=0.70, votes={"paddle": "hes", "crnn": "his"}, support=["paddle"], flagged=True),
        Word(text="average", conf=0.99, votes={}, support=[]),
    ]
    rare_line = ConsensusLine(
        id=1,
        box=(0, 50, 200, 90),
        quad=[[0, 50], [200, 50], [200, 90], [0, 90]],
        hypotheses={},
        words=rare_words,
        text="get hes average",
        conf=0.89,
    )
    out_rare, _ = lexicon_post.correct_lines_dictionary(
        [rare_line],
        scope="all",
        lexicon=frozenset({"get", "hes", "his", "average"}),
    )
    assert out_rare[0].words[1].text == "his"

    # Line-initial TitleCase surname (e.g. "Hevery") is preserved in scope="all" when visual_dist >= 0.75.
    name_words = [
        Word(text="Hevery", conf=0.72, votes={}, support=[], flagged=True),
        Word(text="wrote", conf=0.99, votes={}, support=[]),
        Word(text="this", conf=0.99, votes={}, support=[]),
    ]
    name_line = ConsensusLine(
        id=2,
        box=(0, 100, 200, 140),
        quad=[[0, 100], [200, 100], [200, 140], [0, 140]],
        hypotheses={},
        words=name_words,
        text="Hevery wrote this",
        conf=0.90,
    )
    out_name, edits_name = lexicon_post.correct_lines_dictionary([name_line], scope="all")
    assert out_name[0].words[0].text == "Hevery", f"Line-initial name was mutated: {edits_name}"
