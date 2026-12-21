"""Tests for docdigitize.extract (Section 16: Structured Information Extraction)."""
from __future__ import annotations

import pytest

from docdigitize import extract, review
from docdigitize.errors import InputError


def _make_line(lid: int, text: str, y: int, confs: list[float] | None = None) -> dict:
    tokens = text.split()
    words = []
    x = 10
    for i, tok in enumerate(tokens):
        w_width = max(20, len(tok) * 10)
        c = confs[i] if confs and i < len(confs) else 0.90
        words.append({"text": tok, "conf": c, "box": [x, y, x + w_width, y + 20], "flagged": c < 0.7, "votes": {}})
        x += w_width + 8
    return {
        "id": lid,
        "box": [10, y, x, y + 20],
        "quad": [[10, y], [x, y], [x, y + 20], [10, y + 20]],
        "text": text,
        "conf": round(sum(w["conf"] for w in words) / len(words), 3) if words else 0.0,
        "hypotheses": {},
        "words": words,
    }


def _sample_run() -> dict:
    lines = [
        _make_line(0, "Quarterly Service Agreement", 10),
        _make_line(1, "Date: 2026-04-15", 40, [0.95, 0.80]),
        _make_line(2, "Signed January 12, 2024 and 12/05/2025", 70),
        _make_line(3, "Invoice INV-2026-0042 Ref: ABC-991 Order #7788 Case No. 12-A ID: X99", 100),
        _make_line(4, "Address: 123 Main Street, Suite 4B, Springfield, IL 62704", 130),
        _make_line(5, "From: Jane Doe and Dr. Robert Smith", 160),
        _make_line(6, "Website: https://example.com", 190),
        _make_line(7, "Meeting time 12:30", 220),
        _make_line(8, "Ticket code TKT-5512", 250),
    ]
    run = {
        "id": "aaaabbbbcccc",
        "version": "3.1.0",
        "created_at": "2026-04-15T12:00:00",
        "source": {"name": "agreement.pdf", "kind": "upload", "sample_id": None, "pages": 1},
        "engines_used": ["paddle"],
        "pages": [
            {
                "index": 0,
                "width": 1000,
                "height": 1400,
                "lines": lines,
                "structure": {
                    "regions": [
                        {"id": "r0", "region_type": "heading", "reading_order": 0, "line_ids": [0]},
                        {"id": "r1", "region_type": "paragraph", "reading_order": 1, "line_ids": [1, 2, 3, 4, 5, 6, 7, 8]},
                    ]
                },
                "tables": [
                    {
                        "rows": 2,
                        "cols": 2,
                        "box": [10, 300, 500, 420],
                        "supported": True,
                        "cells": [
                            {"row": 0, "col": 0, "text": "Item"},
                            {"row": 0, "col": 1, "text": "Amount"},
                            {"row": 1, "col": 0, "text": "OCR"},
                            {"row": 1, "col": 1, "text": "$100"},
                        ],
                    }
                ],
            }
        ],
        "summary": {"lines": len(lines), "words": 40, "flagged": 0, "mean_conf": 0.90, "seconds": 1.0},
        "correction": None,
        "review": None,
    }
    review.refresh(run)
    return run


def test_builtin_extractors_and_metadata() -> None:
    run = _sample_run()
    res = extract.extract_run(run, custom_fields=[{"label": "Ticket", "pattern": r"\bTKT-\d{4}\b"}])
    fields = res["fields"]
    by_type: dict[str, list[dict]] = {}
    for f in fields:
        by_type.setdefault(f["field_type"], []).append(f)

    # Title from heading region
    assert any(f["value"] == "Quarterly Service Agreement" and f["extraction_method"] == "structure_heading" for f in by_type["title"])

    # Dates
    date_vals = {f["value"] for f in by_type["date"]}
    assert "2026-04-15" in date_vals
    assert "January 12, 2024" in date_vals
    assert "12/05/2025" in date_vals

    # Reference numbers
    ref_vals = {f["value"] for f in by_type["reference_number"]}
    assert "INV-2026-0042" in ref_vals
    assert any("ABC-991" in v for v in ref_vals)
    assert any("7788" in v for v in ref_vals)
    assert any("12-A" in v for v in ref_vals)
    assert any("X99" in v for v in ref_vals)

    # Address
    assert any("123 Main Street" in f["value"] for f in by_type["address"])

    # Names
    name_vals = {f["value"] for f in by_type["name"]}
    assert "Jane Doe" in name_vals
    assert "Dr. Robert Smith" in name_vals

    # Key-value pairs exclude raw time line "Meeting time 12:30"
    kv_labels = {f["label"] for f in by_type["key_value"]}
    assert "Date" in kv_labels
    assert "Website" in kv_labels
    assert "Meeting time" not in kv_labels

    # Table summary
    assert len(by_type["table"]) == 1
    tbl = by_type["table"][0]
    assert tbl["extraction_method"] == "table_detector"
    assert tbl["source_location"]["line_id"] is None
    assert tbl["source_location"]["word_indices"] == []
    assert "2x2 table: Item | Amount" == tbl["value"]

    # Custom regex
    assert any(f["label"] == "Ticket" and f["value"] == "TKT-5512" for f in by_type["custom"])

    # Uncertainty matches 1 - confidence; source_text always populated
    for f in fields:
        assert f["uncertainty"] == pytest.approx(round(1.0 - f["confidence"], 3))
        assert f["field_id"].startswith("f_")
        assert len(f["field_id"]) == 14
        assert isinstance(f["source_text"], str) and f["source_text"]
    assert tbl["source_text"] == tbl["value"]
    assert any(
        f["value"] == "INV-2026-0042" and f["source_text"].startswith("Invoice INV-2026-0042")
        for f in by_type["reference_number"]
    )

    assert res["summary"]["total"] == len(fields)
    assert res["summary"]["unverified"] == len(fields)


def test_extract_uses_final_review_text_and_no_tables_option() -> None:
    run = _sample_run()
    # Edit date word via review.apply (line 1, word 1: "2026-04-15" -> "2026-05-01")
    review.apply(run, [{"page": 0, "line": 1, "word": 1, "action": "edit", "text": "2026-05-01"}])

    res = extract.extract_run(run, include_tables=False)
    date_vals = {f["value"] for f in res["fields"] if f["field_type"] == "date"}
    assert "2026-05-01" in date_vals
    assert "2026-04-15" not in date_vals
    assert all(f["field_type"] != "table" for f in res["fields"])


def test_top_line_title_heuristic_without_structure() -> None:
    run = _sample_run()
    del run["pages"][0]["structure"]
    res = extract.extract_run(run)
    titles = [f for f in res["fields"] if f["field_type"] == "title"]
    assert len(titles) == 1
    assert titles[0]["extraction_method"] == "top_line_heuristic"
    assert titles[0]["value"] == "Quarterly Service Agreement"


def test_verify_field_and_preserve_across_reextract() -> None:
    run = _sample_run()
    run["extraction"] = extract.extract_run(run)
    date_field = next(f for f in run["extraction"]["fields"] if f["value"] == "2026-04-15" and f["field_type"] == "date")
    ref_field = next(f for f in run["extraction"]["fields"] if f["value"] == "INV-2026-0042")

    extract.verify_field(run, date_field["field_id"], "verified")
    extract.verify_field(run, ref_field["field_id"], "edited", "INV-2026-0043")

    assert run["extraction"]["summary"]["verified"] == 1
    assert run["extraction"]["summary"]["edited"] == 1

    # Re-extract should preserve verified and edited states for matching field_ids
    re_ext = extract.extract_run(run)
    by_id = {f["field_id"]: f for f in re_ext["fields"]}
    assert by_id[date_field["field_id"]]["verification_status"] == "verified"
    assert by_id[date_field["field_id"]]["verified_value"] is None
    assert by_id[ref_field["field_id"]]["verification_status"] == "edited"
    assert by_id[ref_field["field_id"]]["verified_value"] == "INV-2026-0043"
    assert re_ext["summary"]["verified"] == 1
    assert re_ext["summary"]["edited"] == 1


def test_custom_regex_validation_and_redos_rejection() -> None:
    run = _sample_run()
    # Invalid regex syntax
    with pytest.raises(InputError):
        extract.extract_run(run, custom_fields=[{"label": "Bad", "pattern": "[unclosed"}])

    # ReDoS patterns (including bypass regressions)
    for bad in (
        r"(\w+)+",
        r"(a+)+",
        r"(.*)*",
        r"([^x]+)+",
        r"(a|aa)+",
        r"((a+)b)+",
        r"(a|\S\S)+z",
        r"(?i)(a|AA)+z",
        r"(?i:a|AA)+z",
        r"(a|b|\x61\x61)+z",
        r"a+a+a+a+a+a+a+a+a+a+z",
        r"(a+)(?:b|\1)+z",
        r"(a+)\1+z",
        r"(?P<g>a+)(?P=g)+z",
        r"\w+\w+",
    ):
        with pytest.raises(InputError):
            extract.extract_run(run, custom_fields=[{"label": "Slow", "pattern": bad}])

    # Bad label / type / count
    with pytest.raises(InputError):
        extract.extract_run(run, custom_fields=[{"label": "  ", "pattern": r"\d+"}])
    with pytest.raises(InputError):
        extract.extract_run(run, custom_fields=[{"label": "X", "pattern": r"\d+", "field_type": "unknown"}])
    with pytest.raises(InputError):
        extract.extract_run(run, custom_fields=[{"label": f"L{i}", "pattern": r"\d+"} for i in range(21)])


def test_verify_field_validation_errors() -> None:
    run = _sample_run()
    with pytest.raises(InputError):
        extract.verify_field(run, "f_000000000000", "verified")

    run["extraction"] = extract.extract_run(run)
    fid = run["extraction"]["fields"][0]["field_id"]

    with pytest.raises(InputError):
        extract.verify_field(run, fid, "bogus")
    with pytest.raises(InputError):
        extract.verify_field(run, fid, "edited", "   ")
    with pytest.raises(InputError):
        extract.verify_field(run, fid, "edited", "x" * 501)
    with pytest.raises(InputError):
        extract.verify_field(run, "f_nonexistent0", "rejected")


def test_reading_order_none_and_non_dict_region() -> None:
    run = _sample_run()
    run["pages"][0]["structure"]["regions"] = [
        "bad-region",
        {"id": "r0", "region_type": "heading", "reading_order": None, "line_ids": [0]},
        {"id": "r1", "region_type": "paragraph", "reading_order": 1, "line_ids": [1]},
    ]
    res = extract.extract_run(run)
    titles = [f for f in res["fields"] if f["field_type"] == "title"]
    assert len(titles) == 1
    assert titles[0]["value"] == "Quarterly Service Agreement"
    assert titles[0]["source_text"] == "Quarterly Service Agreement"


def test_custom_match_and_line_char_caps() -> None:
    run = _sample_run()
    many_tokens = " ".join(f"X{i}" for i in range(40))
    long_line = ("a" * (extract.MAX_CUSTOM_LINE_CHARS + 50)) + " ENDMARKER"
    run["pages"][0]["lines"] = [
        _make_line(0, many_tokens, 10),
        _make_line(1, long_line, 40),
    ]
    review.refresh(run)
    res = extract.extract_run(
        run,
        custom_fields=[
            {"label": "Tok", "pattern": r"\bX\d+\b"},
            {"label": "End", "pattern": r"ENDMARKER"},
        ],
    )
    tok_fields = [f for f in res["fields"] if f["label"] == "Tok"]
    end_fields = [f for f in res["fields"] if f["label"] == "End"]
    assert len(tok_fields) == extract.MAX_CUSTOM_MATCHES_PER_PAGE
    assert end_fields == []
