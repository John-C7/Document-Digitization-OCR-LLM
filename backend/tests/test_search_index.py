"""Tests for docdigitize.search_index (Section 15: Searchable Document Collections)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from docdigitize import review, search_index
from docdigitize.errors import InputError


def _make_run(
    run_id: str,
    name: str,
    lines: list[dict],
    *,
    created_at: str = "2026-12-20T10:00:00",
    engines_used: list[str] | None = None,
    mean_conf: float = 0.92,
    correction: dict | None = None,
    review_state: dict | None = None,
) -> dict:
    total_words = sum(len(line["words"]) for line in lines)
    run = {
        "id": run_id,
        "version": "3.1.0",
        "created_at": created_at,
        "source": {"name": name, "kind": "upload", "sample_id": None, "pages": 1},
        "engines_used": engines_used if engines_used is not None else ["paddle", "tesseract"],
        "pages": [
            {
                "index": 0,
                "width": 1000,
                "height": 1400,
                "skew_deg": 0.0,
                "detector": "db",
                "timings_ms": {},
                "images": {"original": f"/api/runs/{run_id}/pages/0/original.jpg"},
                "lines": lines,
            }
        ],
        "summary": {
            "lines": len(lines),
            "words": total_words,
            "flagged": sum(1 for ln in lines for w in ln["words"] if w.get("flagged")),
            "mean_conf": mean_conf,
            "seconds": 1.2,
        },
        "text": "\n".join(ln["text"] for ln in lines),
        "correction": correction,
        "review": review_state,
        "ground_truth": None,
        "metrics": None,
    }
    review.refresh(run)
    return run


def _word(text: str, box: list[float] | None, conf: float = 0.95, flagged: bool = False) -> dict:
    return {"text": text, "conf": conf, "box": box, "flagged": flagged, "votes": {}}


def _line(lid: int, text: str, words: list[dict], box: list[float] | None = None) -> dict:
    return {
        "id": lid,
        "box": box or [10, 20, 400, 60],
        "quad": [[10, 20], [400, 20], [400, 60], [10, 60]],
        "text": text,
        "conf": 0.95,
        "hypotheses": {},
        "words": words,
    }


def _write_run(runs_dir: Path, run: dict) -> Path:
    d = runs_dir / run["id"]
    d.mkdir(parents=True, exist_ok=True)
    p = d / "run.json"
    p.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    return p


def test_index_run_and_remove_run(tmp_path: Path) -> None:
    r1 = _make_run(
        "000000000001",
        "alpha.png",
        [_line(0, "Optical character recognition", [
            _word("Optical", [10, 20, 80, 50]),
            _word("character", [90, 20, 190, 50]),
            _word("recognition", [200, 20, 320, 50]),
        ])],
    )
    _write_run(tmp_path, r1)
    search_index.index_run(tmp_path, r1)

    idx_path = tmp_path / ".search_index.json"
    assert idx_path.exists()

    res = search_index.search_collection(tmp_path, "recognition", mode="lexical")
    assert res["total_indexed"] == 1
    assert len(res["results"]) == 1
    assert res["results"][0]["id"] == "000000000001"
    assert res["results"][0]["hits"] == 1

    # Remove run from disk and index
    (tmp_path / "000000000001" / "run.json").unlink()
    search_index.remove_run(tmp_path, "000000000001")
    res_after = search_index.search_collection(tmp_path, "recognition", mode="lexical")
    assert res_after["total_indexed"] == 0
    assert res_after["results"] == []


def test_sync_after_review_and_correction(tmp_path: Path) -> None:
    r1 = _make_run(
        "000000000002",
        "letter.png",
        [_line(0, "Dear Sir", [
            _word("Dear", [10, 10, 60, 40]),
            _word("Sir", [70, 10, 120, 40], flagged=True),
        ])],
    )
    search_index.index_run(tmp_path, r1)
    _write_run(tmp_path, r1)

    assert len(search_index.search_collection(tmp_path, "Sir", mode="lexical")["results"]) == 1

    # Apply LLM correction changing "Sir" -> "Madam"
    r1["correction"] = {"mode": "constrained", "provider": "test", "model": "m1", "changed_words": 1, "pages": {"0": ["Dear Madam"]}}
    review.refresh(r1)
    search_index.index_run(tmp_path, r1)

    assert search_index.search_collection(tmp_path, "Sir", mode="lexical")["results"] == []
    madam = search_index.search_collection(tmp_path, "Madam", mode="lexical")["results"]
    assert len(madam) == 1
    assert madam[0]["corrected"] is True

    # Apply human review overriding "Madam" -> "Excellency"
    review.apply(r1, [{"page": 0, "line": 0, "word": 1, "action": "edit", "text": "Excellency"}])
    search_index.index_run(tmp_path, r1)

    assert search_index.search_collection(tmp_path, "Madam", mode="lexical")["results"] == []
    exc = search_index.search_collection(tmp_path, "Excellency", mode="lexical")["results"]
    assert len(exc) == 1
    assert exc[0]["reviewed"] == [1, 1]


def test_lexical_accent_quote_insensitive_and_union_boxes(tmp_path: Path) -> None:
    r1 = _make_run(
        "000000000003",
        "cafe.png",
        [_line(
            7,
            "Station’s café invoice",
            [
                _word("Station’s", [10, 20, 90, 50]),
                _word("café", [100, 20, 150, 55]),
                _word("invoice", [160, 20, 240, 50]),
            ],
            box=[5, 15, 250, 60],
        )],
    )
    _write_run(tmp_path, r1)
    search_index.rebuild_index(tmp_path)

    res = search_index.search_collection(tmp_path, "station's cafe", mode="lexical")
    assert len(res["results"]) == 1
    item = res["results"][0]
    assert item["match"]["hit"] == "Station’s café"
    assert len(item["locations"]) == 1
    loc = item["locations"][0]
    assert loc["page"] == 0
    assert loc["line_id"] == 7
    assert loc["li"] == 0
    assert loc["word_index"] == 0
    assert loc["last_word"] == 1
    # Union of [10, 20, 90, 50] and [100, 20, 150, 55]
    assert loc["box"] == [10.0, 20.0, 150.0, 55.0]
    assert loc["snippet"]["hit"] == "Station’s café"


def test_lexical_fallback_to_line_box_when_word_boxes_missing(tmp_path: Path) -> None:
    r1 = _make_run(
        "000000000004",
        "nobox.png",
        [_line(3, "Archived ledger", [
            _word("Archived", None),
            _word("ledger", None),
        ], box=[12, 34, 210, 78])],
    )
    _write_run(tmp_path, r1)
    res = search_index.search_collection(tmp_path, "ledger", mode="lexical")
    assert res["results"][0]["locations"][0]["box"] == [12, 34, 210, 78]


def test_semantic_typo_tolerance_and_hybrid_boost(tmp_path: Path) -> None:
    r_exact = _make_run(
        "000000000005",
        "exact.png",
        [_line(0, "Optical recognition pipeline", [
            _word("Optical", [0, 0, 50, 20]),
            _word("recognition", [60, 0, 150, 20]),
            _word("pipeline", [160, 0, 230, 20]),
        ])],
    )
    r_other = _make_run(
        "000000000006",
        "other.png",
        [_line(0, "Grocery receipt banana", [
            _word("Grocery", [0, 0, 50, 20]),
            _word("receipt", [60, 0, 120, 20]),
            _word("banana", [130, 0, 190, 20]),
        ])],
    )
    _write_run(tmp_path, r_exact)
    _write_run(tmp_path, r_other)
    search_index.rebuild_index(tmp_path)

    # Typo query should match r_exact semantically via char 3-gram overlap
    sem = search_index.search_collection(tmp_path, "recagnition", mode="semantic")
    assert len(sem["results"]) == 1
    assert sem["results"][0]["id"] == "000000000005"
    assert sem["results"][0]["score"] > 0
    assert len(sem["results"][0]["locations"]) == 1
    assert sem["results"][0]["locations"][0]["word_index"] == 1

    # Hybrid mode boosts exact lexical hit above pure semantic score
    hyb_exact = search_index.search_collection(tmp_path, "recognition", mode="hybrid")
    assert hyb_exact["results"][0]["id"] == "000000000005"
    assert hyb_exact["results"][0]["score"] > 1.0


def test_metadata_filters_and_empty_query(tmp_path: Path) -> None:
    r1 = _make_run(
        "000000000010",
        "Invoice_Jan.pdf",
        [_line(0, "Total due", [_word("Total", [0, 0, 40, 20]), _word("due", [50, 0, 90, 20])])],
        created_at="2026-12-20T09:00:00",
        engines_used=["paddle"],
        mean_conf=0.80,
    )
    r2 = _make_run(
        "000000000020",
        "Report_Dec.pdf",
        [_line(0, "Annual report", [_word("Annual", [0, 0, 40, 20]), _word("report", [50, 0, 90, 20])])],
        created_at="2026-12-22T23:59:59",
        engines_used=["tesseract", "easyocr"],
        mean_conf=0.95,
        correction={"mode": "constrained", "provider": "p", "model": "m", "changed_words": 0, "pages": {"0": ["Annual report"]}},
    )
    review.apply(r2, [{"page": 0, "line": 0, "word": 0, "action": "accept"}])
    _write_run(tmp_path, r1)
    _write_run(tmp_path, r2)

    # Empty query returns newest first with score 0.0 and empty locations
    all_res = search_index.search_collection(tmp_path, "")
    assert [r["id"] for r in all_res["results"]] == ["000000000020", "000000000010"]
    assert all(r["score"] == 0.0 and r["locations"] == [] for r in all_res["results"])

    assert [r["id"] for r in search_index.search_collection(tmp_path, doc_id="000000000010")["results"]] == ["000000000010"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, name_filter="invoice")["results"]] == ["000000000010"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, date_from="2026-12-22")["results"]] == ["000000000020"]
    # date_to="2026-12-22" must include "2026-12-22T23:59:59"
    assert len(search_index.search_collection(tmp_path, date_to="2026-12-22")["results"]) == 2
    assert [r["id"] for r in search_index.search_collection(tmp_path, corrected=True)["results"]] == ["000000000020"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, corrected=False)["results"]] == ["000000000010"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, reviewed=True)["results"]] == ["000000000020"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, reviewed=False)["results"]] == ["000000000010"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, engine="easyocr")["results"]] == ["000000000020"]
    assert [r["id"] for r in search_index.search_collection(tmp_path, min_conf=0.9)["results"]] == ["000000000020"]


def test_corrupt_index_and_non_run_dirs_auto_rebuild(tmp_path: Path) -> None:
    r1 = _make_run(
        "abcdef123456",
        "valid.png",
        [_line(0, "Hello world", [_word("Hello", [0, 0, 50, 20]), _word("world", [60, 0, 110, 20])])],
    )
    _write_run(tmp_path, r1)

    # Non-hex directory like batches/ and corrupt run dir should be ignored
    batches = tmp_path / "batches"
    batches.mkdir()
    (batches / "run.json").write_text(json.dumps({"id": "batches", "pages": []}), encoding="utf-8")

    corrupt_run = tmp_path / "111111111111"
    corrupt_run.mkdir()
    (corrupt_run / "run.json").write_text("{not valid json", encoding="utf-8")

    # Write corrupt .search_index.json
    (tmp_path / ".search_index.json").write_text("{broken", encoding="utf-8")

    res = search_index.search_collection(tmp_path, "world", mode="lexical")
    assert res["total_indexed"] == 1
    assert res["results"][0]["id"] == "abcdef123456"

    # Corrupt index file should have been replaced with valid JSON
    rebuilt = json.loads((tmp_path / ".search_index.json").read_text(encoding="utf-8"))
    assert list(rebuilt["docs"].keys()) == ["abcdef123456"]


def test_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", mode="fuzzy")
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", limit=0)
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", limit=201)
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", date_from="20-12-2026")
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", date_to="2026-13-45")
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", min_conf=1.5)
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", min_conf=-0.1)
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", min_conf=float("nan"))
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", min_conf=float("inf"))
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", date_from="2026-12-23", date_to="2026-12-22")
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "ok", date_from="2026-12-22T15:00:00", date_to="2026-12-22T09:00:00")
    with pytest.raises(InputError):
        search_index.search_collection(tmp_path, "x" * 101)
    with pytest.raises(InputError):
        search_index.index_run(tmp_path, {"id": "not-hex", "pages": []})


def test_external_run_modification_reconciled(tmp_path: Path) -> None:
    import os

    r1 = _make_run(
        "0000000000aa",
        "mutable.png",
        [_line(0, "Original phrase", [_word("Original", [0, 0, 60, 20]), _word("phrase", [70, 0, 120, 20])])],
    )
    run_file = _write_run(tmp_path, r1)
    search_index.rebuild_index(tmp_path)

    res1 = search_index.search_collection(tmp_path, "Original", mode="lexical")
    assert len(res1["results"]) == 1
    assert "_run_mtime_ns" not in res1["results"][0]
    assert "_run_size" not in res1["results"][0]

    # Externally modify run.json with new content and ensure mtime_ns advances
    old_st = run_file.stat()
    r1_mod = _make_run(
        "0000000000aa",
        "mutable.png",
        [_line(0, "Updated content here", [
            _word("Updated", [0, 0, 60, 20]),
            _word("content", [70, 0, 120, 20]),
            _word("here", [130, 0, 170, 20]),
        ])],
    )
    run_file.write_text(json.dumps(r1_mod, ensure_ascii=False), encoding="utf-8")
    os.utime(run_file, ns=(old_st.st_atime_ns, old_st.st_mtime_ns + 1_000_000_000))

    assert search_index.search_collection(tmp_path, "Original", mode="lexical")["results"] == []
    res2 = search_index.search_collection(tmp_path, "Updated", mode="lexical")
    assert len(res2["results"]) == 1
    assert res2["results"][0]["id"] == "0000000000aa"


def test_limit_truncation_and_multiline_lexical_hit(tmp_path: Path) -> None:
    for i in range(4):
        rid = f"0000000000b{i}"
        r = _make_run(
            rid,
            f"doc_{i}.png",
            [
                _line(0, "Hello alpha", [_word("Hello", [0, 0, 40, 20]), _word("alpha", [50, 0, 90, 20])]),
                _line(1, "beta world", [_word("beta", [0, 30, 40, 50]), _word("world", [50, 30, 90, 50])]),
            ],
            created_at=f"2026-12-20T10:0{i}:00",
        )
        _write_run(tmp_path, r)
    search_index.rebuild_index(tmp_path)

    # limit truncation
    limited = search_index.search_collection(tmp_path, "", limit=2)
    assert limited["total_indexed"] == 4
    assert len(limited["results"]) == 2

    # Multi-line lexical phrase spans line 0 ("alpha") and line 1 ("beta")
    ml = search_index.search_collection(tmp_path, "alpha beta", mode="lexical", limit=2)
    assert len(ml["results"]) == 2
    hit = ml["results"][0]
    assert hit["locations"] == []
    assert hit["match"]["hit"] == "alpha beta"
    assert hit["hits"] == 1
