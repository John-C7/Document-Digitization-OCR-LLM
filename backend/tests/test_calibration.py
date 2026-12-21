"""Unit tests for uncertainty detection, confidence calibration, and review metrics."""
from __future__ import annotations

import math

import pytest

from docdigitize import metrics, rover
from docdigitize.model import Word


def _nll(confs: list[float], correct: list[bool]) -> float:
    total = 0.0
    for c, ok in zip(confs, correct):
        p = max(1e-6, min(1.0 - 1e-6, c))
        y = 1.0 if ok else 0.0
        total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
    return total / len(confs)


def test_word_agreement_computes_engine_fraction():
    assert rover.word_agreement({}, []) == 0.0
    assert rover.word_agreement({"paddle": "hello", "crnn": "HELLO"}, ["paddle", "crnn"]) == 1.0
    assert rover.word_agreement({"paddle": "hello", "crnn": None, "tesseract": "hello"}, ["paddle", "tesseract"]) == round(2 / 3, 4)
    assert rover.word_agreement({"paddle": "hello", "crnn": None}, ["paddle"]) == 0.5
    # Duplicate entries in support are deduplicated.
    assert rover.word_agreement({"paddle": "hello", "crnn": "hallo"}, ["paddle", "paddle"]) == 0.5


def test_flag_word_reasons_covers_all_reason_codes():
    lx = frozenset({"hello", "world", "first"})

    clean = Word("hello", 0.95, {"paddle": "hello", "crnn": "HELLO"}, ["paddle", "crnn"])
    assert rover.flag_word_reasons(clean, lx, agreement=1.0) == []

    # Punctuation/case-only differences are not engine disagreement.
    punct = Word("hello,", 0.95, {"paddle": "hello,", "crnn": "HELLO"}, ["paddle", "crnn"])
    assert rover.flag_word_reasons(punct, lx, agreement=1.0) == []

    low = Word("hello", 0.4, {"paddle": "hello", "crnn": "HELLO"}, ["paddle", "crnn"])
    assert rover.flag_word_reasons(low, lx, agreement=1.0) == ["low_confidence"]

    disagree = Word("hello", 0.7, {"paddle": "hello", "crnn": "HALLO"}, ["paddle"])
    assert "engine_disagreement" in rover.flag_word_reasons(disagree, lx, agreement=0.5)

    unilat = Word("hello", 0.75, {"paddle": "hello", "crnn": None}, ["paddle"])
    assert rover.flag_word_reasons(unilat, lx, agreement=0.5) == ["engine_disagreement", "unilateral_insertion"]
    assert rover.flag_word_reasons(unilat, lx, agreement=None) == ["unilateral_insertion"]

    oov = Word("zqxjwk", 0.9, {"paddle": "zqxjwk", "crnn": "ZQXJWK"}, ["paddle", "crnn"])
    assert rover.flag_word_reasons(oov, lx, agreement=1.0) == ["oov"]

    # Pure numbers and short words are not flagged as OOV.
    num = Word("2025", 0.95, {"paddle": "2025", "crnn": "2025"}, ["paddle", "crnn"])
    assert rover.flag_word_reasons(num, lx, agreement=1.0) == []
    ordinal = Word("1st", 0.95, {"paddle": "1st", "crnn": "1ST"}, ["paddle", "crnn"])
    assert rover.flag_word_reasons(ordinal, lx, agreement=1.0) == []

    # Suspicious characters: mixed alpha+digit, repeated punct, replacement char.
    for bad in ("th3", "rn1", "0O", "hello;;", "wait..", "a\ufffdb"):
        w = Word(bad, 0.95, {"paddle": bad, "crnn": bad}, ["paddle", "crnn"])
        assert "suspicious_chars" in rover.flag_word_reasons(w, lx, agreement=1.0), f"expected suspicious_chars for {bad}"

    # Ellipsis is allowed.
    ell = Word("wait...", 0.95, {"paddle": "wait...", "crnn": "WAIT..."}, ["paddle", "crnn"])
    assert "suspicious_chars" not in rover.flag_word_reasons(ell, lx, agreement=1.0)

    # Unlikely boundary: very long unhyphenated token or awkward internal punctuation.
    long_tok = Word("a" * 24, 0.95, {"paddle": "a" * 24, "crnn": "A" * 24}, ["paddle", "crnn"])
    assert "unlikely_boundary" in rover.flag_word_reasons(long_tok, lx, agreement=1.0)
    merged_comma = Word("hello,world", 0.95, {"paddle": "hello,world", "crnn": "HELLO,WORLD"}, ["paddle", "crnn"])
    assert "unlikely_boundary" in rover.flag_word_reasons(merged_comma, lx, agreement=1.0)
    money = Word("1,000", 0.95, {"paddle": "1,000", "crnn": "1,000"}, ["paddle", "crnn"])
    assert "unlikely_boundary" not in rover.flag_word_reasons(money, lx, agreement=1.0)


def test_word_risk_score_bounds_and_monotonicity():
    w_hi = Word("hello", 1.0, {"paddle": "hello"}, ["paddle"])
    w_lo = Word("hello", 0.3, {"paddle": "hello"}, ["paddle"])
    assert rover.word_risk_score(w_hi, []) == 0.0
    r_hi = rover.word_risk_score(w_hi, ["engine_disagreement"])
    r_lo = rover.word_risk_score(w_lo, ["engine_disagreement"])
    assert r_lo > r_hi > 0.0

    # Higher document importance increases score, clamped at 1.0.
    r_std = rover.word_risk_score(w_lo, ["low_confidence"], doc_importance=1.0)
    r_imp = rover.word_risk_score(w_lo, ["low_confidence"], doc_importance=1.5)
    assert r_imp > r_std
    assert rover.word_risk_score(w_lo, ["engine_disagreement", "suspicious_chars", "unilateral_insertion", "oov"], doc_importance=2.0) == 1.0
    assert rover.word_risk_score(w_lo, ["low_confidence"], doc_importance=0.0) == 0.0


def test_calibrate_confidence_identity_scaling_and_clamping():
    for p in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        assert rover.calibrate_confidence(p, temperature=1.0, bias=0.0) == round(p, 4)

    # Higher temperature softens overconfident probabilities toward 0.5.
    assert rover.calibrate_confidence(0.9, temperature=2.0) < 0.9
    assert rover.calibrate_confidence(0.9, temperature=2.0) > 0.5
    assert rover.calibrate_confidence(0.1, temperature=2.0) > 0.1
    assert rover.calibrate_confidence(0.1, temperature=2.0) < 0.5

    # Positive bias shifts probability upward.
    assert rover.calibrate_confidence(0.5, temperature=1.0, bias=1.0) > 0.5

    # Edge values do not raise math domain errors.
    assert 0.0 <= rover.calibrate_confidence(0.0) <= 1.0
    assert 0.0 <= rover.calibrate_confidence(1.0) <= 1.0


def test_fit_temperature_improves_nll_on_overconfident_data():
    # Empty and degenerate inputs return 1.0.
    assert rover.fit_temperature([], []) == 1.0
    assert rover.fit_temperature([0.9, 0.8], [True, True]) == 1.0
    assert rover.fit_temperature([0.9, 0.8], [False, False]) == 1.0

    # Strongly overconfident model: predicts 0.95 when true accuracy is ~0.6.
    confs = [0.95] * 60 + [0.95] * 40
    correct = [True] * 60 + [False] * 40
    temp = rover.fit_temperature(confs, correct)
    assert temp > 1.5
    cal = [rover.calibrate_confidence(c, temperature=temp) for c in confs]
    assert _nll(cal, correct) < _nll(confs, correct)

    # Mismatched lengths raise ValueError.
    with pytest.raises(ValueError):
        rover.fit_temperature([0.5], [True, False])


def test_annotate_word_returns_step3_ready_dict():
    lx = frozenset({"hello", "world"})
    w = Word("hello", 0.55, {"paddle": "hello", "crnn": "HALLO"}, ["paddle"])
    raw_confs = {"paddle": 0.9, "crnn": 0.7}
    ann = rover.annotate_word(w, lx, raw_confs=raw_confs, temperature=1.5)
    assert set(ann.keys()) == {"raw_confs", "agreement", "calibrated_conf", "flag_reasons", "risk_score"}
    assert ann["raw_confs"] == raw_confs and ann["raw_confs"] is not raw_confs
    assert ann["agreement"] == 0.5
    assert ann["calibrated_conf"] == rover.calibrate_confidence(0.55, temperature=1.5)
    assert "low_confidence" in ann["flag_reasons"]
    assert "engine_disagreement" in ann["flag_reasons"]
    assert 0.0 < ann["risk_score"] <= 1.0


def test_calibration_and_reliability_metrics():
    assert metrics.expected_calibration_error([], []) == 0.0
    assert metrics.brier_score([], []) == 0.0
    assert len(metrics.reliability_diagram([], [], n_bins=5)) == 5

    # Perfectly calibrated single-bin case (avg_conf == accuracy == 0.8).
    confs = [0.8] * 10
    correct = [True] * 8 + [False] * 2
    assert metrics.expected_calibration_error(confs, correct, n_bins=10) == 0.0
    assert metrics.brier_score(confs, correct) == 0.16

    diag = metrics.reliability_diagram(confs, correct, n_bins=10)
    assert len(diag) == 10
    bin8 = diag[8]
    assert bin8["count"] == 10
    assert bin8["avg_conf"] == 0.8
    assert bin8["accuracy"] == 0.8
    assert bin8["gap"] == 0.0
    assert set(bin8.keys()) == {"bin_low", "bin_high", "count", "avg_conf", "accuracy", "gap"}

    # Overconfident case has positive ECE and higher Brier score.
    over_confs = [0.95] * 10
    assert metrics.expected_calibration_error(over_confs, correct) == 0.15
    assert metrics.brier_score(over_confs, correct) > metrics.brier_score(confs, correct)

    # Validation checks.
    with pytest.raises(ValueError):
        metrics.expected_calibration_error([0.5], [True, False])
    with pytest.raises(ValueError):
        metrics.reliability_diagram([0.5], [True], n_bins=0)
    with pytest.raises(ValueError):
        metrics.brier_score([0.5], [])


def test_review_metrics_summary():
    empty = metrics.review_metrics([], [])
    assert empty == {
        "total": 0,
        "flagged_count": 0,
        "wrong_count": 0,
        "flagged_pct": 0.0,
        "error_recall": 0.0,
        "error_precision": 0.0,
        "remaining_errors": 0,
        "high_conf_errors": 0,
        "high_conf_error_rate": 0.0,
    }

    flagged = [True, True, True, False, False, False, False, False, False, False]
    wrong = [True, True, False, True, False, False, False, False, False, False]
    res = metrics.review_metrics(flagged, wrong)
    assert res["total"] == 10
    assert res["flagged_count"] == 3
    assert res["wrong_count"] == 3
    assert res["flagged_pct"] == 0.3
    assert res["error_recall"] == round(2 / 3, 4)
    assert res["error_precision"] == round(2 / 3, 4)
    assert res["remaining_errors"] == 1
    assert res["high_conf_errors"] == 1
    assert res["high_conf_error_rate"] == round(1 / 7, 4)

    with pytest.raises(ValueError):
        metrics.review_metrics([True], [True, False])


def test_review_fixes_non_finite_and_benign_tokens():
    lx = frozenset({"hello", "world", "first"})
    # Benign alphanumeric tokens, multi-apostrophe names/contractions, and proper nouns.
    for benign in ("1990s", "10kg", "12pm", "3D", "v2", "A4", "COVID-19", "1st-class", "O'Connor's", "couldn't've", "Shakespeare"):
        w = Word(benign, 0.95, {"paddle": benign, "crnn": benign.upper()}, ["paddle", "crnn"])
        reasons = rover.flag_word_reasons(w, lx, agreement=1.0)
        assert "suspicious_chars" not in reasons, f"unexpected suspicious_chars for {benign}"
        assert "unlikely_boundary" not in reasons, f"unexpected unlikely_boundary for {benign}"
        assert "oov" not in reasons, f"unexpected oov for {benign}"

    # Non-finite values are rejected instead of silently clamping to 1.0.
    with pytest.raises(ValueError):
        rover.calibrate_confidence(float("nan"))
    with pytest.raises(ValueError):
        rover.calibrate_confidence(0.8, temperature=0.0)
    with pytest.raises(ValueError):
        rover.calibrate_confidence(0.8, bias=float("nan"))
    with pytest.raises(ValueError):
        rover.word_risk_score(Word("hello", float("nan"), {}, []), [])
    with pytest.raises(ValueError):
        rover.fit_temperature([float("nan"), 0.5], [True, False])
    with pytest.raises(ValueError):
        metrics.reliability_diagram([float("nan")], [True])
    with pytest.raises(ValueError):
        metrics.expected_calibration_error([float("inf")], [True])
    with pytest.raises(ValueError):
        metrics.brier_score([float("nan")], [False])
