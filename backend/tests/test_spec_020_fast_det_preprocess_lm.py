"""Tests for Spec 020: fast alias-free preprocessing, ONNX DBNet tuning, zone-sliced rescue,
extended word_class, fast pruned LM beam search, and character 5-gram OOV scoring.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from docdigitize import onnx_det
from docdigitize.imaging import (
    PreprocessOptions,
    estimate_skew,
    normalize_illumination,
    preprocess,
    sauvola,
)
from docdigitize.layout import rescue_missing_lines
from docdigitize.model import Line
from htr_pipeline.reader.ctc import ctc_prefix_beam_search_raw_top_k
from htr_pipeline.reader.lm import (
    ArpaModel,
    CharNgramModel,
    ctc_lm_beam_search,
    rescore_beams_with_lm,
    word_class,
)

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models")]
import build_lm  # noqa: E402


def _line(line_id: int, box: tuple[int, int, int, int]) -> Line:
    x0, y0, x1, y1 = box
    return Line(
        id=line_id,
        box=box,
        quad=[[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]],
        segments=[{"box": box, "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": "", "score": None, "words": []}],
    )


def _old_sauvola_f64(gray: np.ndarray, window: int = 31, k: float = 0.2) -> np.ndarray:
    g = gray.astype(np.float64)
    mean = cv2.boxFilter(g, -1, (window, window))
    sq = cv2.boxFilter(g * g, -1, (window, window))
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    t = mean * (1 + k * (std / 128 - 1))
    return np.where(g > t, 255, 0).astype(np.uint8)


def test_SC_020_01_alias_free_skew_and_fast_sauvola_parity():
    # Upright bright page surrounded by a solid dark desk border (historically triggered +-26.6° lattice Moire
    # under forward-mapped coordinate projection).
    desk = np.full((800, 760), 18, dtype=np.uint8)
    desk[40:760, 170:720] = 242
    for y in range(90, 710, 48):
        cv2.putText(desk, "Thank you for being a member", (195, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 25, 2, cv2.LINE_AA)
    assert estimate_skew(desk) == 0.0

    # Wide-angle tilted page still recovers within 0.8°.
    clean = np.full((700, 1000), 248, dtype=np.uint8)
    for y in range(120, 580, 58):
        cv2.putText(clean, "Handwritten line angle test", (150, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 25, 2, cv2.LINE_AA)
    m = cv2.getRotationMatrix2D((500.0, 350.0), 18.0, 0.82)
    tilted = cv2.warpAffine(clean, m, (1000, 700), flags=cv2.INTER_CUBIC, borderValue=248)
    assert abs(estimate_skew(tilted) + 18.0) <= 0.8

    # float32 Sauvola achieves >= 99.95% pixel agreement with float64 on a textured page.
    rng = np.random.default_rng(20)
    noisy = np.clip(clean.astype(np.int16) + rng.integers(-12, 13, clean.shape), 0, 255).astype(np.uint8)
    s_old = _old_sauvola_f64(noisy)
    s_new = sauvola(noisy)
    assert s_new.dtype == np.uint8
    assert float((s_old == s_new).mean()) >= 0.9995

    # Full-page uneven illumination is flattened while clean page returns identical copy.
    grad = np.linspace(120, 245, 900)[None, :].repeat(640, axis=0).astype(np.uint8)
    cv2.putText(grad, "Shadowed notebook page", (80, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 25, 3, cv2.LINE_AA)
    normed = normalize_illumination(grad)
    assert abs(float(normed[:, 20:50].mean()) - float(normed[:, -50:-20].mean())) < 18.0
    prep = preprocess(cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR), PreprocessOptions())
    assert prep.quality is not None and "normalize_illumination" in prep.applied_stages
    assert np.array_equal(normalize_illumination(clean), clean)


def test_SC_020_02_onnx_dbnet_norm_parity_clamp_and_zone_rescue(monkeypatch):
    # Fused NCHW norm matches reference 3-copy math within 1e-5.
    rng = np.random.default_rng(202)
    img = rng.integers(0, 256, (500, 700, 3), dtype=np.uint8)
    t_new, sx, sy = onnx_det.preprocess_dbnet(img, max_side_len=2048)
    resized, sx_ref, sy_ref = onnx_det._resize_for_dbnet(img, max_side_len=2048)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    t_ref = np.transpose((resized.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1))[None, ...]
    assert (sx, sy) == (sx_ref, sy_ref)
    assert t_new.shape == t_ref.shape and t_new.dtype == np.float32
    assert float(np.max(np.abs(t_new - t_ref))) < 1e-5

    # Logit probability map (outside [0, 1]) is still sigmoid-converted cleanly via cv2.minMaxLoc path.
    logits = np.full((128, 256), -6.0, dtype=np.float32)
    logits[40:64, 32:220] = 5.0
    segs = onnx_det.db_postprocess(logits, 256, 128, 1.0, 1.0, thresh=0.2, box_thresh=0.45)
    assert len(segs) == 1

    # Config clamp keeps ONNX_DET_MAX_SIDE_LEN in [1600, 2048], default 2048.
    from dataclasses import replace

    from docdigitize import config as cfg_mod

    assert cfg_mod.settings.onnx_det_max_side_len == 2048
    monkeypatch.setattr(cfg_mod, "settings", replace(cfg_mod.settings, onnx_det_max_side_len=960))
    assert onnx_det.default_max_side_len() == 1600
    monkeypatch.setattr(cfg_mod, "settings", replace(cfg_mod.settings, onnx_det_max_side_len=4096))
    assert onnx_det.default_max_side_len() == 2048

    # Zone-sliced rescue skips blank margin zones, returns early with zero zones, and still rescues missing bands.
    page = np.full((600, 700, 3), 255, dtype=np.uint8)
    for y in (100, 220, 340):
        for x in range(80, 620, 16):
            page[y : y + 36, x : x + 7] = 15
    prep = preprocess(page, PreprocessOptions(deskew=False))
    existing = [_line(0, (70, 96, 630, 140)), _line(1, (70, 336, 630, 380))]
    merged, rescued = rescue_missing_lines(existing, prep, max_box_coverage=0.30)
    assert rescued == 1 and len(merged) == 3

    # Full coverage -> zero zones -> immediate return with 0 rescued.
    full = [_line(0, (0, 0, 700, 600))]
    merged_full, rescued_full = rescue_missing_lines(full, prep)
    assert rescued_full == 0 and len(merged_full) == 1


def test_SC_020_03_extended_word_class_identifiers_units_and_domains():
    cases = {
        # Mixed-case inner-capital identifiers -> <code>
        "AngularJS": "<code>",
        "camelCase": "<code>",
        "macOS": "<code>",
        "CodeWithCurious": "<code>",
        "NodeJS": "<code>",
        # Slash units & underscore identifiers -> <code>
        "m/s": "<code>",
        "km/h": "<code>",
        "b/w": "<code>",
        "snake_case": "<code>",
        "user_id": "<code>",
        # Dot-joined domains / code tokens -> <code>
        "Node.js": "<code>",
        "booking.com": "<code>",
        "CodeWithCurious.com": "<code>",
        "yec.co": "<code>",
        # Normal capitalized words, acronyms, short abbreviations remain regular LM words (None)
        "Bhutan": None,
        "Kerala": None,
        "USA": None,
        "API": None,
        "YEC": None,
        "U.S": None,
        "e.g": None,
        "word": None,
        "/": None,
        "_": None,
        # Spec 014 rules still intact
        "1950": "<num>",
        "12:30": "<num>",
        "B2C-7": "<code>",
        "community@yec.co": "<code>",
        "https://x.org": "<code>",
    }
    assert {w: word_class(w) for w in cases} == cases


def test_SC_020_03_split_punctuation_linear_time_no_redos():
    from docdigitize.detok import split_punctuation

    assert split_punctuation("(word,") == "( word ,"
    assert split_punctuation("...") == "..."
    assert split_punctuation('""') == '" "'
    assert split_punctuation("don't 3.14 a.b") == "don't 3.14 a.b"

    dotted_tail = "Boards" + "." * 80
    dotted_mid = "a" + "." * 80 + "b"
    t0 = time.perf_counter()
    assert split_punctuation(dotted_tail) == f"Boards {'.' * 80}"
    assert split_punctuation(dotted_mid) == dotted_mid
    assert split_punctuation("." * 80) == "." * 80
    assert (time.perf_counter() - t0) < 0.05


def test_SC_020_04_fast_pruned_lm_beam_matches_unpruned_and_rescores_nbest(tmp_path):
    chars = list(" abcehilot")
    c_idx = {c: i + 1 for i, c in enumerate(chars)}
    num_c = len(chars) + 1

    def make_probs(script):
        rows = []
        for count, dist in script:
            v = np.full(num_c, 1e-6, dtype=np.float32)
            used = 0.0
            for ch, p in dist.items():
                v[c_idx[ch]] = p
                used += p
            v[0] = max(1e-6, 1.0 - used)
            v /= float(v.sum())
            rows.extend([v.copy() for _ in range(count)])
        return np.stack(rows, axis=0)[:, None, :]

    probs = make_probs([
        (25, {}),
        (1, {"t": 0.96}), (1, {}), (1, {"h": 0.95}), (1, {}), (1, {"e": 0.96}), (1, {}),
        (1, {" ": 0.97}),
        (1, {"c": 0.94}), (1, {}), (1, {"o": 0.52, "a": 0.44}), (1, {}), (1, {"t": 0.96}),
        (30, {}),
    ])
    arpa = tmp_path / "m.arpa"
    arpa.write_text(
        "\\data\\\n\n\\1-grams:\n-6\t<unk>\t-0.3\n-1\tthe\t-0.3\n-2\tcat\t-0.3\n-3.5\tcot\t-0.3\n\n"
        "\\2-grams:\n-0.3\tthe cat\n-3.0\tthe cot\n\n\\end\\\n",
        encoding="utf-8",
    )
    lm = ArpaModel(arpa)

    unpruned = ctc_lm_beam_search(probs, chars, lm, alpha=0.5, beta=0.5, beam_width=20,
                                  char_rel_prune=None, beam_rel_prune=None)[0]
    fast = ctc_lm_beam_search(probs, chars, lm, alpha=0.5, beta=0.5, beam_width=20)[0]
    assert fast[0].text == unpruned[0].text == "the cat"
    assert fast[0].acoustic == pytest.approx(unpruned[0].acoustic, abs=1e-3)
    assert fast[0].fused == pytest.approx(unpruned[0].fused, abs=1e-3)

    # Confirm near-tie N-best rescoring picks "the cat" and preserves acoustic score.
    raw = ctc_prefix_beam_search_raw_top_k(probs, chars, beam_width=10, top_k=10)[0]
    rescored = rescore_beams_with_lm(raw, lm, alpha=0.5, beta=0.0, margin=4.0)
    assert rescored[0].text == "the cat"
    orig_cat = next(b for b in raw if b[0] == "the cat")
    assert rescored[0].acoustic == pytest.approx(orig_cat[2], abs=1e-6)
    # Out-of-margin winner never gets flipped.
    far = [("the cot", -0.5, -0.07), ("the cat", -6.0, -0.85)]
    assert rescore_beams_with_lm(far, lm, alpha=0.5, margin=3.0)[0].text == "the cot"

    # Quick non-degenerate timing check on long blank-heavy tensor.
    t0 = time.perf_counter()
    for _ in range(10):
        ctc_lm_beam_search(probs, chars, lm, alpha=0.5, beta=0.5, beam_width=20)
    assert (time.perf_counter() - t0) < 2.0


def test_SC_020_05_char5_oov_scorer_ranks_plausible_word_over_gibberish(tmp_path):
    # Train a tiny char 5-gram on ordinary English-looking words.
    sample_words = [
        "reading", "writing", "leading", "healing", "dealing", "sealing", "meaning", "leaning",
        "building", "heading", "trading", "grading", "loading", "holding", "folding", "binding",
        "standing", "landing", "ending", "sending", "tending", "bending", "finding", "minding",
        "playing", "staying", "saying", "making", "taking", "baking", "waking", "shaping",
        "nation", "station", "motion", "potion", "action", "option", "section", "mention",
    ] * 3
    char_dict = build_lm.build_char_ngram(sample_words, order=5, min_count=2)
    arpa = tmp_path / "words.arpa"
    arpa.write_text(
        "\\data\\\n\n\\1-grams:\n-5.5\t<unk>\t0.0\n-1.0\tthe\t-0.3\n\n\\end\\\n",
        encoding="utf-8",
    )
    char_path = tmp_path / "words.char5.json.gz"
    build_lm.write_char_ngram(char_path, char_dict)

    # Sidecar auto-loads next to words.arpa and folds its hash into sha256.
    bare_lm = ArpaModel(arpa, char_lm_path=tmp_path / "nonexistent.json.gz")
    assert bare_lm.char_lm is None
    lm = ArpaModel(arpa)
    assert lm.char_lm is not None and isinstance(lm.char_lm, CharNgramModel)
    assert lm.sha256 != bare_lm.sha256

    plausible = lm.score((), "beading")[0]
    gibberish = lm.score((), "qzxxjv")[0]
    known = lm.score((), "the")[0]
    assert plausible > gibberish
    assert known > plausible
    # Without sidecar, both OOV words receive the exact flat <unk> cost.
    assert bare_lm.score((), "beading")[0] == bare_lm.score((), "qzxxjv")[0] == -5.5
    # Verify bounded log10 adjustment (never exceeds min_delta / max_delta).
    delta = lm.char_lm.oov_delta("qzxxjv")
    assert math.isfinite(delta) and lm.char_lm.min_delta <= delta <= lm.char_lm.max_delta
