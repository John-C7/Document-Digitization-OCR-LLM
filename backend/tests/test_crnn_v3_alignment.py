"""Tests for Spec 011 (Milestone 1.1): CRNN v3 detokenizer, beam margin, span fidelity, crop margins."""
from __future__ import annotations

import math
import types

import numpy as np

from docdigitize.cache import deserialize_hypotheses, serialize_hypotheses
from docdigitize.engines import crnn as crnn_mod
from docdigitize.engines.textnorm import (
    detokenize_text,
    detokenize_tokens,
    parse_semver_major,
)
from docdigitize.imaging import Prepared, crop_quad
from docdigitize.layout import safe_crop_box
from docdigitize.model import Hypothesis, Line, Token


def test_SC_011_01_semver_major_parsing():
    assert parse_semver_major("1.2") == 1
    assert parse_semver_major("3.0") == 3
    assert parse_semver_major("4.0.1") == 4
    assert parse_semver_major("10.0") == 10
    assert parse_semver_major("v10.2-rc1") == 10
    assert parse_semver_major(None) == 0
    assert parse_semver_major("") == 0
    assert parse_semver_major("10.0") >= 4


def test_SC_011_01_detokenize_tokens_punctuation_contractions_and_guards():
    raw = [
        Token("operations", 0.9, (0, 10, 80, 30)),
        Token(":", 0.7, (82, 12, 86, 28)),
        Token("don", 0.8, (90, 10, 120, 30)),
        Token("'", 0.6, (121, 10, 124, 18)),
        Token("t", 0.8, (125, 10, 132, 30)),
        Token('"', 0.9, (140, 10, 145, 20)),
        Token("Bella", 0.95, (146, 10, 190, 30)),
        Token('"', 0.9, (191, 10, 196, 20)),
        Token(",", 0.8, (197, 22, 201, 30)),
        Token("yes", 0.9, (210, 10, 235, 30)),
        Token("---", 0.9, (240, 18, 265, 22)),
        Token("no", 0.9, (270, 10, 290, 30)),
        Token("a", 0.9, (300, 10, 310, 30)),
        Token("-", 0.9, (315, 18, 322, 22)),
        Token("b", 0.9, (327, 10, 337, 30)),
    ]
    out = detokenize_tokens(raw)
    texts = [t.text for t in out]
    assert texts == ["operations:", "don't", '"Bella",', "yes", "---", "no", "a", "-", "b"]
    # Merged box is union and merged conf is mean of finite confidences
    assert out[0].box == (0, 10, 86, 30)
    assert math.isclose(out[0].conf, 0.8, abs_tol=1e-6)
    assert out[1].box == (90, 10, 132, 30)
    assert math.isclose(out[1].conf, (0.8 + 0.6 + 0.8) / 3.0, abs_tol=1e-6)
    # Idempotency
    assert detokenize_tokens(out) == out

    # Preserve decimals, currency, ratios/times, URLs, emails, ellipses, hyphens, possessives
    text_in = "Paid $1,000.50 at 12:30 for 3.14 kg ... see https://example.com/a or x@y.org mid-way Peasants' ( ok ) !"
    det = detokenize_text(text_in)
    assert "$1,000.50" in det
    assert "12:30" in det
    assert "3.14" in det
    assert "https://example.com/a" in det
    assert "x@y.org" in det
    assert "mid-way" in det
    assert "Peasants'" in det
    assert "(ok)!" in det
    assert detokenize_text(det) == det

    # Non-finite conf ignored in average; all None stays None
    toks_nf = [Token("hi", float("nan"), (0, 0, 10, 10)), Token(",", 0.5, (11, 0, 14, 10))]
    out_nf = detokenize_tokens(toks_nf)
    assert len(out_nf) == 1 and math.isclose(out_nf[0].conf, 0.5, abs_tol=1e-6)
    toks_none = [Token("hi", None, None), Token(".", None, None)]
    assert detokenize_tokens(toks_none)[0].conf is None


def test_SC_011_01_crnn_spaced_punctuation_metadata_gating():
    eng_v3 = crnn_mod.CRNNEngine()
    eng_v3.granularity = "line"
    eng_v3.model_version = "3.0"
    eng_v3._meta = {"version": "3.0", "granularity": "line"}
    assert eng_v3._resolve_spaced_punctuation() is True

    eng_v4 = crnn_mod.CRNNEngine()
    eng_v4.granularity = "line"
    eng_v4.model_version = "4.0"
    eng_v4._meta = {"version": "4.0", "granularity": "line"}
    assert eng_v4._resolve_spaced_punctuation() is False

    eng_v10 = crnn_mod.CRNNEngine()
    eng_v10.granularity = "line"
    eng_v10.model_version = "10.0"
    eng_v10._meta = {"version": "10.0", "granularity": "line"}
    assert eng_v10._resolve_spaced_punctuation() is False

    eng_override = crnn_mod.CRNNEngine()
    eng_override.granularity = "line"
    eng_override.model_version = "4.0"
    eng_override._meta = {"version": "4.0", "granularity": "line", "spaced_punctuation": True}
    assert eng_override._resolve_spaced_punctuation() is True


def test_SC_011_02_beam_conf_not_double_normalized_margin_and_span_fidelity(monkeypatch):
    # Fake CTC reader returning already length-normalized log-probs (~ -0.05 per char, NOT summed)
    chars = list("ab ")
    probs = np.zeros((10, 1, 4), dtype=np.float32)
    probs[:, 0, 0] = 1.0

    import htr_pipeline.reader.ctc as ctc_mod

    monkeypatch.setattr(
        ctc_mod,
        "ctc_prefix_beam_search",
        lambda *_a, **_kw: [[
            ("ab ba", -0.05),
            ("ab  ba", -0.051),  # whitespace duplicate must be ignored for beam_margin!
            ("ab bb", -0.25),
        ]],
    )
    monkeypatch.setattr(
        ctc_mod,
        "ctc_best_path_with_spans",
        lambda *_a, **_kw: [(
            "ab ba",
            0.91,
            [("ab", 0.94, 1, 4), ("ba", 0.88, 6, 9)],
        )],
    )

    eng = crnn_mod.CRNNEngine(decoder="prefix_beam_search", top_k_beams=3, beam_lexicon_rescore=False)
    eng.granularity = "line"
    eng.case_aware = True
    eng.spaced_punctuation = False
    eng._chars = chars
    eng._transform = lambda img, target_height=64: np.zeros((target_height, 64), dtype=np.float32)
    eng._session = types.SimpleNamespace(run=lambda *_a, **_kw: [probs])
    eng._read_word = object()
    eng._default_read = eng._read_word

    crop = np.full((32, 100), 255, dtype=np.uint8)
    text, line_conf, tokens, alts, margin, scale = eng._infer_line_with_details(crop, (0, 0, 100, 32))
    assert text == "ab ba"
    # Direct exp(-0.05), NOT exp(-0.05 / 5)!
    assert math.isclose(line_conf, math.exp(-0.05), abs_tol=1e-5)
    assert math.isclose(margin, 0.20, abs_tol=1e-5)
    assert scale == "acoustic"
    assert len(alts) == 3
    # Exact CTC spans reused when top beam matches greedy best-path!
    assert [t.box for t in tokens] == [(10, 0, 40, 32), (60, 0, 90, 32)]
    assert math.isclose(tokens[0].conf, 0.94, abs_tol=1e-5)
    assert math.isclose(tokens[1].conf, 0.88, abs_tol=1e-5)

    # Cache round-trip preserves beam_margin and beam_margin_scale
    hyps = [Hypothesis("crnn", text, line_conf, tokens, 12.5, alternatives=alts, beam_margin=margin, beam_margin_scale=scale)]
    restored = deserialize_hypotheses(serialize_hypotheses(hyps))
    assert math.isclose(restored[0].beam_margin, margin, abs_tol=1e-6)
    assert restored[0].beam_margin_scale == "acoustic"


def test_SC_011_02_default_decoder_upgrade_for_v3_line_mode(monkeypatch):
    eng = crnn_mod.CRNNEngine()
    assert eng.decoder == "best_path"
    assert eng.top_k_beams == 1

    fake_session = types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    fake_reader = types.ModuleType("htr_pipeline.reader")
    fake_reader._load_model = lambda use_gpu=None: (fake_session, list("abcABC "))
    fake_reader._load_model_meta = lambda use_gpu=None: {"version": "3.0", "granularity": "line", "input_height": 64}
    fake_reader.transform = lambda x, target_height=64: x
    fake_reader.read = lambda *a, **kw: ""
    fake_reader.model_sha256 = lambda: "deadbeef"
    monkeypatch.setitem(__import__("sys").modules, "htr_pipeline.reader", fake_reader)
    monkeypatch.setattr(crnn_mod.CRNNEngine, "_resolve_kenlm_meta", lambda self, _rm: None)

    eng._load()
    assert eng.granularity == "line"
    assert eng.case_aware is True
    assert eng.decoder == "prefix_beam_search"
    assert eng.top_k_beams == 5
    assert eng.beam_width == 10
    assert eng.spaced_punctuation is True

    # Explicit override is honored
    eng_explicit = crnn_mod.CRNNEngine(decoder="best_path", top_k_beams=1)
    eng_explicit._load()
    assert eng_explicit.decoder == "best_path"
    assert eng_explicit.top_k_beams == 1


def test_SC_011_06_safe_crop_box_and_crop_quad_separate_pad_xy():
    img = np.full((100, 200), 255, dtype=np.uint8)
    quad = np.array([[50, 30], [150, 30], [150, 70], [50, 70]], dtype=np.float32)
    cropped = crop_quad(img, quad, pad=4, pad_x=12, pad_y=4)
    assert cropped.shape == (48, 124)

    box = (50, 30, 150, 70)
    neighbor_right = (158, 30, 190, 70)
    neighbor_below = (50, 74, 150, 95)
    sb = safe_crop_box(box, [box, neighbor_right, neighbor_below], 200, 100, pad=4, pad_x=16, pad_y=4)
    # Left expands full 16px, right clamps at midpoint (150+158)//2 = 154, below clamps at (70+74)//2 = 72
    assert sb == (34, 26, 154, 72)

    # CRNNEngine._read uses wider horizontal crop margin safely clamped against neighbor
    seen_shapes = []

    class CapCRNN(crnn_mod.CRNNEngine):
        def _infer_line_with_details(self, crop, line_box):
            seen_shapes.append(crop.shape)
            return "ok", 0.9, [Token("ok", 0.9, line_box)], [], None, "acoustic"

    eng = CapCRNN()
    eng.granularity = "line"
    prep = Prepared(img, img, img, img, img, img)
    ln = Line(0, box, [[50, 30], [150, 30], [150, 70], [50, 70]], crop_box=sb)
    eng._read(prep, [ln])
    assert len(seen_shapes) == 1
    # Height stays small (~48), width expanded safely wider than raw 100 + 8 = 108
    assert seen_shapes[0][1] > 110
    assert seen_shapes[0][1] <= 125
