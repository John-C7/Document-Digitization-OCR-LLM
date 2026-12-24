"""Tests for Spec 012 (Milestone 1.3): fast adaptive detection, batching, and cascade routing."""
from __future__ import annotations

import math
import types

import numpy as np

from docdigitize import config, pipeline
from docdigitize.cache import LocalScanCache
from docdigitize.engines import crnn as crnn_mod
from docdigitize.engines import paddle as paddle_mod
from docdigitize.imaging import Prepared
from docdigitize.layout import is_single_line_strip, validate_lines_fallback_reason
from docdigitize.model import Hypothesis, Line, Token


def _prep(gray: np.ndarray) -> Prepared:
    color = np.stack([gray, gray, gray], axis=-1) if gray.ndim == 2 else gray
    g = gray if gray.ndim == 2 else gray[:, :, 0]
    return Prepared(color, color, g, g, g, g)


def test_SC_012_01_single_line_strip_and_skewed_banner_rejection():
    # Clean single horizontal text line strip (w=800, h=80 -> aspect=10.0)
    strip = np.full((80, 800), 255, dtype=np.uint8)
    for x in range(20, 780, 40):
        strip[26:54, x:x + 28] = 0
    assert is_single_line_strip(_prep(strip)) is True

    # Two distinct horizontal text lines -> rejected
    two_line = np.full((120, 800), 255, dtype=np.uint8)
    for x in range(20, 780, 40):
        two_line[18:40, x:x + 28] = 0
        two_line[78:102, x:x + 28] = 0
    assert is_single_line_strip(_prep(two_line)) is False

    # Skewed 2-line banner whose GLOBAL projection smears into 1 band,
    # but LEFT/MID/RIGHT third slices clearly show 2 bands!
    skewed = np.full((140, 840), 255, dtype=np.uint8)
    # Left third: top band [10:35], bottom band [60:85]
    skewed[10:35, 30:250] = 0
    skewed[60:85, 30:250] = 0
    # Middle third: shifted down so global projection overlaps [35:60]
    skewed[32:57, 300:540] = 0
    skewed[82:107, 300:540] = 0
    # Right third: shifted further down
    skewed[52:77, 580:810] = 0
    skewed[102:127, 580:810] = 0
    assert is_single_line_strip(_prep(skewed)) is False

    # Too tall -> rejected even if 1 band
    tall = np.full((300, 1200), 255, dtype=np.uint8)
    tall[120:170, 50:1150] = 0
    assert is_single_line_strip(_prep(tall)) is False

    # PaddleEngine._read must recognize empty-text short-circuited line via _rec.predict
    eng = paddle_mod.PaddleEngine()
    eng._rec = types.SimpleNamespace(
        predict=lambda crops: [{"rec_text": "Hello world.", "rec_score": 0.94} for _ in crops]
    )
    ln = Line(
        id=0,
        box=(0, 0, 800, 80),
        quad=[[0, 0], [800, 0], [800, 80], [0, 80]],
        segments=[{"box": (0, 0, 800, 80), "quad": [[0, 0], [800, 0], [800, 80], [0, 80]], "text": "", "score": None, "words": []}],
    )
    hyps = eng.read(_prep(strip), [ln])
    assert len(hyps) == 1
    assert hyps[0].text == "Hello world."
    assert math.isclose(hyps[0].conf, 0.94, abs_tol=1e-5)


def test_SC_012_02_paddle_detect_only_and_read_lines():
    img = np.full((200, 600), 255, dtype=np.uint8)
    img[20:60, 20:500] = 0
    img[110:150, 20:480] = 0
    prep = _prep(img)

    rec_calls = []

    def fake_det_predict(_arr):
        return [{
            "dt_polys": [
                np.array([[20, 20], [500, 20], [500, 60], [20, 60]], dtype=np.float32),
                np.array([[20, 110], [480, 110], [480, 150], [20, 150]], dtype=np.float32),
            ]
        }]

    def fake_rec_predict(crops):
        rec_calls.append(len(crops))
        return [{"rec_text": f"hello world line {i}", "rec_score": 0.91} for i in range(len(crops))]

    eng = paddle_mod.PaddleEngine()
    eng._det = types.SimpleNamespace(predict=fake_det_predict)
    eng._rec = types.SimpleNamespace(predict=fake_rec_predict)

    lines = eng.detect_only(prep)
    assert len(lines) == 2
    assert rec_calls == []  # Zero recognition during detect_only!

    hyps = eng.read_lines(prep, lines[:1])
    assert rec_calls == [1]
    assert len(hyps) == 1 and hyps[0].text == "hello world line 0"


def test_SC_012_03_detector_sig_and_quality_gate_fallback(monkeypatch):
    monkeypatch.setattr(config, "settings", config.Settings())
    sig_default = pipeline._detector_model_sig("auto")
    assert "fast_detector" in sig_default

    # Low foreground ink coverage or merged/rotated flags trigger fallback reason
    page = np.full((400, 400), 255, dtype=np.uint8)
    page[50:90, 50:350] = 0
    page[200:240, 50:350] = 0
    # Only one tiny box returned covering tiny fraction of ink
    bad_lines = [Line(0, (50, 50, 100, 90), [[50, 50], [100, 50], [100, 90], [50, 90]])]
    reason = validate_lines_fallback_reason(bad_lines, 400, 400, page)
    assert reason is not None

    good_lines = [
        Line(0, (50, 50, 350, 90), [[50, 50], [350, 50], [350, 90], [50, 90]]),
        Line(1, (50, 200, 350, 240), [[50, 200], [350, 200], [350, 240], [50, 240]]),
    ]
    assert validate_lines_fallback_reason(good_lines, 400, 400, page) is None


def test_SC_012_04_width_bucketed_batched_crnn_parity():
    rng = np.random.default_rng(7)
    chars = list("ab ")
    # Deterministic linear-ish fake ONNX session: output probs strictly depend on input column mean.
    # Must return exact same output for batch=1 vs width-bucketed batch=4!
    def fake_run(_outs, feed):
        x = feed["input"]  # (B, 1, H, W)
        b, _c, _h, w = x.shape
        t = w // 4
        out = np.zeros((t, b, 4), dtype=np.float32)
        for bi in range(b):
            for ti in range(t):
                m = float(x[bi, 0, :, ti * 4 : (ti + 1) * 4].mean())
                logits = np.array([m * 0.5, m * 1.1, -m * 0.3, 0.1], dtype=np.float32)
                e = np.exp(logits - logits.max())
                out[ti, bi] = e / e.sum()
        return [out]

    class FakeSession:
        def run(self, outs, feed):
            return fake_run(outs, feed)

    def make_eng():
        eng = crnn_mod.CRNNEngine(decoder="best_path", top_k_beams=1)
        eng.granularity = "line"
        eng.case_aware = True
        eng.spaced_punctuation = False
        eng._chars = chars
        eng._session = FakeSession()
        eng._transform = lambda img, target_height=64: np.resize(img.astype(np.float32) / 255.0, (target_height, max(16, (img.shape[1] // 4) * 4)))
        eng._read_word = object()
        eng._default_read = eng._read_word
        return eng

    page = (rng.integers(0, 255, size=(300, 600), dtype=np.uint8))
    prep = _prep(page)
    lines = [
        Line(0, (10, 10, 210, 46), [[10, 10], [210, 10], [210, 46], [10, 46]]),
        Line(1, (10, 60, 450, 96), [[10, 60], [450, 60], [450, 96], [10, 96]]),
        Line(2, (10, 110, 170, 146), [[10, 110], [170, 110], [170, 146], [10, 146]]),
        Line(3, (10, 160, 330, 196), [[10, 160], [330, 160], [330, 196], [10, 196]]),
    ]
    eng1 = make_eng()
    eng4 = make_eng()
    h1 = eng1._read_lines_batched(prep, lines, batch_size=1)
    h4 = eng4._read_lines_batched(prep, lines, batch_size=4)
    assert len(h1) == len(h4) == 4
    for a, b in zip(h1, h4):
        assert a.text == b.text
        if a.conf is not None and b.conf is not None:
            assert abs(a.conf - b.conf) < 1e-4


def test_SC_012_05_cascade_skips_easy_lines_and_never_caches_partial_paddle(monkeypatch, tmp_path):
    img = np.full((180, 400), 255, dtype=np.uint8)
    img[20:55, 10:390] = 0
    img[100:135, 10:390] = 0
    lines = [
        Line(0, (10, 20, 390, 55), [[10, 20], [390, 20], [390, 55], [10, 55]]),
        Line(1, (10, 100, 390, 135), [[10, 100], [390, 100], [390, 135], [10, 135]]),
    ]
    paddle_seen: list[list[int]] = []

    class FakeCRNN:
        name = "crnn"
        label = "CRNN"
        case_aware = True
        granularity = "line"
        version = "3.0"
        model = "v3"
        model_hash = "abc"
        decoder = "prefix_beam_search"
        beam_width = 10
        top_k_beams = 5
        state = "ready"
        error = None

        def ensure_loaded(self):
            return True

        def read(self, _prep, in_lines, cancel_check=None):
            out = []
            for ln in in_lines:
                if ln.id == 0:
                    # Easy, high-conf, high-margin, in-lexicon line -> skip Paddle!
                    out.append(Hypothesis(
                        "crnn", "the cat sat", 0.99,
                        [Token("the", 0.99), Token("cat", 0.98), Token("sat", 0.99)],
                        beam_margin=0.45, beam_margin_scale="acoustic",
                    ))
                else:
                    # Hard/OOV/low-margin line -> must route to Paddle!
                    out.append(Hypothesis(
                        "crnn", "xqzvr", 0.72,
                        [Token("xqzvr", 0.72)],
                        beam_margin=0.02, beam_margin_scale="acoustic",
                    ))
            return out

    class FakePaddle:
        name = "paddle"
        label = "PP-OCRv6"
        case_aware = True
        version = "3.7.0"
        model = "paddle"
        model_hash = "def"
        state = "ready"
        error = None

        def ensure_loaded(self):
            return True

        def detect_only(self, _prep):
            return lines

        def read_lines(self, _prep, in_lines):
            paddle_seen.append([ln.id for ln in in_lines])
            return [Hypothesis("paddle", "clear", 0.95, [Token("clear", 0.95)]) for _ in in_lines]

        def read(self, _prep, in_lines):
            return self.read_lines(_prep, in_lines)

    fake_map = {"crnn": FakeCRNN(), "paddle": FakePaddle()}
    monkeypatch.setattr(pipeline.engines, "get", lambda n: fake_map.get(n))
    monkeypatch.setattr(pipeline, "detect_lines", lambda prep, **_kw: (lines, "fake det"))
    monkeypatch.setattr(pipeline, "lexicon", lambda: frozenset({"the", "cat", "sat", "clear"}))

    cache = LocalScanCache(tmp_path / "cache", enabled=True)
    opts = pipeline.RunOptions(
        engines=["paddle", "crnn"],
        weights={"paddle": 0.7, "crnn": 1.0},
        routing_mode="cascade",
        cascade_conf_thresh=0.90,
        cascade_word_conf_thresh=0.85,
        cascade_margin_thresh=0.10,
    )
    res = pipeline.run_page(0, img, opts, cache=cache)
    assert paddle_seen == [[1]]  # Only hard line 1 routed to Paddle!
    assert res.timings_ms["routed_htr_only"] == 1
    assert res.timings_ms["routed_ensemble"] == 1
    assert res.timings_ms["cascade_skip_ratio"] == 0.5
    assert res.lines[0].text == "the cat sat"
    assert res.lines[1].text == "clear"

    # Partial Paddle hypotheses must NOT have been cached under full-page Tier 1 key!
    stats = cache.stats()
    # Only detection + crnn full-page entries should exist (2 entries, NOT 3 with partial paddle!)
    assert stats["entries"] <= 2
