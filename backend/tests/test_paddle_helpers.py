import numpy as np

from docdigitize.engines.paddle import collapsed, glue_punctuation, join_contractions, split_at_gaps
from docdigitize.model import Token


def test_SC_001_03_collapsed_readings_are_detected():
    assert collapsed({"box": (0, 0, 1430, 128), "text": "["})
    assert not collapsed({"box": (0, 0, 1430, 128), "text": "from the dissection of living animals"})
    assert not collapsed({"box": (0, 0, 200, 120), "text": "It"})  # short words are fine


def test_SC_001_03_chunks_are_cut_in_gaps_and_cover_the_line():
    crop = np.full((100, 2000), 255, np.uint8)
    for x in range(0, 2000, 160):  # "words" 120 px wide with 40 px gaps
        crop[30:70, x:x + 120] = 0
    chunks = split_at_gaps(crop, max_aspect=6.0)
    assert chunks[0][0] == 0 and chunks[-1][1] == 2000
    assert all(b - a <= 600 for a, b in chunks)
    for a, _ in chunks[1:]:
        assert crop[50, a] == 255  # each cut lands on paper, not ink


def test_SC_001_05_contractions_are_joined():
    toks = [Token("I"), Token("can'"), Token("t"), Token("bear"), Token("we'"), Token("ve")]
    assert [t.text for t in join_contractions(toks)] == ["I", "can't", "bear", "we've"]
    assert [t.text for t in join_contractions([Token("'"), Token("t")])] == ["'", "t"]
    assert [t.text for t in join_contractions([Token("I"), Token("can"), Token("'t")])] == ["I", "can't"]


def test_glue_punctuation_opening_and_closing():
    items = [
        ("(", (0, 10, 5, 40)),
        ("hello", (6, 10, 50, 40)),
        (",", (51, 30, 55, 42)),
        ("[", (60, 10, 65, 40)),
        ("sic", (66, 10, 90, 40)),
        ("]", (91, 10, 96, 40)),
        ("{", (100, 10, 105, 40)),
        ("x", (106, 10, 115, 40)),
        ("}", (116, 10, 121, 40)),
        (")", (122, 10, 127, 40)),
        (";", (128, 20, 132, 42)),
    ]
    glued = glue_punctuation(items)
    assert [w for w, _ in glued] == ["(hello,", "[sic]", "{x});"]
    assert glued[0][1] == (0, 10, 55, 42)

    quoted = glue_punctuation([
        ("He", (0, 0, 20, 20)),
        ("said", (25, 0, 60, 20)),
        ('"', (65, 0, 70, 10)),
        ("hi", (71, 0, 90, 20)),
        ("!", (91, 0, 95, 20)),
        ('"', (96, 0, 101, 10)),
    ])
    assert [w for w, _ in quoted] == ["He", "said", '"hi!"']

    single_q = glue_punctuation([
        ("'", (0, 0, 4, 10)),
        ("yes", (5, 0, 30, 20)),
        ("'", (31, 0, 35, 10)),
        ("dogs", (40, 0, 80, 20)),
        ("'", (81, 0, 85, 10)),
    ])
    assert [w for w, _ in single_q] == ["'yes'", "dogs'"]

    # Trailing dangling opening bracket is preserved without losing characters.
    assert [w for w, _ in glue_punctuation([("a", (0, 0, 10, 10)), ("(", (15, 0, 20, 10))])] == ["a", "("]

    # Split contraction followed by a single-quoted phrase keeps quote parity intact.
    mixed = glue_punctuation([
        ("can", (0, 0, 30, 20)),
        ("'", (31, 0, 34, 10)),
        ("t", (35, 0, 42, 20)),
        ("say", (50, 0, 80, 20)),
        ("'", (85, 0, 88, 10)),
        ("hi", (89, 0, 105, 20)),
        ("'", (106, 0, 109, 10)),
    ])
    assert [t.text for t in join_contractions([Token(w, box=b) for w, b in mixed])] == ["can't", "say", "'hi'"]

    # Whitespace-only trailing token does not turn opening quote into closing quote.
    ws_glued = glue_punctuation([
        ("hi", (0, 0, 20, 20)),
        ("'", (25, 0, 28, 10)),
        ("yo", (29, 0, 49, 20)),
        ("   ", (50, 0, 60, 20)),
    ])
    assert [w for w, _ in ws_glued] == ["hi", "'yo"]


def test_split_at_gaps_pads_internal_cuts_and_keeps_trailing_gap():
    crop = np.full((100, 1000), 255, np.uint8)
    # Ink up to x=450, then a wide trailing empty gap [450, 1000)
    crop[30:70, 20:180] = 0
    crop[30:70, 220:380] = 0
    crop[30:70, 410:450] = 0
    chunks = split_at_gaps(crop, max_aspect=6.0, pad=6)
    assert chunks[0][0] == 0 and chunks[-1][1] == 1000
    assert all(b - a <= 600 for a, b in chunks)
    # Adjacent chunks overlap by 2 * pad around the internal cut.
    assert len(chunks) >= 2
    assert chunks[0][1] > chunks[1][0]
    assert chunks[0][1] - chunks[1][0] == 12


def test_split_at_gaps_respects_max_aspect_on_padded_final_chunk():
    # h=100 -> target=600, pad=6. When a remainder sits right at target width, split earlier
    # so the left-padded final chunk never exceeds target.
    crop = np.full((100, 1188), 255, np.uint8)
    crop[30:70, 50:1150] = 0
    chunks = split_at_gaps(crop, max_aspect=6.0, pad=6)
    assert chunks[0][0] == 0 and chunks[-1][1] == 1188
    assert all(b - a <= 600 for a, b in chunks)


def test_paddle_load_forwards_optional_cpu_and_det_limit_settings(monkeypatch):
    import dataclasses
    import sys
    import types

    from docdigitize.engines import paddle as paddle_mod

    captured = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.paddlex_pipeline = types.SimpleNamespace(text_rec_model=object())

    fake_pkg = types.ModuleType("paddleocr")
    fake_pkg.__version__ = "3.7.0-fake"
    fake_pkg.PaddleOCR = FakePaddleOCR
    monkeypatch.setitem(sys.modules, "paddleocr", fake_pkg)
    monkeypatch.setattr(
        paddle_mod,
        "settings",
        dataclasses.replace(
            paddle_mod.settings,
            paddle_det_limit_side_len=1280,
            paddle_det_limit_type="max",
            paddle_cpu_threads=4,
        ),
    )

    eng = paddle_mod.PaddleEngine()
    eng._load()
    assert captured["text_det_limit_side_len"] == 1280
    assert captured["text_det_limit_type"] == "max"
    assert captured["cpu_threads"] == 4
    assert eng.version == "3.7.0-fake"

    # Unset or invalid optional settings must be omitted cleanly.
    captured.clear()
    monkeypatch.setattr(
        paddle_mod,
        "settings",
        dataclasses.replace(
            paddle_mod.settings,
            paddle_det_limit_side_len=None,
            paddle_det_limit_type="invalid",
            paddle_cpu_threads=None,
        ),
    )
    paddle_mod.PaddleEngine()._load()
    assert "text_det_limit_side_len" not in captured
    assert "text_det_limit_type" not in captured
    assert "cpu_threads" not in captured




def test_SC_011_01_symbols_between_words_stay_words():
    from docdigitize.engines.textnorm import detokenize_text

    for text in ("Smith & Sons", "a + b = c", "the / a", "x * y", "a < b > c", "paid $ 5", "& Sons", "a | b"):
        assert detokenize_text(text) == text
        assert [w for w, _ in glue_punctuation([(w, None) for w in text.split()])] == text.split()
    assert detokenize_text("50 % of ( Smith & Sons ) , he said .") == "50% of (Smith & Sons), he said."
    assert detokenize_text('" wait \u2026 "') == '"wait\u2026"'
