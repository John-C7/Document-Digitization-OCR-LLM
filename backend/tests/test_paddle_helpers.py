import numpy as np

from docdigitize.engines.paddle import collapsed, join_contractions, split_at_gaps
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
