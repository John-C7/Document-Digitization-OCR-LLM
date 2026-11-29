from docdigitize import rover
from docdigitize.model import Hypothesis, Token

CASE = {"paddle": True, "crnn": False, "tesseract": True, "easyocr": True}


def h(engine, text, conf=0.9):
    return Hypothesis(engine, text, conf, [Token(w, conf) for w in text.split()])


def test_SC_002_01_alignment_pairs_similar_words_and_marks_gaps():
    pairs = rover.align(["the", "doorman", "turned"], ["The", "doormam", "has", "turned"])
    assert pairs == [(0, 0), (1, 1), (None, 2), (2, 3)]


def test_SC_002_02_null_votes_drop_a_word_only_one_engine_saw():
    hyps = {"paddle": h("paddle", "the next red-eyed"), "crnn": h("crnn", "THE NEXT RED-EYED", None),
            "tesseract": h("tesseract", "the haul next red-eyed")}
    words = rover.vote(hyps, {"paddle": 1, "crnn": 1, "tesseract": 1}, CASE)
    assert [w.text for w in words] == ["the", "next", "red-eyed"]


def test_SC_002_02_majority_beats_the_strongest_engine_when_it_is_alone():
    hyps = {"paddle": h("paddle", "went an together", 0.6), "crnn": h("crnn", "WENT ON TOGETHER", None),
            "tesseract": h("tesseract", "went on together", 0.8)}
    words = rover.vote(hyps, {"paddle": 1, "crnn": 1, "tesseract": 0.45}, CASE)
    assert [w.text for w in words] == ["went", "on", "together"]


def test_SC_002_03_case_insensitive_vote_takes_case_from_a_case_aware_engine():
    hyps = {"paddle": h("paddle", "Finally Catherine"), "crnn": h("crnn", "FINALLY CATHERINE", None)}
    words = rover.vote(hyps, {"paddle": 1, "crnn": 1}, CASE)
    assert [w.text for w in words] == ["Finally", "Catherine"]
    assert all(set(w.support) == {"paddle", "crnn"} for w in words)


def test_SC_002_03_crnn_only_word_is_not_shouted():
    hyps = {"crnn": h("crnn", "THE DOORMAN", None)}
    words = rover.vote(hyps, {"crnn": 1}, CASE)
    assert [w.text for w in words] == ["the", "doorman"]


def test_SC_002_04_confidence_is_the_vote_share_and_low_ones_are_flagged():
    hyps = {"paddle": h("paddle", "attentian", 0.9), "crnn": h("crnn", "ATTENTION", None),
            "tesseract": h("tesseract", "attention", 0.9)}
    w = rover.vote(hyps, {"paddle": 1, "crnn": 1, "tesseract": 1}, CASE)[0]
    assert w.text == "attention"
    assert 0.5 < w.conf < 0.75
    unanimous = rover.vote({"paddle": h("paddle", "the"), "tesseract": h("tesseract", "the")},
                           {"paddle": 1, "tesseract": 1}, CASE)[0]
    assert unanimous.conf == 1.0 and not unanimous.flagged
    split = rover.vote({"paddle": h("paddle", "nest", 0.5), "tesseract": h("tesseract", "next", 0.5)},
                       {"paddle": 1, "tesseract": 1}, CASE)[0]
    assert split.flagged and split.conf <= 0.5


def test_SC_002_05_weight_zero_reads_but_does_not_vote():
    hyps = {"paddle": h("paddle", "the next"), "easyocr": h("easyocr", "khe hext and more")}
    words = rover.vote(hyps, {"paddle": 1, "easyocr": 0}, CASE)
    assert [w.text for w in words] == ["the", "next"]
    assert "easyocr" not in words[0].votes


def test_SC_002_06_sentence_case_after_a_full_stop_for_crnn_only_words():
    hyps = {"paddle": h("paddle", "world."), "crnn": h("crnn", "WORLD. FINALLY", None)}
    words = rover.vote(hyps, {"paddle": 0.5, "crnn": 1}, CASE)
    rover.sentence_case_fix(words, CASE)
    assert [w.text for w in words] == ["world.", "Finally"]


def test_SC_002_01_punctuation_does_not_split_the_vote():
    hyps = {"paddle": h("paddle", "dark;"), "crnn": h("crnn", "DARK", None)}
    w = rover.vote(hyps, {"paddle": 1, "crnn": 1}, CASE)[0]
    assert w.text == "dark;" and w.conf == 1.0


def test_SC_002_07_lexicon_breaks_spelling_disagreements_but_never_inserts():
    lx = frozenset({"attention", "the", "it"})
    hyps = {"paddle": h("paddle", "attentian", 0.9), "crnn": h("crnn", "ATTENTION", None)}
    w = {"paddle": 1, "crnn": 0.9}
    assert [x.text for x in rover.vote(hyps, w, CASE, lx, 1.5)] == ["attention"]
    assert [x.text for x in rover.vote(hyps, w, CASE, lx, 1.0)] == ["attentian"]
    # an inserted dictionary word gets no bonus against "no word here"
    ins = {"paddle": h("paddle", "can't bear", 0.9), "crnn": h("crnn", "CAN'T IT BEAR", None),
           "tesseract": h("tesseract", "can't bear", 0.5)}
    w3 = {"paddle": 1, "crnn": 0.9, "tesseract": 0.7}
    assert [x.text for x in rover.vote(ins, w3, CASE, lx, 1.5)] == ["can't", "bear"]
    assert [x.text for x in rover.vote(ins, w3, CASE, lx, 5.0)] == ["can't", "bear"]


def test_SC_002_07_contractions_count_as_words():
    lx = frozenset({"don", "it"})
    assert rover.in_lexicon("don't", lx) and rover.in_lexicon("it'll", lx) and not rover.in_lexicon("xq'zz", lx)


def test_SC_002_03_punctuation_is_kept_when_another_engine_spells_the_word():
    lx = frozenset({"station"})
    hyps = {"paddle": h("paddle", "statia,", 0.9), "crnn": h("crnn", "STATION", None)}
    assert rover.vote(hyps, {"paddle": 1, "crnn": 0.9}, CASE, lx, 1.5)[0].text == "station,"
