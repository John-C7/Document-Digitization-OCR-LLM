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


def test_SC_002_03_punctuation_is_kept_only_from_matching_backers():
    lx = frozenset({"station"})
    # Non-matching "statia," must not leak its comma onto winning "station".
    hyps = {"paddle": h("paddle", "statia,", 0.9), "crnn": h("crnn", "STATION", None)}
    assert rover.vote(hyps, {"paddle": 1, "crnn": 0.9}, CASE, lx, 1.5)[0].text == "station"
    # A matching backer that saw edge punctuation donates it even if a stronger backer dropped it.
    hyps2 = {"paddle": h("paddle", "dark", 0.9), "tesseract": h("tesseract", "dark,", 0.9),
             "crnn": h("crnn", "DARK", None)}
    assert rover.vote(hyps2, {"paddle": 1, "tesseract": 0.7, "crnn": 0.7}, CASE)[0].text == "dark,"
    # A non-matching engine's punctuation does not leak onto a different winning word.
    hyps3 = {"paddle": h("paddle", "(hello,", 0.9), "tesseract": h("tesseract", "world.", 0.9),
             "crnn": h("crnn", "WORLD", None)}
    assert rover.vote(hyps3, {"paddle": 1, "tesseract": 0.7, "crnn": 0.7}, CASE)[0].text == "world."


def test_default_weights_tune_down_crnn():
    from docdigitize.config import DEFAULT_WEIGHTS
    assert DEFAULT_WEIGHTS["crnn"] == 0.59
    assert DEFAULT_WEIGHTS["tesseract"] == 0.0
    assert DEFAULT_WEIGHTS["easyocr"] == 0.0
    assert DEFAULT_WEIGHTS["paddle"] == 1.0


def test_live_crnn_confidence_drops_unilateral_and_zero_sim_disagreements():
    from docdigitize.config import DEFAULT_WEIGHTS

    lx = frozenset({"hello", "world", "cat", "dog", "extra"})
    # Unilateral CRNN word even at high live CTC confidence (0.95) is dropped under default weights.
    ins = {
        "paddle": h("paddle", "hello world", 0.90),
        "crnn": h("crnn", "HELLO EXTRA WORLD", 0.95),
    }
    assert [w.text for w in rover.vote(ins, DEFAULT_WEIGHTS, CASE, lx)] == ["hello", "world"]

    # 0-similarity disagreement splits via GAP=-0.45; CRNN must not survive to emit both words.
    dis = {
        "paddle": h("paddle", "cat", 0.90),
        "crnn": h("crnn", "DOG", 0.95),
    }
    assert [w.text for w in rover.vote(dis, DEFAULT_WEIGHTS, CASE, lx)] == ["cat"]


def test_align_prefers_two_gaps_over_zero_similarity_substitution():
    assert rover.align(["cat"], ["dog"]) == [(0, None), (None, 0)]
    assert rover.align(["the", "cat", "sat"], ["the", "dog", "sat"]) == [
        (0, 0), (1, None), (None, 1), (2, 2),
    ]


def test_split_merge_2_to_1_prevents_duplicated_word():
    # Backbone reads "can not" while the other two engines read "cannot".
    hyps = {
        "paddle": h("paddle", "the can not go", 0.9),
        "crnn": h("crnn", "THE CANNOT GO", None),
        "tesseract": h("tesseract", "the cannot go", 0.9),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7, "tesseract": 0.7}, CASE)
    assert [w.text for w in words] == ["the", "cannot", "go"]


def test_split_merge_1_to_2_emits_both_words_with_boxes():
    b_can, b_not = (10, 0, 40, 20), (45, 0, 75, 20)
    hyps = {
        "paddle": Hypothesis("paddle", "the cannot go", 0.9, [
            Token("the", 0.9, (0, 0, 8, 20)),
            Token("cannot", 0.9, (10, 0, 75, 20)),
            Token("go", 0.9, (80, 0, 100, 20)),
        ]),
        "crnn": h("crnn", "THE CAN NOT GO", None),
        "tesseract": Hypothesis("tesseract", "the can not go", 0.9, [
            Token("the", 0.9, (0, 0, 8, 20)),
            Token("can", 0.9, b_can),
            Token("not", 0.9, b_not),
            Token("go", 0.9, (80, 0, 100, 20)),
        ]),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7, "tesseract": 0.7}, CASE)
    assert [w.text for w in words] == ["the", "can", "not", "go"]
    assert words[1].box == b_can and words[2].box == b_not
    assert set(words[1].support) == {"crnn", "tesseract"}


def test_split_merge_minority_split_does_not_leak_extra_word():
    hyps = {
        "paddle": h("paddle", "the doorman left", 0.9),
        "crnn": h("crnn", "THE DOOR MAN LEFT", None),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7}, CASE)
    assert [w.text for w in words] == ["the", "doorman", "left"]


def test_split_merge_rejects_dissimilar_words():
    assert not rover._is_split_merge("cat", "dog", "catalog")
    assert not rover._is_split_merge("a", ",", "a,")
    assert rover._is_split_merge("door", "mam", "doorman")
    assert rover._is_split_merge("red", "eyed", "red-eyed")


def test_line_empty_engine_does_not_cast_null_votes():
    hyps = {
        "paddle": h("paddle", "the next", 0.9),
        "crnn": h("crnn", "THE NEXT", None),
        "tesseract": Hypothesis("tesseract", "", None, []),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7, "tesseract": 0.7}, CASE)
    assert [w.text for w in words] == ["the", "next"]
    assert all(w.conf == 1.0 and not w.flagged for w in words)
    assert all(w.votes["tesseract"] is None for w in words)
    # Inactive engine must not lower active agreement or trigger disagreement/unilateral flags.
    assert all(w.agreement == 1.0 for w in words)
    assert all("engine_disagreement" not in w.flag_reasons and "unilateral_insertion" not in w.flag_reasons for w in words)
    # Non-finite token confidence is sanitized to None (valid JSON).
    nan_hyps = {
        "paddle": Hypothesis("paddle", "hello", 0.9, [Token("hello", float("nan"))]),
        "crnn": h("crnn", "HELLO", None),
    }
    nan_words = rover.vote(nan_hyps, {"paddle": 1.0, "crnn": 0.7}, CASE)
    assert nan_words[0].raw_confs["paddle"] is None
    # Single active engine with two blank engines still survives.
    single = {
        "paddle": h("paddle", "alone", 0.9),
        "crnn": Hypothesis("crnn", "", None, []),
        "tesseract": Hypothesis("tesseract", "   ", None, [Token("   ", 0.5)]),
    }
    out = rover.vote(single, {"paddle": 1.0, "crnn": 0.7, "tesseract": 0.7}, CASE)
    assert [w.text for w in out] == ["alone"] and out[0].conf == 1.0


def test_null_compared_against_total_non_null_vote_mass():
    # Null = 1.0 * 0.6 = 0.60 beats each single candidate (0.525, 0.595)
    # but loses to total non-null mass (1.12), so the word is kept and flagged.
    hyps = {
        "paddle": h("paddle", "the go", 0.5),
        "tesseract": h("tesseract", "the nest go", 0.5),
        "crnn": h("crnn", "THE NEXT GO", None),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "tesseract": 0.7, "crnn": 0.7}, CASE)
    assert [w.text for w in words] == ["the", "next", "go"]
    assert words[1].flagged


def test_surface_preserves_standalone_I_internal_caps_and_normalizes_apostrophes():
    # Standalone "I" preserved when capitalized by any backing engine.
    hyps_i = {"paddle": h("paddle", "i went", 0.9), "tesseract": h("tesseract", "I went", 0.9)}
    assert [w.text for w in rover.vote(hyps_i, {"paddle": 1.0, "tesseract": 0.7}, CASE)] == ["I", "went"]
    hyps_i_crnn = {"paddle": h("paddle", "i went", 0.9), "crnn": h("crnn", "I WENT", None)}
    assert [w.text for w in rover.vote(hyps_i_crnn, {"paddle": 1.0, "crnn": 0.7}, CASE)] == ["I", "went"]

    # Internal capitals preserved when borrowing case pattern from a case-aware engine.
    hyps_mc = {"paddle": h("paddle", "McDonal", 0.9), "crnn": h("crnn", "MCDONALD", None)}
    assert rover.vote(hyps_mc, {"paddle": 0.7, "crnn": 1.0}, CASE)[0].text == "McDonald"
    hyps_mc_match = {"paddle": h("paddle", "McDonald", 0.9), "crnn": h("crnn", "MCDONALD", None)}
    assert rover.vote(hyps_mc_match, {"paddle": 1.0, "crnn": 0.7}, CASE)[0].text == "McDonald"
    hyps_ip = {"paddle": h("paddle", "iPhon,", 0.9), "crnn": h("crnn", "IPHONE", None)}
    # Preserves internal capital 'P', and does not copy ',' from non-matching typo "iPhon,".
    assert rover.vote(hyps_ip, {"paddle": 0.7, "crnn": 1.0}, CASE)[0].text == "iPhone"

    # Curly apostrophe normalized to ASCII straight apostrophe in key and surface.
    hyps_apo = {"paddle": h("paddle", "don\u2019t", 0.9), "crnn": h("crnn", "DON'T", None)}
    w = rover.vote(hyps_apo, {"paddle": 1.0, "crnn": 0.7}, CASE)[0]
    assert w.text == "don't" and w.conf == 1.0


def test_lexicon_bonus_safer_for_short_words_digits_hyphens_and_proper_nouns():
    lx = frozenset({"so", "fob", "smith", "devices", "red", "eyed", "attention"})
    assert rover.in_lexicon("red-eyed", lx)
    # Short 2-3 char lexicon bonus is scaled down so a weaker engine does not override a stronger one.
    short3 = {"paddle": h("paddle", "fop", 0.9), "crnn": h("crnn", "FOB", None)}
    assert rover.vote(short3, {"paddle": 1.0, "crnn": 0.9}, CASE, lx, 1.5)[0].text == "fop"
    # Equal-weight tie still breaks toward the lexicon word.
    short3_tie = {"paddle": h("paddle", "fop", 0.9), "tesseract": h("tesseract", "fob", 0.9)}
    assert rover.vote(short3_tie, {"paddle": 0.8, "tesseract": 0.8}, CASE, lx, 1.5)[0].text == "fob"

    # Digits are not overridden by a dictionary word like "SO".
    digits = {"paddle": h("paddle", "50", 0.9), "crnn": h("crnn", "SO", None)}
    assert rover.vote(digits, {"paddle": 1.0, "crnn": 0.9}, CASE, lx, 1.5)[0].text == "50"

    # Mid-sentence capitalized proper noun and internal-cap name are protected from lexicon bonus.
    name = {"paddle": h("paddle", "met Smyth", 0.9), "crnn": h("crnn", "MET SMITH", None)}
    assert [w.text for w in rover.vote(name, {"paddle": 1.0, "crnn": 0.9}, CASE, lx, 1.5)] == ["met", "Smyth"]
    brand = {"paddle": h("paddle", "DeVries", 0.9), "crnn": h("crnn", "DEVICES", None)}
    assert rover.vote(brand, {"paddle": 1.0, "crnn": 0.9}, CASE, lx, 1.5)[0].text == "DeVries"

    # Sentence-start typo still benefits from lexicon bonus.
    start = {"paddle": h("paddle", "Attentian", 0.9), "crnn": h("crnn", "ATTENTION", None)}
    assert rover.vote(start, {"paddle": 1.0, "crnn": 0.9}, CASE, lx, 1.5)[0].text == "Attention"

    # Closing quote after period still counts as sentence end for the next word.
    after_quote = {"paddle": h("paddle", 'Stop." Attentian', 0.9), "crnn": h("crnn", "STOP ATTENTION", None)}
    assert [w.text for w in rover.vote(after_quote, {"paddle": 1.0, "crnn": 0.9}, CASE, lx, 1.5)] == ['Stop."', "Attention"]

    # Split/merge parts do not get misclassified as camelCase internal caps.
    lx2 = frozenset({"doorman", "door", "man"})
    split_merge = {"paddle": h("paddle", "Door Man left", 0.9), "crnn": h("crnn", "DOORMAN LEFT", None)}
    assert [w.text for w in rover.vote(split_merge, {"paddle": 1.0, "crnn": 0.9}, CASE, lx2, 1.5)] == ["Doorman", "left"]


def test_repeated_words_alignment_and_vote():
    # Repeated tokens align cleanly without collapsing distinct occurrences.
    pairs = rover.align(["the", "cat", "and", "the", "cat"], ["the", "cat", "and", "the", "cat"])
    assert pairs == [(i, i) for i in range(5)]

    hyps = {
        "paddle": h("paddle", "very very good", 0.9),
        "crnn": h("crnn", "VERY GOOD", None),
        "tesseract": h("tesseract", "very very good", 0.8),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7, "tesseract": 0.7}, CASE)
    assert [w.text for w in words] == ["very", "very", "good"]
    assert words[0].conf < 1.0 or words[1].conf < 1.0

    # Under default weights, a duplicate word added only by CRNN is dropped by Paddle's null vote.
    from docdigitize.config import DEFAULT_WEIGHTS
    dup_ins = {
        "paddle": h("paddle", "very good", 0.9),
        "crnn": h("crnn", "VERY VERY GOOD", 0.95),
    }
    assert [w.text for w in rover.vote(dup_ins, DEFAULT_WEIGHTS, CASE)] == ["very", "good"]


def test_token_leading_trailing_whitespace_is_stripped():
    hyps = {
        "paddle": Hypothesis("paddle", "hello world", 0.9, [Token("  hello  ", 0.9), Token(" world", 0.9)]),
        "crnn": h("crnn", "HELLO WORLD", None),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7}, CASE)
    assert [w.text for w in words] == ["hello", "world"]
    assert all(w.conf == 1.0 for w in words)


def test_punctuation_preservation_and_splits_merges():
    hyps = {
        "paddle": h("paddle", '"hello," world!', 0.9),
        "crnn": h("crnn", "HELLO WORLD", None),
    }
    words = rover.vote(hyps, {"paddle": 1.0, "crnn": 0.7}, CASE)
    assert [w.text for w in words] == ['"hello,"', "world!"]
    assert all(w.conf == 1.0 for w in words)

    # All-punctuation token survives without losing characters.
    punct_hyps = {
        "paddle": h("paddle", "yes --- no", 0.9),
        "tesseract": h("tesseract", "yes --- no", 0.9),
    }
    assert [w.text for w in rover.vote(punct_hyps, {"paddle": 1.0, "tesseract": 0.7}, CASE)] == ["yes", "---", "no"]

    # Custom flag_below kwarg works without changing default behavior.
    split_hyps = {
        "paddle": h("paddle", "hello", 0.9),
        "tesseract": h("tesseract", "hallo", 0.4),
    }
    default_w = rover.vote(split_hyps, {"paddle": 1.0, "tesseract": 0.6}, CASE)[0]
    strict_w = rover.vote(split_hyps, {"paddle": 1.0, "tesseract": 0.6}, CASE, flag_below=0.85)[0]
    assert not default_w.flagged and strict_w.flagged


def test_adaptive_weights_adjusts_conservatively_on_degradations():
    from types import SimpleNamespace

    base = {"paddle": 1.0, "crnn": 0.59, "tesseract": 0.2, "easyocr": 0.1}
    copy_none = rover.adaptive_weights(base, None)
    assert copy_none == base and copy_none is not base

    clean = rover.adaptive_weights(base, SimpleNamespace(is_blurry=False, is_noisy=False, uneven_illumination=False))
    assert clean == base

    degraded = rover.adaptive_weights(base, SimpleNamespace(is_blurry=True, is_noisy=True, uneven_illumination=False))
    assert degraded["crnn"] > base["crnn"]
    assert degraded["tesseract"] < base["tesseract"]
    assert degraded["easyocr"] < base["easyocr"]
    assert all(v >= 0.0 for v in degraded.values())

    via_warnings = rover.adaptive_weights(base, SimpleNamespace(warnings=["heavy blur detected"]))
    assert via_warnings["crnn"] > base["crnn"]

    neg_base = {"paddle": 1.0, "crnn": -0.5}
    assert rover.adaptive_weights(neg_base, None)["crnn"] == 0.0


def test_correlate_discount_downweights_nearly_identical_secondary_engine():
    hyps = {
        "paddle": h("paddle", "the quick brown fox jumps over", 0.9),
        "tesseract": h("tesseract", "The quick brown fox jumps over.", 0.9),
        "crnn": h("crnn", "THE QU1CK BR0WN F0X JUMPD OVER", None),
    }
    weights = {"paddle": 1.0, "tesseract": 0.8, "crnn": 0.6}
    eff = rover.correlate_discount(weights, hyps)
    assert eff["paddle"] == 1.0
    # Tesseract matches paddle (>0.95 normalized similarity) so it gets discounted.
    assert eff["tesseract"] < weights["tesseract"]
    assert eff["tesseract"] == 0.4
    # Distinct hypothesis is not discounted.
    assert eff["crnn"] == 0.6

    # Empty text does not crash or falsely correlate.
    empty_hyps = {"paddle": h("paddle", "", 0.9), "crnn": h("crnn", "", None)}
    assert rover.correlate_discount({"paddle": 1.0, "crnn": 0.6}, empty_hyps) == {"paddle": 1.0, "crnn": 0.6}


def test_vote_char_consensus_recovers_missing_char_and_preserves_case():
    hyps = {
        "paddle": h("paddle", "Helo World", 0.9),
        "crnn": h("crnn", "HELLO WORLD", None),
        "tesseract": h("tesseract", "Hello World", 0.9),
    }
    out = rover.vote_char_consensus(hyps, {"paddle": 1.0, "crnn": 0.7, "tesseract": 0.7}, CASE)
    assert out == "Hello World"

    # Case-unaware only output is lowercased (not shouted).
    crnn_only = {"crnn": h("crnn", "THE DOORMAN", None)}
    assert rover.vote_char_consensus(crnn_only, {"crnn": 1.0}, CASE) == "the doorman"

    # Empty/zero-weight returns empty string.
    assert rover.vote_char_consensus(crnn_only, {"crnn": 0.0}, CASE) == ""
    assert rover.vote_char_consensus({}, {"paddle": 1.0}, CASE) == ""
