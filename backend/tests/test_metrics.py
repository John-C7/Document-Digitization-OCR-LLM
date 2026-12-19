from docdigitize import metrics


def test_SC_005_03_raw_and_normalised_rates():
    m = metrics.score("The cat sat.", "THE CAT SAT")
    assert m["cer"] > 0.5            # case and the full stop count in the raw rate
    assert m["cer_norm"] == 0.0 and m["wer_norm"] == 0.0


def test_SC_005_03_line_breaks_count_as_spaces_and_quotes_are_unified():
    assert metrics.score("a b\nc", "a b c")["cer"] == 0.0
    assert metrics.score("can’t", "can't")["cer"] == 0.0


def test_SC_005_03_pooled_is_total_edits_over_total_length():
    p = metrics.pooled([("abcd", "abcx"), ("ab", "ab")])
    assert p["cer"] == round(1 / 6, 4) and p["items"] == 2


def test_SC_005_03_empty_reference():
    assert metrics.cer("", "") == 0.0 and metrics.cer("", "x") == 1.0
    assert metrics.wer("", "") == 0.0 and metrics.wer("", "x") == 1.0
    assert metrics.cer("abc", "") == 1.0 and metrics.wer("a b", "") == 1.0


def test_canonical_and_normalized_handle_typography():
    assert metrics.canonical("\u201cHello\u201d \u2013 it\u2019s \u2014 fine") == '"Hello" - it\'s - fine'
    assert metrics.normalized("'Hello,' she said—it's ok!") == "hello she said it's ok"


def test_pooled_weights_by_reference_length():
    p = metrics.pooled([("a" * 10, "a" * 9 + "x"), ("bb", "xx")])
    assert p["cer"] == round(3 / 12, 4)
    assert p["ref_chars"] == 12 and p["ref_words"] == 2 and p["items"] == 2


def test_wer_raw_vs_normalized():
    m = metrics.score("Hello, world!", "hello world")
    assert m["wer"] == 1.0
    assert m["wer_norm"] == 0.0
