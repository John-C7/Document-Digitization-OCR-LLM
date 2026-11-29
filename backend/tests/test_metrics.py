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
