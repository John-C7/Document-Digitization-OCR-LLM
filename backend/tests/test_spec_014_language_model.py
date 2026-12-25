"""Spec 014, part 2: language model fusion, confidences, fallback and the model builder."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from docdigitize.detok import lm_tokens
from docdigitize.engines.crnn import CRNNEngine
from docdigitize.model import Line
from docdigitize.pipeline import _engine_fingerprint
from htr_pipeline.reader.ctc import ctc_best_path, ctc_best_path_with_spans, ctc_prefix_beam_search_top_k
from htr_pipeline.reader.lm import ArpaModel, ctc_align, ctc_lm_beam_search, word_class

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "models")]

import build_lm  # noqa: E402
import tune_lm  # noqa: E402

CHARS = list(" ,.0123456789@abcdefghijklmnopqrstuvwxyz")
BOX = (0, 0, 400, 40)


def ctc(text: str, swaps: dict[int, list[tuple[str, float]]] | None = None, peak: float = 0.96) -> np.ndarray:
    """Network output spelling ``text``; ``swaps`` gives position -> [(character, probability), ...]."""
    rows = []
    for i, c in enumerate(text):
        row = np.full(len(CHARS) + 1, 1e-6)
        for ch, p in (swaps or {}).get(i, [(c, peak)]):
            row[CHARS.index(ch) + 1] = p
        row[0] = max(1e-6, 1 - row[1:].sum())
        blank = np.full(len(CHARS) + 1, 1e-6)
        blank[0] = 1 - blank[1:].sum()
        rows += [row, blank]
    return np.array(rows)[:, None, :]


def write_arpa(path: Path, unigrams: dict[str, float], bigrams: dict[str, float] | None = None) -> Path:
    lines = ["\\data\\", "", "\\1-grams:", *(f"{p}\t{w}\t-0.3" for w, p in unigrams.items())]
    if bigrams:
        lines += ["", "\\2-grams:", *(f"{p}\t{w}" for w, p in bigrams.items())]
    path.write_text("\n".join([*lines, "", "\\end\\", ""]), encoding="utf-8")
    return path


@pytest.fixture()
def lm_file(tmp_path):
    return write_arpa(tmp_path / "w.arpa", {"<unk>": -6, "the": -1, "cat": -2, "sat": -2, ",": -1, "in": -1.5, "<num>": -2.5},
                      {"the cat": -0.5, "cat sat": -0.4})


def engine(path: Path | None, **kw) -> CRNNEngine:
    eng = CRNNEngine(decoder="prefix_beam_search", top_k_beams=5, kenlm_path=path if path else "", **kw)
    eng._chars, eng.granularity = CHARS, "line"
    eng._load_language_model()
    return eng


# "the cot sat": the network slightly prefers "cot"
OVERRULED = ctc("the cot sat", {5: [("o", 0.55), ("a", 0.40)]})
CLEAR = ctc("the cat sat", {5: [("a", 0.90), ("o", 0.05)]})


def test_SC_014_05_the_model_reorders_beams_but_scores_stay_acoustic(lm_file):
    lm = ArpaModel(lm_file)
    plain = dict(ctc_prefix_beam_search_top_k(OVERRULED, CHARS, beam_width=25)[0])
    beams = ctc_lm_beam_search(OVERRULED, CHARS, lm)[0]
    assert ctc_best_path(OVERRULED, CHARS) == ["the cot sat"] and beams[0].text == "the cat sat"
    for b in beams[:2]:
        assert b.acoustic == pytest.approx(plain[b.text], abs=1e-3)
    want = sum((-1, -0.5, -0.4)) * 0.5 * math.log(10) + 3  # the, the cat, cat sat; alpha 0.5, beta 1
    assert beams[0].fused == pytest.approx(beams[0].acoustic * 11 + want, abs=1e-6)
    off = ctc_lm_beam_search(OVERRULED, CHARS, lm, alpha=0, beta=0)[0]
    assert off[0].text == "the cot sat"


def test_SC_014_05_cascade_margin_check_still_runs_with_a_model(lm_file):
    eng = engine(lm_file)
    text, conf, _tokens, alts, margin, scale = eng._decode_line_probs(OVERRULED, BOX)
    assert text == "the cat sat" and scale == "acoustic"
    assert margin == 0.0 and alts[0][1] < alts[1][1]  # overruled: never a confident line
    text, _c, _t, _a, margin, scale = eng._decode_line_probs(CLEAR, BOX)
    plain = engine(None)._decode_line_probs(CLEAR, BOX)
    assert (text, scale) == (plain[0], plain[5])
    assert margin == pytest.approx(plain[4], abs=1e-3) and margin > 0.1


def test_SC_014_06_confidence_is_computed_for_the_chosen_text(lm_file):
    text, conf, tokens, _alts, _m, _s = engine(lm_file)._decode_line_probs(OVERRULED, BOX)
    assert [t.text for t in tokens] == ["the", "cat", "sat"]
    assert conf is not None and 0 < conf < 1
    confs = [t.conf for t in tokens]
    assert confs[0] == pytest.approx(0.96, abs=1e-3)
    assert confs[1] == pytest.approx((0.96 + 0.40 + 0.96) / 3, abs=1e-3)  # "a" had 0.40, not "o"'s 0.55
    assert tokens[0].box[2] <= tokens[1].box[0] < tokens[1].box[2] <= tokens[2].box[0]


def test_SC_014_06_alignment_agrees_with_the_greedy_path_and_handles_repeats():
    probs = ctc("the hall, 1950")
    text, conf, spans = ctc_best_path_with_spans(probs, CHARS)[0]
    got = ctc_align(probs, CHARS, text)
    assert got[0] == pytest.approx(conf)
    assert [(w, s, e) for w, _c, s, e in got[1]] == [(w, s, e) for w, _c, s, e in spans]
    assert ctc_align(probs[:3], CHARS, "too long for this") is None
    # "ll" needs a blank between the letters: two timesteps cannot spell it
    assert ctc_align(probs[:2], CHARS, "ll") is None and ctc_align(probs[:3], CHARS, "ll") is not None


def test_SC_014_07_missing_or_broken_model_reads_like_the_plain_beam_and_says_so(tmp_path):
    broken = tmp_path / "cut.arpa"
    broken.write_text("\\data\\\n\\1-grams:\n-1\tthe\n", encoding="utf-8")
    binary = tmp_path / "lm.bin"
    binary.write_bytes(b"mmap lm http://kheafield.com/code format version 5\n\0\xff\xfe")
    plain = engine(None)
    for bad in (tmp_path / "missing.arpa", broken, binary):
        eng = engine(bad)
        summary = eng.language_model_summary()
        assert summary["active"] is False and summary["error"] and summary["sha256"] is None
        assert eng._decode_line_probs(OVERRULED, BOX) == plain._decode_line_probs(OVERRULED, BOX)


def test_SC_014_07_cached_readings_are_keyed_by_the_model_in_use(tmp_path, lm_file):
    def key(eng):
        return str(_engine_fingerprint(eng, "crnn")[2])

    with_lm = engine(lm_file)
    assert with_lm.language_model_summary()["active"]
    before = key(with_lm)
    assert before != key(engine(tmp_path / "missing.arpa"))
    assert before != key(engine(lm_file, kenlm_alpha=0.9))
    write_arpa(lm_file, {"<unk>": -6, "the": -2})  # same path, other model
    assert key(engine(lm_file)) != before


def test_SC_014_08_punctuation_is_split_for_scoring_only(lm_file):
    lm = ArpaModel(lm_file)
    probs = ctc("the cat, sat", peak=0.9999)
    beam = ctc_lm_beam_search(probs, CHARS, lm, alpha=1, beta=0, split_words=lm_tokens)[0][0]
    assert beam.text == "the cat, sat"  # returned as written
    ln = math.log(10)
    # the | the cat | "," backs off from cat | sat backs off from ","
    assert beam.fused - beam.acoustic * 12 == pytest.approx((-1 - 0.5 + (-0.3 - 1) + (-0.3 - 2)) * ln, abs=1e-6)
    assert build_lm.model_words('He said "no", at 12:30.') == ["He", "said", '"', "no", '"', ",", "at", "<num>", "."]


def test_SC_014_08_contractions_count_the_same_with_either_spacing(tmp_path):
    joined, spaced = "I don't, it's the men's.", "I don ' t , it ' s the men ' s ."
    assert lm_tokens(joined) == lm_tokens(spaced) == build_lm.model_words(joined) == spaced.split()
    chars = [*CHARS, "'"]
    lm = ArpaModel(write_arpa(tmp_path / "w.arpa", {"<unk>": -6, "don": -2, "'": -1, "t": -2}))

    def bonus(text):
        rows = np.full((2 * len(text), 1, len(chars) + 1), 1e-9)
        for i, c in enumerate(text):
            rows[2 * i, 0, chars.index(c) + 1] = rows[2 * i + 1, 0, 0] = 1.0
        best = ctc_lm_beam_search(rows, chars, lm, alpha=0.5, beta=2, split_words=lm_tokens)[0][0]
        assert best.text == text
        return best.fused - best.acoustic * len(text)

    assert bonus("don't") == pytest.approx(bonus("don ' t"), abs=1e-6)


def test_SC_014_08_punctuation_earns_no_word_bonus(lm_file):
    probs, lm = ctc("the cat,", peak=0.9999), ArpaModel(lm_file)
    scores = [ctc_lm_beam_search(probs, CHARS, lm, alpha=0, beta=b, split_words=lm_tokens)[0][0].fused for b in (0, 1)]
    assert scores[1] - scores[0] == pytest.approx(2)  # "the" and "cat"


def test_SC_014_07_broken_input_is_named_or_refused(tmp_path):
    with pytest.raises(ValueError, match="'dog' is in a 2-gram"):
        ArpaModel(write_arpa(tmp_path / "w.arpa", {"the": -1}, {"the dog": -1}))
    assert ctc_align(np.zeros((0, 1, len(CHARS) + 1)), CHARS, "the") is None
    assert ctc_align(ctc("the")[:, :, :5], CHARS, "the") is None  # fewer classes than characters


def test_SC_014_08_builder_cleans_text_and_drops_held_out_sentences():
    wiki = " = Title = \n The 3 @,@ 000 men 's camp was well @-@ known . It <unk> away . \n café life — quiet . \n"
    assert list(build_lm.sentences(wiki)) == ["The 3,000 men's camp was well-known.", "cafe life - quiet."]
    book = "licence\n*** START OF THE BOOK ***\nIt was\nlate. He left.\n\nEND\n*** END OF THE BOOK ***\nmore licence"
    assert list(build_lm.sentences(book)) == ["It was late.", "He left."]

    held = build_lm.HeldOut(["one two three four five six seven eight nine", "a short line of words", "too short"])
    assert held.overlaps("He wrote: two, three four FIVE six seven eight nine.")
    assert not held.overlaps("two three four five six seven eight and then")
    assert held.overlaps("Here is a short line of words again") and not held.overlaps("this is too short")


@pytest.mark.parametrize("prune", [(0, 0), (1, 1)])
def test_SC_014_08_built_model_is_a_probability_distribution(tmp_path, prune):
    rng = np.random.default_rng(1)
    words = [f"w{chr(97 + i)}" for i in range(12)]
    weight = 1 / np.arange(1, 13)
    sents = [" ".join(rng.choice(words, p=weight / weight.sum(), size=rng.integers(1, 9))) for _ in range(400)]
    ids, names, stats = build_lm.encode(sents, build_lm.HeldOut([]), min_count=2, max_words=10**6)
    assert stats["sentences"] == 400
    path = tmp_path / "m.arpa.gz"
    sizes = build_lm.write_arpa(path, names, build_lm.estimate(ids, len(names) - 1, prune))
    lm = ArpaModel(path)
    assert lm.order == 3 and sizes["3"] > 0
    vocab = [w for w in lm.vocab if w not in ("<s>", "</s>")]
    for ctx in [(), ("wa",), ("wl",), ("wa", "wa"), ("wa", "wb"), ("wk", "wl"), ("wl", "wl")]:
        state = tuple(lm.vocab[w] for w in ctx)
        assert sum(10 ** lm.score(state, w)[0] for w in vocab) == pytest.approx(1.0, abs=1e-3), ctx
    # it learned something: a pair seen often beats the word alone
    assert lm.score((), "wa")[0] > lm.score((), "wl")[0] > lm.score((), "zzz")[0]


def test_SC_014_09_numbers_and_codes_are_not_treated_as_unknown_words(tmp_path, lm_file):
    lm = ArpaModel(lm_file)
    num = lm.score((), "1950")[0]
    assert num == lm.score((), "1958")[0] == -2.5
    assert lm.score((), "zzz")[0] == -6
    bare = ArpaModel(write_arpa(tmp_path / "bare.arpa", {"<unk>": -6, "the": -1}))
    assert bare.score((), "1950")[0] == bare.score((), "a@b.org")[0] == -4.0
    kinds = {"1950": "<num>", "$1,200.50": "<num>", "12:30": "<num>", "3rd": "<num>", "50%": "<num>", ".5": "<num>",
             "B2C-7": "<code>", "l0ve": "<code>", "a@b.org": "<code>", "https://x.org": "<code>", "word": None, "@": None}
    assert {w: word_class(w) for w in kinds} == kinds
    # the network decides between two numbers, whatever the weights
    probs = ctc("in 1950", {6: [("0", 0.55), ("8", 0.44)]}, peak=0.9999)
    for alpha in (0.5, 2.0):
        assert ctc_lm_beam_search(probs, CHARS, lm, alpha=alpha)[0][0].text == "in 1950"


def test_SC_014_08_gate_needs_a_clear_gain_and_no_harm():
    def counts(char_edits, word_edits, n=200):
        return np.array([[char_edits, 40, w, 8] for w in np.resize(word_edits, n)], dtype=float)

    base, better, same = counts(2, [1, 2]), counts(2, [1, 1]), counts(2, [2, 1])
    hard = counts(2, [1])
    assert tune_lm.gate(base, better, hard, hard)["passed"]
    assert not tune_lm.gate(base, same, hard, hard)["passed"]                 # no clear WER gain
    assert not tune_lm.gate(base, counts(3, [1, 1]), hard, hard)["passed"]    # CER rose
    assert not tune_lm.gate(base, better, hard, counts(3, [1]))["passed"]     # Hard-ASCII got worse


def test_SC_014_05_a_line_the_model_overruled_goes_to_the_ensemble(lm_file):
    """The cascade reads margin and scale from the hypothesis; both must arrive."""
    from docdigitize.imaging import PreprocessOptions, preprocess

    eng = engine(lm_file)
    eng._session = type("S", (), {"run": lambda self, _o, _i: [OVERRULED]})()
    eng._transform = lambda img, target_height=48: np.zeros((48, 64), np.float32)
    eng._read_word = eng._default_read = object()
    page = preprocess(np.full((60, 420, 3), 255, np.uint8), PreprocessOptions(deskew=False))
    line = Line(id=0, box=(5, 5, 400, 50), quad=[[5, 5], [400, 5], [400, 50], [5, 50]], segments=[])
    hyp = eng._read_lines_batched(page, [line])[0]
    assert (hyp.text, hyp.beam_margin, hyp.beam_margin_scale) == ("the cat sat", 0.0, "acoustic")
