"""Tests for Spec 011 (Milestone 1.2): ROVER v3 weights, calibration, beam corroboration, coherence unblock."""
from __future__ import annotations

import types

from docdigitize import coherence, config, rover
from docdigitize.api import _options
from docdigitize.model import ConsensusLine, Hypothesis, Token, Word


def _h(engine: str, text: str, conf: float = 0.9, *, alts: list[tuple[str, float]] | None = None) -> Hypothesis:
    return Hypothesis(engine, text, conf, [Token(w, conf) for w in text.split()], alternatives=alts or [])


def test_SC_011_03_resolve_default_weights_and_api_none():
    # Legacy v1 keeps exact DEFAULT_WEIGHTS
    assert config.DEFAULT_WEIGHTS == {"paddle": 1.0, "crnn": 0.59, "tesseract": 0.0, "easyocr": 0.0}
    v1_eng = types.SimpleNamespace(case_aware=False, granularity="word")
    assert config.resolve_default_weights(v1_eng) == config.DEFAULT_WEIGHTS
    assert config.resolve_default_weights(None) == config.DEFAULT_WEIGHTS

    # v3 line-mode case-aware resolves to V3_DEFAULT_WEIGHTS
    v3_eng = types.SimpleNamespace(case_aware=True, granularity="line")
    resolved = config.resolve_default_weights(v3_eng)
    assert resolved == config.V3_DEFAULT_WEIGHTS
    assert resolved["crnn"] >= resolved["paddle"]

    # API _options passes weights=None when omitted, preserves explicit dict
    opts_omitted = _options("{}")
    assert opts_omitted.weights is None

    opts_explicit = _options('{"weights": {"paddle": 1.0, "crnn": 0.59}}')
    assert opts_explicit.weights is not None
    assert opts_explicit.weights["paddle"] == 1.0
    assert opts_explicit.weights["crnn"] == 0.59


def test_SC_011_04_engine_calibration_and_beam_corroboration():
    case = {"paddle": True, "crnn": True}
    # Without calibration, paddle slightly higher conf wins when weights equal
    hyps = {
        "paddle": _h("paddle", "the cat", 0.95),
        "crnn": _h("crnn", "the cut", 0.80, alts=[("the cut", -0.10), ("the cat", -0.18)]),
    }
    words_no_cal = rover.vote(hyps, {"paddle": 1.0, "crnn": 1.0}, case)
    assert [w.text for w in words_no_cal] == ["the", "cat"]

    # Calibration that downweights overconfident paddle lets crnn win
    cal = {"paddle": lambda _c: 0.1, "crnn": lambda _c: 0.99}
    words_cal = rover.vote(hyps, {"paddle": 1.0, "crnn": 1.0}, case, engine_calibrators=cal)
    assert [w.text for w in words_cal] == ["the", "cut"]

    # Beam corroboration boosts paddle's competing word "cat" when it appears in CRNN top-K within delta
    hyps_corrob = {
        "paddle": _h("paddle", "cat", 0.80),
        "crnn": _h("crnn", "cut", 0.90, alts=[("cut", -0.10), ("cat", -0.25)]),
    }
    words_plain = rover.vote(hyps_corrob, {"paddle": 0.70, "crnn": 1.0}, case)
    assert words_plain[0].text == "cut"

    words_corrob = rover.vote(
        hyps_corrob,
        {"paddle": 0.70, "crnn": 1.0},
        case,
        beam_corrob_bonus=1.8,
        beam_corrob_delta=0.3,
    )
    assert words_corrob[0].text == "cat"

    # Never corroborate unilateral insertions against NULL votes
    hyps_ins = {
        "paddle": _h("paddle", "hello extra", 0.50),
        "crnn": _h("crnn", "hello", 0.95, alts=[("hello", -0.05), ("hello extra", -0.06)]),
    }
    words_ins = rover.vote(
        hyps_ins,
        {"paddle": 0.60, "crnn": 1.0},
        case,
        beam_corrob_bonus=5.0,
        beam_corrob_delta=0.5,
    )
    assert [w.text for w in words_ins] == ["hello"]


def test_SC_011_05_coherence_reasons_or_risk_preserves_sc_002_04():
    # Word.conf is 0.63 >= FLAG_BELOW (0.60) so flagged=False (SC-002-04 intact!)
    w = Word(
        text="teh",
        conf=0.63,
        votes={"crnn": "teh", "paddle": "the"},
        support=["crnn"],
        flagged=False,
        flag_reasons=["engine_disagreement", "oov"],
        risk_score=0.45,
    )
    line = ConsensusLine(
        id=0,
        box=(0, 0, 100, 30),
        quad=[[0, 0], [100, 0], [100, 30], [0, 30]],
        hypotheses={
            "crnn": _h("crnn", "teh"),
            "paddle": _h("paddle", "the"),
        },
        words=[w],
        text="teh",
        conf=0.63,
    )
    lex = frozenset({"the", "cat", "sat"})

    # conf_only skips because flagged=False
    _, edits_conf = coherence.rescore_lines([line], lexicon=lex, trigger_mode="conf_only")
    assert edits_conf == []

    # reasons_or_risk rescues unlocked disagreeing word while keeping Word.conf < lock_threshold (0.85)
    rescored, edits_rr = coherence.rescore_lines([line], lexicon=lex, trigger_mode="reasons_or_risk")
    assert len(edits_rr) == 1
    assert rescored[0].words[0].text == "the"

    # High-conf word (>= 0.85) stays locked even with flag_reasons
    w_locked = Word(
        text="teh",
        conf=0.90,
        votes={"crnn": "teh", "paddle": "the"},
        support=["crnn"],
        flagged=False,
        flag_reasons=["engine_disagreement", "oov"],
        risk_score=0.45,
    )
    line_locked = ConsensusLine(
        id=1,
        box=(0, 0, 100, 30),
        quad=[[0, 0], [100, 0], [100, 30], [0, 30]],
        hypotheses={"crnn": _h("crnn", "teh"), "paddle": _h("paddle", "the")},
        words=[w_locked],
        text="teh",
        conf=0.90,
    )
    _, edits_locked = coherence.rescore_lines([line_locked], lexicon=lex, trigger_mode="reasons_or_risk")
    assert edits_locked == []

    # OOV alone below min_risk is NOT touched (protects rare/proper nouns)
    w_oov = Word(
        text="Zyzx",
        conf=0.72,
        votes={"crnn": "Zyzx", "paddle": "Zyzx"},
        support=["crnn", "paddle"],
        flagged=False,
        flag_reasons=["oov"],
        risk_score=0.10,
    )
    line_oov = ConsensusLine(
        id=2,
        box=(0, 0, 100, 30),
        quad=[[0, 0], [100, 0], [100, 30], [0, 30]],
        hypotheses={"crnn": _h("crnn", "Zyzx"), "paddle": _h("paddle", "Zyzx")},
        words=[w_oov],
        text="Zyzx",
        conf=0.72,
    )
    _, edits_oov = coherence.rescore_lines([line_oov], lexicon=lex, trigger_mode="reasons_or_risk")
    assert edits_oov == []


def test_SC_013_02_writer_words_never_cost_a_dictionary_word_its_bonus():
    lex = frozenset({"house"})
    aware = {"paddle": True, "crnn": True}

    def winner(paddle, crnn, writer):
        hyps = {
            "paddle": Hypothesis("paddle", paddle[0], paddle[1], [Token(*paddle)]),
            "crnn": Hypothesis("crnn", crnn[0], crnn[1], [Token(*crnn)]),
        }
        words = rover.vote(hyps, config.V3_DEFAULT_WEIGHTS, aware, lex, 2.5, writer_lexicon=writer)
        return " ".join(w.text for w in words)

    # The dictionary bonus rescues "house"; learning "house" from this writer must not undo that.
    assert winner(("house", 0.90), ("hovse", 0.95), frozenset()) == "house"
    assert winner(("house", 0.90), ("hovse", 0.95), frozenset({"house"})) == "house"
    # A name only this writer uses gets the same bonus against a misreading...
    assert winner(("quill", 0.90), ("qvill", 0.95), frozenset()) == "qvill"
    assert winner(("quill", 0.90), ("qvill", 0.95), frozenset({"quill"})) == "quill"
    # ...and competes with a dictionary word on the engines' confidence alone.
    assert winner(("house", 0.90), ("hoase", 0.95), frozenset({"hoase"})) == "hoase"


def test_SC_011_03_partial_weights_fill_in_from_the_loaded_model():
    v3 = types.SimpleNamespace(case_aware=True, granularity="line")
    assert config.effective_weights({"tesseract": 0.3}, v3) == {**config.V3_DEFAULT_WEIGHTS, "tesseract": 0.3}
    assert config.effective_weights(None, None) == config.DEFAULT_WEIGHTS
    assert _options('{"weights": {"tesseract": 0.3}}').weights == {"tesseract": 0.3}
