"""Unit and integration tests for CTC prefix/KenLM beam search and local coherence rescoring."""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from docdigitize import api, coherence, pipeline, runs
from docdigitize.engines import crnn as crnn_mod
from docdigitize.imaging import PreprocessOptions, preprocess
from docdigitize.layout import group_lines
from docdigitize.model import CoherenceEdit, ConsensusLine, Hypothesis, Token, Word
from htr_pipeline import reader as htr_reader
from htr_pipeline.reader.ctc import (
    ctc_kenlm_beam_search,
    ctc_prefix_beam_search,
    ctc_prefix_beam_search_top_k,
)


def _make_ctc_probs(seq_probs: list[list[float]]) -> np.ndarray:
    """Build (T, B=1, C) probability array from per-timestep probability rows."""
    arr = np.asarray(seq_probs, dtype=np.float64)[:, None, :]
    return arr / arr.sum(axis=-1, keepdims=True)


def _make_word(
    text: str,
    *,
    conf: float = 0.45,
    flagged: bool = True,
    votes: dict[str, str | None] | None = None,
    support: list[str] | None = None,
    raw_confs: dict[str, float | None] | None = None,
) -> Word:
    return Word(
        text=text,
        conf=conf,
        votes=votes if votes is not None else {"paddle": text},
        support=support if support is not None else ["paddle"],
        flagged=flagged,
        raw_confs=raw_confs if raw_confs is not None else {"paddle": conf},
    )


def _make_line(
    words: list[Word],
    *,
    line_id: int = 0,
    hypotheses: dict[str, Hypothesis] | None = None,
) -> ConsensusLine:
    conf = sum(w.conf for w in words) / len(words) if words else 0.0
    return ConsensusLine(
        id=line_id,
        box=(0, 0, 200, 30),
        quad=[[0, 0], [200, 0], [200, 30], [0, 30]],
        hypotheses=hypotheses or {},
        words=words,
        text=" ".join(w.text for w in words),
        conf=round(conf, 3),
    )


def test_prefix_beam_search_top_k_probs_and_logits_ranked():
    chars = ["A", "B", "C"]
    # Blank=0, A=1, B=2, C=3. Ambiguous frame 1 between A and B.
    probs = _make_ctc_probs([
        [0.05, 0.90, 0.03, 0.02],  # A
        [0.998, 0.001, 0.0005, 0.0005],  # blank-dominated frame (exercises skip path)
        [0.05, 0.05, 0.55, 0.35],  # B or C
    ])
    top_k = ctc_prefix_beam_search_top_k(probs, chars, beam_width=6, top_k=4)
    assert len(top_k) == 1
    hyps = top_k[0]
    assert len(hyps) == 4
    texts = [t for t, _ in hyps]
    scores = [s for _, s in hyps]
    assert "AB" in texts and "AC" in texts
    assert texts[0] == "AB"
    assert scores == sorted(scores, reverse=True)
    assert all(s <= 0.0 and math.isfinite(s) for s in scores)

    # Identical decoding from raw logits.
    logits = np.log(np.clip(probs, 1e-12, 1.0)) + 2.5
    top_k_logits = ctc_prefix_beam_search(logits, chars, beam_width=6, return_top_k=4)
    assert [t for t, _ in top_k_logits[0]] == texts
    for (_, s1), (_, s2) in zip(hyps, top_k_logits[0]):
        assert s1 == pytest.approx(s2, abs=1e-6)


def test_prefix_beam_search_default_return_top_k_one_backwards_compat():
    chars = ["C", "A", "T"]
    probs = _make_ctc_probs([
        [0.05, 0.90, 0.03, 0.02],
        [0.05, 0.02, 0.90, 0.03],
        [0.05, 0.02, 0.03, 0.90],
    ])
    single = ctc_prefix_beam_search(probs, chars, beam_width=5, return_top_k=1)
    assert isinstance(single, list) and len(single) == 1
    text, conf = single[0]
    assert text == "CAT"
    assert isinstance(conf, float) and 0.0 < conf <= 1.0

    # All-blank input returns ("", None).
    blank = _make_ctc_probs([[1.0, 0.0, 0.0, 0.0]])
    assert ctc_prefix_beam_search(blank, chars) == [("", None)]


def test_ctc_kenlm_beam_search_falls_back_gracefully(tmp_path):
    chars = ["H", "I"]
    probs = _make_ctc_probs([
        [0.05, 0.90, 0.05],
        [0.05, 0.05, 0.90],
    ])
    expected = ctc_prefix_beam_search_top_k(probs, chars, beam_width=8, top_k=3)
    # Missing path -> graceful fallback.
    out_missing = ctc_kenlm_beam_search(
        probs, chars, kenlm_path=tmp_path / "does_not_exist.arpa", beam_width=8, top_k=3
    )
    assert out_missing == expected
    # Unset path -> graceful fallback.
    out_none = ctc_kenlm_beam_search(probs, chars, kenlm_path=None, beam_width=8, top_k=3)
    assert out_none == expected


def test_crnn_prefix_beam_search_emits_alternatives_and_keeps_legacy_decoders():
    chars = ["A", "B"]
    probs = _make_ctc_probs([
        [0.05, 0.60, 0.35],
        [0.95, 0.02, 0.03],
    ])

    class FakeSession:
        def run(self, _outputs, _inputs):
            return [probs]

    img = np.full((60, 120, 3), 255, dtype=np.uint8)
    img[15:45, 20:100] = 0
    prep = preprocess(img, PreprocessOptions(deskew=False))
    lines = group_lines([{
        "box": (10, 10, 110, 50),
        "quad": [[10, 10], [110, 10], [110, 50], [10, 50]],
        "text": "",
        "score": 0.9,
        "words": [("a", (15, 12, 105, 48))],
    }])

    eng_pb = crnn_mod.CRNNEngine(decoder="prefix_beam_search", top_k_beams=3)
    eng_pb._session = FakeSession()
    eng_pb._chars = chars
    eng_pb._transform = lambda arr: np.zeros((48, 64), dtype=np.float32)
    eng_pb._default_read = htr_reader.read
    eng_pb._read_word = htr_reader.read
    eng_pb.state = "ready"
    hyp_pb = eng_pb.read(prep, lines)[0]
    assert hyp_pb.text == "A"
    assert len(hyp_pb.alternatives) >= 2
    assert hyp_pb.alternatives[0][0] == "A"

    eng_bp = crnn_mod.CRNNEngine(decoder="best_path", top_k_beams=1)
    eng_bp._session = FakeSession()
    eng_bp._chars = chars
    eng_bp._transform = lambda arr: np.zeros((48, 64), dtype=np.float32)
    eng_bp._default_read = htr_reader.read
    eng_bp._read_word = htr_reader.read
    eng_bp.state = "ready"
    hyp_bp = eng_bp.read(prep, lines)[0]
    assert hyp_bp.text == "A"
    assert hyp_bp.alternatives == []


def test_visual_confusion_edit_one_neighbors_and_cap():
    rn_neighbors = dict(coherence.generate_visual_confusion_neighbors("rnorning"))
    assert "morning" in rn_neighbors
    assert rn_neighbors["morning"] == "visual:rn->m"

    cl_neighbors = dict(coherence.generate_visual_confusion_neighbors("cIear"))
    assert "clear" in cl_neighbors

    d_neighbors = dict(coherence.generate_visual_confusion_neighbors("cloor"))
    assert "door" in d_neighbors

    vv_neighbors = dict(coherence.generate_visual_confusion_neighbors("vvord"))
    assert "word" in vv_neighbors

    zero_neighbors = dict(coherence.generate_visual_confusion_neighbors("0pen"))
    assert "Open" in zero_neighbors

    s_neighbors = dict(coherence.generate_visual_confusion_neighbors("5tart"))
    assert "Start" in s_neighbors

    b_neighbors = dict(coherence.generate_visual_confusion_neighbors("8ook"))
    assert "Book" in b_neighbors

    # Verify max_candidates=8 keeps ROVER winner and competing engine votes first.
    w = _make_word(
        "rnarnarn",
        conf=0.40,
        flagged=True,
        votes={"paddle": "rnarnarn", "crnn": "VOTEONE", "tesseract": "votetwo"},
    )
    line = _make_line([w])
    cands = coherence._build_candidates_for_slot(
        line,
        0,
        max_candidates=8,
        lex=frozenset({"mamam"}),
        sess_lex=frozenset(),
        is_numeric_protected=False,
        is_proper_noun=False,
    )
    assert len(cands) <= 8
    assert [c.text for c in cands[:3]] == ["rnarnarn", "VOTEONE", "votetwo"]


def test_rescore_fixes_visual_confusion_and_emits_provenance():
    lex = frozenset({"good", "morning", "today"})
    line = _make_line([
        _make_word("Good", conf=0.95, flagged=False),
        _make_word("rnorning", conf=0.45, flagged=True),
        _make_word("today", conf=0.95, flagged=False),
    ])
    rescored, edits = coherence.rescore_lines([line], lexicon=lex)
    assert rescored[0].text == "Good morning today"
    assert line.text == "Good rnorning today"  # input not mutated
    assert len(edits) == 1
    edit = edits[0]
    assert isinstance(edit, CoherenceEdit)
    d = asdict(edit)
    assert set(d.keys()) == {
        "line_id",
        "word_idx",
        "original",
        "replacement",
        "candidates_scored",
        "ocr_score",
        "lm_score",
        "margin",
        "backend",
        "reason",
    }
    assert d["line_id"] == 0
    assert d["word_idx"] == 1
    assert d["original"] == "rnorning"
    assert d["replacement"] == "morning"
    assert d["candidates_scored"] >= 2
    assert d["margin"] >= 0.15
    assert d["backend"] == "ngram"
    assert d["reason"] == "visual:rn->m"


def test_five_hard_protection_locks():
    lex = frozenset({"good", "morning", "paid", "for", "met", "john", "smith", "book"})

    # Lock 1: unflagged or conf >= lock_threshold never modified.
    line_unflagged = _make_line([_make_word("rnorning", conf=0.40, flagged=False)])
    out1, edits1 = coherence.rescore_lines([line_unflagged], lexicon=lex, lock_threshold=0.85)
    assert out1[0].text == "rnorning" and edits1 == []

    line_high_conf = _make_line([_make_word("rnorning", conf=0.90, flagged=True)])
    out2, edits2 = coherence.rescore_lines([line_high_conf], lexicon=lex, lock_threshold=0.85)
    assert out2[0].text == "rnorning" and edits2 == []

    # Lock 2: numeric, date, currency, and ID tokens are protected from visual confusion.
    for tok in ("2025", "12/31/2025", "$150.00", "INV-1042", "50B"):
        line_num = _make_line([
            _make_word("Paid", conf=0.95, flagged=False),
            _make_word(tok, conf=0.40, flagged=True),
        ])
        out_n, edits_n = coherence.rescore_lines([line_num], lexicon=lex)
        assert out_n[0].words[1].text == tok and edits_n == []

    # Lock 3: mid-sentence proper noun skipped without competing engine vote or session lexicon.
    line_pn = _make_line([
        _make_word("met", conf=0.95, flagged=False),
        _make_word("Clair", conf=0.40, flagged=True),
    ])
    out_pn, edits_pn = coherence.rescore_lines([line_pn], lexicon=frozenset({"dair", "met"}))
    assert out_pn[0].words[1].text == "Clair" and edits_pn == []

    # Lock 4: word count never changes even if an engine vote contains whitespace.
    line_wc = _make_line([
        _make_word("the", conf=0.95, flagged=False),
        _make_word(
            "rnorning",
            conf=0.40,
            flagged=True,
            votes={"paddle": "rnorning", "tesseract": "two words"},
        ),
    ])
    out_wc, _ = coherence.rescore_lines([line_wc], lexicon=frozenset({"the", "two", "words"}))
    assert len(out_wc[0].words) == 2
    assert all(" " not in w.text for w in out_wc[0].words)

    # Lock 5: human-review locked_words prevents edits.
    line_locked = _make_line([
        _make_word("Good", conf=0.95, flagged=False),
        _make_word("rnorning", conf=0.45, flagged=True),
    ], line_id=7)
    out_l, edits_l = coherence.rescore_lines(
        [line_locked], lexicon=lex, locked_words={(7, 1)}
    )
    assert out_l[0].text == "Good rnorning" and edits_l == []


def test_session_lexicon_rescues_proper_noun():
    # "C1aire" is a mid-sentence capitalized proper noun with visual confusion 1->l -> "Claire".
    line = _make_line([
        _make_word("met", conf=0.95, flagged=False),
        _make_word("C1aire", conf=0.45, flagged=True),
    ])
    # Without session_lexicon: locked by proper-noun guard.
    out_no_sess, edits_no_sess = coherence.rescore_lines([line], lexicon=frozenset({"met", "claire"}))
    assert out_no_sess[0].words[1].text == "C1aire" and edits_no_sess == []

    # With session_lexicon: rescued to "Claire".
    out_sess, edits_sess = coherence.rescore_lines(
        [line],
        lexicon=frozenset({"met"}),
        session_lexicon=frozenset({"claire"}),
    )
    assert out_sess[0].words[1].text == "Claire"
    assert len(edits_sess) == 1
    assert edits_sess[0].replacement == "Claire"


def test_ctc_beam_alternatives_feed_coherence_rescorer():
    line = _make_line(
        [
            _make_word("Good", conf=0.95, flagged=False),
            _make_word("rnorning", conf=0.40, flagged=True),
        ],
        hypotheses={
            "crnn": Hypothesis(
                engine="crnn",
                text="GOOD RNORNING",
                conf=0.45,
                alternatives=[
                    ("GOOD RNORNING", -0.6),
                    ("GOOD MORNING", -0.55),
                ],
            )
        },
    )
    rescored, edits = coherence.rescore_lines([line], lexicon=frozenset({"good", "morning"}))
    assert rescored[0].text == "Good morning"
    assert len(edits) == 1
    assert edits[0].reason == "ctc_beam"


def test_mlm_onnx_missing_model_falls_back_to_ngram(monkeypatch, tmp_path):
    monkeypatch.setattr(
        coherence,
        "settings",
        dataclasses.replace(coherence.settings, coherence_mlm_onnx_path=str(tmp_path / "missing.onnx")),
    )
    line = _make_line([
        _make_word("Good", conf=0.95, flagged=False),
        _make_word("rnorning", conf=0.45, flagged=True),
    ])
    rescored, edits = coherence.rescore_lines(
        [line], backend="mlm_onnx", lexicon=frozenset({"good", "morning"})
    )
    assert rescored[0].text == "Good morning"
    assert len(edits) == 1
    assert edits[0].backend == "ngram"


def test_evaluate_preservation_stats_helper():
    orig = _make_line([
        _make_word("Paid", conf=0.95, flagged=False),
        _make_word("$120", conf=0.45, flagged=True),
        _make_word("rnorning", conf=0.45, flagged=True),
        _make_word("Smith", conf=0.45, flagged=True),
    ], line_id=1)
    edits = [
        CoherenceEdit(1, 2, "rnorning", "morning", 4, -0.9, 1.8, 0.7, "ngram", "visual:rn->m"),
    ]
    stats = coherence.evaluate_preservation_stats(
        edits, orig_lines=[orig], ref_lines=["Paid $120 morning Smith"]
    )
    assert stats["total_edits"] == 1
    assert stats["numeric_total"] == 1 and stats["numeric_edited"] == 0
    assert stats["numeric_preserved_rate"] == 1.0
    assert stats["proper_noun_total"] == 1 and stats["proper_noun_edited"] == 0
    assert stats["proper_noun_preserved_rate"] == 1.0
    assert stats["helpful_edits"] == 1
    assert stats["clean_word_overcorrections"] == 0


def test_pipeline_coherence_noop_when_disabled_and_runs_when_enabled(monkeypatch):
    from docdigitize import engines
    from docdigitize.engines.base import Engine

    class StubEngine(Engine):
        def __init__(self, name, text, conf, case_aware=True):
            super().__init__()
            self.name, self.label, self._text, self._conf = name, name, text, conf
            self.case_aware = case_aware
            self.state = "ready"

        def _load(self):
            pass

        def _read(self, prep, lines):
            return [
                Hypothesis(self.name, self._text, self._conf, [Token(w, self._conf) for w in self._text.split()])
                for _ in lines
            ]

    fakes = {
        "paddle": StubEngine("paddle", "Good rnorning", 0.35),
        "crnn": StubEngine("crnn", "GOOD RNORNLNG", 0.85, case_aware=False),
    }
    monkeypatch.setattr(engines, "REGISTRY", fakes)
    monkeypatch.setattr(
        pipeline,
        "detect_lines",
        lambda prep, detector="auto": (
            group_lines([{
                "box": (5, 5, 195, 55),
                "quad": [[5, 5], [195, 5], [195, 55], [5, 55]],
                "text": "",
                "score": 0.9,
                "words": [],
            }]),
            "stub det",
        ),
    )
    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    img[20:40, 20:180] = 0

    off_page = pipeline.run_page(
        0,
        img,
        pipeline.RunOptions(engines=["paddle", "crnn"], weights={"paddle": 1.0, "crnn": 0.59}, coherence_rescore=False),
    )
    assert "coherence" not in off_page.timings_ms
    assert off_page.coherence_edits == []

    on_page = pipeline.run_page(
        0,
        img,
        pipeline.RunOptions(
            engines=["paddle", "crnn"],
            weights={"paddle": 1.0, "crnn": 0.59},
            coherence_rescore=True,
            coherence_backend="ngram",
        ),
    )
    assert "coherence" in on_page.timings_ms
    assert isinstance(on_page.coherence_edits, list)
    assert any(e["replacement"] == "morning" for e in on_page.coherence_edits)


def test_pipeline_multiview_retry_triggers_for_low_confidence_lines(monkeypatch):
    from docdigitize import engines
    from docdigitize.engines.base import Engine

    calls: list[int] = []

    class RetryingEngine(Engine):
        name = "paddle"
        label = "paddle"
        case_aware = True

        def __init__(self):
            super().__init__()
            self.state = "ready"

        def _load(self):
            pass

        def _read(self, prep, lines):
            calls.append(len(lines))
            if len(calls) == 1:
                return [Hypothesis("paddle", "rnorning", 0.35, [Token("rnorning", 0.35)]) for _ in lines]
            return [Hypothesis("paddle", "morning", 0.92, [Token("morning", 0.92)]) for _ in lines]

    monkeypatch.setattr(engines, "REGISTRY", {"paddle": RetryingEngine()})
    monkeypatch.setattr(
        pipeline,
        "detect_lines",
        lambda prep, detector="auto": (
            group_lines([{
                "box": (5, 5, 195, 55),
                "quad": [[5, 5], [195, 5], [195, 55], [5, 55]],
                "text": "",
                "score": 0.9,
                "words": [],
            }]),
            "stub det",
        ),
    )
    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    page = pipeline.run_page(
        0,
        img,
        pipeline.RunOptions(engines=["paddle"], weights={"paddle": 1.0}, multiview_retry_below=0.6),
    )
    assert calls == [1, 1]
    assert "multiview_retry" in page.timings_ms
    assert page.lines[0].text == "morning"


def test_api_round_trip_coherence_options_and_validation(client, tmp_path, monkeypatch):
    bad = client.post(
        "/api/runs",
        data={"sample_id": "sample_2_line", "options": json.dumps({"coherence_backend": "invalid"})},
    )
    assert bad.status_code == 422

    bad_lambda = client.post(
        "/api/runs",
        data={"sample_id": "sample_2_line", "options": json.dumps({"coherence_lambda": 9.9})},
    )
    assert bad_lambda.status_code == 422

    bad_mv = client.post(
        "/api/runs",
        data={"sample_id": "sample_2_line", "options": json.dumps({"multiview_retry_below": 1.5})},
    )
    assert bad_mv.status_code == 422

    ok = client.post(
        "/api/runs",
        data={
            "sample_id": "sample_2_line",
            "options": json.dumps({
                "coherence_rescore": True,
                "coherence_backend": "ngram",
                "coherence_lambda": 0.4,
                "coherence_lock_threshold": 0.85,
                "coherence_min_delta": 0.15,
                "multiview_retry_below": 0.5,
            }),
        },
    )
    assert ok.status_code == 200
    run = ok.json()
    assert run["options"]["coherence_rescore"] is True
    assert run["options"]["coherence_backend"] == "ngram"
    assert run["options"]["coherence_lambda"] == 0.4
    assert run["options"]["multiview_retry_below"] == 0.5
    assert "coherence_edits" in run["pages"][0]
    assert isinstance(run["pages"][0]["coherence_edits"], list)

    fetched = client.get(f"/api/runs/{run['id']}").json()
    assert fetched["pages"][0]["coherence_edits"] == run["pages"][0]["coherence_edits"]
    assert api._lines_of(fetched["pages"][0])[0].hypotheses.keys() == set(fetched["pages"][0]["lines"][0]["hypotheses"].keys())
    # Verify persisted run.json matches.
    saved = json.loads((runs.run_dir(run["id"]) / "run.json").read_text(encoding="utf-8"))
    assert "coherence_edits" in saved["pages"][0]


def test_eval_coherence_preservation_stats_isolated_per_item():
    import sys
    from pathlib import Path

    eval_dir = str(Path(__file__).resolve().parents[2] / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    import run_eval

    # Two items both start with line_id=0; item 2 has a mismatched ref line count.
    # Item 1 fixes "rnorning" -> "morning" (helpful, not an overcorrection).
    # Item 2 has a proper noun "Smith" and a numeric token "2025" on line_id=0.
    items = [
        {"id": "item1", "gt": "Good morning"},
        {"id": "item2", "gt": "Paid 2025"},
    ]
    cache = {
        "item1": {
            "lines": [{
                "paddle": {"text": "Good rnorning", "conf": 0.35, "tokens": [["Good", 0.95], ["rnorning", 0.35]]},
                "crnn": {"text": "GOOD RNORNLNG", "conf": 0.85, "tokens": [["GOOD", 0.95], ["RNORNLNG", 0.85]]},
            }]
        },
        "item2": {
            "lines": [
                {
                    "paddle": {"text": "Paid 2025", "conf": 0.95, "tokens": [["Paid", 0.95], ["2025", 0.95]]},
                    "crnn": {"text": "PAID 2025", "conf": 0.95, "tokens": [["PAID", 0.95], ["2025", 0.95]]},
                },
                {
                    "paddle": {"text": "met Smith", "conf": 0.95, "tokens": [["met", 0.95], ["Smith", 0.95]]},
                    "crnn": {"text": "MET SMITH", "conf": 0.95, "tokens": [["MET", 0.95], ["SMITH", 0.95]]},
                },
            ]
        },
    }
    res = run_eval.coherence_eval(items, cache, {"paddle": 1.0, "crnn": 0.59}, backend="ngram")
    pres = res["preservation"]
    assert pres["numeric_total"] == 1 and pres["numeric_edited"] == 0
    assert pres["numeric_preserved_rate"] == 1.0
    assert pres["proper_noun_total"] == 1 and pres["proper_noun_edited"] == 0
    assert pres["proper_noun_preserved_rate"] == 1.0
    # Item 1's edit must be credited against item 1's reference (helpful_edits=1, overcorrections=0).
    assert pres["total_edits"] == 1
    assert pres["helpful_edits"] == 1
    assert pres["clean_word_overcorrections"] == 0


def test_ctc_beam_scores_are_relative_to_primary_beam():
    # Simulate positive LM-fused KenLM scores (e.g. +4.0 and +3.9) alongside w.conf=0.45.
    line = _make_line(
        [
            _make_word("Good", conf=0.95, flagged=False),
            _make_word("rnorning", conf=0.45, flagged=True),
        ],
        hypotheses={
            "crnn": Hypothesis(
                engine="crnn",
                text="GOOD RNORNING",
                conf=None,
                alternatives=[
                    ("GOOD RNORNING", 4.0),
                    ("GOOD MORNING", 3.9),
                ],
            )
        },
    )
    cands = coherence._build_candidates_for_slot(
        line,
        1,
        max_candidates=8,
        lex=frozenset({"good", "morning"}),
        sess_lex=frozenset(),
        is_numeric_protected=False,
        is_proper_noun=False,
    )
    winner_ocr = math.log(0.45)
    by_text = {c.text: c for c in cands}
    assert by_text["morning"].source == "ctc_beam"
    # Relative delta is -0.1, anchored to winner_ocr (never raw log(1.0)=0.0 or +3.9).
    assert by_text["morning"].ocr_score == pytest.approx(winner_ocr - 0.1, abs=1e-6)


def test_crnn_kenlm_resolves_relative_path_and_emits_alternatives(tmp_path, monkeypatch):
    import types

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    lm_file = model_dir / "words.arpa"
    lm_file.write_text("", encoding="utf-8")
    (model_dir / "reader.json").write_text(
        json.dumps({"chars": ["A", "B"], "kenlm_path": "words.arpa"}),
        encoding="utf-8",
    )
    fake_reader = types.SimpleNamespace(
        model_path=lambda name: model_dir / name,
    )
    eng = crnn_mod.CRNNEngine(decoder="prefix_beam_search", top_k_beams=1)
    eng._resolve_kenlm_meta(fake_reader)
    assert eng.kenlm_path == str(lm_file.resolve())

    # With kenlm_path active and top_k_beams=1, alternatives are still emitted (effective top_k=5).
    probs = _make_ctc_probs([
        [0.05, 0.60, 0.35],
        [0.95, 0.02, 0.03],
    ])

    class FakeSession:
        def run(self, _outputs, _inputs):
            return [probs]

    img = np.full((60, 120, 3), 255, dtype=np.uint8)
    img[15:45, 20:100] = 0
    prep = preprocess(img, PreprocessOptions(deskew=False))
    lines = group_lines([{
        "box": (10, 10, 110, 50),
        "quad": [[10, 10], [110, 10], [110, 50], [10, 50]],
        "text": "",
        "score": 0.9,
        "words": [("a", (15, 12, 105, 48))],
    }])
    eng._session = FakeSession()
    eng._chars = ["A", "B"]
    eng._transform = lambda arr: np.zeros((48, 64), dtype=np.float32)
    eng._default_read = htr_reader.read
    eng._read_word = htr_reader.read
    eng.state = "ready"
    monkeypatch.setattr(
        "htr_pipeline.reader.ctc.ctc_kenlm_beam_search",
        lambda *_a, **_kw: [[("A", 5.2), ("B", 4.9)]],
    )
    hyp = eng.read(prep, lines)[0]
    assert hyp.text == "A"
    assert len(hyp.alternatives) == 2
    assert hyp.alternatives[0] == ("A", 5.2)


def test_multiview_retry_checks_cancellation_between_engines(monkeypatch):
    from docdigitize import engines
    from docdigitize.engines.base import Engine

    cancelled = False
    read_log: list[str] = []

    class Cancelled(Exception):
        pass

    class SlowEngine(Engine):
        case_aware = True

        def __init__(self, name, cancel_on_retry=False):
            super().__init__()
            self.name = name
            self.label = name
            self._cancel_on_retry = cancel_on_retry
            self._calls = 0
            self.state = "ready"

        def _load(self):
            pass

        def _read(self, prep, lines):
            nonlocal cancelled
            self._calls += 1
            read_log.append(f"{self.name}:{self._calls}")
            if self._cancel_on_retry and self._calls == 2:
                cancelled = True
            text = "rnorning" if self.name == "paddle" else "rnornlng"
            return [Hypothesis(self.name, text, 0.30, [Token(text, 0.30)]) for _ in lines]

    def check():
        if cancelled:
            raise Cancelled()

    monkeypatch.setattr(
        engines,
        "REGISTRY",
        {
            "paddle": SlowEngine("paddle", cancel_on_retry=True),
            "crnn": SlowEngine("crnn", cancel_on_retry=False),
        },
    )
    monkeypatch.setattr(
        pipeline,
        "detect_lines",
        lambda prep, detector="auto": (
            group_lines([{
                "box": (5, 5, 195, 55),
                "quad": [[5, 5], [195, 5], [195, 55], [5, 55]],
                "text": "",
                "score": 0.9,
                "words": [],
            }]),
            "stub det",
        ),
    )
    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    with pytest.raises(Cancelled):
        pipeline.run_page(
            0,
            img,
            pipeline.RunOptions(engines=["paddle", "crnn"], weights={"paddle": 1.0, "crnn": 1.0}, multiview_retry_below=0.6),
            cancel_check=check,
        )
    # Must stop before retrying the second engine ("crnn:2").
    assert "paddle:2" in read_log
    assert "crnn:2" not in read_log


def test_short_alphanumeric_ids_stay_locked_even_with_session_lexicon():
    for tok in ("B0X", "5OB", "50B", "A1B2", "INV-1042"):
        line = _make_line([
            _make_word("code", conf=0.95, flagged=False),
            _make_word(tok, conf=0.40, flagged=True),
        ])
        out, edits = coherence.rescore_lines(
            [line],
            lexicon=frozenset({"code"}),
            session_lexicon=frozenset({"box", "sob", "bob", "aib", "inv"}),
        )
        assert out[0].words[1].text == tok
        assert edits == []


def test_mlm_multi_subword_falls_back_to_ngram(monkeypatch, tmp_path):
    model_dir = tmp_path / "mlm"
    model_dir.mkdir()
    model_path = model_dir / "model.onnx"
    model_path.write_bytes(b"fake")
    monkeypatch.setattr(
        coherence,
        "settings",
        dataclasses.replace(coherence.settings, coherence_mlm_onnx_path=str(model_path)),
    )

    class FakeTokenizer:
        mask_token = "[MASK]"
        mask_token_id = 103

        def encode(self, text, add_special_tokens=False):
            return [1, 2] if len(text) > 5 else [1]

    class FakeSession:
        def get_inputs(self):
            return []

        def run(self, _out, _inp):
            raise AssertionError("session.run must not be called for multi-subword candidates")

    monkeypatch.setattr(coherence, "_load_mlm_tokenizer", lambda _dir: FakeTokenizer())
    cands = [
        coherence._Candidate("rnorning", "rover_winner", "rover_winner", -0.8),
        coherence._Candidate("morning", "visual:rn->m", "visual", -0.98),
    ]
    assert coherence._score_sentence_with_mlm(FakeSession(), ["Good", "rnorning"], 1, cands) is None
