import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

import fetch_iam_lines  # noqa: E402
import run_eval  # noqa: E402


def test_SC_005_01_iam_transcripts_are_detokenised():
    assert fetch_iam_lines.detokenize("affairs . The Wesker") == "affairs. The Wesker"
    assert fetch_iam_lines.detokenize("I don ' t know , he said") == "I don't know, he said"
    assert (
        fetch_iam_lines.detokenize('assuredness " Bella Bella Marie " ( Parlophone )')
        == 'assuredness "Bella Bella Marie" (Parlophone)'
    )
    assert (
        fetch_iam_lines.detokenize('" For the stone shall cry out of the wall " , like')
        == '"For the stone shall cry out of the wall", like'
    )
    assert fetch_iam_lines.detokenize('soul . " The text') == 'soul." The text'
    assert fetch_iam_lines.detokenize('soul , " said Megan') == 'soul," said Megan'
    assert fetch_iam_lines.detokenize('She said icily , " As you') == 'She said icily, "As you'
    assert (
        fetch_iam_lines.detokenize('" But I want it ! " she protested . " It \' s my ring . "')
        == '"But I want it!" she protested. "It\'s my ring."'
    )
    assert (
        fetch_iam_lines.detokenize("you not killed ? ' ' Because we know all things , ' the")
        == "you not killed?' 'Because we know all things,' the"
    )
    assert fetch_iam_lines.detokenize("steely . ' I see . ' Scorn") == "steely. 'I see.' Scorn"
    assert fetch_iam_lines.detokenize("house . ' She watched") == "house.' She watched"
    assert fetch_iam_lines.detokenize("Peasants' Revolt of 1381 .") == "Peasants' Revolt of 1381."
    assert fetch_iam_lines.detokenize('said - 3" Bill') == 'said - 3" Bill'
    assert fetch_iam_lines.detokenize('\" \' hello ! \' \"') == '"\'hello!\'"'
    assert fetch_iam_lines.detokenize('yes , " she said . " No .') == 'yes," she said. "No.'
    assert (
        fetch_iam_lines.detokenize('Hello , " she said . " Good , " he said .')
        == 'Hello," she said. "Good," he said.'
    )
    assert fetch_iam_lines.detokenize("Peasants ' Revolt of 1381 .") == "Peasants' Revolt of 1381."
    assert fetch_iam_lines.detokenize("He shouted ' M is missing '") == "He shouted 'M is missing'"


def cache_item(paddle, crnn):
    return {"id": "x", "seconds": 1, "lines": [{"paddle": {"text": paddle, "conf": 0.9, "tokens": [[w, 0.9] for w in paddle.split()]},
                                                 "crnn": {"text": crnn, "conf": None, "tokens": [[w, None] for w in crnn.split()]}}]}


def test_SC_005_04_scores_each_engine_and_rover_from_the_cache():
    items = [{"id": "x", "gt": "the next station"}]
    cache = {"x": cache_item("the nest station", "THE NEXT STATION")}
    assert run_eval.score_system(items, cache, "paddle")["wer"] > 0
    rover = run_eval.score_system(items, cache, "rover", {"paddle": 1.0, "crnn": 0.9}, 1.0)
    assert rover["items"] == 1


def test_SC_005_06_calibration_bins_and_flag_rates():
    items = [{"id": "x", "gt": "the next station"}]
    cache = {"x": cache_item("the nest station", "THE NEXT STATION")}
    cal = run_eval.calibration(items, cache, {"paddle": 1.0, "crnn": 0.9})
    assert cal["words"] == 3 and len(cal["bins"]) == 10 and 0 <= cal["ece"] <= 1
    assert cal["deletions"] == 0 and 0 <= cal["brier"] <= 1
    assert all("mean_conf" in b for b in cal["bins"])


def test_calibration_uses_mean_conf_brier_and_deletions(monkeypatch):
    from docdigitize.model import Word

    words = [
        Word("the", 0.9, {}, ["paddle"], None, False),
        Word("brwon", 0.4, {}, ["paddle"], None, True),
    ]
    monkeypatch.setattr(run_eval, "system_text", lambda *a, **k: ("the brwon", words))
    items = [{"id": "x", "gt": "the quick brown"}]
    cal = run_eval.calibration(items, {"x": {}}, {"paddle": 1.0})

    # 1 correct ("the", conf 0.9), 1 flagged wrong ("brwon", conf 0.4), 1 deleted ("quick")
    assert cal["words"] == 2
    assert cal["deletions"] == 1
    assert cal["errors"] == 2
    assert cal["errors_caught_by_flags"] == 0.5
    # Bin 9: acc=1.0, mean_conf=0.9 -> |1.0 - 0.9| = 0.1 (midpoint 0.95 would give 0.05)
    # Bin 4: acc=0.0, mean_conf=0.4 -> |0.0 - 0.4| = 0.4 (midpoint 0.45 would give 0.45)
    assert cal["bins"][9]["mean_conf"] == 0.9
    assert cal["bins"][4]["mean_conf"] == 0.4
    assert cal["ece"] == round((0.1 + 0.4) / 2, 3)
    assert cal["brier"] == round(((0.9 - 1.0) ** 2 + (0.4 - 0.0) ** 2) / 2, 4)


def test_calibration_all_deleted_reference(monkeypatch):
    monkeypatch.setattr(run_eval, "system_text", lambda *a, **k: ("", []))
    cal = run_eval.calibration([{"id": "x", "gt": "alpha beta"}], {"x": {}}, {"paddle": 1.0})
    assert cal["words"] == 0
    assert cal["deletions"] == 2
    assert cal["errors"] == 2
    assert cal["ece"] == 0.0
    assert cal["brier"] == 0.0
    assert cal["errors_caught_by_flags"] == 0.0


def test_paired_bootstrap_ci_deterministic_and_directional():
    import pytest

    base = [
        ("hello world", "hxllo world"),
        ("good morning", "gxod morning"),
        ("test line one", "txst line one"),
        ("final sample text", "fxnal sample text"),
    ]
    cand = [
        ("hello world", "hello world"),
        ("good morning", "good morning"),
        ("test line one", "test line one"),
        ("final sample text", "final sample text"),
    ]
    r1 = run_eval.paired_bootstrap_ci(base, cand, n_resamples=300, seed=42)
    r2 = run_eval.paired_bootstrap_ci(base, cand, n_resamples=300, seed=42)
    assert r1 == r2
    assert r1["cer"]["delta"] < 0 and r1["cer"]["ci_high"] < 0
    assert r1["wer"]["delta"] < 0 and r1["wer"]["ci_high"] < 0

    same = run_eval.paired_bootstrap_ci(cand, cand, n_resamples=100, seed=7)
    assert same["cer"] == {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "baseline": 0.0, "candidate": 0.0}

    empty = run_eval.paired_bootstrap_ci([], [], n_resamples=100, seed=0)
    assert empty["n_items"] == 0 and empty["cer"]["delta"] == 0.0

    with pytest.raises(ValueError):
        run_eval.paired_bootstrap_ci(base[:2], cand)
    with pytest.raises(ValueError):
        run_eval.paired_bootstrap_ci([("a", "b")], [("c", "d")])


def test_llm_eval_applies_sentence_case_fix(monkeypatch):
    from docdigitize import correct as correct_mod

    seen_lines = []

    def fake_correct(lines, req):
        seen_lines.append([ln.text for ln in lines])
        return {"lines": [ln.text for ln in lines]}

    monkeypatch.setattr(correct_mod, "correct", fake_correct)
    monkeypatch.setattr(run_eval, "DEFAULT_WEIGHTS", {"paddle": 1.0, "crnn": 0.9})
    items = [{"id": "x", "gt": "end. Start"}]
    cache = {
        "x": {
            "id": "x",
            "seconds": 1,
            "lines": [
                {
                    "paddle": {"text": "end.", "conf": 0.9, "tokens": [["end.", 0.9]]},
                    "crnn": {"text": "END START", "conf": 0.9, "tokens": [["END", 0.9], ["START", 0.9]]},
                }
            ],
        }
    }
    res = run_eval.llm_eval(items, cache)
    assert seen_lines[0] == ["end. Start"]
    assert res["constrained"]["failures"] == 0


def test_SC_005_05_weight_search_returns_weights_and_a_bonus():
    items = [{"id": "x", "gt": "the next station", "split": "iam_val_b"}]
    cache = {"x": cache_item("the nest station", "THE NEXT STATION")}
    w, b = run_eval.search_weights(items, cache)
    assert w["paddle"] == 1.0 and b in (1.0, 1.25, 1.5, 2.0)


def test_SC_005_02_ocr_runs_once_then_comes_from_the_cache(tmp_path, monkeypatch):
    import numpy as np

    from docdigitize.model import ConsensusLine, Hypothesis
    calls = []

    class Page:
        timings_ms = {}
        applied_stages = ()
        quality = None
        profile = None
        lines = [ConsensusLine(0, (0, 0, 1, 1), [], {"paddle": Hypothesis("paddle", "hi", 0.9)}, [], "hi", 1.0)]

    monkeypatch.setattr(run_eval, "CACHE", tmp_path)
    monkeypatch.setattr(run_eval, "run_page", lambda *a, **k: calls.append(1) or Page())
    monkeypatch.setattr(run_eval.cv2, "imread", lambda p: np.zeros((4, 4, 3), np.uint8))
    item = {"id": "a", "image": tmp_path / "a.png"}
    first = run_eval.ocr("set", item, fresh=False)
    second = run_eval.ocr("set", item, fresh=False)
    assert first == second and len(calls) == 1
    run_eval.ocr("set", item, fresh=True)
    assert len(calls) == 2


def test_llm_eval_passes_hypotheses_and_sentence_case_fix(monkeypatch):
    import docdigitize.correct as correct_mod

    seen = []
    monkeypatch.setattr(
        correct_mod,
        "correct",
        lambda lines, req: seen.append(lines) or {"lines": [ln.text for ln in lines]},
    )
    items = [{"id": "x", "gt": "hello"}]
    cache = {"x": cache_item("hello", "HELLO")}
    run_eval.llm_eval(items, cache)
    assert seen and "paddle" in seen[0][0].hypotheses and "crnn" in seen[0][0].hypotheses


def test_SC_005_07_results_render_as_markdown_tables():
    m = {"cer": 0.1, "wer": 0.2, "cer_norm": 0.05, "wer_norm": 0.1}
    d = {"items": 3, "systems": {e: m for e in run_eval.ENGINES + ["rover", "rover_equal", "rover_no_lexicon"]},
         "ablation": {f"without_{e}": m for e in run_eval.ENGINES},
         "calibration": {"ece": 0.1, "brier": 0.08, "deletions": 2, "words": 10, "flagged_error_rate": 0.5,
                         "unflagged_error_rate": 0.05, "errors_caught_by_flags": 0.8},
         "bootstrap": {"rover_vs_paddle": {"n_resamples": 1000, "seed": 0,
                                           "cer": {"delta": -0.01, "ci_low": -0.02, "ci_high": 0.0},
                                           "wer": {"delta": -0.02, "ci_low": -0.04, "ci_high": -0.005}}},
         "seconds_per_item": 1.0}
    md = run_eval.render({"version": "3", "generated": "2026-10-02", "machine": "test", "datasets": {"samples": d}})
    assert "| PP-OCRv6 (medium) | 10.0 | 20.0 | 5.0 | 10.0 |" in md
    assert "ECE 0.100, Brier 0.080" in md
    assert "incl. 2 deletions" in md
    assert "rover_vs_paddle" in md and "-1.00 pp" in md
