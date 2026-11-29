import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

import fetch_iam_lines  # noqa: E402
import run_eval  # noqa: E402


def test_SC_005_01_iam_transcripts_are_detokenised():
    assert fetch_iam_lines.detokenize("affairs . The Wesker") == "affairs. The Wesker"
    assert fetch_iam_lines.detokenize("I don ' t know , he said") == "I don't know, he said"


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


def test_SC_005_05_weight_search_returns_weights_and_a_bonus():
    items = [{"id": "x", "gt": "the next station"}]
    cache = {"x": cache_item("the nest station", "THE NEXT STATION")}
    w, b = run_eval.search_weights(items, cache)
    assert w["paddle"] == 1.0 and b in (1.0, 1.25, 1.5, 2.0)


def test_SC_005_02_ocr_runs_once_then_comes_from_the_cache(tmp_path, monkeypatch):
    import numpy as np

    from docdigitize.model import ConsensusLine, Hypothesis
    calls = []

    class Page:
        timings_ms = {}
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


def test_SC_005_07_results_render_as_markdown_tables():
    m = {"cer": 0.1, "wer": 0.2, "cer_norm": 0.05, "wer_norm": 0.1}
    d = {"items": 3, "systems": {e: m for e in run_eval.ENGINES + ["rover", "rover_equal", "rover_no_lexicon"]},
         "ablation": {f"without_{e}": m for e in run_eval.ENGINES},
         "calibration": {"ece": 0.1, "words": 10, "flagged_error_rate": 0.5, "unflagged_error_rate": 0.05,
                         "errors_caught_by_flags": 0.8},
         "seconds_per_item": 1.0}
    md = run_eval.render({"version": "3", "generated": "2026-10-02", "machine": "test", "datasets": {"samples": d}})
    assert "| PP-OCRv6 (medium) | 10.0 | 20.0 | 5.0 | 10.0 |" in md and "ECE 0.100" in md
