"""Real engines on the bundled samples. Slow (~1 min on CPU) and needs the models:
    make models && uv run pytest -m models
Skipped by default (pytest -m "not models" in CI)."""
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def page():
    pytest.importorskip("paddleocr")
    from docdigitize import engines
    from docdigitize.pipeline import RunOptions, run_page
    if not engines.get("paddle").ensure_loaded():
        pytest.skip(engines.get("paddle").error)
    return run_page(0, cv2.imread(str(ROOT / "data" / "sample_2.png")), RunOptions())


def test_SC_001_01_pp_ocrv6_finds_all_eleven_lines(page):
    assert len(page.lines) == 11
    assert page.detector.startswith("PP-OCRv6")


def test_SC_001_06_every_available_engine_read_every_line(page):
    from docdigitize import engines
    ready = {e.name for e in engines.REGISTRY.values() if e.state == "ready"}
    assert {"paddle"} <= ready
    assert all(set(line.hypotheses) == ready for line in page.lines)


def test_SC_005_08_full_page_quality_floor(page):
    from docdigitize import metrics
    gt = (ROOT / "eval" / "ground_truth" / "sample_2.txt").read_text()
    m = metrics.score(gt, page.text)
    assert m["cer"] < 0.08 and m["cer_norm"] < 0.06, m


def test_SC_001_03_collapsed_iam_style_line_is_reread():
    pytest.importorskip("paddleocr")
    import numpy as np

    from docdigitize import engines
    from docdigitize.imaging import PreprocessOptions, preprocess
    p = engines.get("paddle")
    if not p.ensure_loaded():
        pytest.skip(p.error)
    img = cv2.imread(str(ROOT / "data" / "sample_2_line.png"))
    lines = p.detect(preprocess(img, PreprocessOptions()))
    assert len(lines) == 1 and len(" ".join(s["text"] for s in lines[0].segments)) > 25
    assert np.asarray(lines[0].quad).shape == (4, 2)
