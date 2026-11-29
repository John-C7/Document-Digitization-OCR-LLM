"""Engines with their models replaced by fakes: checks the glue, not the neural nets."""
import numpy as np
import pytest

from docdigitize.engines.crnn import CRNNEngine
from docdigitize.engines.paddle import PaddleEngine
from docdigitize.engines.tesseract import LINE_HEIGHT, TesseractEngine
from docdigitize.imaging import PreprocessOptions, preprocess
from docdigitize.layout import group_lines


def page(w=1200, h=120):
    img = np.full((h, w, 3), 255, np.uint8)
    img[40:80, 50:w - 50:7] = 0  # some "ink"
    return preprocess(img, PreprocessOptions(deskew=False))


def line_for(prep):
    h, w = prep.color.shape[:2]
    return group_lines([{"box": (10, 10, w - 10, h - 10), "quad": [[10, 10], [w - 10, 10], [w - 10, h - 10], [10, h - 10]],
                         "text": "", "score": 0.9, "words": [("one", (50, 30, 200, 90)), ("two", (220, 30, 400, 90))]}])


def test_SC_001_04_whole_strip_is_read_when_nothing_is_detected():
    eng = PaddleEngine()

    class OCR:
        def predict(self, img):
            return [{"rec_texts": [], "rec_scores": [], "rec_polys": [], "text_word": [], "text_word_region": []}]

    class Rec:
        def predict(self, crops):
            return [{"rec_text": "chunk", "rec_score": 0.8}]
    eng._ocr, eng._rec, eng.state = OCR(), Rec(), "ready"
    lines = eng.detect(page())
    assert len(lines) == 1 and lines[0].segments[0]["whole_image"]
    assert lines[0].segments[0]["text"].startswith("chunk")


def test_SC_001_07_tesseract_gets_40px_line_crops(monkeypatch):
    eng = TesseractEngine()
    seen = []

    class PT:
        class Output:
            DICT = "dict"

        @staticmethod
        def image_to_data(img, config, output_type):
            seen.append((img.shape, config))
            return {"text": ["The", "", "doorman"], "conf": ["91", "-1", "45"]}
    eng._pt, eng.state = PT, "ready"
    prep = page()
    hyp = eng.read(prep, line_for(prep))[0]
    assert hyp.text == "The doorman" and hyp.tokens[1].conf == 0.45
    assert seen[0][0][0] == LINE_HEIGHT + 20 and "--psm 7" in seen[0][1]


def test_SC_001_08_crnn_reads_each_word_box_and_is_case_unaware():
    eng = CRNNEngine()
    crops = []
    eng._read_word = lambda img, decoder, tree: crops.append(img.shape) or "WORD"
    eng.state = "ready"
    prep = page()
    hyp = eng.read(prep, line_for(prep))[0]
    assert hyp.text == "WORD WORD" and len(crops) == 2 and not CRNNEngine.case_aware


def test_SC_001_09_model_files_are_found_or_explained(tmp_path, monkeypatch):
    from htr_pipeline import model_files
    monkeypatch.setenv("HTR_MODELS_DIR", str(tmp_path))
    (tmp_path / "reader.json").write_text("{}")
    assert model_files.model_path("reader.json") == tmp_path / "reader.json"
    monkeypatch.setattr(model_files, "_REPO_MODELS", tmp_path / "nope")
    monkeypatch.setattr(model_files, "_PACKAGE_MODELS", tmp_path / "nope2")
    with pytest.raises(FileNotFoundError, match="make models"):
        model_files.model_path("missing.onnx")
