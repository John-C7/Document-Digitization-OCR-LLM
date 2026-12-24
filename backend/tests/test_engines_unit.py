"""Engines with their models replaced by fakes: checks the glue, not the neural nets."""
from pathlib import Path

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


def test_paddle_detect_glues_punct_and_joins_contractions():
    eng = PaddleEngine()

    class OCR:
        def predict(self, img):
            poly = [[10, 10], [400, 10], [400, 60], [10, 60]]
            return [{
                "rec_texts": ["(can't) dark;"],
                "rec_scores": [0.95],
                "rec_polys": [poly],
                "text_word": [["(", "can'", "t", ")", "dark", ";"]],
                "text_word_region": [[
                    [[10, 10], [18, 10], [18, 50], [10, 50]],
                    [[20, 10], [90, 10], [90, 50], [20, 50]],
                    [[92, 10], [110, 10], [110, 50], [92, 50]],
                    [[112, 10], [120, 10], [120, 50], [112, 50]],
                    [[140, 10], [220, 10], [220, 50], [140, 50]],
                    [[222, 10], [230, 10], [230, 50], [222, 50]],
                ]],
            }]

    eng._ocr, eng._rec, eng.state = OCR(), None, "ready"
    lines = eng.detect(page(w=600, h=80))
    assert [w for w, _ in lines[0].segments[0]["words"]] == ["(can't)", "dark;"]


def test_paddle_reread_in_chunks_batches_calls():
    eng = PaddleEngine()
    calls = []

    class OCR:
        def predict(self, img):
            return [{"rec_texts": [], "rec_scores": [], "rec_polys": [], "text_word": [], "text_word_region": []}]

    class Rec:
        def predict(self, crops):
            calls.append(len(crops))
            for i in range(len(crops)):
                yield {"rec_text": (f"part{i}", []), "rec_score": 0.9}

    eng._ocr, eng._rec, eng.state = OCR(), Rec(), "ready"
    lines = eng.detect(page(w=1500, h=100))
    assert len(calls) == 1 and calls[0] >= 2
    assert lines[0].segments[0]["text"].startswith("part0 part1")


def test_paddle_load_reuses_pipeline_rec_model(monkeypatch):
    import sys
    import types

    sentinel_rec = object()
    created_rec = []

    class FakePipeline:
        text_rec_model = sentinel_rec

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.paddlex_pipeline = FakePipeline()

    class FakeTextRecognition:
        def __init__(self, **kwargs):
            created_rec.append(kwargs)

    fake_mod = types.SimpleNamespace(
        __version__="3.7.0-fake",
        PaddleOCR=FakePaddleOCR,
        TextRecognition=FakeTextRecognition,
    )
    monkeypatch.delenv("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", raising=False)
    monkeypatch.setitem(sys.modules, "paddleocr", fake_mod)
    eng = PaddleEngine()
    eng._load()
    assert eng._rec is sentinel_rec
    assert created_rec == []
    if sys.platform == "win32":
        assert eng._ocr.kwargs.get("enable_mkldnn") is False


def test_crnn_skips_prefix_tree_for_best_path(tmp_path, monkeypatch):
    import sys
    import types

    lex = tmp_path / "words.txt"
    lex.write_text("HELLO WORLD\n", encoding="utf-8")
    monkeypatch.setattr("docdigitize.engines.crnn.settings", types.SimpleNamespace(lexicon_path=lex))

    fake_reader = types.SimpleNamespace(
        _load_model=lambda: (object(), ["A", "B"]),
        read=lambda img, dec, tree: "A",
        transform=lambda img: np.zeros((48, 32), np.float32),
    )
    monkeypatch.setitem(sys.modules, "htr_pipeline.reader", fake_reader)

    eng_bp = CRNNEngine()
    eng_bp._load()
    assert eng_bp._tree is None

    eng_bs = CRNNEngine(decoder="word_beam_search")
    eng_bs._load()
    assert eng_bs._tree is not None and eng_bs._tree.is_word("HELLO")


def test_crnn_filters_punctuation_only_and_tiny_boxes():
    eng = CRNNEngine()
    crops = []
    eng._read_word = lambda img, decoder, tree: crops.append(img.shape) or "WORD"
    eng.state = "ready"
    prep = page()
    h, w = prep.color.shape[:2]
    lines = group_lines([{
        "box": (10, 10, w - 10, h - 10),
        "quad": [[10, 10], [w - 10, 10], [w - 10, h - 10], [10, h - 10]],
        "text": "",
        "score": 0.9,
        "words": [
            ("(", (20, 30, 30, 90)),
            (".", (35, 70, 42, 78)),
            ("tiny", (50, 50, 53, 53)),
            ("hello", (60, 30, 180, 90)),
            (";", (185, 30, 195, 90)),
        ],
    }])
    hyp = eng.read(prep, lines)[0]
    assert hyp.text == "WORD" and len(crops) == 1


def test_crnn_extracts_ctc_confidence_from_session():
    chars = ["A", "B"]
    # Timesteps: blank, A(0.8), A(0.9), blank, B(0.7) -> mean peak = (0.9 + 0.7) / 2 = 0.8
    probs = np.array([
        [[0.9, 0.05, 0.05]],
        [[0.1, 0.8, 0.1]],
        [[0.05, 0.9, 0.05]],
        [[0.8, 0.1, 0.1]],
        [[0.1, 0.2, 0.7]],
    ], dtype=np.float32)

    class FakeSession:
        def run(self, *_args):
            return [probs]

    def fake_read(*_args):
        return "SHOULD_NOT_CALL"

    eng = CRNNEngine()
    eng._session = FakeSession()
    eng._chars = chars
    eng._transform = lambda img: np.zeros((48, 32), np.float32)
    eng._read_word = fake_read
    eng._default_read = fake_read
    eng.state = "ready"
    prep = page()
    hyp = eng.read(prep, line_for(prep))[0]
    assert hyp.text == "AB AB"
    assert hyp.tokens[0].conf == pytest.approx(0.8)
    assert hyp.conf == pytest.approx(0.8)


def test_ctc_beam_search_log_space_and_oov_fallback():
    from htr_pipeline.reader.ctc import PrefixTree, ctc_best_path_with_conf, ctc_single_word_beam_search

    chars = ["A", "B"]
    # Two paths for "A": (A, blank) = 0.36, (blank, A) = 0.36 -> total "A" beats "B".
    # Under unmerged beams each path is separate; merged log-space sums them properly.
    probs = np.array([
        [[0.4, 0.4, 0.2]],
        [[0.4, 0.4, 0.2]],
    ], dtype=np.float64)
    tree = PrefixTree(["A", "B"])
    assert ctc_single_word_beam_search(probs, chars, beam_width=2, prefix_tree=tree) == ["A"]

    # Long sequence should not underflow to empty string.
    long_probs = np.tile(np.array([[[0.7, 0.2, 0.1]]], dtype=np.float64), (1500, 1, 1))
    long_probs[100, 0] = [0.05, 0.9, 0.05]
    long_probs[500, 0] = [0.05, 0.05, 0.9]
    out_long = ctc_single_word_beam_search(long_probs, chars, beam_width=5, prefix_tree=PrefixTree(["AB"]))
    assert out_long == ["AB"]

    # OOV word (no complete dictionary word reachable) falls back to non-empty best decoded path.
    oov_probs = np.array([
        [[0.05, 0.05, 0.9]],
        [[0.05, 0.9, 0.05]],
    ], dtype=np.float64)
    assert ctc_single_word_beam_search(oov_probs, chars, beam_width=5, prefix_tree=PrefixTree(["BAB"])) == ["BA"]
    # Even when prefix tree has no matching first char at all, fall back to ctc_best_path instead of "".
    oov_strict = np.array([
        [[0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0]],
    ], dtype=np.float64)
    assert ctc_single_word_beam_search(oov_strict, chars, beam_width=5, prefix_tree=PrefixTree(["AA"])) == ["BA"]

    # Non-prefix OOV word (where "BAB" is unreachable due to prob 0.0 for 'B' at t=2)
    # must fall back to ctc_best_path ("BAZ"), not truncated prefix ("BA").
    chars3 = ["A", "B", "Z"]
    oov_non_prefix = np.array([
        [[0.05, 0.05, 0.90, 0.00]],
        [[0.05, 0.90, 0.05, 0.00]],
        [[0.05, 0.05, 0.00, 0.90]],
    ], dtype=np.float64)
    assert ctc_single_word_beam_search(oov_non_prefix, chars3, beam_width=5, prefix_tree=PrefixTree(["BAB"])) == ["BAZ"]

    # ctc_best_path_with_conf handles logits too.
    logits = np.array([
        [[-5.0, 5.0, -5.0]],
        [[5.0, -5.0, -5.0]],
        [[-5.0, -5.0, 5.0]],
    ], dtype=np.float64)
    text, conf = ctc_best_path_with_conf(logits, chars)[0]
    assert text == "AB" and conf is not None and conf > 0.99


def test_crnn_infer_word_normalizes_nfc():
    eng = CRNNEngine()
    word = np.full((32, 80), 255, dtype=np.uint8)
    # Fallback _read_word path returns NFD "A\u0308" (A + combining diaeresis)
    eng._read_word = lambda img, decoder, tree: "A\u0308B"
    text, conf = eng._infer_word(word)
    assert text == "\u00c4B" and conf is None

    # Session path returns NFD char directly
    class FakeSession:
        def run(self, *_args):
            return [np.array([[[0.05, 0.95]]], dtype=np.float32)]

    def fake_read(*_args):
        return "UNUSED"

    eng._session = FakeSession()
    eng._chars = ["A\u0308"]
    eng._transform = lambda img: np.zeros((48, 32), np.float32)
    eng._read_word = fake_read
    eng._default_read = fake_read
    text_s, conf_s = eng._infer_word(word)
    assert text_s == "\u00c4" and conf_s == pytest.approx(0.95)


def test_crnn_vocab_summary():
    eng = CRNNEngine(decoder="best_path")
    eng._chars = ["'", "-", "0", "9", "A", "Z", "\u00c4", "\u2019"]
    eng.model_hash = "abcdef1234567890"
    eng.providers = ["CPUExecutionProvider"]

    summary = eng.vocab_summary()
    assert summary["size"] == 8
    assert summary["has_lowercase"] is False
    assert summary["has_uppercase"] is True
    assert summary["has_digits"] is True
    assert summary["punctuation"] == ["'", "-", "\u2019"]
    assert summary["symbols"] == eng._chars
    assert summary["model_hash"] == "abcdef1234567890"
    assert summary["decoder"] == "best_path"
    assert summary["providers"] == ["CPUExecutionProvider"]


def test_crnn_custom_lexicon_path_and_decoder(tmp_path, monkeypatch):
    import sys
    import types

    default_lex = tmp_path / "default.txt"
    default_lex.write_text("DEFAULTONLY\n", encoding="utf-8")
    custom_lex = tmp_path / "custom.txt"
    custom_lex.write_text("CUSTOMWORD\n", encoding="utf-8")
    monkeypatch.setattr("docdigitize.engines.crnn.settings", types.SimpleNamespace(lexicon_path=default_lex))

    class FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    fake_reader = types.SimpleNamespace(
        _load_model=lambda use_gpu=None: (FakeSession(), ["A", "B", "C"]),
        read=lambda img, dec, tree: "A",
        transform=lambda img: np.zeros((48, 32), np.float32),
        model_sha256=lambda: "12345678deadbeef",
    )
    monkeypatch.setitem(sys.modules, "htr_pipeline.reader", fake_reader)

    eng_bp = CRNNEngine(decoder="best_path", lexicon_path=custom_lex)
    eng_bp._load()
    assert eng_bp._tree is None
    assert eng_bp.model_hash == "12345678deadbeef"
    assert "sha256:12345678" in eng_bp.model
    assert eng_bp.providers == ["CPUExecutionProvider"]

    eng_bs = CRNNEngine(decoder="word_beam_search", lexicon_path=custom_lex)
    eng_bs._load()
    assert eng_bs._tree is not None
    assert eng_bs._tree.is_word("CUSTOMWORD")
    assert not eng_bs._tree.is_word("DEFAULTONLY")


def test_htr_select_providers_cpu_and_gpu(monkeypatch):
    from htr_pipeline import reader

    monkeypatch.delenv("DOCDIGITIZE_USE_GPU", raising=False)
    monkeypatch.setattr(reader.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert reader._select_providers(None) == ["CPUExecutionProvider"]
    assert reader._select_providers(False) == ["CPUExecutionProvider"]
    assert reader._select_providers(True) == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setenv("DOCDIGITIZE_USE_GPU", "true")
    monkeypatch.setattr(reader.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert reader._select_providers(None) == ["DmlExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(reader.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert reader._select_providers(True) == ["CPUExecutionProvider"]


def test_htr_transform_and_crnn_extreme_crops(caplog):
    from htr_pipeline.reader import transform

    # Empty / degenerate crops return valid blank canvas
    for bad in (np.empty((0, 0), dtype=np.uint8), np.empty((0, 10), dtype=np.uint8), np.empty((10, 0), dtype=np.uint8)):
        out = transform(bad)
        assert out.shape == (48, 32)
        assert np.allclose(out, 0.5)

    # 1px crops do not crash
    out_thin = transform(np.full((1, 10), 255, dtype=np.uint8))
    assert out_thin.shape[0] == 48 and out_thin.shape[1] >= 32
    out_tall = transform(np.full((200, 1), 255, dtype=np.uint8))
    assert out_tall.shape[0] == 48 and out_tall.shape[1] >= 32

    # Ultra-wide crop is capped instead of allocating huge tensor
    out_wide = transform(np.full((48, 5000), 255, dtype=np.uint8))
    assert out_wide.shape[0] == 48 and out_wide.shape[1] <= 2048 + 4 + 32

    # CRNNEngine skips tiny <= 4px crops and logs warning on aspect > 20
    eng = CRNNEngine()
    called = []
    eng._read_word = lambda img, decoder, tree: called.append(img.shape) or "WIDE"
    assert eng._infer_word(np.full((4, 20), 255, dtype=np.uint8)) == ("", None)
    assert eng._infer_word(np.full((20, 4), 255, dtype=np.uint8)) == ("", None)
    assert called == []

    with caplog.at_level("WARNING", logger="docdigitize.engines.crnn"):
        text, _conf = eng._infer_word(np.full((10, 300), 255, dtype=np.uint8))
    assert text == "WIDE"
    assert any("ultra-wide" in rec.message for rec in caplog.records)


def test_crnn_compare_decoders():
    from htr_pipeline.reader.ctc import PrefixTree

    word = np.full((32, 80), 255, dtype=np.uint8)
    eng = CRNNEngine()
    unloaded = eng.compare_decoders(word)
    assert unloaded == {
        "best_path": {"text": None, "conf": None},
        "word_beam_search": {"text": None, "conf": None},
        "prefix_beam_search": {"text": None, "conf": None},
    }

    chars = ["A", "B", "Z"]
    probs = np.array([
        [[0.05, 0.05, 0.90, 0.00]],
        [[0.05, 0.90, 0.05, 0.00]],
        [[0.05, 0.05, 0.15, 0.75]],
    ], dtype=np.float32)

    class FakeSession:
        def run(self, *_args):
            return [probs]

    eng._session = FakeSession()
    eng._chars = chars
    eng._transform = lambda img: np.zeros((48, 32), np.float32)
    eng._tree = PrefixTree(["BAB"])

    compared = eng.compare_decoders(word)
    assert compared["best_path"]["text"] == "BAZ"
    assert compared["best_path"]["conf"] is not None
    assert compared["word_beam_search"]["text"] == "BAB"
    assert compared["word_beam_search"]["conf"] is None

    # Lazy prefix tree builds from lexicon_path even when default decoder is best_path.
    eng2 = CRNNEngine(decoder="best_path", lexicon_path=Path("nonexistent-lexicon-file.txt"))
    eng2._session = FakeSession()
    eng2._chars = chars
    eng2._transform = lambda img: np.zeros((48, 32), np.float32)
    assert eng2._tree is None
    compared_pt = eng2.compare_decoders(word, prefix_tree=PrefixTree(["BAB"]))
    assert compared_pt["word_beam_search"]["text"] == "BAB"
    # Unknown decoder raises ValueError instead of silently falling through to beam search.
    eng2.decoder = "invalid_decoder"
    eng2._read_word = eng2._default_read = object()
    with pytest.raises(ValueError, match="Unknown CRNN decoder"):
        eng2._infer_word(word)
