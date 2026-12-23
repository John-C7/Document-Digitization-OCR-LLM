"""Tests for the modern HTR v2 training helpers, CRNN dynamic case_aware, TrOCREngine, and Colab notebook."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from docdigitize.engines.crnn import CRNNEngine
from docdigitize.engines.trocr import TrOCREngine
from docdigitize.imaging import PreprocessOptions, preprocess
from docdigitize.layout import group_lines

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_HTR_PATH = REPO_ROOT / "models" / "train_htr.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "train_modern_htr_colab.ipynb"


def _load_train_htr():
    spec = importlib.util.spec_from_file_location("train_htr_test_mod", TRAIN_HTR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_htr_test_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sample_page(w: int = 640, h: int = 96):
    img = np.full((h, w, 3), 255, np.uint8)
    img[30:66, 40:w - 40:6] = 0
    return preprocess(img, PreprocessOptions(deskew=False))


def _sample_line(prep):
    h, w = prep.color.shape[:2]
    return group_lines([{
        "box": (10, 10, w - 10, h - 10),
        "quad": [[10, 10], [w - 10, 10], [w - 10, h - 10], [10, h - 10]],
        "text": "",
        "score": 0.9,
        "words": [("hello", (40, 20, 180, 76)), ("world", (200, 20, 360, 76))],
    }])


def test_full_ascii_vocab_and_codec_roundtrip():
    htr = _load_train_htr()
    chars = htr.FULL_ASCII_CHARS
    assert len(chars) == 95
    assert " " in chars
    assert any(c.islower() for c in chars)
    assert any(c.isupper() for c in chars)
    assert any(c.isdigit() for c in chars)
    for punct in ".,!?;:'\"-()[]{}/@#$%&*+=":
        assert punct in chars
    assert htr.NUM_CLASSES == len(chars) + 1

    text = "Hello, World! 2026 — test."
    encoded = htr.encode_text(text)
    assert all(1 <= idx <= len(chars) for idx in encoded)
    # Direct label mapping preserves repeated chars; em-dash is outside ASCII and skipped
    assert "".join(chars[i - 1] for i in encoded) == "Hello, World! 2026  test."
    # CTC-encoded stream with blank=0 between consecutive identical symbols round-trips cleanly
    ctc_stream = []
    for idx in encoded:
        if ctc_stream and ctc_stream[-1] == idx:
            ctc_stream.append(0)
        ctc_stream.append(idx)
    assert htr.decode_ctc_greedy(ctc_stream) == "Hello, World! 2026  test."

    # CTC collapse repeats and blanks
    h_idx = htr.CHAR_TO_IDX["h"]
    i_idx = htr.CHAR_TO_IDX["i"]
    assert htr.decode_ctc_greedy([0, h_idx, h_idx, 0, h_idx, i_idx, i_idx, 0]) == "hhi"


def test_cer_and_wer_computation():
    htr = _load_train_htr()
    assert htr.compute_cer(["abc", "hello"], ["abc", "hello"]) == 0.0
    assert htr.compute_wer(["one two"], ["one two"]) == 0.0
    # 1 substitution in 4 chars
    assert htr.compute_cer(["abcd"], ["abce"]) == pytest.approx(0.25)
    # 1 substitution in 2 words
    assert htr.compute_wer(["hello world"], ["hello earth"]) == pytest.approx(0.5)
    # Empty target handling
    assert htr.compute_cer([""], [""]) == 0.0
    assert htr.compute_cer(["x"], [""]) == 1.0


def test_writer_disjoint_split_has_zero_overlap():
    htr = _load_train_htr()
    samples = []
    for wid in range(20):
        form_id = f"a{wid:02d}-000u"
        for line_idx in range(3):
            samples.append({
                "id": f"{form_id}-{line_idx:02d}",
                "text": f"sample {wid} line {line_idx}",
            })
    train, val, test = htr.writer_disjoint_split(samples, val_ratio=0.15, test_ratio=0.15, seed=7)
    assert len(train) + len(val) + len(test) == len(samples)
    assert train and val and test

    def writers(items):
        return {htr._extract_writer_id(item) for item in items}

    assert writers(train).isdisjoint(writers(val))
    assert writers(train).isdisjoint(writers(test))
    assert writers(val).isdisjoint(writers(test))


def test_aspect_preserving_resize_matches_htr_contract():
    htr = _load_train_htr()
    img = np.full((60, 200, 3), 240, dtype=np.uint8)
    out = htr.aspect_preserving_resize(img)
    assert out.dtype == np.float32
    assert out.shape[0] == 48
    assert out.shape[1] % 4 == 0
    assert out.min() >= -0.5 - 1e-5
    assert out.max() <= 0.5 + 1e-5

    # Empty image fallback stays safe
    empty_out = htr.aspect_preserving_resize(np.zeros((0, 0), dtype=np.uint8))
    assert empty_out.shape[0] == 48
    assert empty_out.shape[1] % 4 == 0


def test_modern_htr_model_forward_and_onnx_wrapper():
    torch = pytest.importorskip("torch")
    htr = _load_train_htr()
    model_cls, onnx_cls = htr._get_model_classes()
    model = model_cls(num_classes=htr.NUM_CLASSES, d_model=64, nhead=4, num_layers=1, dim_feedforward=128)
    model.eval()
    wrapped = onnx_cls(model).eval()

    with torch.no_grad():
        for w in (128, 256, 384):
            x = torch.randn(2, 1, 48, w)
            logits = model(x)
            assert logits.shape == (w // 4, 2, htr.NUM_CLASSES)
            probs = wrapped(x)
            assert probs.shape == (w // 4, 2, htr.NUM_CLASSES)
            row_sums = probs.sum(dim=-1)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_crnn_dynamic_case_aware_preserves_class_default(monkeypatch, tmp_path):
    # Class attribute must stay False for backwards compatibility (SC-001-08)
    assert CRNNEngine.case_aware is False

    lex = tmp_path / "lex.txt"
    lex.write_text("Hello world\n", encoding="utf-8")

    # 1. Legacy uppercase model stays case_aware=False
    legacy_mod = types.ModuleType("htr_pipeline.reader")
    legacy_mod._load_model = lambda use_gpu=None: (object(), ["A", "B", "C", "1"])
    legacy_mod._load_model_meta = lambda use_gpu=None: {"chars": ["A", "B", "C", "1"], "version": "1.2"}
    legacy_mod.transform = lambda x: x
    legacy_mod.read = lambda x, d, t=None: "AB"
    monkeypatch.setitem(sys.modules, "htr_pipeline.reader", legacy_mod)

    legacy_eng = CRNNEngine(lexicon_path=lex)
    legacy_eng._load()
    assert legacy_eng.case_aware is False
    assert legacy_eng.vocab_summary()["case_aware"] is False
    legacy_tree = legacy_eng._ensure_prefix_tree()
    assert legacy_tree.is_word("HELLO")
    assert not legacy_tree.is_word("hello")

    # 2. Modern mixed-case model automatically becomes case_aware=True
    v2_chars = ["a", "b", "c", "A", "B", "C", "h", "e", "l", "o", "w", "r", "d", "H", "W"]
    v2_mod = types.ModuleType("htr_pipeline.reader")
    v2_mod._load_model = lambda use_gpu=None: (object(), v2_chars)
    v2_mod._load_model_meta = lambda use_gpu=None: {
        "chars": v2_chars,
        "architecture": "hybrid_cnn_transformer_ctc",
        "version": "2.0",
        "input_height": 48,
        "case_aware": True,
    }
    v2_mod.transform = lambda x: x
    v2_mod.read = lambda x, d, t=None: "Hello"
    monkeypatch.setitem(sys.modules, "htr_pipeline.reader", v2_mod)

    v2_eng = CRNNEngine(lexicon_path=lex)
    v2_eng._load()
    assert v2_eng.case_aware is True
    assert CRNNEngine.case_aware is False  # class attr untouched
    summary = v2_eng.vocab_summary()
    assert summary["case_aware"] is True
    assert summary["architecture"] == "hybrid_cnn_transformer_ctc"
    assert summary["version"] == "2.0"
    assert "mixed-case" in v2_eng.model

    v2_tree = v2_eng._ensure_prefix_tree()
    assert v2_tree.is_word("hello")
    assert v2_tree.is_word("Hello")
    assert v2_tree.is_word("HELLO")


def test_trocr_engine_read_and_unavailable_when_missing(monkeypatch):
    # Graceful unavailable when transformers cannot be imported
    monkeypatch.setitem(sys.modules, "transformers", None)
    missing_eng = TrOCREngine()
    assert missing_eng.ensure_loaded() is False
    assert missing_eng.state == "unavailable"
    assert missing_eng.error is not None

    # Mocked inference test (no PyTorch or HuggingFace downloads needed)
    class FakeScalar:
        def __init__(self, val: float):
            self._val = val

        def item(self) -> float:
            return self._val

    class FakeValues:
        def __init__(self, val: float):
            self.values = [FakeScalar(val)]

    class FakeTensor:
        def __init__(self, val: float):
            self._val = val

        def to(self, device: str):
            return self

        def max(self, dim: int = -1):
            return FakeValues(self._val)

    class FakeNoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeTorch:
        @staticmethod
        def no_grad():
            return FakeNoGrad()

        @staticmethod
        def softmax(logits, dim: int = -1):
            return logits

    class FakeGenerated:
        sequences = [[1, 2, 3]]
        scores = [FakeTensor(0.9), FakeTensor(0.7)]

    class FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            ns = types.SimpleNamespace(pixel_values=FakeTensor(1.0))
            return ns

        def batch_decode(self, sequences, skip_special_tokens=True):
            # Decomposed 'e' + combining acute should normalize to NFC '\u00e9'
            return ["cafe\u0301 note"]

    class FakeModel:
        def generate(self, pixel_values, max_new_tokens=64, return_dict_in_generate=True, output_scores=True):
            return FakeGenerated()

    eng = TrOCREngine()
    eng._torch = FakeTorch()
    eng._processor = FakeProcessor()
    eng._model = FakeModel()
    eng.state = "ready"

    prep = _sample_page()
    hyps = eng.read(prep, _sample_line(prep))
    assert len(hyps) == 1
    assert hyps[0].engine == "trocr"
    assert hyps[0].text == "caf\u00e9 note"
    assert hyps[0].conf == pytest.approx(0.8)
    assert [t.text for t in hyps[0].tokens] == ["caf\u00e9", "note"]


def test_colab_notebook_is_valid_nbformat_v4():
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert data.get("nbformat") == 4
    assert data.get("nbformat_minor", 0) >= 4
    cells = data.get("cells", [])
    assert len(cells) >= 7
    joined = "\n".join("".join(c.get("source", [])) for c in cells)
    for expected in (
        "Teklia/IAM-line",
        "models/train_htr.py",
        "reader.onnx",
        "reader_int8.onnx",
        "reader.json",
        "microsoft/trocr-base-handwritten",
        "benchmark_report.json",
        "drive.mount",
    ):
        assert expected in joined, f"Expected {expected!r} in Colab notebook"
