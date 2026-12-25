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
HTR_DATASETS_PATH = REPO_ROOT / "models" / "htr_datasets.py"
TRAIN_TROCR_PATH = REPO_ROOT / "models" / "train_trocr.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "train_modern_htr_colab.ipynb"
V3_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "train_htr_v3_a100_colab.ipynb"


def _load_module_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_train_htr():
    return _load_module_by_path("train_htr_test_mod", TRAIN_HTR_PATH)


def _load_htr_datasets():
    return _load_module_by_path("htr_datasets_test_mod", HTR_DATASETS_PATH)


def _load_train_trocr():
    return _load_module_by_path("train_trocr_test_mod", TRAIN_TROCR_PATH)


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


def test_modern_htr_v2_onnx_wrapper_dynamic_shapes_and_parity():
    torch = pytest.importorskip("torch")
    htr = _load_train_htr()
    model_cls, onnx_cls = htr._get_model_classes()
    model = model_cls(num_classes=htr.NUM_CLASSES, d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    model.eval()
    wrapped = onnx_cls(model).eval()

    shapes = [(1, 1, 48, 128), (1, 1, 48, 256), (1, 1, 48, 512), (2, 1, 48, 384)]
    with torch.no_grad():
        for shape in shapes:
            x = torch.randn(*shape)
            expected = torch.softmax(model(x), dim=-1)
            actual = wrapped(x)
            assert actual.shape == expected.shape
            assert torch.allclose(actual, expected, atol=1e-5)

        dummy = torch.randn(1, 1, 48, 256)
        traced = torch.jit.trace(wrapped, dummy)
        for shape in shapes:
            inp = torch.randn(*shape)
            eager_out = wrapped(inp)
            trace_out = traced(inp)
            assert trace_out.shape == (shape[3] // 4, shape[0], htr.NUM_CLASSES)
            assert torch.allclose(eager_out, trace_out, atol=1e-5)

    try:
        from torch.onnx._internal.torchscript_exporter import _globals, registration
        from torch.onnx._internal.torchscript_exporter import utils as onnx_utils
    except Exception:
        pytest.skip("torch.onnx internal torchscript exporter unavailable")

    _globals.GLOBALS.export_onnx_opset_version = 17
    registration.registry.all_functions()
    dummy = torch.randn(1, 1, 48, 256)
    graph, _, _ = onnx_utils._model_to_graph(
        wrapped,
        (dummy,),
        verbose=False,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 3: "width"}, "output": {0: "time", 1: "batch"}},
        do_constant_folding=True,
    )
    const_reshapes = [
        str(n)
        for n in graph.nodes()
        if n.kind() == "onnx::Reshape" and list(n.inputs())[1].node().kind() == "onnx::Constant"
    ]
    assert const_reshapes == [], f"Found constant-shape ONNX Reshape nodes: {const_reshapes}"


def test_crnn_dynamic_case_aware_preserves_class_default(monkeypatch, tmp_path):
    # Pre-import real submodule so monkeypatching htr_pipeline.reader keeps standalone tests isolated.
    import htr_pipeline.reader.ctc  # noqa: F401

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


# ---------------------------------------------------------------------------
# HTR v3 Phase 2 tests: htr_datasets, Conformer-CTC, train_trocr, beam search,
# line-mode CRNNEngine, and v3 A100 Colab notebook
# ---------------------------------------------------------------------------


def _make_one_hot_ctc(seq: list[int], chars: list[str], *, peak: float = 0.92) -> np.ndarray:
    num_classes = len(chars) + 1
    out = np.full((len(seq), 1, num_classes), (1.0 - peak) / max(1, num_classes - 1), dtype=np.float64)
    for t, idx in enumerate(seq):
        out[t, 0, idx] = peak
    return out


def test_htr_datasets_augment_v3_and_subline_crop():
    import random

    ds = _load_htr_datasets()
    img = np.full((64, 320), 245, dtype=np.uint8)
    # Paint three separated word-like dark ink blocks.
    img[20:48, 20:90] = 25
    img[20:48, 125:205] = 25
    img[20:48, 240:300] = 25

    aug1 = ds.augment_handwriting_v3(img, rng=random.Random(123))
    aug2 = ds.augment_handwriting_v3(img, rng=random.Random(123))
    assert aug1.dtype == np.uint8
    assert aug1.ndim == 2
    assert aug1.shape[0] > 0 and aug1.shape[1] > 0
    assert np.array_equal(aug1, aug2)

    crop, sub_text = ds.make_subline_word_crop(img, "alpha beta gamma", rng=random.Random(7))
    assert crop.dtype == np.uint8
    assert crop.ndim == 2 and crop.shape[0] > 0 and crop.shape[1] >= 4
    assert sub_text
    assert sub_text in "alpha beta gamma"


def test_htr_datasets_synthetic_and_hard_ascii_zero_oov():
    ds = _load_htr_datasets()
    synth_a = ds.SyntheticHandwritingDataset(size=40, seed=99, target_height=64, hard_ascii_ratio=0.5)
    synth_b = ds.SyntheticHandwritingDataset(size=40, seed=99, target_height=64, hard_ascii_ratio=0.5)
    assert len(synth_a) == 40
    rec0_a = synth_a[0]
    rec0_b = synth_b[0]
    assert set(rec0_a.keys()) >= {"id", "writer_id", "text", "dataset", "is_word_crop", "image"}
    assert rec0_a["text"] == rec0_b["text"]
    assert np.array_equal(rec0_a["image"], rec0_b["image"])
    assert rec0_a["image"].shape[0] == 64

    synth_texts = [synth_a[i]["text"] for i in range(len(synth_a))]
    synth_audit = ds.audit_typography(synth_texts)
    assert synth_audit["vocab_coverage"] == pytest.approx(1.0)
    assert synth_audit["out_of_vocab_chars"] == []

    bench_a = ds.generate_hard_ascii_benchmark(n=60, seed=321, target_height=64)
    bench_b = ds.generate_hard_ascii_benchmark(n=60, seed=321, target_height=64)
    assert len(bench_a) == 60
    assert [r["text"] for r in bench_a] == [r["text"] for r in bench_b]
    assert bench_a[0]["image"].shape[0] == 64
    bench_audit = ds.audit_typography([r["text"] for r in bench_a])
    assert bench_audit["vocab_coverage"] == pytest.approx(1.0)
    assert bench_audit["out_of_vocab_chars"] == []


def test_htr_datasets_hygiene_ctc_feasibility_leakage_and_weights():
    ds = _load_htr_datasets()

    # audit_typography detects OOV chars and spaced punctuation
    report = ds.audit_typography(["Hello , world !", "Cost €10"])
    assert report["spaced_punctuation_samples"] == 1
    assert report["spaced_punctuation_count"] >= 2
    assert "€" in report["out_of_vocab_chars"]
    assert report["vocab_coverage"] < 1.0

    # CTC feasibility helpers
    assert ds.min_ctc_steps([1, 1, 2]) == 4
    assert ds.min_ctc_steps([1, 2, 1]) == 3
    assert ds.is_ctc_feasible([1, 1, 2], 4) is True
    assert ds.is_ctc_feasible([1, 1, 2], 3) is False

    # Sampling weights
    weights = ds.compute_dataset_sampling_weights({"a": 100, "b": 400}, alpha=0.5)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["b"] == pytest.approx(2.0 * weights["a"])
    assert ds.compute_dataset_sampling_weights({}) == {}
    assert ds.compute_dataset_sampling_weights({"a": 0}) == {"a": 0.0}

    # verify_zero_leakage passes on disjoint splits
    def _rec(rid: str, wid: str, val: int) -> dict:
        return {"id": rid, "writer_id": wid, "text": "x", "image": np.full((8, 16), val, dtype=np.uint8)}

    tr = [_rec("t1", "w1", 10)]
    va = [_rec("v1", "w2", 20)]
    te = [_rec("e1", "w3", 30)]
    ok_res = ds.verify_zero_leakage(tr, va, te, check_image_hash=True)
    assert ok_res["ok"] is True

    # Writer overlap raises
    with pytest.raises(ValueError, match="Writer ID leakage"):
        ds.verify_zero_leakage(tr, [_rec("v1", "w1", 20)], te, check_image_hash=True)

    # Image SHA-256 overlap raises even with distinct writers
    with pytest.raises(ValueError, match="Image SHA-256 leakage"):
        ds.verify_zero_leakage(tr, [_rec("v1", "w2", 10)], te, check_image_hash=True)


def test_conformer_v3_forward_backward_mask_and_onnx_trace():
    torch = pytest.importorskip("torch")
    htr = _load_train_htr()
    model_cls, onnx_cls = htr._get_v3_model_classes()

    model = model_cls(
        num_classes=htr.NUM_CLASSES,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        conv_kernel_size=7,
        dropout=0.1,
        drop_path=0.1,
        target_height=64,
    )
    model.train()
    x = torch.randn(3, 1, 64, 128)
    kpm = torch.zeros(3, 32, dtype=torch.bool)
    kpm[1, 20:] = True
    kpm[2, :] = True  # all-padded row must not produce NaN

    logits, aux_logits = model(x, key_padding_mask=kpm, return_aux=True)
    assert logits.shape == (32, 3, htr.NUM_CLASSES)
    assert aux_logits.shape == (32, 3, htr.NUM_CLASSES)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(aux_logits).all()

    loss = logits.pow(2).mean() + 0.3 * aux_logits.pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    wrapped_t1 = onnx_cls(model, temperature=1.0).eval()
    wrapped_t2 = onnx_cls(model, temperature=2.0).eval()
    with torch.no_grad():
        sample = torch.randn(1, 1, 64, 128)
        p1 = wrapped_t1(sample)
        p2 = wrapped_t2(sample)
        assert torch.allclose(p1.sum(dim=-1), torch.ones_like(p1.sum(dim=-1)), atol=1e-5)
        assert torch.allclose(p2.sum(dim=-1), torch.ones_like(p2.sum(dim=-1)), atol=1e-5)
        # Higher temperature flattens peak probabilities
        assert float(p2.max().item()) < float(p1.max().item())

        traced = torch.jit.trace(wrapped_t1, sample)
        for w in (128, 256, 512):
            inp = torch.randn(1, 1, 64, w)
            eager_out = wrapped_t1(inp)
            trace_out = traced(inp)
            assert trace_out.shape == (w // 4, 1, htr.NUM_CLASSES)
            assert torch.allclose(eager_out, trace_out, atol=1e-5)


def test_train_htr_v3_sampler_ema_temperature_and_parse_args():
    torch = pytest.importorskip("torch")
    htr = _load_train_htr()

    # BucketBatchSampler covers all indices and changes order by epoch
    sampler = htr.BucketBatchSampler(widths=[50, 52, 200, 210, 120, 125, 400, 405], batch_size=2, seed=11)
    assert len(sampler) == 4
    sampler.set_epoch(0)
    batches_e0 = list(sampler)
    sampler.set_epoch(1)
    batches_e1 = list(sampler)
    assert sorted(i for b in batches_e0 for i in b) == list(range(8))
    assert sorted(i for b in batches_e1 for i in b) == list(range(8))
    assert batches_e0 != batches_e1

    # Warmup-scaled _EMA
    lin = torch.nn.Linear(4, 2)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.zero_()
    ema = htr._EMA(lin, decay=0.999)
    with torch.no_grad():
        lin.weight.fill_(10.0)
    ema.update(lin)
    expected_decay = 2.0 / 11.0
    assert torch.allclose(ema.shadow.weight, torch.full_like(lin.weight, 10.0 * (1.0 - expected_decay)), atol=1e-5)

    # calibrate_temperature runs and returns bounded float
    model_cls, _ = htr._get_v3_model_classes()
    tiny_model = model_cls(
        num_classes=htr.NUM_CLASSES, d_model=32, nhead=4, num_layers=1, dim_feedforward=64, conv_kernel_size=5
    ).eval()
    batch = (
        torch.randn(2, 1, 64, 128),
        torch.tensor([1, 2, 3, 4], dtype=torch.long),
        torch.tensor([32, 32], dtype=torch.long),
        torch.tensor([2, 2], dtype=torch.long),
        ["ab", "cd"],
        torch.zeros(2, 32, dtype=torch.bool),
    )
    temp = htr.calibrate_temperature(tiny_model, [batch], torch.device("cpu"), min_temp=0.5, max_temp=3.0)
    assert 0.5 <= temp <= 3.0

    # parse_args preserves v2 defaults and supports v3 flags
    v2_args = htr.parse_args([])
    assert v2_args.arch == "hybrid_cnn_transformer_ctc"
    assert htr._resolve_target_height(v2_args) == 48

    v3_args = htr.parse_args([
        "--arch", "conformer_ctc",
        "--datasets", "iam,gnhk",
        "--augment-v3",
        "--bucket-batching",
        "--calibrate-temp",
        "--interctc-weight", "0.25",
        "--word-crop-prob", "0.2",
    ])
    assert v3_args.arch == "conformer_ctc"
    assert htr._resolve_target_height(v3_args) == 64
    assert v3_args.augment_v3 is True
    assert v3_args.bucket_batching is True
    assert v3_args.calibrate_temp is True
    assert v3_args.interctc_weight == pytest.approx(0.25)
    assert v3_args.word_crop_prob == pytest.approx(0.2)


def test_train_trocr_pure_python_helpers():
    trocr = _load_train_trocr()
    args = trocr.parse_args(["--datasets", "IAM, gnhk", "--epochs", "5", "--bf16", "--augment-v3"])
    assert args.epochs == 5
    assert args.bf16 is True
    assert args.augment_v3 is True
    assert trocr.parse_dataset_list(args.datasets) == ["iam", "gnhk"]
    assert trocr.normalize_target_text("  cafe\u0301 note  ") == "caf\u00e9 note"
    assert trocr.cap_records([1, 2, 3, 4], 2) == [1, 2]
    assert trocr.cap_records([1, 2, 3, 4], 0) == [1, 2, 3, 4]


def test_ctc_prefix_beam_search_and_spans():
    from htr_pipeline.reader.ctc import ctc_best_path_with_spans, ctc_prefix_beam_search

    chars = list("ab ")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    # Multi-word sequence with repeated char separated by blank: "aab b"
    seq = [0, c2i["a"], 0, c2i["a"], c2i["a"], c2i["b"], c2i[" "], c2i["b"], 0]
    probs = _make_one_hot_ctc(seq, chars, peak=0.92)
    logits = np.log(np.clip(probs, 1e-8, 1.0)) * 2.0

    text_p, conf_p = ctc_prefix_beam_search(probs, chars, beam_width=8)[0]
    text_l, conf_l = ctc_prefix_beam_search(logits, chars, beam_width=8)[0]
    assert text_p == "aab b"
    assert text_l == "aab b"
    assert conf_p is not None and 0.0 < conf_p <= 1.0
    assert conf_l is not None and 0.0 < conf_l <= 1.0

    # Long sequence stability (many blank frames trigger fast path)
    long_seq = [0] * 120 + [c2i["a"], 0, c2i["b"], c2i[" "]] * 6 + [0] * 80
    long_probs = _make_one_hot_ctc(long_seq, chars, peak=0.998)
    long_probs = long_probs / long_probs.sum(axis=-1, keepdims=True)
    long_text, long_conf = ctc_prefix_beam_search(long_probs, chars, beam_width=6)[0]
    assert long_text.strip() == " ".join(["ab"] * 6)
    assert long_conf is not None and 0.0 < long_conf <= 1.0

    # Edge cases: zero timesteps & degenerate classes
    assert ctc_prefix_beam_search(np.zeros((0, 1, 4)), chars, beam_width=0) == [("", None)]
    assert ctc_prefix_beam_search(np.ones((4, 1, 1)), chars, beam_width=1) == [("", None)]

    # Span decoding
    full_text, line_conf, spans = ctc_best_path_with_spans(probs, chars)[0]
    assert full_text == "aab b"
    assert line_conf == pytest.approx(0.92)
    assert len(spans) == 2
    assert spans[0][0] == "aab" and spans[0][2] == 1 and spans[0][3] == 6
    assert spans[1][0] == "b" and spans[1][2] == 7 and spans[1][3] == 8
    assert ctc_best_path_with_spans(np.zeros((0, 1, 4)), chars) == [("", None, [])]


def test_reader_read_prefix_beam_search_and_target_height(monkeypatch):
    import htr_pipeline.reader as reader_mod

    chars = list("hi there")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    seq = [0, c2i["h"], c2i["i"], 0]
    probs = _make_one_hot_ctc(seq, chars, peak=0.95).astype(np.float32)

    seen_heights: list[int] = []

    class FakeSession:
        def run(self, *_args):
            return [probs]

    def fake_transform(img, target_height=48):
        seen_heights.append(target_height)
        return np.zeros((target_height, 32), dtype=np.float32)

    monkeypatch.setattr(reader_mod, "_load_model", lambda use_gpu=None: (FakeSession(), chars))
    monkeypatch.setattr(reader_mod, "_load_model_meta", lambda use_gpu=None: {"chars": chars, "input_height": 64})
    monkeypatch.setattr(reader_mod, "transform", fake_transform)

    img = np.full((40, 120), 255, dtype=np.uint8)
    out_meta_h = reader_mod.read(img, "prefix_beam_search", beam_width=6)
    assert out_meta_h == "hi"
    assert seen_heights[-1] == 64

    out_override_h = reader_mod.read(img, "prefix_beam_search", target_height=56, beam_width=6)
    assert out_override_h == "hi"
    assert seen_heights[-1] == 56


def test_crnn_input_height_forwarding_and_line_granularity(monkeypatch):
    import htr_pipeline.reader.ctc  # noqa: F401
    from htr_pipeline.reader import run_model

    chars = list("helo wrd")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    seq: list[int] = []
    for ch in "hello world":
        idx = c2i[ch]
        if seq and seq[-1] == idx:
            seq.append(0)
        seq.append(idx)
    probs = _make_one_hot_ctc(seq, chars, peak=0.93).astype(np.float32)

    # 1. Line-mode CRNNEngine with target_height-aware transform
    call_count = 0
    seen_heights: list[int] = []

    class FakeSession:
        def run(self, *_args):
            nonlocal call_count
            call_count += 1
            return [probs]

        def get_providers(self):
            return ["CPUExecutionProvider"]

    def transform_with_height(img, target_height=48):
        seen_heights.append(target_height)
        return np.zeros((target_height, 64), dtype=np.float32)

    fake_reader = types.SimpleNamespace(
        _load_model=lambda use_gpu=None: (FakeSession(), chars),
        _load_model_meta=lambda use_gpu=None: {
            "chars": chars,
            "architecture": "conformer_ctc",
            "version": "3.0",
            "input_height": 64,
            "granularity": "line",
            "temperature": 1.25,
        },
        transform=transform_with_height,
        read=lambda img, dec, tree=None: "UNUSED",
        run_model=run_model,
    )
    monkeypatch.setitem(sys.modules, "htr_pipeline.reader", fake_reader)

    assert CRNNEngine.case_aware is False
    eng = CRNNEngine(decoder="best_path")
    eng._load()
    assert eng.granularity == "line"
    assert eng.input_height == 64
    assert eng.temperature == pytest.approx(1.25)
    assert eng.case_aware is True
    assert CRNNEngine.case_aware is False

    summary = eng.vocab_summary()
    assert summary["granularity"] == "line"
    assert summary["temperature"] == pytest.approx(1.25)

    prep = _sample_page()
    lines = _sample_line(prep)
    lx0, ly0, lx1, ly1 = lines[0].box

    hyp_bp = eng.read(prep, lines)[0]
    assert call_count == 1  # single forward pass per line
    assert seen_heights == [64]
    assert hyp_bp.text == "hello world"
    assert [t.text for t in hyp_bp.tokens] == ["hello", "world"]
    for tok in hyp_bp.tokens:
        tx0, ty0, tx1, ty1 = tok.box
        assert lx0 <= tx0 < tx1 <= lx1
        assert ly0 <= ty0 < ty1 <= ly1

    # Switch to prefix_beam_search in line mode
    eng.decoder = "prefix_beam_search"
    call_count = 0
    hyp_pbs = eng.read(prep, lines)[0]
    assert call_count == 1
    assert hyp_pbs.text == "hello world"
    assert [t.text for t in hyp_pbs.tokens] == ["hello", "world"]
    for tok in hyp_pbs.tokens:
        tx0, ty0, tx1, ty1 = tok.box
        assert lx0 <= tx0 < tx1 <= lx1
        assert ly0 <= ty0 < ty1 <= ly1

    # compare_decoders returns all three decoders
    cmp_res = eng.compare_decoders(np.full((48, 160), 200, dtype=np.uint8))
    assert set(cmp_res.keys()) == {"best_path", "word_beam_search", "prefix_beam_search"}
    assert cmp_res["prefix_beam_search"]["text"] == "hello world"

    # 2. Legacy 1-arg transform lambda still works without TypeError
    eng._transform = lambda img: np.zeros((64, 64), dtype=np.float32)
    hyp_legacy_tf = eng.read(prep, lines)[0]
    assert hyp_legacy_tf.text == "hello world"


def test_v3_a100_colab_notebook_is_valid_nbformat_v4():
    assert V3_NOTEBOOK_PATH.is_file(), f"Missing notebook: {V3_NOTEBOOK_PATH}"
    data = json.loads(V3_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert data.get("nbformat") == 4
    assert data.get("nbformat_minor", 0) >= 4
    cells = data.get("cells", [])
    assert len(cells) >= 7
    joined = "\n".join("".join(c.get("source", [])) for c in cells)
    for expected in (
        "conformer_ctc",
        "htr_datasets",
        "pyarrow>=19.0.0,<24",
        "OCR-LLM-Models/htr_v3",
        "train_trocr.py",
        "ctc_prefix_beam_search",
        "benchmark_report_v3.json",
        "htr_v3_bundle.zip",
        "verify_zero_leakage",
        "generate_hard_ascii_benchmark",
    ):
        assert expected in joined, f"Expected {expected!r} in v3 A100 Colab notebook"


def test_htr_datasets_finevision_bentham_row_normalization():
    ds = _load_htr_datasets()
    line_img = np.full((104, 1705), 240, dtype=np.uint8)
    rows = [
        {
            "images": [line_img],
            "texts": [{"user": "Please provide the text content of this handwritten line.", "assistant": "\u201cHello\u201d \u2014 it\u2019s ready."}],
        },
        {
            "images": [],
            "texts": [{"user": "ignored", "assistant": "missing image"}],
        },
        {
            "images": [line_img],
            "texts": [{"user": "ignored"}],
        },
    ]
    out = ds._normalize_hf_split(rows, dataset_name="bentham", split_name="train", single_line_only=True, fold_latin_accents=True)
    assert len(out) == 1
    assert out[0]["dataset"] == "bentham"
    assert out[0]["image"] is line_img
    assert out[0]["text"] == "\"Hello\" - it's ready."


def test_htr_datasets_single_line_hygiene_filters_full_pages(capsys):
    ds = _load_htr_datasets()
    full_page_a = np.full((3000, 4000), 255, dtype=np.uint8)
    full_page_b = np.full((1280, 1675), 255, dtype=np.uint8)
    line_img = np.full((104, 1705), 255, dtype=np.uint8)
    word_img = np.full((64, 120), 255, dtype=np.uint8)

    rows = [
        {"image": full_page_a, "text": "single line label on full page"},
        {"image": full_page_b, "text": "another full page"},
        {"image": line_img, "text": "line one\nline two"},
        {"image": line_img, "text": "%math% x + y = 2"},
        {"image": line_img, "text": "%SC% header text"},
        {"image": line_img, "text": "clean handwritten line"},
        {"image": word_img, "text": "word"},
    ]
    out = ds._normalize_hf_split(rows, dataset_name="gnhk", split_name="train", single_line_only=True)
    assert [r["text"] for r in out] == ["clean handwritten line", "word"]
    captured = capsys.readouterr()
    assert "Filtered 5 multi-line/full-page records from gnhk (train)" in captured.out


def test_htr_datasets_fold_latin_accents_preserves_base_letters():
    ds = _load_htr_datasets()
    htr = _load_train_htr()
    raw = "retrouve en grande difficult\u00e9 financi\u00e8re."
    folded = ds._fold_latin_text(raw)
    assert folded == "retrouve en grande difficulte financiere."
    encoded = htr.encode_text(folded)
    assert len(encoded) == len(folded)
    assert "".join(htr.FULL_ASCII_CHARS[i - 1] for i in encoded) == folded
    with_blanks = [tok for i in encoded for tok in (i, 0)]
    assert htr.decode_ctc_greedy(with_blanks) == folded


def test_grad_accum_and_alias_cli_parsing():
    htr = _load_train_htr()
    trocr = _load_train_trocr()

    assert htr.parse_args([]).grad_accum == 1
    assert htr.parse_args(["--grad-accum", "4"]).grad_accum == 4
    assert htr.parse_args(["--grad-accumulation-steps", "2"]).grad_accum == 2

    assert trocr.parse_args([]).grad_accum == 1
    assert trocr.parse_args(["--grad-accum", "4"]).grad_accum == 4
    assert trocr.parse_args(["--grad-accumulation-steps", "3"]).grad_accum == 3
    assert trocr.parse_args([]).gradient_checkpointing is False
    assert trocr.parse_args(["--gradient-checkpointing"]).gradient_checkpointing is True
