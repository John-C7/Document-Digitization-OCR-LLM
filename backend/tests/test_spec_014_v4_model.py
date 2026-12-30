"""Spec 014 part 3: v4 model and training code. Small random models and rendered text only."""
from __future__ import annotations

import collections
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "HTRPipeline")]

import htr_datasets  # noqa: E402
import htr_v4  # noqa: E402

SMALL = {"d_model": 32, "nhead": 4, "num_layers": 3, "dim_feedforward": 64, "dropout": 0.1, "drop_path": 0.1}


def _model(**extra):
    torch = pytest.importorskip("torch")
    import train_htr

    torch.manual_seed(0)
    cls, _ = train_htr._get_v4_model_classes()
    return torch, train_htr, cls(num_classes=train_htr.NUM_CLASSES, **{**SMALL, **extra})


def _padded_batch(torch, widths=(64, 160, 256), fill=0.5):
    x = torch.full((len(widths), 1, 64, max(widths)), fill)
    mask = torch.ones(len(widths), max(widths) // 4, dtype=torch.bool)
    for i, w in enumerate(widths):
        x[i, :, :, :w] = torch.rand(1, 64, w) - 0.5
        mask[i, : w // 4] = False
    return x, mask


def test_SC_014_10_padding_does_not_change_a_line():
    torch, _, model = _model(num_layers=6)
    model.eval()
    x, mask = _padded_batch(torch)
    junk = x.clone()
    junk[0, :, :, 64:] = 9.0
    with torch.no_grad():
        batch = model(x, mask)
        assert torch.allclose(model(junk, mask)[:16, 0], batch[:16, 0], atol=1e-4)
        for i, w in enumerate((64, 160, 256)):
            alone = model(x[i:i + 1, :, :, :w], torch.zeros(1, w // 4, dtype=torch.bool))
            assert float((alone[:, 0] - batch[: w // 4, i]).abs().max()) < 1e-4


def test_SC_014_10_group_norm_matches_torch_and_sees_valid_pixels_only():
    torch, _, model = _model()
    norm = model.stem.norm
    norms = [type(m).__name__ for m in model.stem.modules() if "Norm" in type(m).__name__]
    assert norms == ["MaskedGroupNorm2d"] * 10  # one, and three in each of the three blocks
    reference = torch.nn.GroupNorm(8, 32)
    x = torch.randn(2, 32, 8, 20) * 3 + 5
    assert torch.allclose(norm(x, torch.ones(2, 1, 1, 20)), reference(x), atol=1e-5)
    valid = torch.ones(2, 1, 1, 20)
    valid[0, ..., 12:] = 0
    junk = x.clone()
    junk[0, ..., 12:] = 1e4
    out = norm(junk, valid)
    assert torch.allclose(out[0, ..., :12], reference(x[:1, ..., :12])[0], atol=1e-5)
    assert not out[0, ..., 12:].any()
    # squares of these values overflow in half precision
    assert torch.allclose(norm((x * 100).half(), torch.ones(2, 1, 1, 20)), reference(x * 100), atol=1e-2)


def test_SC_014_21_int8_export_keeps_convolutions_in_float(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    _, train_htr, model = _model()
    meta = train_htr.export_onnx_and_meta(
        model, tmp_path, cer=0.5, wer=0.5, dataset_name="none", target_height=64,
        architecture=train_htr.V4_MODEL_ARCHITECTURE, version="4.1", granularity="line", quantize=True,
    )
    assert meta["int8_model"] == "reader_int8.onnx"
    ops = {n.op_type for n in onnx.load(str(tmp_path / "reader_int8.onnx")).graph.node}
    assert "MatMulInteger" in ops and "Conv" in ops and "ConvInteger" not in ops


def test_SC_014_10_and_15_exported_model_ignores_padding_and_has_two_inputs(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch, train_htr, model = _model()
    meta = train_htr.export_onnx_and_meta(
        model, tmp_path, cer=0.5, wer=0.5, dataset_name="none", target_height=64,
        architecture=train_htr.V4_MODEL_ARCHITECTURE, version="4.0", granularity="line",
    )
    assert meta == json.loads((tmp_path / "reader.json").read_text(encoding="utf-8"))
    assert meta["spaced_punctuation"] is False
    assert meta["input_height"] == 64
    session = ort.InferenceSession(str(tmp_path / "reader.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["input", "key_padding_mask"]
    assert len(session.get_outputs()) == 1

    from htr_pipeline.reader import run_model

    x, mask = _padded_batch(torch)
    batch = run_model(session, x.numpy(), mask.numpy())
    for i, w in enumerate((64, 160, 256)):
        alone = run_model(session, x[i:i + 1, :, :, :w].numpy())
        assert np.abs(alone[:, 0] - batch[: w // 4, i]).max() < 1e-4
    assert np.allclose(batch.sum(axis=2), 1.0, atol=1e-4)


def test_SC_014_11_training_without_a_mask_is_an_error():
    torch, train_htr, model = _model()
    x, mask = _padded_batch(torch)
    model.train()
    with pytest.raises(ValueError, match="mask"):
        model(x)
    out, aux = train_htr._forward_model(model, x, key_padding_mask=mask, return_aux=True)
    assert out.shape == (64, 3, train_htr.NUM_CLASSES)
    assert [a.shape for a in aux] == [out.shape] * 2


def test_SC_014_11_the_trainer_asks_the_model_whether_it_takes_a_mask():
    torch, train_htr, _ = _model()
    v3_cls, _ = train_htr._get_v3_model_classes()
    v2_cls, _ = train_htr._get_model_classes()
    assert v3_cls.takes_padding_mask and v3_cls.has_aux_output
    assert not getattr(v2_cls, "takes_padding_mask", False)


def test_SC_014_12_auxiliary_output_does_not_change_the_result():
    torch, _, model = _model(num_layers=6)
    assert model.aux_after == (2, 4)
    model.eval()
    x, mask = _padded_batch(torch)
    with torch.no_grad():
        plain = model(x, mask)
        out, aux = model(x, mask, return_aux=True)
        assert len(aux) == 2
        assert torch.equal(plain, out)
        model.condition.weight.mul_(2.0)
        assert not torch.allclose(model(x, mask), plain)  # the feedback is in use


def _fake_records(name, split, n, *, size=1):
    import random

    rows = []
    for i in range(n):
        text = f"Well , line {i} !"
        image = htr_datasets._render_text_line(text, None, random.Random(f"{name}{split}{i}"), 64)
        rows.append({"id": f"{name}_{split}_{i:06d}", "writer_id": f"{name}_{split}_{i:06d}", "writer_id_known": False,
                     "text": text, "dataset": name, "is_word_crop": False, "image": image})
    return rows


def test_SC_014_13_v4_trains_end_to_end_with_its_own_files(tmp_path, monkeypatch, capsys):
    pytest.importorskip("onnx")
    torch, train_htr, _ = _model()
    test_rows = _fake_records("iam", "test", 2)
    monkeypatch.setattr(htr_datasets, "load_iam_hf",
                        lambda *a, **k: (_fake_records("iam", "train", 6), _fake_records("iam", "validation", 12), test_rows))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)
    seen = []
    original = train_htr._make_torch_dataset

    def spy(records, **kwargs):
        seen.append([(r["id"], r["text"]) for r in records])
        return original(records, **kwargs)

    monkeypatch.setattr(train_htr, "_make_torch_dataset", spy)
    train_htr.main([
        "--arch", "masked_conformer_ctc", "--datasets", "iam", "--synthetic-count", "4",
        "--dataset-shares", "iam=0.5,synthetic=0.5", "--steps-per-epoch", "2", "--batch-size", "2", "--epochs", "1",
        "--d-model", "32", "--nhead", "4", "--num-layers", "3", "--dim-feedforward", "64",
        "--output-dir", str(tmp_path), "--num-workers", "0", "--scheduler", "cosine",
    ])
    names = {p.name for p in tmp_path.rglob("*")}
    assert {"best_htr_v4.pt", "last_htr_v4.pt", "reader.onnx", "reader.json"} <= names
    assert not any("v3" in n or "v2" in n for n in names)

    train, val = seen[0], seen[1]
    assert ("iam_train_000000", "Well, line 0!") in train
    half_a = set(json.loads((REPO / "eval" / "iam_validation_split.json").read_text(encoding="utf-8"))["a"])
    assert [i for i, _ in val] == [f"iam_validation_{n:06d}" for n in range(12) if n in half_a]
    assert not any(i.startswith("iam_test") for rows in seen for i, _ in rows)
    assert "test lines not read" in capsys.readouterr().out
    meta = json.loads(next(tmp_path.rglob("reader.json")).read_text(encoding="utf-8"))
    assert (meta["architecture"], meta["input_height"], meta["spaced_punctuation"]) == ("masked_conformer_ctc", 64, False)


@pytest.mark.parametrize("extra", [
    [], ["--datasets", "iam"], ["--datasets", "iam", "--dataset-shares", "iam=1"],
    ["--datasets", "iam", "--dataset-shares", "iam=1", "--steps-per-epoch", "5", "--target-height", "48"],
])
def test_SC_014_13_incomplete_v4_settings_are_refused(extra):
    import train_htr

    with pytest.raises(SystemExit):
        train_htr.parse_args(["--arch", "masked_conformer_ctc", *extra])


def test_SC_014_14_shares_steps_and_order():
    shares = htr_v4.parse_shares("iam=0.5,bentham=0.4,synthetic=0.1")
    names = ["iam"] * 60 + ["bentham"] * 500 + ["synthetic"] * 40
    widths = [100 + (i * 37) % 900 for i in range(len(names))]

    def epochs(first, count):
        sampler = htr_v4.ShareBatchSampler(names, widths, shares, batch_size=16, steps=25, seed=3)
        assert len(sampler) == 25
        out = []
        for e in range(first, first + count):
            sampler.set_epoch(e)
            out.append(list(sampler))
        return out

    runs = epochs(0, 3)
    assert runs == epochs(0, 3)
    assert runs[2] == epochs(2, 1)[0]  # as after a resume
    assert runs[0] != runs[1]
    for batches in runs:
        assert [len(b) for b in batches] == [16] * 25
        seen = collections.Counter(names[i] for b in batches for i in b)
        assert all(abs(seen[n] / 400 - s) <= 0.02 for n, s in shares.items())
    drawn = [i for batches in runs for b in batches for i in b if names[i] == "bentham"]
    assert len(set(drawn)) == len(drawn) == 480  # no repeat before all 500 lines were used


@pytest.mark.parametrize("text", ["iam=0.5", "iam=1.5,rimes=-0.5", "", "iam=0.5,iam=0.5"])
def test_SC_014_14_shares_must_add_up(text):
    with pytest.raises(ValueError):
        htr_v4.parse_shares(text)


def test_SC_014_14_a_dataset_without_lines_or_share_is_an_error():
    with pytest.raises(ValueError, match="no training lines"):
        htr_v4.ShareBatchSampler(["iam"], [10], {"iam": 0.5, "rimes": 0.5}, 2, 2)
    with pytest.raises(ValueError, match="no share"):
        htr_v4.ShareBatchSampler(["iam", "gnhk"], [10, 10], {"iam": 1.0}, 2, 2)


def test_SC_014_14_v4_synthetic_text_is_separate_and_v3_text_unchanged():
    import random

    import train_htr

    n = 1500
    rng = random.Random("texts")
    document = [htr_datasets._sample_document_string(rng) for _ in range(n)]
    assert not set("".join(document)) - set(train_htr.FULL_ASCII_CHARS)
    assert {"$", "/", ":", "%"} <= set("".join(document))

    make = htr_datasets.SyntheticHandwritingDataset
    v4 = [make(size=30, seed=12345, hard_ascii_ratio=1.0, v4_text=True)[i]["text"] for i in range(30)]
    bench = [r["text"] for r in htr_datasets.generate_hard_ascii_benchmark(n=30, seed=12345)]
    v3 = [make(size=30, seed=12345, hard_ascii_ratio=1.0)[i]["text"] for i in range(30)]
    assert v4 != v3
    assert len(set(v4) & set(bench)) <= 1


def test_SC_014_15_the_reader_handles_one_and_two_inputs():
    from htr_pipeline.reader import run_model

    class Session:
        def __init__(self, *names):
            self.names, self.feed = names, None

        def get_inputs(self):
            return [types.SimpleNamespace(name=n) for n in self.names]

        def run(self, _outputs, feed):
            self.feed = feed
            return [np.zeros((4, 1, 96), np.float32)]

    x = np.zeros((2, 1, 64, 32), np.float32)
    old, new = Session("input"), Session("input", "key_padding_mask")
    run_model(old, x)
    assert list(old.feed) == ["input"]
    run_model(new, x)
    assert new.feed["key_padding_mask"].shape == (2, 8)
    assert not new.feed["key_padding_mask"].any()
    mask = np.zeros((2, 8), bool)
    mask[1, 4:] = True
    run_model(new, x, mask)
    assert new.feed["key_padding_mask"] is mask
    with pytest.raises(ValueError, match="padding"):
        run_model(old, x, mask)


def test_SC_014_24_cpu_auto_prefers_int8_with_safe_fallbacks(tmp_path, monkeypatch):
    from htr_pipeline import reader as reader_mod

    fp32 = tmp_path / "reader.onnx"
    int8 = tmp_path / "reader_int8.onnx"
    meta_path = tmp_path / "reader.json"
    fp32.write_bytes(b"fp32-weights")
    int8.write_bytes(b"int8-weights")
    meta_path.write_text(
        json.dumps({"chars": ["a", "b"], "int8_model": "reader_int8.onnx", "architecture": "masked_conformer_ctc"}),
        encoding="utf-8",
    )

    loaded: list[tuple[str, list[str]]] = []

    class FakeSession:
        def __init__(self, path, providers, sess_options=None):
            loaded.append((path, list(providers)))
            self._providers = list(providers)

        def get_providers(self):
            return self._providers

    monkeypatch.setenv("HTR_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("DOCDIGITIZE_READER_PRECISION", raising=False)
    monkeypatch.setattr(reader_mod.ort, "InferenceSession", FakeSession)
    reader_mod._load_bundle_for_providers.cache_clear()

    # CPU + auto -> INT8
    meta_cpu = reader_mod._load_model_meta(use_gpu=False)
    assert Path(loaded[-1][0]) == int8
    assert meta_cpu["loaded_model_file"] == "reader_int8.onnx"
    assert reader_mod.model_sha256(use_gpu=False) == reader_mod.model_sha256(int8)

    # DOCDIGITIZE_READER_PRECISION=fp32 -> FP32
    monkeypatch.setenv("DOCDIGITIZE_READER_PRECISION", "fp32")
    reader_mod._load_bundle_for_providers.cache_clear()
    meta_fp32 = reader_mod._load_model_meta(use_gpu=False)
    assert Path(loaded[-1][0]) == fp32
    assert meta_fp32["loaded_model_file"] == "reader.onnx"
    assert reader_mod.model_sha256(use_gpu=False) == reader_mod.model_sha256(fp32)

    # Invalid precision falls back to auto (INT8 on CPU)
    monkeypatch.setenv("DOCDIGITIZE_READER_PRECISION", "bf16")
    reader_mod._load_bundle_for_providers.cache_clear()
    assert reader_mod._load_model_meta(use_gpu=False)["loaded_model_file"] == "reader_int8.onnx"

    # GPU + auto -> FP32; GPU + int8 -> INT8
    monkeypatch.setenv("DOCDIGITIZE_READER_PRECISION", "auto")
    reader_mod._load_bundle_for_providers.cache_clear()
    _, meta_gpu_auto = reader_mod._load_bundle_for_providers(("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert meta_gpu_auto["loaded_model_file"] == "reader.onnx"
    monkeypatch.setenv("DOCDIGITIZE_READER_PRECISION", "int8")
    _, meta_gpu_int8 = reader_mod._load_bundle_for_providers(("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert meta_gpu_int8["loaded_model_file"] == "reader_int8.onnx"

    # Missing int8 file falls back to FP32
    int8.unlink()
    monkeypatch.setenv("DOCDIGITIZE_READER_PRECISION", "auto")
    reader_mod._load_bundle_for_providers.cache_clear()
    assert reader_mod._load_model_meta(use_gpu=False)["loaded_model_file"] == "reader.onnx"

    # Path traversal in int8_model is ignored
    escape = tmp_path.parent / "evil_int8.onnx"
    escape.write_bytes(b"evil")
    try:
        meta_path.write_text(
            json.dumps({"chars": ["a", "b"], "int8_model": "../evil_int8.onnx"}),
            encoding="utf-8",
        )
        reader_mod._load_bundle_for_providers.cache_clear()
        assert reader_mod._load_model_meta(use_gpu=False)["loaded_model_file"] == "reader.onnx"
    finally:
        escape.unlink(missing_ok=True)
        reader_mod._load_bundle_for_providers.cache_clear()


def test_SC_014_24_crnn_engine_reports_loaded_int8_model(tmp_path, monkeypatch):
    from docdigitize.engines.crnn import CRNNEngine
    from htr_pipeline import reader as reader_mod

    (tmp_path / "reader.onnx").write_bytes(b"fp32-weights")
    int8 = tmp_path / "reader_int8.onnx"
    int8.write_bytes(b"int8-weights")
    (tmp_path / "reader.json").write_text(
        json.dumps({"chars": ["a", "b", " "], "int8_model": "reader_int8.onnx",
                    "architecture": "masked_conformer_ctc", "version": "4.1", "granularity": "line"}),
        encoding="utf-8",
    )

    class FakeSession:
        def __init__(self, path, providers, sess_options=None):
            self._path = path
            self._providers = list(providers)

        def get_providers(self):
            return self._providers

    monkeypatch.setenv("HTR_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("DOCDIGITIZE_READER_PRECISION", raising=False)
    monkeypatch.setattr(reader_mod.ort, "InferenceSession", FakeSession)
    reader_mod._load_bundle_for_providers.cache_clear()
    try:
        engine = CRNNEngine(use_gpu=False)
        engine._load()
        assert engine.model.startswith("reader_int8.onnx (")
        assert engine.vocab_summary()["model_file"] == "reader_int8.onnx"
        assert engine.model_hash == reader_mod.model_sha256(int8)
    finally:
        reader_mod._load_bundle_for_providers.cache_clear()


def test_SC_014_24_score_reader_uses_sibling_int8_by_default_and_respects_precision(tmp_path, monkeypatch):
    eval_dir = str(REPO / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    import onnxruntime as ort
    import score_reader

    model_dir = tmp_path / "model_a"
    other_dir = tmp_path / "model_b"
    model_dir.mkdir()
    other_dir.mkdir()
    fp32 = model_dir / "reader.onnx"
    int8 = model_dir / "reader_int8.onnx"
    fp32.write_bytes(b"fp32-a")
    int8.write_bytes(b"int8-a")
    (model_dir / "reader.json").write_text(
        json.dumps({"chars": ["a", "b", " "], "int8_model": "reader_int8.onnx", "version": "4.1"}),
        encoding="utf-8",
    )
    other_int8 = other_dir / "reader_int8.onnx"
    other_int8.write_bytes(b"int8-b")

    loaded: list[str] = []

    class FakeSession:
        def __init__(self, path, providers):
            loaded.append(path)

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setenv("HTR_MODELS_DIR", str(other_dir))
    monkeypatch.delenv("DOCDIGITIZE_READER_PRECISION", raising=False)

    # Default / auto picks sibling reader_int8.onnx
    assert score_reader.Reader(model_dir).path == int8
    assert Path(loaded[-1]) == int8

    # Explicit precision="fp32" and env DOCDIGITIZE_READER_PRECISION=fp32 pick reader.onnx
    assert score_reader.Reader(model_dir, precision="fp32").path == fp32
    monkeypatch.setenv("DOCDIGITIZE_READER_PRECISION", "fp32")
    assert score_reader.Reader(model_dir).path == fp32
    # Explicit precision overrides env var
    assert score_reader.Reader(model_dir, precision="int8").path == int8

    # Missing sibling reader_int8.onnx falls back to reader.onnx even when HTR_MODELS_DIR has one
    int8.unlink()
    monkeypatch.delenv("DOCDIGITIZE_READER_PRECISION", raising=False)
    assert score_reader.Reader(model_dir).path == fp32
    assert score_reader.Reader(model_dir, precision="int8").path == fp32
