"""Spec 022: line-mode export. Small random models only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "HTRPipeline")]

import htr_v4  # noqa: E402

SMALL = {"d_model": 32, "nhead": 4, "num_layers": 3, "dim_feedforward": 64, "dropout": 0.1, "drop_path": 0.1}


def _model():
    torch = pytest.importorskip("torch")
    import train_htr

    torch.manual_seed(0)
    cls, _ = train_htr._get_v4_model_classes()
    model = cls(num_classes=train_htr.NUM_CLASSES, **SMALL)
    with torch.no_grad():  # a fresh norm has weight 1 and bias 0, which would hide a dropped parameter
        for m in model.modules():
            if type(m).__name__ == "MaskedGroupNorm2d":
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
    return torch, train_htr, model.eval()


def _export(train_htr, model, folder, **extra):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    return train_htr.export_onnx_and_meta(
        model, folder, cer=0.5, wer=0.5, dataset_name="none", target_height=64,
        architecture=train_htr.V4_MODEL_ARCHITECTURE, version="4.1", granularity="line", **extra,
    )


def _session(path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def test_SC_022_01_line_mode_matches_the_masked_model():
    torch, _, model = _model()
    line = htr_v4.to_line_mode(model)
    masked = [m for m in model.modules() if type(m).__name__ == "MaskedGroupNorm2d"]
    native = [m for m in line.modules() if isinstance(m, torch.nn.GroupNorm)]
    assert len(native) == len(masked) == 10
    assert not any(type(m).__name__ == "MaskedGroupNorm2d" for m in line.modules())
    for old, new in zip(masked, native, strict=True):
        assert (new.num_groups, new.eps) == (old.groups, old.eps)
        assert torch.equal(new.weight, old.weight.flatten()) and torch.equal(new.bias, old.bias.flatten())
    seen = []
    for block in line.blocks:
        block.attn.register_forward_pre_hook(
            lambda _m, _a, kwargs: seen.append(kwargs.get("key_padding_mask")), with_kwargs=True)
    for width in (64, 160, 512):
        x = torch.rand(1, 1, 64, width) - 0.5
        with torch.no_grad():
            assert float((line(x) - model(x)).abs().max()) < 1e-5
    assert seen and all(mask is None for mask in seen)


def test_SC_022_02_the_source_model_is_unchanged():
    torch, _, model = _model()
    model.train()
    names = [type(m).__name__ for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    line = htr_v4.to_line_mode(model)
    assert model.training and line.training
    assert [type(m).__name__ for m in model.modules()] == names
    assert model.state_dict().keys() == state.keys()
    assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items())
    assert not {id(p) for p in model.parameters()} & {id(p) for p in line.parameters()}


def test_SC_022_03_single_line_reader_refuses_batches_and_padding(tmp_path):
    torch, train_htr, model = _model()
    meta = _export(train_htr, model, tmp_path, quantize=True, line_mode=True)
    assert meta["input_mode"] == "single_line"
    assert json.loads((tmp_path / "reader.json").read_text(encoding="utf-8")) == meta

    from htr_pipeline.reader import is_single_line, run_model

    x = np.random.default_rng(0).random((2, 1, 64, 160), dtype=np.float32) - 0.5
    for name in ("reader.onnx", "reader_int8.onnx"):
        session = _session(tmp_path / name)
        assert is_single_line(session)
        assert run_model(session, x[:1]).shape[:2] == (40, 1)
        assert run_model(session, x[:1], np.zeros((1, 40), dtype=bool)).shape[:2] == (40, 1)
        with pytest.raises(ValueError, match="one line"):
            run_model(session, x)
        padded = np.zeros((1, 40), dtype=bool)
        padded[0, 30:] = True
        with pytest.raises(ValueError, match="padding"):
            run_model(session, x[:1], padded)
    with torch.no_grad():
        want = torch.softmax(model(torch.from_numpy(x[:1])), dim=-1).numpy()
    assert np.abs(run_model(_session(tmp_path / "reader.onnx"), x[:1]) - want).max() < 1e-4


def test_SC_022_03_the_engine_reads_a_single_line_model_one_line_at_a_time(monkeypatch):
    from docdigitize.engines.base import Line, Prepared
    from docdigitize.engines.crnn import CRNNEngine

    class Session:
        def __init__(self, mode):
            self.mode, self.batches = mode, []

        def get_modelmeta(self):
            return type("M", (), {"custom_metadata_map": {"input_mode": self.mode} if self.mode else {}})

        def get_inputs(self):
            return [type("I", (), {"name": "input"})]

        def run(self, _outputs, feed):
            b, w = feed["input"].shape[0], feed["input"].shape[3]
            self.batches.append(b)
            return [np.full((w // 4, b, 96), 1 / 96, dtype=np.float32)]

    page = np.full((200, 300), 255, dtype=np.uint8)
    prep = Prepared(original=page, color=page, gray=page, normalized=page, enhanced=page, binary=page)
    lines = [Line(id=y, box=(10, y, 200, 40), quad=[]) for y in (10, 60, 110)]
    for mode, want in (("single_line", [1, 1, 1]), (None, [3])):
        engine = CRNNEngine()
        session = Session(mode)
        engine._session, engine._chars = session, ["a"] * 95
        engine._transform = lambda img, target_height=64: np.zeros((64, 128))
        engine._read_word = engine._default_read
        monkeypatch.setattr(engine, "_resolve_line_workers", lambda n: 1)
        monkeypatch.setattr(engine, "_decode_line_probs", lambda p, box: ("x", 1.0, [], [], None, None))
        assert len(engine._read_lines_batched(prep, lines)) == 3
        assert session.batches == want


def test_SC_022_04_masked_and_old_readers_behave_as_before(tmp_path):
    _, train_htr, model = _model()
    meta = _export(train_htr, model, tmp_path)
    assert meta["input_mode"] == "masked_batch"

    from htr_pipeline.reader import is_single_line, run_model

    session = _session(tmp_path / "reader.onnx")
    assert [i.name for i in session.get_inputs()] == ["input", "key_padding_mask"]
    assert not is_single_line(session)
    mask = np.zeros((2, 40), dtype=bool)
    mask[1, 30:] = True
    assert run_model(session, np.zeros((2, 1, 64, 160), dtype=np.float32), mask).shape[:2] == (40, 2)
    assert not is_single_line(object())  # a session without model metadata, as old callers and fakes have

    v3_cls, _ = train_htr._get_v3_model_classes()
    v3 = train_htr.export_onnx_and_meta(
        v3_cls(num_classes=train_htr.NUM_CLASSES, **SMALL), tmp_path / "v3", cer=1, wer=1, dataset_name="none",
        target_height=64, architecture=train_htr.V3_MODEL_ARCHITECTURE, version="3.0",
    )
    assert "input_mode" not in v3


def test_SC_022_03_line_mode_is_a_v4_option():
    pytest.importorskip("torch")
    import train_htr

    args = train_htr.parse_args(["--arch", train_htr.V4_MODEL_ARCHITECTURE, "--export-line-mode",
                                 "--export-only", "--resume", "x.pt"])
    assert args.export_line_mode
    with pytest.raises(SystemExit):
        train_htr.parse_args(["--export-line-mode"])
