"""Spec 025: fast encoder variants. Small random models and rendered text only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "HTRPipeline"), str(REPO / "eval")]

import htr_datasets  # noqa: E402
import htr_v4  # noqa: E402

SMALL = {"d_model": 32, "nhead": 4, "num_layers": 6, "dim_feedforward": 64, "dropout": 0.0, "drop_path": 0.0}
NARROW = (16, 48, 80, 128)
VARIANTS = {
    "slim": {"stem": "slim"},
    "narrow": {"stem_channels": NARROW},
    "mid2": {"mid_stride": 2},
    "fast": {"stem": "slim", "stem_channels": NARROW, "mid_stride": 2},
}


def _model(**extra):
    torch = pytest.importorskip("torch")
    import train_htr

    torch.manual_seed(0)
    cls, _ = train_htr._get_v4_model_classes()
    return torch, train_htr, cls(num_classes=train_htr.NUM_CLASSES, **{**SMALL, **extra})


def _warm(torch, model):
    """A few training passes, so batch-norm running statistics are not the initial 0 and 1."""
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.rand(2, 1, 64, 128) - 0.3, torch.zeros(2, 32, dtype=torch.bool))
    return model.eval()


def _padded_batch(torch, widths=(68, 164, 256), fill=0.5):
    x = torch.full((len(widths), 1, 64, max(widths)), fill)
    mask = torch.ones(len(widths), max(widths) // 4, dtype=torch.bool)
    for i, w in enumerate(widths):
        x[i, :, :, :w] = torch.rand(1, 64, w) - 0.5
        mask[i, : w // 4] = False
    return x, mask


@pytest.mark.parametrize("name", VARIANTS)
def test_SC_025_01_output_length_is_unchanged_for_odd_and_even_widths(name):
    torch, train_htr, model = _model(**VARIANTS[name])
    model.eval()
    with torch.no_grad():
        for steps in (17, 18, 41):
            out, aux = model(torch.rand(1, 1, 64, steps * 4) - 0.5, return_aux=True)
            assert out.shape == (steps, 1, train_htr.NUM_CLASSES)
            assert aux and all(a.shape == out.shape for a in aux)


@pytest.mark.parametrize("name", VARIANTS)
def test_SC_025_02_padding_does_not_change_a_line(name):
    torch, _, model = _model(**VARIANTS[name])
    _warm(torch, model)
    x, mask = _padded_batch(torch)
    junk = x.clone()
    junk[0, :, :, 68:] = 9.0
    with torch.no_grad():
        batch = model(x, mask)
        assert torch.allclose(model(junk, mask)[:17, 0], batch[:17, 0], atol=1e-4)
        for i, w in enumerate((68, 164, 256)):
            alone = model(x[i:i + 1, :, :, :w], torch.zeros(1, w // 4, dtype=torch.bool))
            assert float((alone[:, 0] - batch[: w // 4, i]).abs().max()) < 1e-4


def test_SC_025_02_slim_training_statistics_ignore_padding():
    torch, _, model = _model(stem="slim")
    x, mask = _padded_batch(torch)
    wide = torch.full((3, 1, 64, 384), 7.0)
    wide[..., :256] = x
    for i, w in enumerate((68, 164, 256)):
        wide[i, :, :, w:] = 7.0
    wide_mask = torch.ones(3, 96, dtype=torch.bool)
    wide_mask[:, :64] = mask
    a, b = model.train(), _model(stem="slim")[2].train()
    b.spec_aug.p = a.spec_aug.p = 0.0
    with torch.no_grad():
        out_a, out_b = a(x, mask), b(wide, wide_mask)
    for i, w in enumerate((68, 164, 256)):
        assert float((out_a[: w // 4, i] - out_b[: w // 4, i]).abs().max()) < 1e-4
    stats = [(k, v) for k, v in a.state_dict().items() if "running" in k]
    assert stats and any(float(v.abs().max()) > 0 for k, v in stats if "mean" in k)
    for key, value in stats:
        assert torch.allclose(value, b.state_dict()[key], atol=1e-5), key


def test_SC_025_03_folded_norms_give_the_same_output():
    torch, _, model = _model(stem="slim", stem_channels=NARROW)
    _warm(torch, model)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    fused = htr_v4.fuse_for_export(model)
    assert not any("BatchNorm" in type(m).__name__ for m in fused.modules())
    assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items())
    assert model.state_dict().keys() == state.keys()
    x, mask = _padded_batch(torch)
    with torch.no_grad():
        want, got = model(x, mask), fused(x, mask)
        for i, w in enumerate((68, 164, 256)):
            assert float((got[: w // 4, i] - want[: w // 4, i]).abs().max()) < 1e-5
        line = x[2:3]
        assert float((htr_v4.to_line_mode(fused)(line) - htr_v4.to_line_mode(model)(line)).abs().max()) < 1e-5


def test_SC_025_04_the_default_model_is_unchanged():
    torch, _, model = _model()
    assert model.variant == {}
    _, _, explicit = _model(stem="resnet", stem_channels=(32, 64, 96, 128), mid_stride=1)
    assert explicit.variant == {}
    state = model.state_dict()
    assert state["stem.conv.weight"].shape == (32, 1, 3, 3) and state["proj.0.weight"].shape == (32, 512)
    assert not any("running" in k for k in state)
    assert all(torch.equal(explicit.state_dict()[k], v) for k, v in state.items())
    # mid-stride adds no weights, so a full-rate checkpoint can start it
    _, _, mid = _model(mid_stride=2)
    mid.load_state_dict(state)
    assert mid.variant == {"mid_stride": 2}


def _run(train_htr, monkeypatch, folder, *extra):
    def records(name, split, count):
        import random

        return [{"id": f"{name}_{split}_{i:06d}", "writer_id": str(i), "writer_id_known": False, "text": f"line {i}",
                 "dataset": name, "is_word_crop": False,
                 "image": htr_datasets._render_text_line(f"line {i}", None, random.Random(i), 64)}
                for i in range(count)]

    monkeypatch.setattr(htr_datasets, "load_iam_hf",
                        lambda *a, **k: (records("iam", "train", 4), records("iam", "validation", 12), []))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)
    train_htr.main([
        "--arch", "masked_conformer_ctc", "--datasets", "iam", "--dataset-shares", "iam=1",
        "--steps-per-epoch", "2", "--batch-size", "2", "--epochs", "1", "--d-model", "32", "--nhead", "4",
        "--num-layers", "3", "--dim-feedforward", "64", "--output-dir", str(folder), "--num-workers", "0",
        "--scheduler", "cosine", *extra,
    ])


def test_SC_025_05_the_variant_is_recorded_and_exported(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    import train_htr

    flags = ["--stem", "slim", "--stem-channels", "16,48,80,128", "--mid-stride", "2"]
    want = {"stem": "slim", "stem_channels": [16, 48, 80, 128], "mid_stride": 2}
    _run(train_htr, monkeypatch, tmp_path, *flags)
    ckpt = train_htr._torch_load_checkpoint(tmp_path / "best_htr_v4.pt", "cpu")
    assert ckpt["variant"] == want
    assert json.loads((tmp_path / "reader.json").read_text(encoding="utf-8"))["variant"] == want

    _, _, model = _model(num_layers=3, **VARIANTS["fast"])
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    session = ort.InferenceSession(str(tmp_path / "reader.onnx"), providers=["CPUExecutionProvider"])
    for steps in (41, 42):
        x = np.random.default_rng(0).random((2, 1, 64, steps * 4), dtype=np.float32) - 0.5
        mask = np.zeros((2, steps), dtype=bool)
        mask[1, 25:] = True
        got = session.run(None, {"input": x, "key_padding_mask": mask})[0]
        with torch.no_grad():
            ref = torch.softmax(model(torch.from_numpy(x), torch.from_numpy(mask)), dim=-1).numpy()
        assert np.abs(got[:, 0] - ref[:, 0]).max() < 1e-4 and np.abs(got[:25, 1] - ref[:25, 1]).max() < 1e-4


def test_SC_025_04_checkpoints_without_and_with_another_variant(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("torch")
    import train_htr

    plain, mid = tmp_path / "plain", tmp_path / "mid"
    _run(train_htr, monkeypatch, plain)
    ckpt = train_htr._torch_load_checkpoint(plain / "last_htr_v4.pt", "cpu")
    assert "variant" not in ckpt
    assert "variant" not in json.loads((plain / "reader.json").read_text(encoding="utf-8"))
    _run(train_htr, monkeypatch, plain, "--resume", str(plain / "last_htr_v4.pt"), "--epochs", "2")
    _run(train_htr, monkeypatch, mid, "--mid-stride", "2", "--init-weights", str(plain / "best_htr_v4.pt"))
    # same weight names: only the recorded variant tells these apart
    for folder, flags in ((plain, ["--mid-stride", "2"]), (mid, [])):
        for mode in (["--export-only"], []):
            with pytest.raises(ValueError, match="variant"):
                _run(train_htr, monkeypatch, tmp_path / "x", "--resume", str(folder / "last_htr_v4.pt"), *flags, *mode)


@pytest.mark.parametrize("extra", [
    ["--stem", "slim"], ["--stem-channels", "16,48,80,128"], ["--mid-stride", "2"],
])
def test_SC_025_06_variants_are_v4_options(extra):
    import train_htr

    with pytest.raises(SystemExit):
        train_htr.parse_args(["--arch", "conformer_ctc", *extra])


@pytest.mark.parametrize("extra", [
    ["--stem-channels", "16,48,80"], ["--stem-channels", "a,b,c,d"], ["--stem-channels", "0,48,80,128"],
    ["--stem", "convnext", "--stem-channels", "16,48,80,128"], ["--mid-stride", "2", "--num-layers", "2"],
    ["--mid-stride", "3"],
])
def test_SC_025_06_settings_that_cannot_be_built_are_refused(extra):
    import train_htr

    base = ["--arch", "masked_conformer_ctc", "--datasets", "iam", "--dataset-shares", "iam=1", "--steps-per-epoch", "1"]
    with pytest.raises(SystemExit):
        train_htr.parse_args([*base, *extra])
    assert train_htr.parse_args(base).stem_channels is None


def test_SC_025_07_the_gate_covers_every_variant():
    torch = pytest.importorskip("torch")
    import learning_gate

    assert set(learning_gate.MODELS) == {"v3", "v4", "control", "slim", "narrow", "slim-narrow", "mid2", "fast"}
    small = {"d_model": 32, "nhead": 4, "num_layers": 3, "dim_feedforward": 64, "dropout": 0.0, "drop_path": 0.0}
    got = {name: learning_gate.build(name, small).variant for name in learning_gate.MODELS if name not in ("v3", "control")}
    assert got["v4"] == {} and got["mid2"] == {"mid_stride": 2} and got["slim"] == {"stem": "slim"}
    assert got["fast"] == {"stem": "slim", "stem_channels": list(NARROW), "mid_stride": 2}
    v3, good, bad = {1: 2.29}, {1: 2.07}, {1: 2.85}
    assert learning_gate.verdict({"v3": v3, "v4": good, "control": bad, "slim": good}) == "pass"
    assert learning_gate.verdict({"v3": v3, "v4": good, "control": bad, "slim": bad}) == "fail"
    assert torch is not None


def test_SC_025_05_a_variant_exports_in_line_mode(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch, train_htr, model = _model(**VARIANTS["fast"])
    _warm(torch, model)
    train_htr.export_onnx_and_meta(model, tmp_path, cer=0.5, wer=0.5, dataset_name="iam", target_height=64,
                                   architecture=train_htr.V4_MODEL_ARCHITECTURE, version="4.1", line_mode=True)
    session = ort.InferenceSession(str(tmp_path / "reader.onnx"), providers=["CPUExecutionProvider"])
    for steps in (41, 42, 77):
        x = np.random.default_rng(0).random((1, 1, 64, steps * 4), dtype=np.float32) - 0.5
        got = session.run(None, {"input": x, "key_padding_mask": np.zeros((1, steps), dtype=bool)})[0]
        with torch.no_grad():
            ref = torch.softmax(htr_v4.to_line_mode(model)(torch.from_numpy(x)), dim=-1).numpy()
        assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-4
