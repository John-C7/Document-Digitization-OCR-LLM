"""Spec 028: distillation. Small random models and rendered text only."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "HTRPipeline")]

import htr_datasets  # noqa: E402

torch = pytest.importorskip("torch")

import distill_ctc  # noqa: E402
import train_htr  # noqa: E402

SMALL = {"d_model": 32, "nhead": 4, "num_layers": 3, "dim_feedforward": 64, "dropout": 0.0, "drop_path": 0.0}


def _model(seed=0, **extra):
    torch.manual_seed(seed)
    cls, _ = train_htr._get_v4_model_classes()
    return cls(num_classes=train_htr.NUM_CLASSES, **{**SMALL, **extra})


def test_SC_028_01_identical_outputs_cost_nothing():
    logits = torch.randn(10, 2, 7)
    valid = torch.ones(2, 10, dtype=torch.bool)
    assert float(distill_ctc.frame_kd_loss(logits, logits.clone(), valid)) == pytest.approx(0.0, abs=1e-6)
    other = torch.randn(10, 2, 7)
    assert float(distill_ctc.frame_kd_loss(other, logits, valid)) > 0.01
    # T^2 * KL(teacher || student), averaged over valid frames
    s, t = (other / 2).log_softmax(-1), (logits / 2).log_softmax(-1)
    want = 4 * (t.exp() * (t - s)).sum(-1).mean()
    assert float(distill_ctc.frame_kd_loss(other, logits, valid, temperature=2.0)) == pytest.approx(float(want), rel=1e-5)


def test_SC_028_02_padding_is_ignored():
    student, teacher = torch.randn(10, 2, 7), torch.randn(10, 2, 7)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, 6:] = False
    junk_s, junk_t = student.clone(), teacher.clone()
    junk_s[6:, 1], junk_t[6:, 1] = 50.0, -torch.arange(7.0) * 9
    assert torch.allclose(distill_ctc.frame_kd_loss(junk_s, junk_t, valid), distill_ctc.frame_kd_loss(student, teacher, valid))
    junk_s.requires_grad_(True)
    distill_ctc.frame_kd_loss(junk_s, junk_t, valid).backward()
    assert not junk_s.grad[6:, 1].any() and junk_s.grad[:6, 1].any()
    assert float(distill_ctc.frame_kd_loss(student, teacher, torch.zeros_like(valid))) == 0.0


def test_SC_028_03_the_teacher_gets_no_gradient():
    teacher_logits = torch.randn(10, 1, 7, requires_grad=True)
    student = torch.randn(10, 1, 7, requires_grad=True)
    distill_ctc.frame_kd_loss(student, teacher_logits, torch.ones(1, 10, dtype=torch.bool)).backward()
    assert teacher_logits.grad is None and student.grad is not None


def _teacher_file(path, model, **extra):
    torch.save({"arch": train_htr.V4_MODEL_ARCHITECTURE, "target_height": 64, "ema_state_dict": model.state_dict(),
                "model_state_dict": model.state_dict(), **extra}, path)
    return path


def test_SC_028_04_another_stride_or_alphabet_is_refused(tmp_path):
    with pytest.raises(ValueError, match="shape"):
        distill_ctc.frame_kd_loss(torch.randn(10, 1, 7), torch.randn(5, 1, 7), torch.ones(1, 10, dtype=torch.bool))
    with pytest.raises(ValueError, match="shape"):
        distill_ctc.frame_kd_loss(torch.randn(10, 1, 7), torch.randn(10, 1, 8), torch.ones(1, 10, dtype=torch.bool))

    teacher = _model()
    good = _teacher_file(tmp_path / "good.pt", teacher)
    loaded = distill_ctc.load_teacher(good, train_htr, nhead=4, device="cpu")
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in teacher.state_dict().items())

    fewer = _model()
    fewer.head = torch.nn.Linear(32, 30)
    fewer.condition = torch.nn.Linear(30, 32)
    bad = {
        "alphabet": _teacher_file(tmp_path / "a.pt", fewer),
        "v4": _teacher_file(tmp_path / "b.pt", teacher, arch=train_htr.V3_MODEL_ARCHITECTURE),
        "height": _teacher_file(tmp_path / "c.pt", teacher, target_height=48),
        "stride": _teacher_file(tmp_path / "d.pt", teacher, stride=8),
        "chars": _teacher_file(tmp_path / "e.pt", teacher, chars=list(reversed(train_htr.FULL_ASCII_CHARS))),
    }
    for message, path in bad.items():
        with pytest.raises(ValueError, match=message):
            distill_ctc.load_teacher(path, train_htr, nhead=4, device="cpu")


@pytest.mark.parametrize("extra", [
    {"stem": "slim", "stem_channels": (16, 48, 80, 128), "mid_stride": 2}, {"stem": "convnext"}, {"self_condition": False},
])
def test_SC_028_04_a_teacher_is_rebuilt_from_its_checkpoint(tmp_path, extra):
    teacher = _model(**extra).eval()
    path = _teacher_file(tmp_path / "t.pt", teacher, **({"variant": teacher.variant} if teacher.variant else {}))
    loaded = distill_ctc.load_teacher(path, train_htr, nhead=4, device="cpu")
    x = torch.rand(1, 1, 64, 164) - 0.5
    with torch.no_grad():
        assert torch.allclose(loaded(x), teacher(x))


def test_SC_028_05_a_tiny_student_moves_closer_to_its_teacher():
    teacher, student = _model(seed=1).eval(), _model(seed=2)
    student.train()
    student.spec_aug.p = 0.0
    x = torch.rand(4, 1, 64, 96) - 0.5
    mask = torch.zeros(4, 24, dtype=torch.bool)
    with torch.no_grad():
        target = teacher(x, mask) * 4  # a sharper teacher, so there is something to learn
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        loss = distill_ctc.frame_kd_loss(student(x, mask), target, ~mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.5 * losses[0]


def test_SC_028_06_the_trainer_distils_with_a_teacher(tmp_path, monkeypatch, capsys):
    pytest.importorskip("onnx")

    def records(split, count):
        return [{"id": f"iam_{split}_{i:06d}", "writer_id": str(i), "writer_id_known": False, "text": f"line {i}",
                 "dataset": "iam", "is_word_crop": False,
                 "image": htr_datasets._render_text_line(f"line {i}", None, random.Random(i), 64)}
                for i in range(count)]

    monkeypatch.setattr(htr_datasets, "load_iam_hf", lambda *a, **k: (records("train", 4), records("validation", 12), []))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)
    teacher = _model(seed=3)
    path = _teacher_file(tmp_path / "teacher.pt", teacher)
    before = path.read_bytes()
    used = []
    original = distill_ctc.load_teacher
    monkeypatch.setattr(distill_ctc, "load_teacher", lambda *a, **k: used.append(original(*a, **k)) or used[-1])
    out = tmp_path / "student"
    train_htr.main([
        "--arch", "masked_conformer_ctc", "--datasets", "iam", "--dataset-shares", "iam=1", "--steps-per-epoch", "2",
        "--batch-size", "2", "--epochs", "1", "--d-model", "32", "--nhead", "4", "--num-layers", "3",
        "--dim-feedforward", "64", "--output-dir", str(out), "--num-workers", "0", "--scheduler", "cosine",
        "--mid-stride", "2", "--teacher-checkpoint", str(path), "--teacher-nhead", "4", "--kd-coef", "0.5",
    ])
    assert "Teacher on validation" in capsys.readouterr().out
    assert json.loads((out / "history.json").read_text(encoding="utf-8"))[0]["kd_loss"] > 0
    ckpt = train_htr._torch_load_checkpoint(out / "last_htr_v4.pt", "cpu")
    assert ckpt["distill"]["kd_coef"] == 0.5 and len(ckpt["distill"]["teacher_sha256"]) == 64
    assert path.read_bytes() == before
    assert all(p.grad is None for p in used[0].parameters())
    assert all(torch.equal(used[0].state_dict()[k], v) for k, v in teacher.state_dict().items())


def test_SC_028_06_teacher_options_are_checked():
    base = ["--datasets", "iam", "--dataset-shares", "iam=1", "--steps-per-epoch", "1"]
    v4 = ["--arch", "masked_conformer_ctc", *base]
    assert train_htr.parse_args(v4).teacher_checkpoint is None
    assert train_htr.parse_args([*v4, "--teacher-checkpoint", "t.pt"]).kd_coef == 1.0
    for argv in ([*v4, "--kd-coef", "1"], ["--teacher-checkpoint", "t.pt"],
                 [*v4, "--teacher-checkpoint", "t.pt", "--kd-coef", "-1"]):
        with pytest.raises(SystemExit):
            train_htr.parse_args(argv)
