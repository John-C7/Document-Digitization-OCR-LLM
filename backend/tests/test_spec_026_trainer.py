"""Spec 026, trainer hook. Small random models and rendered text only."""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "HTRPipeline")]

import htr_datasets  # noqa: E402

torch = pytest.importorskip("torch")

import rl_ctc  # noqa: E402
import train_htr  # noqa: E402

BASE = ["--arch", "masked_conformer_ctc", "--datasets", "iam", "--dataset-shares", "iam=1", "--steps-per-epoch", "2",
        "--batch-size", "2", "--d-model", "32", "--nhead", "4", "--num-layers", "3", "--dim-feedforward", "64",
        "--num-workers", "0", "--scheduler", "cosine", "--seed", "7"]


def _records(split, count):
    return [{"id": f"iam_{split}_{i:06d}", "writer_id": str(i), "writer_id_known": False, "text": f"line {i}",
             "dataset": "iam", "is_word_crop": False,
             "image": htr_datasets._render_text_line(f"line {i}", None, random.Random(i), 64)}
            for i in range(count)]


@pytest.fixture
def data(monkeypatch):
    pytest.importorskip("onnx")
    monkeypatch.setattr(htr_datasets, "load_iam_hf", lambda *a, **k: (_records("train", 4), _records("validation", 12), []))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)


@pytest.fixture(scope="module")
def start(tmp_path_factory):
    torch.manual_seed(3)
    cls, _ = train_htr._get_v4_model_classes()
    model = cls(num_classes=train_htr.NUM_CLASSES, d_model=32, nhead=4, num_layers=3, dim_feedforward=64)
    path = tmp_path_factory.mktemp("start") / "start.pt"
    torch.save({"model_state_dict": model.state_dict()}, path)
    return path


def _run(out, *extra, epochs=1):
    return train_htr.main([*BASE, "--epochs", str(epochs), "--output-dir", str(out), *map(str, extra)])


def _last(out):
    return train_htr._torch_load_checkpoint(Path(out) / "last_htr_v4.pt", "cpu")


def test_SC_026_12_post_train_options_are_checked(tmp_path, data):
    ok = train_htr.parse_args([*BASE, "--post-train", "mwer", "--init-weights", "w.pt"])
    assert (ok.ctc_coef, ok.kl_coef, ok.nbest) == (0.2, 0.05, 8)
    plain = train_htr.parse_args(BASE)
    assert plain.post_train is None and plain.ctc_coef is None
    on = [*BASE, "--post-train", "mwer", "--init-weights", "w.pt"]
    for argv in ([*BASE, "--ctc-coef", "0.1"], [*BASE, "--kl-coef", "0.1"], [*BASE, "--nbest", "4"],
                 [*BASE, "--min-differing-share", "0.1", "--min-differing-after", "5"],
                 [*BASE, "--post-train", "mwer"], [*on, "--nbest", "1"], [*on, "--kl-coef", "-1"],
                 [*on, "--teacher-checkpoint", "t.pt"], [*on, "--export-only", "--resume", "w.pt"],
                 [*on, "--min-differing-share", "0.1"], [*on, "--min-differing-after", "5"],
                 ["--post-train", "mwer", "--init-weights", "w.pt"]):
        with pytest.raises(SystemExit):
            train_htr.parse_args(argv)
    for flag in ("--init-weights", "--resume"):
        with pytest.raises(FileNotFoundError):
            _run(tmp_path / "o", "--post-train", "mwer", flag, tmp_path / "missing.pt")


def test_SC_026_13_post_training_starts_from_the_given_weights(tmp_path, data, start, monkeypatch, capsys):
    seen = []
    original = rl_ctc.PostTrainer.loss

    def spy(self, model, images, lengths, mask, texts):
        seen.append((self, model.training, [m.training for m in model.modules() if type(m).__name__ == "Dropout"]))
        return original(self, model, images, lengths, mask, texts)

    monkeypatch.setattr(rl_ctc.PostTrainer, "loss", spy)
    monkeypatch.setattr(train_htr, "_import_rl_ctc", lambda: rl_ctc)
    monkeypatch.setattr(train_htr, "_ctc_batch_loss", lambda *a, **k: pytest.fail("the CTC loss was used"))
    _run(tmp_path / "post", "--post-train", "mwer", "--init-weights", start, "--nbest", "4", "--kl-coef", "0.1")
    assert len(seen) == 2 and all(training and not any(dropout) for _, training, dropout in seen)
    ckpt = _last(tmp_path / "post")
    assert ckpt["post_train"]["config"]["nbest_k"] == 4 and ckpt["post_train"]["config"]["kl_coef"] == 0.1
    assert ckpt["post_train"]["lines"] == 4
    weights = torch.load(start, weights_only=True)["model_state_dict"]
    assert all(torch.equal(ckpt["post_train"]["start"][k], v) for k, v in weights.items())
    assert "interctc" in capsys.readouterr().out.lower()


def test_SC_026_13_a_run_without_post_train_saves_no_state(tmp_path, data):
    _run(tmp_path / "plain")
    assert "post_train" not in _last(tmp_path / "plain")
    assert "differing_share" not in json.loads((tmp_path / "plain" / "history.json").read_text(encoding="utf-8"))[0]


@pytest.mark.parametrize("mode", ["mwer", "scst"])
def test_SC_026_14_a_resumed_run_continues_the_same_run(tmp_path, data, start, monkeypatch, mode):
    half = tmp_path / "half.pt"
    original = train_htr._save_checkpoint

    def keep_first_epoch(state, path):
        original(state, path)
        if state["epoch"] == 0 and Path(path).name.startswith("last"):
            shutil.copy(path, half)

    monkeypatch.setattr(train_htr, "_save_checkpoint", keep_first_epoch)
    flags = ("--post-train", mode, "--lr", "0.01")
    _run(tmp_path / "whole", *flags, "--init-weights", start, epochs=2)
    _run(tmp_path / "resumed", *flags, "--resume", half, epochs=2)
    whole, resumed = _last(tmp_path / "whole"), _last(tmp_path / "resumed")
    assert resumed["epoch"] == 1 and resumed["post_train"]["step"] == whole["post_train"]["step"] == 4
    assert all(torch.equal(resumed["model_state_dict"][k], v) for k, v in whole["model_state_dict"].items())


def test_SC_026_15_a_mismatched_resume_is_refused(tmp_path, data, start):
    _run(tmp_path / "plain")
    _run(tmp_path / "post", "--post-train", "mwer", "--init-weights", start)
    plain, post = tmp_path / "plain" / "last_htr_v4.pt", tmp_path / "post" / "last_htr_v4.pt"
    for flags, message in (
        (("--post-train", "mwer", "--resume", plain), "no post-training state"),
        (("--resume", post), "--post-train"),
        (("--post-train", "scst", "--resume", post), "other settings"),
        (("--post-train", "mwer", "--ctc-coef", "0.5", "--resume", post), "other settings"),
    ):
        with pytest.raises(ValueError, match=message):
            _run(tmp_path / "again", *flags, epochs=2)


def test_SC_026_16_the_differing_share_is_printed_and_can_stop(tmp_path, data, start, capsys):
    on = ("--post-train", "mwer", "--init-weights", start)
    assert _run(tmp_path / "go", *on) == 0
    assert "lines with different risks" in capsys.readouterr().out
    share = json.loads((tmp_path / "go" / "history.json").read_text(encoding="utf-8"))[0]["differing_share"]
    assert 0.0 <= share <= 1.0
    # no share can be below 1.01, so this stops after the first batch
    code = _run(tmp_path / "stop", *on, "--min-differing-share", "1.01", "--min-differing-after", "2")
    assert code != 0 and "Stopping" in capsys.readouterr().out
    assert not (tmp_path / "stop" / "last_htr_v4.pt").exists()


def test_SC_026_17_a_dry_run_uses_the_post_training_loss(tmp_path, data, start, monkeypatch):
    monkeypatch.setattr(train_htr, "_ctc_batch_loss", lambda *a, **k: pytest.fail("the CTC loss was used"))
    assert _run(tmp_path / "dry", "--post-train", "mwer", "--init-weights", start, "--dry-run") == 0
    assert not (tmp_path / "dry").exists()


def test_SC_026_18_references_drop_the_characters_ctc_drops(tmp_path, data, start, monkeypatch):
    def load(*a, **k):
        train = _records("train", 4)
        for i, rec in enumerate(train):
            rec["text"] = "\u20ac" if i == 0 else f"line \u20ac{i}"
        return train, _records("validation", 12), []

    monkeypatch.setattr(htr_datasets, "load_iam_hf", load)
    seen = []
    original = rl_ctc.PostTrainer.loss

    def spy(self, model, images, lengths, mask, texts):
        seen.extend(texts)
        return original(self, model, images, lengths, mask, texts)

    monkeypatch.setattr(rl_ctc.PostTrainer, "loss", spy)
    monkeypatch.setattr(train_htr, "_import_rl_ctc", lambda: rl_ctc)
    assert _run(tmp_path / "o", "--post-train", "mwer", "--init-weights", start) == 0
    assert seen and all("\u20ac" not in t for t in seen) and any(t.startswith("line ") for t in seen)


@pytest.mark.parametrize("cers, best_epoch", [((0.2, 0.5), -1), ((0.5, 0.2), 0)])
def test_SC_026_19_the_start_weights_are_the_initial_best(tmp_path, data, start, monkeypatch, capsys, cers,
                                                          best_epoch):
    scores = iter(cers)
    monkeypatch.setattr(train_htr, "_evaluate", lambda *a, **k: (1.0, next(scores), 1.0))
    _run(tmp_path / "o", "--post-train", "mwer", "--init-weights", start, "--lr", "0.01")
    assert f"Start weights on validation: CER={cers[0]:.4f}" in capsys.readouterr().out
    best = train_htr._torch_load_checkpoint(tmp_path / "o" / "best_htr_v4.pt", "cpu")
    assert best["epoch"] == best_epoch and best["best_cer"] == min(cers) and _last(tmp_path / "o")["best_cer"] == min(cers)
    weights = torch.load(start, weights_only=True)["model_state_dict"]
    kept = all(torch.equal(best["model_state_dict"][k], v) for k, v in weights.items())
    assert kept == (best_epoch == -1)


@pytest.mark.parametrize("name", ["best_htr_v4.pt", "last_htr_v4.pt"])
def test_SC_026_20_the_init_weights_file_is_not_overwritten(tmp_path, data, start, name):
    out = tmp_path / "o"
    out.mkdir()
    shutil.copy(start, out / name)
    with pytest.raises(ValueError, match="overwrite"):
        _run(out, "--post-train", "mwer", "--init-weights", out / name)
    assert (out / name).read_bytes() == start.read_bytes()


def test_SC_026_21_start_weights_of_another_variant_are_refused(tmp_path, data, start):
    with pytest.raises(ValueError, match="variant"):
        _run(tmp_path / "o", "--post-train", "mwer", "--init-weights", start, "--mid-stride", "2")
