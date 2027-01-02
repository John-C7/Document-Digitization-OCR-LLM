"""Spec 029: sampling weights and text pseudo-labels. Rendered text and small random models only."""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "eval"), str(REPO / "HTRPipeline")]

import htr_datasets  # noqa: E402
import htr_v4  # noqa: E402

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

import freeze_real_set as frs  # noqa: E402
import train_htr  # noqa: E402

NAMES = ["a"] * 10 + ["b"] * 10
WIDTHS = [float(100 + i) for i in range(20)]


def _sampler(weights=None, seed=3):
    return htr_v4.ShareBatchSampler(NAMES, WIDTHS, {"a": 0.5, "b": 0.5}, 4, 5, seed, weights=weights)


def _epochs(sampler, n):
    out = []
    for epoch in range(n):
        sampler.set_epoch(epoch)
        out.append(list(sampler))
    return out


def test_SC_029_01_no_weights_keep_the_order():
    plain = htr_v4.ShareBatchSampler(NAMES, WIDTHS, {"a": 0.5, "b": 0.5}, 4, 5, 3)
    assert _epochs(_sampler(None), 4) == _epochs(plain, 4) == _epochs(_sampler([1.0] * 20), 4)
    assert _epochs(_sampler([3.0] * 10 + [0.5] * 10), 4) == _epochs(plain, 4)


def test_SC_029_02_weight_two_is_about_twice_the_draws_inside_a_dataset():
    weights = [2.0] * 2 + [1.0] * 18
    epochs = _epochs(_sampler(weights), 12)  # 120 draws of dataset a, whose weights add to 12
    drawn = Counter(i for batches in epochs for batch in batches for i in batch)
    for batches in epochs:
        assert Counter(NAMES[i] for batch in batches for i in batch) == {"a": 10, "b": 10}
    assert [drawn[i] for i in range(2)] == [20, 20] and all(drawn[i] == 10 for i in range(2, 10))
    assert all(drawn[i] == 12 for i in range(10, 20))
    fraction = Counter(i for batches in _epochs(_sampler([1.5] + [1.0] * 19), 21) for b in batches for i in b)
    assert fraction[0] > fraction[1] >= 1 and all(fraction[i] for i in range(20))


def test_SC_029_03_a_resumed_run_continues_the_weighted_order():
    weights = [2.5 if i % 3 == 0 else 1.0 for i in range(20)]
    whole = _epochs(_sampler(weights), 6)
    later = _sampler(weights)
    later.set_epoch(4)
    assert list(later) == whole[4]
    assert _epochs(_sampler(weights), 6) == whole != _epochs(_sampler(), 6)


def test_SC_029_04_bad_weights_are_refused():
    for weights in ([1.0] * 19, [0.0] + [1.0] * 19, [-1.0] + [1.0] * 19, [float("nan")] + [1.0] * 19,
                    [float("inf")] + [1.0] * 19):
        with pytest.raises(ValueError, match="weight"):
            _sampler(weights)


# ---------------------------------------------------------------------------
# Pseudo-labels
# ---------------------------------------------------------------------------


def _image(text, seed):
    return htr_datasets._render_text_line(text, None, random.Random(seed), 64)


def _manifest(root, rows, name="pseudo_labels"):
    """``rows``: ``(id, image array, extra fields)``."""
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for line_id, image, extra in rows:
        assert cv2.imwrite(str(root / f"{line_id}.png"), image)
        lines.append({"id": line_id, "image": f"{line_id}.png", "text": f"text {line_id}", "writer": "w",
                      "page": f"p-{line_id}", "agreement": 1.0, **extra})
    path = root / "pseudo.json"
    path.write_text(json.dumps({"name": name, "lines": lines}), encoding="utf-8")
    return path


def _frozen(path, image, name="personal_test", writer="someone", page="1"):
    line = {"id": "f", "writer": writer, "page": page, "sha256": frs.exact_hash(image), "near": frs.near_hash(image)}
    path.write_text(json.dumps({"name": name, "lines": [line]}), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def no_default_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(htr_datasets, "FROZEN_DIR", tmp_path / "frozen-default")


def test_SC_029_05_the_loader_keeps_lines_with_enough_agreement(tmp_path):
    path = _manifest(tmp_path / "p", [("one", _image("one", 1), {"agreement": 0.9}),
                                      ("two", _image("two", 2), {"agreement": 0.4})])
    records = htr_datasets.load_pseudo_labels(path, 0.9)
    assert [(r["id"], r["text"], r["dataset"]) for r in records] == [("one", "text one", "pseudo")]
    assert records[0]["image"].ndim == 2 and records[0]["image"].dtype.name == "uint8"
    assert (records[0]["height"], records[0]["width"]) == records[0]["image"].shape
    assert len(htr_datasets.load_pseudo_labels(path, 0.0)) == 2
    for threshold in (0.95, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            htr_datasets.load_pseudo_labels(path, threshold)


@pytest.mark.parametrize("change", [
    {"text": ""}, {"text": "naïve"}, {"agreement": 2}, {"agreement": "1"}, {"image": "../out.png"},
    {"image": "missing.png"}, {"id": "ok"}, {"writer": ""}, {"page": None},
])
def test_SC_029_05_bad_lines_are_refused(tmp_path, change):
    assert cv2.imwrite(str(tmp_path / "out.png"), _image("out", 5))
    path = _manifest(tmp_path / "p", [("ok", _image("ok", 1), {}), ("bad", _image("bad", 2), change)])
    with pytest.raises(ValueError):
        htr_datasets.load_pseudo_labels(path, 0.5)


def test_SC_029_05_another_kind_of_manifest_is_refused(tmp_path):
    path = _manifest(tmp_path / "p", [("one", _image("one", 1), {})], name="personal_test")
    with pytest.raises(ValueError, match="pseudo_labels"):
        htr_datasets.load_pseudo_labels(path, 0.5)


def test_SC_029_06_frozen_set_lines_are_refused(tmp_path):
    held = _image("held back line", 9)
    resaved = cv2.convertScaleAbs(held, alpha=0.9, beta=8)  # other pixels, same ink
    other = _image("something else entirely", 4)
    frozen = _frozen(tmp_path / "personal_test.json", held)
    for rows in ([("same", held, {})], [("near", resaved, {})],
                 [("page", other, {"writer": "someone", "page": "1"})]):
        path = _manifest(tmp_path / rows[0][0], rows)
        assert htr_datasets.load_pseudo_labels(path, 0.5)
        with pytest.raises(ValueError, match="personal_test"):
            htr_datasets.load_pseudo_labels(path, 0.5, [frozen])
    default = htr_datasets.FROZEN_DIR
    default.mkdir()
    _frozen(default / "real_notes_val.json", held, name="real_notes_val")
    with pytest.raises(ValueError, match="real_notes_val"):
        htr_datasets.load_pseudo_labels(tmp_path / "same" / "pseudo.json", 0.5)
    with pytest.raises(ValueError, match="manifest"):
        htr_datasets.load_pseudo_labels(tmp_path / "same" / "pseudo.json", 0.5,
                                        [_manifest(tmp_path / "wrong", [("w", other, {})])])


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

BASE = ["--arch", "masked_conformer_ctc", "--datasets", "iam", "--steps-per-epoch", "2", "--batch-size", "4",
        "--epochs", "1", "--d-model", "32", "--nhead", "4", "--num-layers", "3", "--dim-feedforward", "64",
        "--num-workers", "0", "--scheduler", "cosine"]
SHARES = ["--dataset-shares", "iam=0.5,pseudo=0.5"]


def _records(split, count):
    return [{"id": f"iam_{split}_{i:06d}", "writer_id": str(i), "writer_id_known": False, "text": f"line {i}",
             "dataset": "iam", "is_word_crop": False, "image": _image(f"line {i}", i)} for i in range(count)]


@pytest.fixture
def data(monkeypatch):
    pytest.importorskip("onnx")
    monkeypatch.setattr(htr_datasets, "load_iam_hf", lambda *a, **k: (_records("train", 4), _records("validation", 12), []))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)


def _pseudo(tmp_path, name="p", seed=50):
    return _manifest(tmp_path / name, [(f"s{i}", _image(f"pseudo {i}", seed + i), {}) for i in range(3)])


def _run(out, *extra):
    return train_htr.main([*BASE, "--output-dir", str(out), *map(str, extra)])


def _pseudo_flags(path, agreement="0.8"):
    return [*SHARES, "--pseudo-labels", path, "--min-agreement", agreement, "--no-frozen-sets"]


def test_SC_029_07_pseudo_labels_are_only_trained_on(tmp_path, data, monkeypatch):
    made = []
    original = train_htr._make_torch_dataset

    def spy(records, **kwargs):
        made.append((kwargs["train"], [r["id"] for r in records]))
        return original(records, **kwargs)

    monkeypatch.setattr(train_htr, "_make_torch_dataset", spy)
    _run(tmp_path / "out", *_pseudo_flags(_pseudo(tmp_path)), "--max-samples", "2")
    (train, train_ids), *held = made
    assert train and train_ids == ["iam_train_000000", "iam_train_000001", "s0", "s1", "s2"]
    assert all(not is_train and not any(i.startswith("s") for i in ids) for is_train, ids in held)
    leaked = _manifest(tmp_path / "leak", [("copy", _records("validation", 1)[0]["image"], {})])
    with pytest.raises(ValueError, match="validation or test"):
        _run(tmp_path / "again", *_pseudo_flags(leaked))


def test_SC_029_06_the_trainer_wants_a_frozen_manifest(tmp_path, data):
    path = _pseudo(tmp_path)
    flags = [*SHARES, "--pseudo-labels", path, "--min-agreement", "0.8"]
    with pytest.raises(ValueError, match="--no-frozen-sets"):
        _run(tmp_path / "a", *flags)
    frozen = _frozen(tmp_path / "personal_test.json", _image("pseudo 1", 51))
    with pytest.raises(ValueError, match="personal_test"):
        _run(tmp_path / "b", *flags, "--frozen-manifest", frozen)
    default = htr_datasets.FROZEN_DIR
    default.mkdir()
    _frozen(default / "personal_test.json", _image("unrelated held line", 99))
    with pytest.raises(ValueError, match="--no-frozen-sets"):
        _run(tmp_path / "c", *flags, "--no-frozen-sets")
    assert _run(tmp_path / "d", *flags) == 0


def test_SC_029_08_the_flags_are_checked(tmp_path):
    shares = [*BASE, *SHARES]
    assert train_htr.parse_args(shares).hard_weight is None
    assert train_htr.parse_args([*shares, "--pseudo-labels", "m", "--min-agreement", "1"]).min_agreement == 1.0
    plain = ["--datasets", "iam"]
    for argv in ([*plain, "--hard-weight", "2"], [*shares, "--hard-weight", "0"], [*shares, "--hard-weight", "nan"],
                 [*shares, "--pseudo-labels", "m"], [*shares, "--min-agreement", "1"],
                 [*shares, "--no-frozen-sets"], [*shares, "--frozen-manifest", "f"],
                 ["--pseudo-labels", "m", "--min-agreement", "1"]):
        with pytest.raises(SystemExit):
            train_htr.parse_args(argv)


def test_SC_029_09_the_settings_are_recorded_and_compared_on_resume(tmp_path, data, capsys):
    path = _pseudo(tmp_path)
    _run(tmp_path / "plain", "--dataset-shares", "iam=1")
    last = "last_htr_v4.pt"
    assert "sampling" not in train_htr._torch_load_checkpoint(tmp_path / "plain" / last, "cpu")
    _run(tmp_path / "a", *_pseudo_flags(path))
    saved = train_htr._torch_load_checkpoint(tmp_path / "a" / last, "cpu")["sampling"]
    assert saved["min_agreement"] == 0.8 and len(saved["pseudo_labels_sha256"][0]) == 64
    capsys.readouterr()
    _run(tmp_path / "b", *_pseudo_flags(path), "--resume", tmp_path / "a" / last)
    assert "Warning: sampling" not in capsys.readouterr().out
    _run(tmp_path / "c", *_pseudo_flags(path, "0.9"), "--resume", tmp_path / "a" / last)
    assert "Warning: sampling" in capsys.readouterr().out
    _run(tmp_path / "d", "--dataset-shares", "iam=1", "--resume", tmp_path / "a" / last)
    assert "Warning: sampling" in capsys.readouterr().out


def test_SC_029_10_the_hard_weight_needs_hard_examples(tmp_path, data, monkeypatch):
    with pytest.raises(ValueError, match="hard"):
        _run(tmp_path / "none", "--dataset-shares", "iam=1", "--hard-weight", "2")
    bundle = [{**r, "id": f"b{i}", "dataset": "bundle", "is_hard_example": i == 0}
              for i, r in enumerate(_records("train", 3))]
    monkeypatch.setattr(train_htr, "_load_synth_bundles", lambda folders: bundle if folders else [])
    seen = []
    original = htr_v4.ShareBatchSampler.__init__

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("weights"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(htr_v4.ShareBatchSampler, "__init__", spy)
    monkeypatch.setattr(train_htr, "_import_htr_v4", lambda: htr_v4)
    _run(tmp_path / "hard", "--dataset-shares", "iam=0.5,bundle=0.5", "--synth-bundle", "x", "--hard-weight", "3")
    assert seen == [[1.0] * 4 + [3.0, 1.0, 1.0]]
    saved = train_htr._torch_load_checkpoint(tmp_path / "hard" / "last_htr_v4.pt", "cpu")["sampling"]
    assert saved["hard_weight"] == 3.0


def _half_a(record):
    return bool(htr_datasets.iam_validation_a([record]))


@pytest.mark.parametrize("held", ["validation half B", "test", "capped validation"])
def test_SC_029_07_rows_the_run_does_not_use_are_checked_too(tmp_path, data, monkeypatch, held):
    validation, test = _records("validation", 40), [
        {**r, "id": f"iam_test_{i:06d}", "image": _image(f"test row {i}", 200 + i)}
        for i, r in enumerate(_records("test", 2))]
    monkeypatch.setattr(htr_datasets, "load_iam_hf", lambda *a, **k: (_records("train", 4), validation, test))
    half_a = [r for r in validation if _half_a(r)]
    row = {"validation half B": next(r for r in validation if not _half_a(r)),
           "test": test[1], "capped validation": half_a[-1]}[held]
    extra = ["--max-samples", "2"] if held == "capped validation" else []
    leaked = _manifest(tmp_path / "leak", [("copy", row["image"], {})])
    with pytest.raises(ValueError, match="validation or test"):
        _run(tmp_path / "out", *_pseudo_flags(leaked), *extra)
