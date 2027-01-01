"""Spec 021: synthetic bundles. Bundles are built here from noise; no model files, no downloads."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models")]

import htr_datasets  # noqa: E402

SMALL_MODEL = ["--arch", "masked_conformer_ctc", "--d-model", "32", "--nhead", "4", "--num-layers", "3",
               "--dim-feedforward", "64", "--batch-size", "4"]


def _sha(img: np.ndarray) -> str:
    return hashlib.sha256(f"{img.shape}|{img.dtype}".encode("ascii") + img.tobytes()).hexdigest()


def _bundle(root: Path, name: str = "b1", texts=("hello world", "x -> {y} .", "42 km/h"), width: int = 240) -> Path:
    folder = root / name
    (folder / "images").mkdir(parents=True)
    rows = []
    for i, text in enumerate(texts):
        img = np.random.default_rng(i).integers(0, 255, (64, width), dtype=np.uint8)
        rel = f"images/{name}_{i}.png"
        cv2.imencode(".png", img)[1].tofile(str(folder / rel))
        rows.append({"id": f"{name}_{i}", "image_path": rel, "text": text, "writer_id": "w", "generator": "g",
                     "teacher_cer": None, "student_cer": None, "is_hard_example": False, "style_cosine": None,
                     "sha256": _sha(img), "width": width, "height": 64})
    manifest = {"schema_version": "2.0.0", "bundle_id": name, "target_height": 64,
                "vocab_charset": "ascii_printable_95", "n_samples": len(rows)}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    _write_rows(folder, rows)
    return folder


def _rows(folder: Path) -> list[dict]:
    return [json.loads(s) for s in (folder / "samples.jsonl").read_text().splitlines()]


def _write_rows(folder: Path, rows: list[dict]) -> None:
    (folder / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_SC_021_01_valid_bundle_loads(tmp_path):
    records = htr_datasets.load_synth_bundle(_bundle(tmp_path))
    assert [r["text"] for r in records] == ["hello world", "x -> {y} .", "42 km/h"]  # not detokenised
    first = records[0]
    assert first["dataset"] == "bundle" and first["writer_id"] == "w" and first["writer_id_known"]
    assert first["image"].shape == (64, 240) and (first["width"], first["height"]) == (240, 64)


@pytest.mark.parametrize("key,value", [("schema_version", "3.0.0"), ("target_height", 48),
                                       ("vocab_charset", "latin"), ("n_samples", 9)])
def test_SC_021_02_bad_manifest_is_refused(tmp_path, key, value):
    folder = _bundle(tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text())
    (folder / "manifest.json").write_text(json.dumps({**manifest, key: value}))
    with pytest.raises(ValueError):
        htr_datasets.load_synth_bundle(folder)


@pytest.mark.parametrize("change", [
    {"image_path": "../b1/images/b1_0.png"}, {"image_path": "images/missing.png"}, {"sha256": "0" * 64},
    {"width": 100}, {"text": "naïve"}, {"text": "x" * 40}, {"text": ""}, {"id": "b1_1"},
])
def test_SC_021_02_bad_record_is_refused(tmp_path, change):
    folder = _bundle(tmp_path)
    rows = _rows(folder)
    rows[0].update(change)
    _write_rows(folder, rows)
    with pytest.raises(ValueError):
        htr_datasets.load_synth_bundle(folder)


def test_SC_021_02_empty_bundle_is_refused(tmp_path):
    with pytest.raises(ValueError):
        htr_datasets.load_synth_bundle(_bundle(tmp_path, texts=()))


def test_SC_021_02_missing_field_and_corrupt_image_are_refused(tmp_path):
    folder = _bundle(tmp_path, "a")
    rows = _rows(folder)
    del rows[0]["sha256"]
    _write_rows(folder, rows)
    with pytest.raises(ValueError, match="sample 1"):
        htr_datasets.load_synth_bundle(folder)
    folder = _bundle(tmp_path, "b")
    (folder / _rows(folder)[0]["image_path"]).write_bytes(b"not a png")
    with pytest.raises(ValueError):
        htr_datasets.load_synth_bundle(folder)
    (folder / "manifest.json").unlink()
    with pytest.raises(ValueError):
        htr_datasets.load_synth_bundle(folder)


def test_SC_021_03_bundles_are_added_after_the_cap_and_only_to_training(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import train_htr

    lines = [{"id": f"iam{i}", "image": np.zeros((64, 240), dtype=np.uint8), "text": "ab", "writer_id": "w",
              "dataset": "iam", "width": 240, "height": 64} for i in range(3)]
    monkeypatch.setattr(train_htr, "_load_multi_datasets", lambda *_a, **_k: (lines, lines, lines))
    seen = []
    real = train_htr._make_torch_dataset

    def spy(records, **kwargs):
        seen.append([r["id"] for r in records])
        return real(records, **kwargs)

    monkeypatch.setattr(train_htr, "_make_torch_dataset", spy)
    train_htr.main([*SMALL_MODEL, "--dry-run", "--datasets", "iam", "--max-samples", "1",
                    "--dataset-shares", "iam=0.5,bundle=0.5", "--steps-per-epoch", "1",
                    "--synth-bundle", str(_bundle(tmp_path)), "--output-dir", str(tmp_path / "out")])
    train, val, test = seen
    assert train == ["iam0", "b1_0", "b1_1", "b1_2"]
    assert val == test == ["iam0"]


def test_SC_021_03_no_bundle_leaves_a_lazy_split_alone(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import train_htr

    class Lazy(list):
        def __iter__(self):
            raise AssertionError("a run without --synth-bundle must not materialise the split")

    lines = Lazy([{"image": np.zeros((64, 240), dtype=np.uint8), "text": "ab"}])
    monkeypatch.setattr(train_htr, "_load_hf_splits", lambda *_a: (lines, [], []))
    seen = []

    def stop(records, **_k):
        seen.append(records)
        raise KeyboardInterrupt

    monkeypatch.setattr(train_htr, "_make_torch_dataset", stop)
    with pytest.raises(KeyboardInterrupt):
        train_htr.main(["--num-workers", "0", "--output-dir", str(tmp_path / "out")])
    assert seen[0] is lines


def test_SC_021_03_repeated_ids_across_bundles_are_refused(tmp_path):
    pytest.importorskip("torch")
    import train_htr

    args = train_htr.parse_args(["--synth-bundle", str(_bundle(tmp_path, "a")),
                                 "--synth-bundle", str(_bundle(tmp_path, "b"))])
    assert len(train_htr._load_synth_bundles(args.synth_bundle)) == 6
    with pytest.raises(ValueError):  # the same ids twice
        train_htr._load_synth_bundles([args.synth_bundle[0], args.synth_bundle[0]])


def test_SC_021_04_dry_run_writes_nothing_and_downloads_nothing(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    import train_htr

    def no_download(*_a, **_k):
        raise AssertionError("dry run with only bundles must not fetch a dataset")

    def no_step(*_a, **_k):
        raise AssertionError("dry run must not take an optimizer step")

    monkeypatch.setattr(train_htr, "_load_hf_splits", no_download)
    monkeypatch.setattr(torch.optim.AdamW, "step", no_step)
    out = tmp_path / "out"
    code = train_htr.main([*SMALL_MODEL, "--dry-run", "--synth-bundle", str(_bundle(tmp_path)),
                           "--output-dir", str(out)])
    assert code == 0 and not out.exists()
    assert "Dry run passed: 3 bundle lines" in capsys.readouterr().out


def test_SC_021_04_dry_run_fails_when_a_line_would_be_dropped(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import train_htr

    real = train_htr._filter_ctc_feasible
    monkeypatch.setattr(train_htr, "_filter_ctc_feasible", lambda records, *a: real(records, *a)[:-1])
    with pytest.raises(RuntimeError, match="dropped"):
        train_htr.main([*SMALL_MODEL, "--dry-run", "--synth-bundle", str(_bundle(tmp_path)),
                        "--output-dir", str(tmp_path / "out")])
