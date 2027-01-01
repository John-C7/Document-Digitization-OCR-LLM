"""Spec 024: frozen real-note sets. Every image is drawn here; no real page is used."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "eval")]

import freeze_real_set as frs  # noqa: E402
import splits  # noqa: E402

TEXTS = ["meeting moved to Tuesday", "buy milk and eggs", "call the bank at noon", "draft review on Friday",
         "fix the login bug first", "lunch with the new team", "send 42 forms by May", "water the plants"]


def _image(text: str) -> np.ndarray:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 2)
    img = np.full((h + 40, w + 40), 235, np.uint8)
    cv2.putText(img, text, (20, h + 20), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 30, 2, cv2.LINE_AA)
    return img


def _source(root: Path, texts=TEXTS, name="src", writers=("w1", "w2"), page="p") -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    rows = []
    for i, text in enumerate(texts):
        cv2.imencode(".png", _image(text))[1].tofile(str(folder / f"{i}.png"))
        rows.append({"id": f"{name}_{i}", "image": f"{i}.png", "text": text,
                     "writer": writers[i % len(writers)], "page": f"{page}{i // 2}"})
    _write(folder, rows)
    return folder


def _write(folder: Path, rows: list[dict]) -> None:
    (folder / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _rows(folder: Path) -> list[dict]:
    return [json.loads(s) for s in (folder / "lines.jsonl").read_text(encoding="utf-8").splitlines()]


def _freeze(source: Path, out: Path, name="real_notes_val", train=frozenset(), minimum=2) -> dict:
    return frs.freeze(source, out, name, set(train), minimum)


def test_SC_024_01_manifest_has_counts_and_hashes_but_no_text(tmp_path):
    manifest = _freeze(_source(tmp_path), tmp_path / "out", train={"0" * 64})
    assert manifest["counts"] == {"lines": 8, "writers": 2, "pages": 8}
    assert manifest["train_hashes_checked"] == 1
    saved = (tmp_path / "out" / "real_notes_val.json").read_text(encoding="utf-8")
    assert json.loads(saved) == manifest
    assert not any(text in saved for text in TEXTS) and "meeting" not in saved


@pytest.mark.parametrize("damage,message", [
    (lambda f, r: r[1].update(id=r[0]["id"]), "repeated id"),
    (lambda f, r: r[1].update(image=r[0]["image"]), "same image"),
    (lambda f, r: r[1].update(text="  "), "empty"),
    (lambda f, r: r[1].update(image="../other.png"), "outside"),
    (lambda f, r: cv2.imencode(".png", np.full((64, 200), 255, np.uint8))[1].tofile(str(f / "1.png")), "blank"),
])
def test_SC_024_01_bad_sources_are_refused_and_nothing_is_written(tmp_path, damage, message):
    folder = _source(tmp_path)
    rows = _rows(folder)
    damage(folder, rows)
    _write(folder, rows)
    with pytest.raises(ValueError, match=message):
        _freeze(folder, tmp_path / "out")
    assert not (tmp_path / "out" / "real_notes_val.json").exists()


def test_SC_024_01_too_few_lines_are_refused(tmp_path):
    with pytest.raises(ValueError, match="at least 9"):
        _freeze(_source(tmp_path), tmp_path / "out", minimum=9)


def test_SC_024_02_never_overwritten_or_silently_changed(tmp_path):
    folder, out = _source(tmp_path), tmp_path / "out"
    _freeze(folder, out)
    before = (out / "real_notes_val.json").read_bytes()
    with pytest.raises(ValueError, match="already frozen"):
        _freeze(folder, out)
    assert (out / "real_notes_val.json").read_bytes() == before
    assert [i["raw"] for i in splits.load_real_set(out, "real_notes_val", folder)] == TEXTS
    rows = _rows(folder)
    rows[2]["text"] += "!"
    _write(folder, rows)
    with pytest.raises(ValueError, match="changed"):
        splits.load_real_set(out, "real_notes_val", folder)
    rows[2]["text"] = TEXTS[2]
    _write(folder, rows)
    cv2.imencode(".png", _image("something else"))[1].tofile(str(folder / "0.png"))
    with pytest.raises(ValueError, match="changed"):
        splits.load_real_set(out, "real_notes_val", folder)


@pytest.mark.parametrize("variant", [
    lambda im: im,
    lambda im: cv2.copyMakeBorder(im, 9, 6, 31, 4, cv2.BORDER_CONSTANT, value=235),
    lambda im: cv2.resize(im, None, fx=1.7, fy=1.7),
    lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 50])[1], cv2.IMREAD_GRAYSCALE),
    lambda im: np.clip(im * 0.8 + 40, 0, 255).astype(np.uint8),
])
def test_SC_024_03_training_images_and_near_copies_are_refused(tmp_path, variant):
    train = frs.image_hashes(variant(_image(TEXTS[3])))
    with pytest.raises(ValueError, match="training"):
        _freeze(_source(tmp_path), tmp_path / "out", train=train)


def test_SC_024_03_other_lines_are_not_near(tmp_path):
    others = ["an entirely different note", "zebra crossing closed", "7 + 8 = 15"]
    train = set().union(*(frs.image_hashes(_image(t)) for t in others))
    assert _freeze(_source(tmp_path), tmp_path / "out", train=train)["train_hashes_checked"] == len(train)


def test_SC_024_04_no_page_in_two_sets(tmp_path):
    out = tmp_path / "out"
    _freeze(_source(tmp_path), out)
    other = ["zebra crossing closed", "an entirely different note"]
    with pytest.raises(ValueError, match="page"):
        _freeze(_source(tmp_path, other, "same_page", writers=("w1",)), out, "personal_test")
    with pytest.raises(ValueError, match="image"):
        _freeze(_source(tmp_path, TEXTS[:2], "same_image", page="q"), out, "personal_test")
    assert _freeze(_source(tmp_path, other, "fresh", page="q"), out, "personal_test")["counts"]["lines"] == 2


def test_SC_024_05_non_ascii_labels_are_reported_not_changed(tmp_path):
    folder = _source(tmp_path)
    rows = _rows(folder)
    rows[1]["text"] = " it\u2019s caf\u00e9 "
    _write(folder, rows)
    manifest = _freeze(folder, tmp_path / "out")
    assert manifest["non_ascii"] == [{"id": "src_1", "codepoints": ["U+00E9", "U+2019"]}]
    assert splits.load_real_set(tmp_path / "out", "real_notes_val", folder)[1]["raw"] == " it\u2019s caf\u00e9 "


def test_SC_024_06_personal_test_is_blocked_from_tuning(tmp_path):
    for name, page in (("real_notes_val", "p"), ("personal_test", "q")):
        texts = TEXTS[:4] if page == "p" else TEXTS[4:]
        folder = _source(tmp_path, texts, name, page=page)
        _freeze(folder, tmp_path / "out", name)
        items = splits.load_real_set(tmp_path / "out", name, folder)
        if name == "personal_test":
            with pytest.raises(splits.TestDataInTuning):
                splits.require_tuning_items(items)
        else:
            splits.require_tuning_items(items)
    with pytest.raises(ValueError, match="name"):
        _freeze(folder, tmp_path / "out", "holiday_set")


def test_SC_024_07_intervals_resample_writers_or_pages():
    items = [{"raw": "abcdefghij", "writer": w, "page": f"p{i}"} for i, w in enumerate("aabbcc")]
    hyps = ["abcdefghij"] * 2 + ["abcdefghiX"] * 2 + ["abcdefghXX"] * 2
    got = frs.cer_interval(items, hyps)
    assert (got["by"], got["groups"], got["cer"]) == ("writer", 3, 0.1)
    assert 0 <= got["low"] < got["cer"] < got["high"] <= 0.2
    one = [{**it, "writer": "a"} for it in items]
    got = frs.cer_interval(one, hyps)
    assert (got["by"], got["groups"], got["writers"]) == ("page", 6, 1)
    got = frs.cer_interval([{**it, "page": "p"} for it in one], hyps)
    assert (got["groups"], got["low"], got["high"]) == (1, None, None)
