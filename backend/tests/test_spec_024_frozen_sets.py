"""Spec 024: frozen real-note sets. Every image is drawn here; no real page is used."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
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


UNRELATED = frs.image_hashes(_image("zzz qqq 000 wholly unrelated ink"))


def _freeze(source: Path, out: Path, name="real_notes_val", train=UNRELATED, minimum=2, **kw) -> dict:
    return frs.freeze(source, out, name, set(train), minimum, **kw)


def test_SC_024_01_manifest_has_counts_and_hashes_but_no_text(tmp_path):
    manifest = _freeze(_source(tmp_path), tmp_path / "out")
    assert manifest["counts"] == {"lines": 8, "writers": 2, "pages": 8}
    assert manifest["train_hashes_checked"] == {"exact": 1, "near": 1}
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
    assert _freeze(_source(tmp_path), tmp_path / "out", train=train)["train_hashes_checked"] == {"exact": 3, "near": 3}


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


@pytest.mark.parametrize("field,value", [("writer", None), ("page", None), ("id", None), ("text", None),
                                         ("image", None), ("writer", True), ("page", 1.5), ("text", 7),
                                         ("writer", ["w"])])
def test_SC_024_01_null_and_wrongly_typed_fields_are_refused(tmp_path, field, value):
    folder = _source(tmp_path)
    rows = _rows(folder)
    rows[1][field] = value
    _write(folder, rows)
    with pytest.raises(ValueError, match=field):
        _freeze(folder, tmp_path / "out")


def test_SC_024_04_spaces_do_not_make_a_new_page(tmp_path):
    out = tmp_path / "out"
    _freeze(_source(tmp_path), out)
    folder = _source(tmp_path, ["zebra crossing closed", "an entirely different note"], "b", writers=("w1",))
    rows = _rows(folder)
    for row in rows:
        row.update(writer=" w1 ", page="p0 ")
    _write(folder, rows)
    with pytest.raises(ValueError, match="page"):
        _freeze(folder, out, "personal_test")
    numbered = _source(tmp_path, TEXTS[:2], "ints")
    _write(numbered, [{**r, "writer": 3, "page": 7} for r in _rows(numbered)])
    assert _freeze(numbered, tmp_path / "o2")["counts"] == {"lines": 2, "writers": 1, "pages": 1}


@pytest.mark.parametrize("train", [{"abc"}, {"0" * 63}, {"G" * 64}, {"near:zz"}, {7}, set()])
def test_SC_024_03_a_useless_hash_list_is_refused(tmp_path, train):
    with pytest.raises(ValueError, match="hash"):
        _freeze(_source(tmp_path), tmp_path / "out", train=train)


@pytest.mark.parametrize("content", ["[]", "{}", '"' + "0" * 64 + '"', '["x"]', '{"' + "0" * 64 + '": 1}'])
def test_SC_024_03_a_hash_file_must_be_a_list_of_hashes(tmp_path, content):
    (tmp_path / "h.json").write_text(content)
    with pytest.raises(ValueError, match="hash"):
        frs._training_hashes([], [tmp_path / "h.json"])


def test_SC_024_03_exact_hashes_alone_need_an_explicit_flag(tmp_path):
    folder = _source(tmp_path)
    with pytest.raises(ValueError, match="near"):
        _freeze(folder, tmp_path / "out", train={"0" * 64})
    manifest = _freeze(folder, tmp_path / "out", train={"0" * 64}, allow_no_near=True)
    assert manifest["train_hashes_checked"] == {"exact": 1, "near": 0}


def test_SC_024_03_a_training_file_hashed_by_its_bytes_is_refused(tmp_path):
    folder = _source(tmp_path)  # the trainer hashes path-only records by file bytes
    train = {hashlib.sha256((folder / "3.png").read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="training"):
        _freeze(folder, tmp_path / "out", train=train, allow_no_near=True)


@pytest.mark.parametrize("which", ["source", "out"])
def test_SC_024_08_real_pages_stay_out_of_the_repository(tmp_path, monkeypatch, which):
    repo = tmp_path / "repo"
    monkeypatch.setattr(frs, "ROOT", repo)
    inside = _source(repo / "backend") if which == "source" else repo / "backend" / "out"
    source = inside if which == "source" else _source(tmp_path)
    out = inside if which == "out" else tmp_path / "out"
    with pytest.raises(ValueError, match="eval/data"):
        _freeze(source, out)
    assert not (out / "real_notes_val.json").exists()
    allowed = _source(repo / "eval" / "data", name="ok")
    assert _freeze(allowed, repo / "eval" / "data" / "real")["counts"]["lines"] == 8


def test_SC_024_08_a_relative_path_is_resolved_where_the_command_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO / "backend")  # what `uv --directory backend` does
    with pytest.raises(ValueError, match="eval/data"):
        frs.freeze(_source(tmp_path), Path("real"), "real_notes_val", set(UNRELATED), 2)
    assert not (REPO / "backend" / "real").exists()


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":  # a junction needs no special rights, and git stages through it
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def _two_repositories(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    repo, other = tmp_path / "repo", tmp_path / "other"
    for root in (repo, other):
        (root / ".git").mkdir(parents=True)
    monkeypatch.setattr(frs, "ROOT", repo)
    return repo, other


def _linked(case: str, tmp_path: Path, repo: Path, other: Path) -> tuple[Path, Path]:
    """The path to type, and the folder it ends in."""
    own_data, plain = repo / "eval" / "data" / "x", tmp_path / "plain"
    typed, end = {"repo_to_outside": (repo / "link", plain), "repo_alias_to_data": (repo / "alias", own_data),
                  "other_to_outside": (other / "link", plain), "other_alias_to_data": (other / "alias", own_data),
                  "chain_through_repo": (tmp_path / "start" / "a", plain)}[case]
    end.mkdir(parents=True)
    if case == "chain_through_repo":
        _link(repo / "b", end)
        _link(typed, repo / "b")
    else:
        _link(typed, end)
    return typed, end


@pytest.mark.parametrize("which", ["source", "out"])
@pytest.mark.parametrize("case", ["repo_to_outside", "repo_alias_to_data", "other_to_outside", "other_alias_to_data",
                                  "chain_through_repo"])
def test_SC_024_08_a_link_in_a_work_tree_is_refused(tmp_path, monkeypatch, case, which):
    repo, other = _two_repositories(tmp_path, monkeypatch)
    typed, end = _linked(case, tmp_path, repo, other)
    real = _source(tmp_path)
    if which == "source":
        for item in real.iterdir():
            item.rename(end / item.name)
    source, out = (typed, tmp_path / "out") if which == "source" else (real, typed / "real")
    with pytest.raises(ValueError, match="work tree"):
        _freeze(source, out)
    assert not list(tmp_path.rglob("real_notes_val.json"))


def test_SC_024_08_links_that_touch_no_work_tree_are_followed(tmp_path, monkeypatch):
    repo, _ = _two_repositories(tmp_path, monkeypatch)
    (tmp_path / "plain").mkdir()
    _link(tmp_path / "a", tmp_path / "plain")
    _link(repo / "eval" / "data" / "out", tmp_path / "plain")  # typed and ending both out of git's reach
    for path in (tmp_path / "a" / "real", repo / "eval" / "data" / "out" / "real"):
        frs.require_private(path, "the output folder", repo)  # raises if refused


@pytest.mark.parametrize("which", ["source", "out"])
def test_SC_024_08_another_repository_a_nested_one_and_dot_dot_are_refused(tmp_path, monkeypatch, which):
    repo, other = _two_repositories(tmp_path, monkeypatch)
    (repo / "eval" / "data" / "nested" / ".git").mkdir(parents=True)
    (tmp_path / "sub").mkdir()
    for folder, match in [(other, "work tree"), (repo / "eval" / "data" / "nested", "work tree"),
                          (tmp_path / "sub" / ".." / "fine", r"'\.\.'")]:
        source = _source(folder, name=f"s_{folder.name}") if which == "source" else _source(tmp_path, name=folder.name + "2")
        out = folder / "real" if which == "out" else tmp_path / "out"
        with pytest.raises(ValueError, match=match):
            _freeze(source, out)
    assert not list(tmp_path.rglob("real_notes_val.json"))


def test_SC_024_08_the_manifest_file_itself_is_checked(tmp_path, monkeypatch):
    repo, _ = _two_repositories(tmp_path, monkeypatch)
    (repo / "backend").mkdir()
    _link(tmp_path / "out" / "real_notes_val.json", repo / "backend")
    with pytest.raises(ValueError, match="work tree"):
        _freeze(_source(tmp_path), tmp_path / "out")


def test_SC_024_02_counts_are_checked_and_the_manifest_is_identified(tmp_path, capsys):
    folder, out = _source(tmp_path), tmp_path / "out"
    _freeze(folder, out)
    path = out / "real_notes_val.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    splits.load_real_set(out, "real_notes_val", folder)
    assert digest in capsys.readouterr().err
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["counts"]["writers"] = 9
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="counts"):
        splits.load_real_set(out, "real_notes_val", folder)


def test_SC_024_07_no_lines_give_no_number():
    got = frs.cer_interval([], [])
    assert (got["cer"], got["low"], got["high"], got["groups"], got["writers"]) == (None, None, None, 0, 0)
