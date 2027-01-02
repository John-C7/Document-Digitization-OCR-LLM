"""Spec 027: writer LoRA. Random tiny models and drawn text only; no real handwriting."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "models"), str(REPO / "eval")]

import adapt_writer  # noqa: E402
import freeze_real_set as frs  # noqa: E402
import lora  # noqa: E402
import train_htr  # noqa: E402

SMALL = {"d_model": 32, "nhead": 4, "num_layers": 3, "dim_feedforward": 64, "dropout": 0.1, "drop_path": 0.1}


@pytest.fixture(autouse=True)
def _no_local_manifest(tmp_path, monkeypatch):
    """A developer's own personal_test manifest must not decide these tests."""
    monkeypatch.setattr(adapt_writer, "DEFAULT_PERSONAL_TEST", tmp_path / "default_manifest.json", raising=False)


def _model(seed=0):
    torch.manual_seed(seed)
    cls, _ = train_htr._get_v4_model_classes()
    return cls(num_classes=train_htr.NUM_CLASSES, **SMALL)


def _input():
    torch.manual_seed(7)
    return torch.rand(2, 1, 64, 96) - 0.5, torch.zeros(2, 24, dtype=torch.bool)


def _train(model, steps=3):
    x, mask = _input()
    model.eval()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        model(x, mask).log_softmax(-1)[:, :, 1].mean().neg().backward()
        opt.step()
    return model


def _out(model):
    model.eval()
    with torch.no_grad():
        return model(*_input())


def test_SC_027_01_new_adapter_changes_nothing():
    model = _model()
    before = _out(model)
    names = lora.add_lora(model, rank=4, alpha=8)
    assert torch.equal(before, _out(model))
    assert len(names) == 3 * (2 + 4)  # per block: qkv, proj and two linears in each of ffn1 and ffn2
    assert "blocks.0.attn.qkv" in names and "blocks.2.ffn2.4" in names
    assert all(isinstance(model.get_submodule(n), lora.LoRALinear) for n in names)
    with pytest.raises(ValueError, match="already"):
        lora.add_lora(model, rank=4, alpha=8)
    with pytest.raises(ValueError, match="no linear layer"):
        lora.add_lora(_model(), rank=4, alpha=8, targets=("nothing",))
    layer = lora.LoRALinear(torch.nn.Linear(5, 3))
    assert layer.rank == 8 and layer.scale == 2.0


def test_SC_027_02_only_lora_parameters_train():
    model = _model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    lora.add_lora(model, rank=4, alpha=8)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith(("lora_a", "lora_b")) for n in trainable)
    _train(model)
    after = {k.replace(".base.", "."): v for k, v in model.state_dict().items() if not k.endswith(("lora_a", "lora_b"))}
    assert after.keys() == before.keys()
    assert all(after[k].numpy().tobytes() == v.numpy().tobytes() for k, v in before.items())
    assert any(p.abs().sum() > 0 for n, p in model.named_parameters() if n.endswith("lora_b"))


def test_SC_027_03_merged_matches_unmerged():
    model = _model()
    base = _out(model)
    lora.add_lora(model, rank=4, alpha=8)
    _train(model)
    adapted = _out(model)
    assert (adapted - base).abs().max() > 1e-3
    merged = lora.merge_lora(model)
    assert not any(isinstance(m, lora.LoRALinear) for m in merged.modules())
    assert (_out(merged) - adapted).abs().max() < 1e-5
    assert any(isinstance(m, lora.LoRALinear) for m in model.modules())
    assert torch.equal(_out(model), adapted)
    assert merged.state_dict().keys() == _model().state_dict().keys()


def test_SC_027_04_adapter_belongs_to_one_base(tmp_path):
    model = _model()
    lora.add_lora(model, rank=4, alpha=8)
    _train(model)
    lora.save_adapter(model, tmp_path / "a.pt", "a" * 64)
    data = torch.load(tmp_path / "a.pt", weights_only=True)
    assert data["base_sha256"] == "a" * 64 and data["rank"] == 4
    assert all(k.endswith(("lora_a", "lora_b")) for k in data["state"])
    loaded = lora.load_adapter(_model(), tmp_path / "a.pt", "a" * 64)
    assert torch.equal(_out(loaded), _out(model))
    fresh = _model()
    with pytest.raises(ValueError, match="base"):
        lora.load_adapter(fresh, tmp_path / "a.pt", "b" * 64)
    assert not any(isinstance(m, lora.LoRALinear) for m in fresh.modules())


def test_SC_027_11_a_variant_base_checkpoint_is_refused(tmp_path):
    cls, _ = train_htr._get_v4_model_classes()
    model = cls(num_classes=train_htr.NUM_CLASSES, mid_stride=2, **SMALL)
    torch.save({"arch": train_htr.V4_MODEL_ARCHITECTURE, "model_state_dict": model.state_dict(),
                "variant": model.variant}, tmp_path / "mid2.pt")
    with pytest.raises(ValueError, match="variant"):
        adapt_writer.load_base(tmp_path / "mid2.pt", SMALL["nhead"])


# --- the command ------------------------------------------------------------------------------------


def _image(text: str) -> np.ndarray:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 2)
    img = np.full((h + 40, w + 40), 235, np.uint8)
    cv2.putText(img, text, (20, h + 20), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 30, 2, cv2.LINE_AA)
    return img


def _source(root: Path, name: str, texts, writer: str, pages=4) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    rows = []
    for i, text in enumerate(texts):
        cv2.imencode(".png", _image(text))[1].tofile(str(folder / f"{i}.png"))
        rows.append({"id": f"{name}_{i}", "image": f"{i}.png", "text": text, "writer": writer,
                     "page": f"{name}{i % pages}"})
    (folder / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


WRITER = ["buy milk", "call home", "the red door", "water plants", "go at noon", "send the form", "fix it", "team lunch"]
REPLAY = ["old maps", "green hill", "a quiet road", "nine boats"]


def _setup(tmp_path: Path) -> dict:
    model = _model()
    base = tmp_path / "base.pt"
    torch.save({"arch": train_htr.V4_MODEL_ARCHITECTURE, "version": "4.1", "target_height": 64,
                "model_state_dict": model.state_dict()}, base)
    return {"base": base, "writer": _source(tmp_path, "me", WRITER, "me"),
            "replay": _source(tmp_path, "gen", REPLAY, "other"), "out": tmp_path / "out"}


def _argv(paths, *extra, steps=1):
    return ["--base", str(paths["base"]), "--writer-data", str(paths["writer"]), "--replay", str(paths["replay"]),
            "--steps", str(steps), "--out", str(paths["out"]), "--nhead", "4", "--batch-size", "5", *extra]


def _args(paths, *extra, steps=1):
    return adapt_writer.parse_args(_argv(paths, *extra, steps=steps))


def _fake_cer(monkeypatch, values):
    """Scores in the order they are asked for: writer before, replay before, writer after, replay after."""
    queue = list(values)
    monkeypatch.setattr(adapt_writer, "score", lambda model, records, **kw: (queue.pop(0), 1.0))


def _manifest(path: Path, source: Path, ids) -> Path:
    lines = [{k: v for k, v in x.items() if k not in ("text", "file_sha256")}
             for x in frs.read_source(source) if x["id"] in ids]
    path.write_text(json.dumps({"name": "personal_test", "lines": lines}), encoding="utf-8")
    return path


def test_SC_027_05_personal_test_lines_are_refused(tmp_path):
    paths = _setup(tmp_path)
    test_set = _source(tmp_path, "held", ["secret line one"], "me", pages=1)
    # the same image under another page, as training data
    rows = [json.loads(s) for s in (paths["writer"] / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = _manifest(tmp_path / "personal_test.json", test_set, {"held_0"})
    (paths["writer"] / "x.png").write_bytes((test_set / "0.png").read_bytes())
    extra = {"id": "sneaky", "image": "x.png", "text": "secret line one", "writer": "me", "page": "zz"}
    (paths["writer"] / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*rows, extra]),
                                                 encoding="utf-8")
    with pytest.raises(ValueError, match="sneaky.*personal_test"):
        adapt_writer.run(_args(paths, "--personal-test", str(manifest)))
    assert not paths["out"].exists()
    # a page of the test set, in the replay data
    (paths["writer"] / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    page = _manifest(tmp_path / "page.json", paths["replay"], {"gen_1"})
    with pytest.raises(ValueError, match="personal_test"):
        adapt_writer.run(_args(paths, "--personal-test", str(page)))
    # no manifest: stop unless told there is no such set
    with pytest.raises(ValueError, match="no personal_test manifest"):
        adapt_writer.run(_args(paths, "--personal-test", str(tmp_path / "absent.json")))


def test_SC_027_06_pages_are_held_out_and_batches_are_mostly_writer_lines(tmp_path, monkeypatch):
    paths = _setup(tmp_path)
    lines = frs.read_source(paths["writer"])
    train, val = adapt_writer.split_by_page(lines, 0.25, seed=1)
    assert train and val and len(train) + len(val) == len(lines)
    assert not {x["page"] for x in train} & {x["page"] for x in val}
    assert adapt_writer.split_by_page(lines, 0.25, seed=1) == (train, val)
    with pytest.raises(ValueError, match="pages"):
        adapt_writer.split_by_page([x for x in lines if x["page"] == "me0"], 0.25, seed=1)

    sampler = adapt_writer.batch_sampler(["writer"] * 40 + ["replay"] * 10, [100] * 50, batch_size=10, steps=6, seed=0)
    drawn = [i for batch in sampler for i in batch]
    assert len(drawn) == 60 and sum(i >= 40 for i in drawn) == 12

    rows = [json.loads(s) for s in (paths["writer"] / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["writer"] = "someone else"
    (paths["writer"] / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="one writer"):
        adapt_writer.run(_args(paths, "--no-personal-test"))


def test_SC_027_07_adapter_is_kept_only_if_the_writer_gains(tmp_path, monkeypatch):
    paths = _setup(tmp_path)
    _fake_cer(monkeypatch, [0.5, 0.2, 0.5, 0.3])  # no gain
    report = adapt_writer.run(_args(paths, "--no-personal-test"))
    assert report["kept"] == "general" and not (paths["out"] / "adapter.pt").exists()
    _fake_cer(monkeypatch, [0.5, 0.2, 0.4, 0.3])
    report = adapt_writer.run(_args(paths, "--no-personal-test"))
    assert report["kept"] == "adapter"
    assert report["writer"]["cer_before"] == 0.5 and report["writer"]["cer_after"] == 0.4
    assert report["replay"]["cer_before"] == 0.2 and report["replay"]["cer_after"] == 0.3
    assert report == json.loads((paths["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["writer"]["val_lines"] and "text" not in json.dumps(report)
    lora.load_adapter(_model(), paths["out"] / "adapter.pt", lora.file_sha256(paths["base"]))
    with pytest.raises(ValueError, match="already"):
        adapt_writer.run(_args(paths, "--no-personal-test"))


def test_SC_027_07_a_real_run_without_steps_keeps_the_general_model(tmp_path):
    paths = _setup(tmp_path)
    assert adapt_writer.main(_argv(paths, "--no-personal-test", steps=0)) == 0
    report = json.loads((paths["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["kept"] == "general" and report["writer"]["cer_before"] == report["writer"]["cer_after"]


def test_SC_027_08_private_paths_only(tmp_path, capsys):
    paths = _setup(tmp_path)
    for key in ("out", "writer", "replay"):
        bad = {**paths, key: REPO / "writers" / "me"}
        with pytest.raises(ValueError, match="git"):
            adapt_writer.run(_args(bad, "--no-personal-test"))
    clone = tmp_path / "other_clone"
    (clone / ".git").mkdir(parents=True)
    assert adapt_writer.main(_argv({**paths, "out": clone / "w"}, "--no-personal-test")) == 1
    assert "refused" in capsys.readouterr().err
    assert not (REPO / "writers").exists() and not (clone / "w").exists()
    adapt_writer.require_private(REPO / "eval" / "data" / "writers" / "me", "the output folder")


def test_SC_027_09_merged_reader_is_exported_locally(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    paths = _setup(tmp_path)
    _fake_cer(monkeypatch, [0.5, 0.2, 0.4, 0.2])
    adapt_writer.run(_args(paths, "--no-personal-test", "--export", steps=2))
    export = paths["out"] / "export"
    meta = json.loads((export / "reader.json").read_text(encoding="utf-8"))
    assert meta["metrics_split"] == "writer_validation" and meta["cer"] == 0.4
    model = lora.merge_lora(lora.load_adapter(_model(), paths["out"] / "adapter.pt", lora.file_sha256(paths["base"])))
    x, mask = _input()
    session = ort.InferenceSession(str(export / "reader.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": x.numpy(), "key_padding_mask": mask.numpy()})[0]
    assert np.abs(got - _out(model).softmax(-1).numpy()).max() < 1e-4


def _rows(folder: Path) -> list[dict]:
    return [json.loads(x) for x in (folder / "lines.jsonl").read_text(encoding="utf-8").splitlines()]


def _write_rows(folder: Path, rows) -> None:
    (folder / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _copy(source: Path, target: Path, index: int, name: str, *, scale=1.0, **fields) -> None:
    """Add line ``index`` of ``source`` to ``target``, optionally resized (a near copy)."""
    image = cv2.imdecode(np.fromfile(str(source / f"{index}.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imencode(".png", image)[1].tofile(str(target / name))
    row = {**_rows(source)[index], "id": name, "image": name, **fields}
    _write_rows(target, [*_rows(target), row])


@pytest.mark.parametrize("case", ["same image", "near image", "same page"])
def test_SC_027_06_replay_must_not_hold_writer_lines(tmp_path, case):
    paths = _setup(tmp_path)
    if case == "same page":
        _copy(paths["replay"], paths["replay"], 0, "leak", writer="me", page="me1")
    else:
        _copy(paths["writer"], paths["replay"], 2, "leak", writer="other", page="gen9",
              scale=0.8 if case == "near image" else 1.0)
    with pytest.raises(ValueError, match="leak.*writer data"):
        adapt_writer.run(_args(paths, "--no-personal-test"))
    assert not paths["out"].exists()


@pytest.mark.parametrize("key,scale", [("writer", 1.0), ("writer", 0.8), ("replay", 1.0)])
def test_SC_027_06_copies_must_not_straddle_the_split(tmp_path, key, scale):
    paths = _setup(tmp_path)
    for page in range(1, 4):  # line 0 on every page: whichever page is held out, a copy is trained on
        _copy(paths[key], paths[key], 0, f"copy{page}.png", page=_rows(paths[key])[page]["page"], scale=scale)
    with pytest.raises(ValueError, match="held out"):
        adapt_writer.run(_args(paths, "--no-personal-test"))
    assert not paths["out"].exists()


def test_SC_027_05_the_check_cannot_be_waved_away(tmp_path, monkeypatch):
    paths = _setup(tmp_path)
    test_set = _source(tmp_path, "held", ["secret line one"], "me", pages=1)
    good = _manifest(tmp_path / "pt.json", test_set, {"held_0"})
    with pytest.raises(ValueError, match="exists"):
        adapt_writer.run(_args(paths, "--personal-test", str(good), "--no-personal-test"))
    lines = json.loads(good.read_text(encoding="utf-8"))["lines"]
    for body in ({"name": "real_notes_val", "lines": lines}, {"name": "personal_test", "lines": []}):
        (tmp_path / "bad.json").write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(ValueError, match="not a personal_test manifest"):
            adapt_writer.run(_args(paths, "--personal-test", str(tmp_path / "bad.json")))
    assert not paths["out"].exists()
    _fake_cer(monkeypatch, [0.5, 0.2, 0.5, 0.2] * 3)
    report = adapt_writer.run(_args(paths, "--personal-test", str(good), steps=0))
    assert report["personal_test"] == {"checked": True, "lines": 1}
    report = adapt_writer.run(_args(paths, "--no-personal-test", steps=0))
    assert report["personal_test"] == {"checked": False, "reason": "--no-personal-test"}
    # the default manifest counts even when another one is named or the flag is given
    own = _manifest(tmp_path / "default_manifest.json", paths["writer"], {"me_0"})
    for extra in (["--no-personal-test"], ["--personal-test", str(good)]):
        with pytest.raises(ValueError, match="exists|me_0"):
            adapt_writer.run(_args(paths, *extra, steps=0))
    assert own.is_file()


def _link(link: Path, target: Path) -> None:
    if os.name == "nt":  # a junction needs no special rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def test_SC_027_08_outputs_that_lead_into_a_work_tree_are_refused(tmp_path):
    paths = _setup(tmp_path)
    clone = tmp_path / "clone"
    (clone / ".git").mkdir(parents=True)
    (clone / "leak").mkdir()
    paths["out"].mkdir()
    _link(paths["out"] / "export", clone / "leak")
    with pytest.raises(ValueError, match="git"):
        adapt_writer.run(_args(paths, "--no-personal-test", "--export"))
    assert not list((clone / "leak").iterdir()) and list(paths["out"].iterdir()) == [paths["out"] / "export"]


@pytest.mark.parametrize("key", ["out", "writer", "replay"])
@pytest.mark.parametrize("case", ["repo_to_outside", "repo_alias_to_data", "other_to_outside", "other_alias_to_data",
                                  "chain_through_repo"])
def test_SC_027_08_a_link_in_a_work_tree_is_refused(tmp_path, monkeypatch, case, key):
    paths = _setup(tmp_path)
    repo, other, plain = tmp_path / "repo", tmp_path / "other", tmp_path / "plain"
    for root in (repo, other):
        (root / ".git").mkdir(parents=True)
    monkeypatch.setattr(adapt_writer, "ROOT", repo)
    own_data = repo / "eval" / "data" / "x"
    typed, end = {"repo_to_outside": (repo / "link", plain), "repo_alias_to_data": (repo / "alias", own_data),
                  "other_to_outside": (other / "link", plain), "other_alias_to_data": (other / "alias", own_data),
                  "chain_through_repo": (tmp_path / "start", plain)}[case]
    end.mkdir(parents=True)
    if case == "chain_through_repo":
        _link(repo / "b", end)
        _link(typed, repo / "b")
    else:
        _link(typed, end)
    with pytest.raises(ValueError, match="work tree"):
        adapt_writer.run(_args({**paths, key: typed}, "--no-personal-test"))
    assert not list(end.iterdir())


def test_SC_027_08_dot_dot_is_refused(tmp_path):
    (tmp_path / "sub").mkdir()
    with pytest.raises(ValueError, match=r"refused.*'\.\.'"):
        adapt_writer.require_private(tmp_path / "sub" / ".." / "w", "the output folder")


def test_SC_027_08_a_repository_nested_under_eval_data_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / ".git").mkdir(parents=True)
    (root / "eval" / "data" / "nested" / ".git").mkdir(parents=True)
    monkeypatch.setattr(adapt_writer, "ROOT", root)
    adapt_writer.require_private(root / "eval" / "data" / "writers" / "me", "the output folder")
    for bad in (root / "eval" / "data" / "nested" / "w", root / "eval" / "w"):
        with pytest.raises(ValueError, match="git"):
            adapt_writer.require_private(bad, "the output folder")


def test_SC_027_07_the_report_is_written_before_the_export(tmp_path, monkeypatch):
    paths = _setup(tmp_path)
    _fake_cer(monkeypatch, [0.5, 0.2, 0.4, 0.2])

    def broken(*args, **kwargs):
        raise RuntimeError("no onnx here")

    monkeypatch.setattr(adapt_writer, "export", broken)
    with pytest.raises(RuntimeError, match="no onnx"):
        adapt_writer.run(_args(paths, "--no-personal-test", "--export"))
    report = json.loads((paths["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["kept"] == "adapter" and (paths["out"] / "adapter.pt").is_file()


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def test_SC_027_10_base_checkpoint_cannot_run_code(tmp_path):
    marker = tmp_path / "ran"
    torch.save({"arch": _Payload(str(marker))}, tmp_path / "evil.pt")
    with pytest.raises(ValueError, match="cannot be loaded safely"):
        adapt_writer.load_base(tmp_path / "evil.pt", 4)
    assert not marker.exists()


def test_SC_027_10_a_trainer_checkpoint_loads(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    import random

    import htr_datasets

    def rows(split, n):
        return [{"id": f"iam_{split}_{i:06d}", "writer_id": f"w{i}", "writer_id_known": False, "dataset": "iam",
                 "text": f"line {i}", "is_word_crop": False,
                 "image": htr_datasets._render_text_line(f"line {i}", None, random.Random(i), 64)} for i in range(n)]

    monkeypatch.setattr(htr_datasets, "load_iam_hf",
                        lambda *a, **k: (rows("train", 4), rows("validation", 12), rows("test", 1)))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets, raising=False)
    train_htr.main(["--arch", "masked_conformer_ctc", "--datasets", "iam", "--dataset-shares", "iam=1",
                    "--steps-per-epoch", "1", "--batch-size", "2", "--epochs", "1", "--d-model", "32", "--nhead", "4",
                    "--num-layers", "3", "--dim-feedforward", "64", "--output-dir", str(tmp_path),
                    "--num-workers", "0", "--scheduler", "cosine"])
    for name in ("best_htr_v4.pt", "last_htr_v4.pt"):
        model, checkpoint = adapt_writer.load_base(next(tmp_path.rglob(name)), 4)
        assert checkpoint["arch"] == train_htr.V4_MODEL_ARCHITECTURE
