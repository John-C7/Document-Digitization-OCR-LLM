"""Spec 014 part 4: the ablation runs, Gate 3 and the notebook. Tiny random models, no training data."""
from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "eval"), str(REPO / "models"), str(REPO / "HTRPipeline")]

import ablate_v4  # noqa: E402

NOTEBOOK = REPO / "notebooks" / "ablate_htr_v4_l4_colab.ipynb"
SMALL = ["--d-model", "32", "--nhead", "4", "--num-layers", "3", "--dim-feedforward", "64"]


def test_SC_014_16_commands_differ_only_in_the_model(tmp_path):
    train_htr = pytest.importorskip("train_htr")
    parsed = {}
    for run in ablate_v4.RUNS:
        cmd = ablate_v4.command(run, tmp_path / run, tmp_path, steps_per_epoch=10)
        parsed[run] = vars(train_htr.parse_args(cmd[2:]))
    differs = {k for k in parsed["A"] if len({str(p[k]) for p in parsed.values()}) > 1}
    assert differs == {"arch", "no_self_condition", "stem", "interctc_weight", "output_dir", "run_name"}
    assert all(p["v4_data"] for p in parsed.values())
    assert [parsed[r]["interctc_weight"] for r in "ABCD"] == [0.3, 0.3, 0.2, 0.2]
    assert "--resume" not in cmd
    (tmp_path / "D").mkdir()
    (tmp_path / "D" / "last_htr_v4.pt").touch()
    assert ablate_v4.command("D", tmp_path / "D", tmp_path, steps_per_epoch=10)[-2:] == ["--resume", str(tmp_path / "D" / "last_htr_v4.pt")]


@pytest.mark.parametrize("extra", [["--no-self-condition"], ["--stem", "convnext"]])
def test_SC_014_16_v4_options_are_refused_for_v3(extra):
    train_htr = pytest.importorskip("train_htr")
    with pytest.raises(SystemExit):
        train_htr.parse_args(["--arch", "conformer_ctc", *extra])


@pytest.mark.parametrize("options", [{"self_condition": False}, {"stem": "convnext"}])
def test_SC_014_16_every_v4_variant_ignores_padding(options):
    torch = pytest.importorskip("torch")
    import train_htr

    torch.manual_seed(0)
    model = train_htr._get_v4_model_classes()[0](
        num_classes=96, d_model=32, nhead=4, num_layers=6, dim_feedforward=64, **options).eval()
    assert model.aux_after == ((3,) if options.get("self_condition") is False else (2, 4))
    x = torch.full((2, 1, 64, 256), 0.5)
    x[0, :, :, :96], x[1] = torch.rand(1, 64, 96) - 0.5, torch.rand(1, 64, 256) - 0.5
    mask = torch.zeros(2, 64, dtype=torch.bool)
    mask[0, 24:] = True
    with torch.no_grad():
        batch = model(x, mask)
        alone = model(x[:1, :, :, :96], mask[:1, :24])
    assert batch.shape == (64, 2, 96)
    assert float((alone[:, 0] - batch[:24, 0]).abs().max()) < 1e-4


def test_SC_014_16_runs_see_the_same_lines_also_after_a_resume(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import htr_datasets
    import train_htr

    def rows(split, n):
        return [{"id": f"iam_{split}_{i:06d}", "writer_id": str(i), "writer_id_known": False, "text": f"line {i}", "dataset": "iam",
                 "is_word_crop": False, "image": htr_datasets._render_text_line(f"line {i}", None, random.Random(i), 64)}
                for i in range(n)]

    monkeypatch.setattr(htr_datasets, "load_iam_hf", lambda *a, **k: (rows("train", 6), rows("validation", 12), rows("test", 2)))
    monkeypatch.setattr(train_htr, "_import_htr_datasets", lambda: htr_datasets)
    exports = []
    monkeypatch.setattr(train_htr, "export_onnx_and_meta",
                        lambda *a, **k: exports.append(k["v4_data"]) or {"architecture": k["architecture"]})
    seen: list = []
    forward = train_htr._forward_model

    def spy(model, images, key_padding_mask=None, *, return_aux=False):
        if return_aux:
            seen.append(images.clone())
        return forward(model, images, key_padding_mask, return_aux=return_aux)

    monkeypatch.setattr(train_htr, "_forward_model", spy)

    def train(run, *extra):
        seen.clear()
        train_htr.main([*ablate_v4.RUNS[run], *SMALL, "--datasets", "iam", "--dataset-shares", "iam=1", "--steps-per-epoch", "2",
                        "--batch-size", "2", "--epochs", "2", "--scheduler", "cosine", "--augment-v3", "--num-workers", "0",
                        "--output-dir", str(tmp_path / run), *extra])
        return list(seen)

    a, c = train("A"), train("C")
    assert len(a) == len(c) == 4
    assert all(torch.equal(x, y) for x, y in zip(a, c, strict=True))
    history = json.loads((tmp_path / "C" / "history.json").read_text(encoding="utf-8"))
    assert all(row["train_seconds"] > 0 and row["val_seconds"] > 0 for row in history)

    last = tmp_path / "C" / "last_htr_v4.pt"
    uninterrupted = torch.load(last, map_location="cpu", weights_only=False)["model_state_dict"]
    save = train_htr._save_checkpoint

    def die_after_first_epoch(state, path):
        save(state, path)
        if path.name.startswith("last"):
            raise KeyboardInterrupt

    elsewhere = ("--output-dir", str(tmp_path / "killed"))
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(train_htr, "_save_checkpoint", die_after_first_epoch)
        train("C", *elsewhere)
    train("C", *elsewhere, "--resume", str(tmp_path / "killed" / last.name))
    weights = torch.load(tmp_path / "killed" / last.name, map_location="cpu", weights_only=False)["model_state_dict"]
    assert all(torch.equal(weights[k], v) for k, v in uninterrupted.items())  # dropout and SpecAugment included

    state = torch.load(last, map_location="cpu", weights_only=False)
    torch.save({**state, "epoch": 0, "history": state["history"][:1]}, last)
    resumed = train("C", "--resume", str(last))
    assert len(resumed) == 2
    assert all(torch.equal(x, y) for x, y in zip(resumed, c[2:], strict=True))
    assert exports == [True] * 4


def _run(errors, ms=70.0, seeds=(42,), lines=400):
    """``errors`` character edits in total, spread over lines of 50 characters and 10 words."""
    counts = np.tile([0.0, 50.0, 0.0, 10.0], (lines, 1))
    counts[: errors % lines, 0] += 1
    counts[:, 0] += errors // lines
    return {"counts": {s: counts for s in seeds}, "ms": ms}


def test_SC_014_17_gate_keeps_what_helps():
    # 20,000 characters: 20 edits are 0.10 pp
    runs = {"A": _run(1000), "B": _run(1001), "C": _run(940), "D": _run(935)}
    result = ablate_v4.gate3(runs)
    assert (result["B"]["keep"], result["C"]["keep"], result["D"]["keep"]) == (True, True, False)
    assert (result["model"], result["final"]) == ("C", True)

    slow = ablate_v4.gate3({**runs, "C": _run(940, ms=81.0)})
    assert not slow["C"]["keep"]
    assert slow["D"]["against"] == "B" and slow["D"]["keep"] and slow["model"] == "D"

    harmed = ablate_v4.gate3({**runs, "B": _run(1300)})
    assert not harmed["B"]["keep"] and harmed["model"] is None
    assert not harmed["C"]["keep"] and not harmed["D"]["keep"]  # better than a collapsed B is not good
    assert harmed["final"]
    alone = ablate_v4.gate3({"A": _run(1000), "B": _run(1001)})
    assert alone["B"]["keep"] and alone["model"] == "B" and "C" not in alone


def test_SC_014_17_a_close_result_needs_a_second_seed():
    one = ablate_v4.gate3({"A": _run(1000), "B": _run(1000), "C": _run(975)})
    assert one["C"]["needs_second_seed"] and not one["C"]["keep"] and not one["final"]
    seeds = (42, 43)
    two = ablate_v4.gate3({"A": _run(1000), "B": _run(1000, seeds=seeds), "C": _run(975, seeds=seeds)})
    assert two["C"]["keep"] and two["final"]


def test_SC_014_17_compare_reads_exported_runs(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    import htr_datasets
    import score_reader
    import train_htr

    for run in "ABC":
        torch.manual_seed(ord(run))
        args = train_htr.parse_args([*ablate_v4.RUNS[run], *SMALL, "--export-only"])
        model, arch, version = train_htr._build_model_from_args(args, 64)
        train_htr.export_onnx_and_meta(model, tmp_path / f"{run}-s42", cer=1, wer=1, dataset_name="none", target_height=64,
                                       architecture=arch, version=version, granularity="line", v4_data=True)
        assert json.loads((tmp_path / f"{run}-s42" / "reader.json").read_text(encoding="utf-8"))["spaced_punctuation"] is False
    items = [{"id": str(i), "split": "iam_val_b", "raw": f"line {i} .",
              "image": htr_datasets._render_text_line(f"line {i}.", None, random.Random(i), 64)} for i in range(3)]
    asked = []
    monkeypatch.setattr(score_reader, "load_items", lambda name, fonts=None: asked.append(name) or items)
    monkeypatch.setattr(sys, "argv", ["ablate_v4.py", "compare", "--runs", str(tmp_path), "--fonts-dir", str(tmp_path)])
    assert ablate_v4.main() == 0
    assert asked == ["iam_val_b", "hard_ascii_val"]
    report = json.loads((tmp_path / "gate3.json").read_text(encoding="utf-8"))
    assert set(report["hard_ascii_val_cer"]) == {"A-s42", "B-s42", "C-s42"}
    assert set(report["runs"]) == set("ABC") and set(report["gate3"]) == {"B", "C", "model", "final"}


def test_SC_014_18_steps_fit_the_budget():
    smoke = {r: {"step_seconds": 0.25, "val_seconds": 5.0, "overhead_seconds": 300.0} for r in "ABCD"}
    plan = ablate_v4.plan(smoke, cu_per_hour=2.0, cu_used=1.0)
    assert 1.0 + plan["cu_forecast"] * 1.15 <= 12.0
    assert plan["steps_per_epoch"] * plan["epochs"] >= ablate_v4.MIN_STEPS
    late = ablate_v4.plan(smoke, cu_per_hour=2.0, cu_used=5.0)
    assert 5.0 + late["cu_forecast"] + ablate_v4.GATE3_CU <= ablate_v4.CAP - ablate_v4.RESERVE  # Gate 3 still fits before the stop
    with pytest.raises(ValueError, match="fewer than"):
        ablate_v4.plan(smoke, cu_per_hour=2.0, cu_used=11.0)
    with pytest.raises(ValueError, match="smoke"):
        ablate_v4.plan({"A": smoke["A"]}, cu_per_hour=2.0, cu_used=1.0)


def test_SC_014_18_notebook_is_valid_and_asks_for_the_numbers():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "L4"
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for source in code:
        ast.parse(source)
    assert all(c["outputs"] == [] for c in nb["cells"] if c["cell_type"] == "code")
    joined = "\n".join(code)
    for part in ("release_on_error()", "budget.watch()", "fallback.start()", "CU_NOW = None", "CU_PER_HOUR = None", "ablate_v4.forecast(", "ablate_v4.command(",
                 "htr_v4/ablations", "runtime.unassign()", "budget.stop(", '"compare"', "cap=CAP", "ablate_v4.failing"):
        assert part in joined
    setup = code[0]
    assert setup.index("fallback.cancel()") < setup.index("fallback.start()") < setup.index("assert ")  # any failure releases the GPU
    assert "--split\", \"test" not in joined and "iam_test" not in joined


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def _budget(tmp_path, balance=50.0, **kw):
    clock, released = Clock(), []
    b = ablate_v4.Budget(tmp_path / "budget.json", balance=balance, cu_per_hour=2.0, clock=clock,
                         release=lambda: released.append(1), **kw)
    return b, clock, released


def test_SC_014_18_units_add_up_across_sessions_and_stop_before_the_cap(tmp_path):
    b, clock, released = _budget(tmp_path, idle_seconds=1e9)
    clock.now = 3600
    b.tick()
    assert b.used == pytest.approx(2.0) and not released
    b, _, _ = _budget(tmp_path, balance=49.0)  # the balance lags: keep our own higher count
    assert b.used == pytest.approx(2.0)
    b, clock, released = _budget(tmp_path, balance=45.0, idle_seconds=1e9)  # the balance fell further: use it
    assert b.used == pytest.approx(5.0)
    clock.now = 3.24 * 3600
    b.tick()
    assert not released
    clock.now = 3.26 * 3600
    b.tick()
    b.tick()
    assert released == [1] and b.used < ablate_v4.CAP
    with pytest.raises(RuntimeError, match="used up"):
        b.start([sys.executable, "-c", ""], tmp_path / "x.log")
    assert "used up" in json.loads((tmp_path / "budget.json").read_text(encoding="utf-8"))["stopped"]
    assert _budget(tmp_path, balance=38.0)[2] == [1]  # a new session cannot go on


def test_SC_014_18_an_idle_gpu_is_released_but_a_busy_one_is_not(tmp_path):
    b, clock, released = _budget(tmp_path)
    process = b.start([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")
    clock.now = ablate_v4.IDLE_SECONDS + 60
    b.tick()
    assert not released
    b.kill()
    assert process.poll() is not None
    clock.now += ablate_v4.IDLE_SECONDS - 60
    b.tick()
    assert not released
    clock.now += 120
    b.tick()
    assert released == [1]


def test_SC_014_18_a_stop_kills_the_run_and_always_releases(tmp_path, monkeypatch):
    b, _, released = _budget(tmp_path)
    process = b.start([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")

    def full(*_):
        raise OSError("Drive is full")

    monkeypatch.setattr(ablate_v4, "write_json", full)
    with pytest.raises(OSError):
        b.stop("test")
    assert process.poll() is not None and released == [1]


def test_SC_014_18_a_failed_command_shows_its_error(tmp_path):
    b, _, _ = _budget(tmp_path)
    with pytest.raises(RuntimeError, match="the reason"):
        b.run([sys.executable, "-c", "raise SystemExit('the reason')"], tmp_path / "logs" / "x.log")
    b.run([sys.executable, "-c", "print('fine')"], tmp_path / "logs" / "x.log")
    assert "fine" in (tmp_path / "logs" / "x.log").read_text(encoding="utf-8")


def test_SC_014_16_synthetic_lines_are_rendered_once(tmp_path, monkeypatch):
    import htr_datasets
    import train_htr

    def lines(seed):
        return htr_datasets.SyntheticHandwritingDataset(size=3, seed=seed, v4_text=True)

    first = train_htr._render_once(lines(1), tmp_path)
    monkeypatch.setattr(htr_datasets, "_render_text_line", None)  # rendering again would fail
    again = train_htr._render_once(lines(1), tmp_path)
    assert [r["text"] for r in again] == [r["text"] for r in first]
    assert all(np.array_equal(a["image"], b["image"]) for a, b in zip(again, first, strict=True))
    with pytest.raises(TypeError):
        train_htr._render_once(lines(2), tmp_path)


def test_SC_014_19_the_gate_counts_only_if_the_control_fails():
    import learning_gate

    v3, good, bad = {1: 2.29, 2: 2.50}, {1: 2.07, 2: 2.31}, {1: 2.85, 2: 2.77}
    assert learning_gate.verdict({"v3": v3, "v4": good, "control": bad}) == "pass"
    assert learning_gate.verdict({"v3": v3, "v4": bad, "control": bad}) == "fail"
    assert learning_gate.verdict({"v3": v3, "v4": {1: 2.07, 2: 2.70}, "control": bad}) == "fail"  # every seed counts
    assert learning_gate.verdict({"v3": v3, "v4": good, "control": {1: 2.85, 2: 2.55}}) == "invalid"
    assert learning_gate.verdict({"v3": v3, "v4": {1: float("nan"), 2: 2.3}, "control": bad}) == "fail"
    with pytest.raises(SystemExit):
        learning_gate.parse_args(["--fonts-dir", ".", "--steps", "100"])


def test_SC_014_19_the_control_has_the_old_normalisation(tmp_path):
    torch = pytest.importorskip("torch")
    import learning_gate

    small = {"d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "dropout": 0.0, "drop_path": 0.0}
    norms = {name: {type(m).__name__ for m in learning_gate.build(name, small).stem.modules()} for name in ("v4", "control")}
    assert "MaskedGroupNorm2d" in norms["v4"] and "MaskedGroupNorm2d" not in norms["control"]
    stem = learning_gate.build("control", small).stem  # as in 4.0: no norm on the shortcut, convolutions with a bias
    assert all(isinstance(b.norm_skip.norm, torch.nn.Identity) and b.skip.bias is not None for b in stem.blocks)
    lines = learning_gate.lines([None], 6)
    assert [t for _, _, t in lines] == [t for _, _, t in learning_gate.lines([None], 6)]
    before = torch.get_num_threads()
    log = learning_gate.train("control", 1, 2, lines[:4], lines[4:], small, batch=2)
    torch.set_num_threads(before)
    assert log[-1]["step"] == 2 and log[-1]["val_loss"] > 0


def test_SC_014_20_a_collapsing_run_is_stopped(tmp_path):
    def history(*cers):
        return [{"epoch": i, "val_cer": c} for i, c in enumerate(cers, start=1)]

    assert not ablate_v4.failing(history(1.0, 0.9))  # too early to say
    assert not ablate_v4.failing(history(0.794, 0.650, 0.509))  # run A
    for collapsed in ((1.0, 0.9006, 0.8983), (0.9995, 0.7875, 0.7555, 0.60), (1.0, 0.93, float("nan"))):
        assert "epoch 3" in ablate_v4.failing(history(*collapsed))

    b, _, released = _budget(tmp_path)
    with pytest.raises(RuntimeError, match="too high"):
        b.run([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log", check=lambda: "too high", every=0.05)
    assert b._process.poll() is not None and not released  # the notebook's error handler releases the GPU
    b.run([sys.executable, "-c", "print(1)"], tmp_path / "x.log", check=lambda: "", every=0.05)


def test_SC_014_20_the_steps_are_fixed_and_a_run_must_fit():
    timing = {"step_seconds": 0.29, "val_seconds": 8.0, "overhead_seconds": 200.0}
    first = {"epochs": 8, "steps_per_epoch": 1029}
    cu = ablate_v4.forecast(timing, first, cu_per_hour=2.73)
    assert cu == pytest.approx((200 + 8 * (8 + 1029 * 0.29)) / 3600 * 2.73)
    assert ablate_v4.fits(cu, left=cu + ablate_v4.GATE3_CU)
    assert not ablate_v4.fits(cu, left=cu + ablate_v4.GATE3_CU - 0.01)


def test_SC_014_20_run_a_is_copied_whole_or_not_at_all(tmp_path):
    source, target = tmp_path / "old", tmp_path / "new" / "A-s42"
    source.mkdir()
    (source / "reader.onnx").write_bytes(b"model")
    with pytest.raises(FileNotFoundError):
        ablate_v4.reuse(source, target)
    assert not target.exists()
    for name in ("reader.json", "history.json"):
        (source / name).write_text("{}", encoding="utf-8")
    ablate_v4.reuse(source, target)
    ablate_v4.reuse(source, target)
    assert sorted(p.name for p in target.iterdir()) == ["history.json", "reader.json", "reader.onnx"]


def test_SC_014_20_an_interrupted_export_is_not_judged(tmp_path):
    for name, files in (("B-s42", ("reader.onnx", "reader.json")), ("C-s42", ("reader.onnx",)), ("D-s42", ())):
        (tmp_path / name).mkdir()
        for file in files:
            (tmp_path / name / file).write_bytes(b"")
    assert [d.name for d in ablate_v4.finished(tmp_path)] == ["B-s42"]


def test_SC_014_20_the_notebook_repeats_b_then_c():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    joined = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "CAP = 11" in joined and "ablate_v4.reuse(" in joined
    assert "ablate_v4.plan(" not in joined and 'FIRST_DIR / "plan.json"' in joined
    assert "needs_second_seed" in joined
    assert joined.index('train("B")') < joined.index('["B"]["keep"]') < joined.index('train("C")')
