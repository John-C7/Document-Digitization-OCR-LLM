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
    state = torch.load(last, map_location="cpu", weights_only=False)
    torch.save({**state, "epoch": 0, "history": state["history"][:1]}, last)
    resumed = train("C", "--resume", str(last))
    assert len(resumed) == 2
    assert all(torch.equal(x, y) for x, y in zip(resumed, c[2:], strict=True))
    assert exports == [True] * 3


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
    items = [{"id": str(i), "split": "iam_val_a", "raw": f"line {i} .",
              "image": htr_datasets._render_text_line(f"line {i}.", None, random.Random(i), 64)} for i in range(3)]
    asked = []
    monkeypatch.setattr(score_reader, "load_items", lambda name: asked.append(name) or items)
    monkeypatch.setattr(sys, "argv", ["ablate_v4.py", "compare", "--runs", str(tmp_path)])
    assert ablate_v4.main() == 0
    assert asked == ["iam_val_a"]
    report = json.loads((tmp_path / "gate3.json").read_text(encoding="utf-8"))
    assert set(report["runs"]) == set("ABC") and set(report["gate3"]) == {"B", "C", "model", "final"}


def test_SC_014_18_steps_fit_the_budget():
    smoke = {r: {"step_seconds": 0.25, "val_seconds": 5.0, "overhead_seconds": 300.0} for r in "ABCD"}
    plan = ablate_v4.plan(smoke, cu_per_hour=2.0, cu_used=1.0)
    assert 1.0 + plan["cu_forecast"] * 1.15 <= 12.0
    assert plan["steps_per_epoch"] * plan["epochs"] >= ablate_v4.MIN_STEPS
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
    for part in ("CU_BEFORE_SMOKE = None", "CU_NOW = None", "CU_PER_HOUR = None", "ablate_v4.plan(", "ablate_v4.command(",
                 "htr_v4/ablations", "runtime.unassign()", '"compare"'):
        assert part in joined
    assert "--split\", \"test" not in joined and "iam_test" not in joined
