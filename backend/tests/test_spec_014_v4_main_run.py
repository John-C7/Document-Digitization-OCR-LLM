"""Spec 014 part 5: the main v4 run and the rule that lets v4 replace v3. No training data."""
from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "eval"), str(REPO / "models"), str(REPO / "HTRPipeline")]

import ablate_v4  # noqa: E402
import main_v4  # noqa: E402

NOTEBOOK = REPO / "notebooks" / "train_htr_v4_main_l4_colab.ipynb"


def test_SC_014_22_stage_commands(tmp_path):
    train_htr = pytest.importorskip("train_htr")

    def args(stage, model="C", **kw):
        return train_htr.parse_args(main_v4.command(stage, model, tmp_path, tmp_path / "fonts", **kw)[2:])

    one = args("stage1")
    assert (one.epochs, one.steps_per_epoch, one.lr, one.synthetic_count, one.init_weights, one.resume) == (25, 2000, 1e-3, 60000, None, None)
    assert one.v4_data and not one.no_self_condition and args("stage1", "B").no_self_condition
    with pytest.raises(FileNotFoundError, match="stage 2 needs"):
        args("stage2")
    (tmp_path / "stage1").mkdir()
    (tmp_path / "stage1" / "best_htr_v4.pt").touch()
    two = args("stage2")
    assert two.init_weights == tmp_path / "stage1" / "best_htr_v4.pt" and two.resume is None
    assert (two.lr, two.word_crop_prob, two.calibrate_temp, two.datasets) == (1.5e-4, 0.15, True, "iam,bentham")
    assert two.patience > two.epochs
    (tmp_path / "stage2").mkdir()
    (tmp_path / "stage2" / "last_htr_v4.pt").touch()
    again = args("stage2")
    assert again.resume == tmp_path / "stage2" / "last_htr_v4.pt" and again.init_weights is None
    small = args("stage1", smoke_steps=60)
    assert (small.epochs, small.steps_per_epoch) == (1, 60)
    with pytest.raises(ValueError, match="run B or C"):
        main_v4.command("stage1", "A", tmp_path, tmp_path)


def test_SC_014_22_the_forecast_counts_what_is_left():
    smoke = {s: {"step_seconds": 0.56, "val_seconds": 4.0, "overhead_seconds": 400.0} for s in main_v4.STAGES}
    full = main_v4.remaining_units(smoke, {}, cu_per_hour=2.73)
    assert full == pytest.approx((800 + 45 * 4 + 70_000 * 0.56) / 3600 * 2.73)
    assert full < main_v4.CAP - ablate_v4.RESERVE
    assert main_v4.remaining_units(smoke, {"stage1": 25, "stage2": 10}, cu_per_hour=2.73) < full / 4


def test_SC_014_22_notebook():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    code = ["".join(c["source"]) for c in cells]
    for source in code:
        ast.parse(source)
    assert all(c["outputs"] == [] for c in cells)
    joined = "\n".join(code)
    for part in ("CU_NOW = None", "CU_PER_HOUR = None", "cap=main_v4.CAP", "main_v4.remaining_units(", "main_v4.command(",
                 "release_on_error()", "budget.watch()", "ablate_v4.failing_run(", "budget.stop(", "htr_v4/main", "gate3.json"):
        assert part in joined
    assert "FIRST_DIR" not in joined and "iam_test" not in joined
    assert code[0].index("fallback.start()") < code[0].index("assert ")


def test_SC_014_23_v4_must_be_clearly_better():
    assert main_v4.decide((-0.012, -0.002), 0.10, 0.001)["replace_v3"]
    assert not main_v4.decide((-0.012, 0.0001), 0.10, 0.001)["replace_v3"]
    assert not main_v4.decide((-0.012, -0.002), 0.30, 0.001)["replace_v3"]
    assert not main_v4.decide((-0.012, -0.002), 0.10, 0.006)["replace_v3"]


def test_SC_014_23_the_interval_resamples_blocks_of_rows():
    import numpy as np

    counts = np.arange(40, dtype=float).reshape(10, 4)
    blocks = main_v4.by_block([f"iam_validation_{i:04d}" for i in range(4, 14)], counts)
    assert np.array_equal(blocks, [counts[:4].sum(axis=0), counts[4:].sum(axis=0)])


def test_SC_014_23_compare_reads_both_sets(tmp_path, monkeypatch):
    import numpy as np
    import score_reader

    texts = {"old": "abcx efgx", "new": "abcd efgh"}

    class Fake:
        chars = "x"

        def __init__(self, folder):
            self.name = self.sha = folder.name

        def probs(self, items):
            for _ in items:
                time.sleep(0.002)  # a coarse clock would measure 0
                yield texts[self.name]

    import htr_pipeline.reader.ctc as ctc

    seen = []
    monkeypatch.setattr(score_reader, "Reader", Fake)
    monkeypatch.setattr(score_reader, "load_items", lambda name, fonts=None: seen.append(name) or [{"id": f"x_{i:04d}", "raw": "abcd efgh", "image": np.zeros(1)} for i in range(24)])
    monkeypatch.setattr(ctc, "ctc_best_path", lambda p, chars: (p, 1.0))
    report = main_v4.compare(tmp_path / "old", tmp_path / "new", tmp_path)
    assert seen == ["iam_val_b", "hard_ascii_val"]
    assert report["iam_val_b"]["old"]["cer"] == pytest.approx(2 / 9, abs=1e-4) and report["iam_val_b"]["new"]["cer"] == 0
    assert report["decision"]["cer_clearly_lower"] and report["decision"]["hard_ascii_kept"]
