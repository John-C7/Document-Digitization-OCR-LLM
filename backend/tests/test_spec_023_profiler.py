"""Spec 023: profiler and Pareto report. Tiny files and fake sessions; no model downloads."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "eval")]

import pareto_report  # noqa: E402
import profile_reader  # noqa: E402


class FakeSession:
    def __init__(self, name: str, log: list):
        self.name, self.log = name, log

    def run(self, _outputs, feed):
        self.log.append((self.name, feed["input"].shape))
        return [np.zeros((1, 1, 2), dtype=np.float32)]


def _files(tmp_path: Path, **sizes: int) -> dict[str, Path]:
    out = {}
    for name, size in sizes.items():
        out[name] = tmp_path / f"{name}.onnx"
        out[name].write_bytes(name[0].encode() * size)
    return out


def _fake_profile(models, widths=(64, 128), repeats=4, **kw):
    log: list = []
    ticks = iter(range(10**6))
    rows = profile_reader.profile(models, widths, repeats, 1, warmup=2, clock=lambda: next(ticks) / 1000,
                                  session_factory=lambda path, threads: FakeSession(path.stem, log), **kw)
    return rows, log


def test_SC_023_01_models_take_turns_after_a_warmup(tmp_path):
    rows, log = _fake_profile(_files(tmp_path, a=10, b=10), widths=(64,), repeats=4)
    assert [n for n, _ in log] == ["a", "b", "b", "a"] * 3  # 2 warm-up + 4 timed rounds, order rotating
    assert log[0][1] == (1, 1, 64, 64)
    assert [(r["model"], r["width"]) for r in rows] == [("a", 64), ("b", 64)]
    for r in rows:
        assert r["ms_p10"] <= r["ms"] <= r["ms_p90"] and r["ms"] == pytest.approx(1.0)
        assert r["repeats"] == 4 and r["warmup"] == 2 and r["threads"] == 1
        assert r["ort_version"] and r["cpu"]


def test_SC_023_01_profiles_a_real_onnx_file(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])], "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 64, "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 64, "w"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"random_weights": "true"})
    path = tmp_path / "tiny.onnx"
    onnx.save(model, str(path))
    rows = profile_reader.profile({"tiny": path}, [96], 3, 1)
    assert rows[0]["random_weights"] and rows[0]["ms"] >= 0 and rows[0]["width"] == 96


def test_SC_023_02_size_and_hash_come_from_the_file(tmp_path):
    models = _files(tmp_path, a=3 * 2**20, b=2**20)
    (tmp_path / "b.onnx.data").write_bytes(b"0" * 2**20)
    (tmp_path / "reader.json").write_text(json.dumps({"mib": 99, "input_height": 32}))
    rows, log = _fake_profile(models, widths=(64,))
    assert {r["model"]: r["mib"] for r in rows} == {"a": 3.0, "b": 2.0}
    assert rows[0]["sha256"] == hashlib.sha256(models["a"].read_bytes()).hexdigest()
    assert rows[0]["file"] == "a.onnx" and log[0][1] == (1, 1, 32, 64)  # height from reader.json


def _eval_file(tmp_path: Path, row: dict, cer: float, name="e.json", set_name="iam_val_b") -> Path:
    rates = {"spaced": {"cer": cer + 0.5}, "joined": {"cer": cer}}
    path = tmp_path / name
    path.write_text(json.dumps({"set": set_name, "lines": 7, "model_sha256": row["sha256"], "beam_width": 10,
                                "greedy": rates, "beam": rates}))
    return path


def test_SC_023_03_cer_comes_only_from_saved_eval_output(tmp_path):
    rows, _ = _fake_profile(_files(tmp_path, a=10, b=20), widths=(64,))
    rows[1]["cer"] = 0.001  # typed into the profile file: discarded
    good = _eval_file(tmp_path, rows[0], 0.25)
    other_set = _eval_file(tmp_path, rows[1], 0.1, "o.json", set_name="iam_test")
    a, b = pareto_report.attach_cer(rows, [good, other_set], set_name="iam_val_b")
    assert (a["cer"], a["cer_dataset"], a["cer_split"]) == (0.25, "IAM", "validation B")
    assert (a["cer_decoder"], a["cer_view"], a["cer_lines"], a["cer_source"]) == ("greedy", "joined", 7, "e.json")
    assert b["cer"] is None
    with pytest.raises(ValueError, match="disagree"):
        pareto_report.attach_cer(rows, [good, _eval_file(tmp_path, rows[0], 0.3, "f.json")], set_name="iam_val_b")


def test_SC_023_04_a_missing_cer_stays_not_measured(tmp_path):
    rows, _ = _fake_profile(_files(tmp_path, a=10, b=20), widths=(64,))
    rows = pareto_report.attach_cer(rows, [_eval_file(tmp_path, rows[0], 0.25)], set_name="iam_val_b")
    rows[1]["ms"] = rows[0]["ms"] * 10
    marked = pareto_report.pareto(rows)
    assert [r["dominated"] for r in marked] == [False, None]
    text = pareto_report.render(marked)
    assert "not measured" in text and "IAM validation B" in text


def test_SC_023_05_random_weights_are_flagged_and_get_no_cer(tmp_path):
    rows, _ = _fake_profile(_files(tmp_path, a=10, b=20), widths=(64,), random_weights=("b",))
    assert [r["random_weights"] for r in rows] == [False, True]
    rows = pareto_report.attach_cer(rows, [_eval_file(tmp_path, rows[1], 0.2)], set_name="iam_val_b")
    assert rows[1]["cer"] is None
    text = pareto_report.render(pareto_report.pareto(rows, keys=("ms", "mib")))
    assert "random weights" in next(line for line in text.splitlines() if line.startswith("| b "))
    with pytest.raises(ValueError, match="unknown"):
        _fake_profile(_files(tmp_path, a=10), random_weights=("typo",))


def test_SC_023_06_dominated_rows_are_marked():
    base = {"width": 64, "threads": 1, "cpu": "c", "ort_version": "1", "cer_dataset": "IAM",
            "cer_split": "validation B", "cer_decoder": "greedy", "cer_view": "joined"}
    rows = [{**base, "model": m, "cer": c, "ms": t, "mib": s}
            for m, c, t, s in (("best", 0.1, 10, 5), ("worse", 0.2, 10, 5), ("trade", 0.3, 5, 5), ("same", 0.1, 10, 5))]
    rows.append({**base, "model": "wider", "width": 128, "cer": 0.9, "ms": 99, "mib": 9})
    rows.append({**base, "model": "test-split", "cer_split": "test", "cer": 0.9, "ms": 99, "mib": 9})
    marked = pareto_report.pareto(rows)
    assert {r["model"]: r["dominated"] for r in marked} == {
        "best": False, "worse": True, "trade": False, "same": False, "wider": False, "test-split": False}
    assert marked[1]["dominated_by"] == ["best", "same"]
    assert "dominated" not in rows[0]  # the input is not changed
