"""Unit tests for docdigitize.evaluation."""
from __future__ import annotations

import hashlib
import math
import tracemalloc

import pytest

from docdigitize.evaluation import (
    DatasetManifest,
    DatasetSample,
    bootstrap_ci,
    box_iou,
    config_hash,
    detection_metrics,
    hardware_snapshot,
    reading_order_accuracy,
    run_controlled_ablation,
    sha256_file,
    validate_dataset_splits,
)


def test_dataset_manifest_and_sha256_file(tmp_path):
    img = tmp_path / "sample.bin"
    payload = b"docdigitize-test-payload"
    img.write_bytes(payload)

    digest = sha256_file(img)
    assert digest == hashlib.sha256(payload).hexdigest()

    sample = DatasetSample(
        id="s1",
        split="train",
        image_path=str(img),
        image_sha256=digest,
        ground_truth="Hello world",
        category="printed",
        license="CC-BY-4.0",
        provenance="unit-test",
    )
    manifest = DatasetManifest(
        name="toy",
        version="1.0",
        samples=[sample],
        description="Toy manifest",
        license="CC-BY-4.0",
    )
    assert manifest.name == "toy"
    assert len(manifest.samples) == 1


def test_validate_dataset_splits_clean():
    samples = [
        DatasetSample(id="tr1", split="train", image_sha256="aaa1", ground_truth="Alpha one"),
        DatasetSample(id="tr2", split="train", image_sha256="aaa2", ground_truth="Beta two"),
        DatasetSample(id="va1", split="val", image_sha256="bbb1", ground_truth="Gamma three"),
        DatasetSample(id="te1", split="test", image_sha256="ccc1", ground_truth="Delta four"),
    ]
    report = validate_dataset_splits(samples)
    assert report["ok"] is True
    assert report["total_samples"] == 4
    assert report["splits"] == {"test": 1, "train": 2, "val": 1}
    assert report["duplicate_ids"] == []
    assert report["duplicate_hashes"] == []
    assert report["duplicate_texts"] == []
    assert report["cross_split_leaks"] == []


def test_validate_dataset_splits_detects_duplicates_and_leaks():
    samples = [
        DatasetSample(id="s1", split="train", image_sha256="ABCDEF", ground_truth="Hello   World"),
        DatasetSample(id="s1", split="train", image_sha256="unique1", ground_truth="Different text"),
        DatasetSample(id="s2", split="val", image_sha256="abcdef", ground_truth="Other text"),
        DatasetSample(id="s3", split="test", image_sha256="unique2", ground_truth="  hello world\n"),
    ]
    report = validate_dataset_splits(samples)
    assert report["ok"] is False
    assert report["duplicate_ids"] == ["s1"]
    assert report["duplicate_hashes"] == ["abcdef"]
    assert report["duplicate_texts"] == ["hello world"]

    leak_kinds = {(item["kind"], tuple(item["splits"])) for item in report["cross_split_leaks"]}
    assert ("image_sha256", ("train", "val")) in leak_kinds
    assert ("ground_truth", ("test", "train")) in leak_kinds


def test_box_iou_and_detection_perfect():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0

    boxes = [(0, 0, 10, 10), (20, 20, 40, 40)]
    metrics = detection_metrics(boxes, boxes)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["missed_rate"] == 0.0
    assert metrics["merged_count"] == 0
    assert metrics["split_count"] == 0


def test_detection_metrics_empty_combinations():
    both_empty = detection_metrics([], [])
    assert both_empty["precision"] == 1.0
    assert both_empty["recall"] == 1.0
    assert both_empty["f1"] == 1.0
    assert both_empty["missed_rate"] == 0.0

    no_preds = detection_metrics([], [(0, 0, 10, 10)])
    assert no_preds["fn"] == 1
    assert no_preds["precision"] == 0.0
    assert no_preds["recall"] == 0.0
    assert no_preds["f1"] == 0.0
    assert no_preds["missed_rate"] == 1.0

    no_gt = detection_metrics([(0, 0, 10, 10)], [])
    assert no_gt["fp"] == 1
    assert no_gt["precision"] == 0.0
    assert no_gt["recall"] == 0.0
    assert no_gt["f1"] == 0.0
    assert no_gt["missed_rate"] == 0.0


def test_detection_metrics_merged_split_and_missed():
    gt = [(0, 0, 10, 10), (12, 0, 22, 10), (50, 50, 60, 60)]
    # Pred 0 merges gt[0] and gt[1]; gt[2] is missed.
    pred_merged = [(0, 0, 22, 10)]
    res_merged = detection_metrics(pred_merged, gt)
    assert res_merged["merged_count"] == 1
    assert res_merged["split_count"] == 0
    assert res_merged["fn"] == 3
    assert res_merged["missed_rate"] == 1.0

    # Two preds split one wide gt box.
    gt_wide = [(0, 0, 100, 10)]
    pred_split = [(0, 0, 48, 10), (50, 0, 100, 10)]
    res_split = detection_metrics(pred_split, gt_wide)
    assert res_split["split_count"] == 1
    assert res_split["merged_count"] == 0


@pytest.mark.parametrize("bad_threshold", [0.0, -0.1, 1.1, math.nan, math.inf])
def test_detection_metrics_invalid_threshold(bad_threshold):
    with pytest.raises(ValueError):
        detection_metrics([], [], iou_threshold=bad_threshold)


def test_reading_order_accuracy_cases():
    exact = reading_order_accuracy(["a", "b", "c"], ["a", "b", "c"])
    assert exact == {
        "exact_match": True,
        "matched_count": 3,
        "pairwise_accuracy": 1.0,
        "kendall_tau": 1.0,
    }

    reversed_order = reading_order_accuracy(["c", "b", "a"], ["a", "b", "c"])
    assert reversed_order["exact_match"] is False
    assert reversed_order["matched_count"] == 3
    assert reversed_order["pairwise_accuracy"] == 0.0
    assert reversed_order["kendall_tau"] == -1.0

    partial = reading_order_accuracy(["x", "b", "a", "y"], ["a", "b", "c"])
    assert partial["exact_match"] is False
    assert partial["matched_count"] == 2
    assert partial["pairwise_accuracy"] == 0.0
    assert partial["kendall_tau"] == -1.0

    single_common = reading_order_accuracy(["a", "z"], ["a", "b"])
    assert single_common["matched_count"] == 1
    assert single_common["pairwise_accuracy"] == 1.0
    assert single_common["kendall_tau"] == 1.0


def test_reading_order_accuracy_duplicate_ids_raise():
    with pytest.raises(ValueError):
        reading_order_accuracy(["a", "a", "b"], ["a", "b"])
    with pytest.raises(ValueError):
        reading_order_accuracy(["a", "b"], ["a", "b", "b"])


def test_bootstrap_ci_properties_and_validation():
    empty = bootstrap_ci([])
    assert empty == {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0, "ci": 0.95}

    const = bootstrap_ci([0.5, 0.5, 0.5, 0.5], n_resamples=200, seed=7)
    assert const == {"mean": 0.5, "low": 0.5, "high": 0.5, "n": 4, "ci": 0.95}

    vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]
    first = bootstrap_ci(vals, n_resamples=300, seed=123)
    second = bootstrap_ci(vals, n_resamples=300, seed=123)
    assert first == second
    assert first["low"] <= first["mean"] <= first["high"]
    assert first["n"] == len(vals)

    with pytest.raises(ValueError):
        bootstrap_ci([0.1, math.nan])
    with pytest.raises(ValueError):
        bootstrap_ci([0.1, math.inf])
    with pytest.raises(ValueError):
        bootstrap_ci([0.1], ci=0.0)
    with pytest.raises(ValueError):
        bootstrap_ci([0.1], ci=1.0)
    with pytest.raises(ValueError):
        bootstrap_ci([0.1], n_resamples=0)


def test_config_hash_key_order_invariance():
    a = config_hash({"b": 2, "a": {"y": 1, "x": 0}})
    b = config_hash({"a": {"x": 0, "y": 1}, "b": 2})
    assert a == b
    assert len(a) == 64


def test_hardware_snapshot_safe_fields():
    snap = hardware_snapshot()
    assert {"os", "os_release", "machine", "python_version", "cpu_count"} <= set(snap.keys())
    assert isinstance(snap["python_version"], str)


def test_run_controlled_ablation_and_test_guard():
    configs = [
        {"name": "baseline", "alpha": 0.1},
        {"name": "worse_variant", "alpha": 0.9},
    ]

    def fake_eval(cfg: dict) -> dict:
        return {"cer": 0.05 if cfg["alpha"] < 0.5 else 0.18}

    with pytest.raises(ValueError):
        run_controlled_ablation(
            configs,
            fake_eval,
            dataset_name="bench",
            dataset_version="v1",
            split="test",
        )

    assert not tracemalloc.is_tracing()
    report = run_controlled_ablation(
        configs,
        fake_eval,
        dataset_name="bench",
        dataset_version="v1",
        split="validation",
        seed=99,
    )
    assert not tracemalloc.is_tracing()
    assert report["dataset_name"] == "bench"
    assert report["dataset_version"] == "v1"
    assert report["split"] == "validation"
    assert report["seed"] == 99
    assert "hardware" in report
    assert len(report["results"]) == 2
    assert report["results"][0]["name"] == "baseline"
    assert report["results"][1]["name"] == "worse_variant"
    assert report["results"][1]["metrics"]["cer"] == 0.18
    for item in report["results"]:
        assert len(item["config_hash"]) == 64
        assert item["latency_ms"] >= 0.0
        assert item["peak_memory_kb"] >= 0.0

    allowed = run_controlled_ablation(
        configs[:1],
        fake_eval,
        dataset_name="bench",
        dataset_version="v1",
        split="test",
        allow_test_tuning=True,
    )
    assert allowed["split"] == "test"
    assert len(allowed["results"]) == 1


def test_evaluation_review_regression_guards():
    from docdigitize.evaluation import box_iou, reading_order_accuracy, validate_dataset_splits

    # Disjoint non-empty reading orders score 0.0, not 1.0; empty-vs-empty scores 1.0.
    disjoint = reading_order_accuracy(["x", "y"], ["a", "b"])
    assert disjoint["exact_match"] is False
    assert disjoint["matched_count"] == 0
    assert disjoint["pairwise_accuracy"] == 0.0
    assert disjoint["kendall_tau"] == 0.0
    both_empty = reading_order_accuracy([], [])
    assert both_empty["exact_match"] is True
    assert both_empty["pairwise_accuracy"] == 1.0
    assert both_empty["kendall_tau"] == 1.0

    # Case-insensitive split normalization and stripped sample IDs.
    report = validate_dataset_splits([
        DatasetSample(id="s1 ", split="Train", ground_truth="hello"),
        DatasetSample(id="s1", split="train", ground_truth="world"),
    ])
    assert report["splits"] == {"train": 2}
    assert report["duplicate_ids"] == ["s1"]
    assert report["cross_split_leaks"] == []

    # Non-finite coordinates rejected by box_iou.
    with pytest.raises(ValueError):
        box_iou((0, 0, math.inf, 10), (0, 0, math.inf, 10))
    with pytest.raises(ValueError):
        box_iou((0, 0, math.nan, 10), (0, 0, 10, 10))

    # tracemalloc cleanup on exception and pre-active tracing preservation.
    def boom(_cfg: dict) -> dict:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_controlled_ablation([{"name": "err"}], boom, dataset_name="b", dataset_version="v1")
    assert not tracemalloc.is_tracing()

    tracemalloc.start()
    try:
        res = run_controlled_ablation(
            [{"name": "ok"}], lambda _c: {"cer": 0.1}, dataset_name="b", dataset_version="v1"
        )
        assert tracemalloc.is_tracing()
        assert res["results"][0]["peak_memory_kb"] is None
    finally:
        tracemalloc.stop()
