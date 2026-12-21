"""Unit tests for profiling, bounded LRU caching, and cold/warm benchmarks (Section 12)."""
from __future__ import annotations

import threading
import time
import tracemalloc

import pytest

from docdigitize.profiling import (
    BoundedResultCache,
    PageProfile,
    StageProfiler,
    benchmark_cold_vs_warm,
    make_cache_key,
)


def test_stage_profiler_timing_and_to_dict():
    was_tracing = tracemalloc.is_tracing()
    profiler = StageProfiler(page_index=2, cold_start=True)
    with profiler.stage("preprocess"):
        _ = [i for i in range(1000)]
        time.sleep(0.005)
    profiler.record("detect", wall_ms=12.5, cpu_ms=4.0, peak_mem_kb=256.0)

    profile = profiler.finish()
    assert isinstance(profile, PageProfile)
    assert profile.page_index == 2
    assert profile.cold_start is True
    assert len(profile.stages) == 2
    assert profile.stages[0].stage == "preprocess"
    assert profile.stages[0].wall_ms >= 0.0
    assert profile.stages[1].stage == "detect"
    assert profile.stages[1].wall_ms == 12.5
    assert profile.total_ms == round(profile.stages[0].wall_ms + 12.5, 3)
    if not was_tracing:
        assert profile.stages[0].peak_mem_kb is not None
        assert not tracemalloc.is_tracing()

    as_dict = profiler.to_dict()
    assert as_dict["page_index"] == 2
    assert as_dict["cold_start"] is True
    assert [s["stage"] for s in as_dict["stages"]] == ["preprocess", "detect"]
    assert as_dict["peak_mem_kb"] == profile.peak_mem_kb


def test_stage_profiler_preserves_preactive_tracemalloc():
    started_here = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_here = True
    try:
        profiler = StageProfiler(page_index=0)
        with profiler.stage("work"):
            _ = bytearray(1024)
        assert tracemalloc.is_tracing() is True
        profile = profiler.finish()
        assert profile.stages[0].peak_mem_kb is None
        assert profile.peak_mem_kb is None
    finally:
        if started_here and tracemalloc.is_tracing():
            tracemalloc.stop()


def test_make_cache_key_determinism_and_sensitivity():
    k1 = make_cache_key(b"image-bytes", {"b": 2, "a": 1})
    k2 = make_cache_key(b"image-bytes", {"a": 1, "b": 2})
    assert k1 == k2
    assert len(k1) == 64

    assert make_cache_key(b"other-bytes", {"a": 1, "b": 2}) != k1
    assert make_cache_key(b"image-bytes", {"a": 1, "b": 3}) != k1
    assert make_cache_key(b"image-bytes", None) != k1
    # Length-prefix prevents boundary collisions
    assert make_cache_key(b"ab", {"c": 1}) != make_cache_key(b"a", {"b": 1, "c": 1})


def test_bounded_result_cache_lru_and_bytes_cap():
    cache = BoundedResultCache(max_entries=2, max_bytes=100)
    assert cache.get("missing") is None
    assert cache.stats()["misses"] == 1

    assert cache.put("a", "val_a", 40) is True
    assert cache.put("b", "val_b", 40) is True
    # Touch "a" so "b" becomes least recently used
    assert cache.get("a") == "val_a"
    assert cache.stats()["hits"] == 1

    # Exceeds max_entries -> evicts "b"
    assert cache.put("c", "val_c", 40) is True
    assert cache.get("b") is None
    assert cache.get("a") == "val_a"
    assert cache.get("c") == "val_c"
    assert cache.stats()["evictions"] == 1

    # Exceeds max_bytes -> evicts "a" (LRU after "c" hit)
    assert cache.put("d", "val_d", 70) is True
    assert cache.get("a") is None
    assert cache.get("c") is None
    assert cache.get("d") == "val_d"
    st = cache.stats()
    assert st["entries"] == 1
    assert st["bytes"] == 70

    # Replace existing key updates byte total without inflating entry count
    assert cache.put("d", "val_d2", 50) is True
    st = cache.stats()
    assert st["entries"] == 1
    assert st["bytes"] == 50

    # Oversized item rejected without evicting existing entries
    assert cache.put("huge", "x", 101) is False
    assert cache.get("d") == "val_d2"

    # Negative size rejected
    with pytest.raises(ValueError):
        cache.put("neg", "x", -1)

    cache.clear()
    assert cache.stats()["entries"] == 0
    assert cache.stats()["bytes"] == 0

    zero_cache = BoundedResultCache(max_entries=0, max_bytes=100)
    assert zero_cache.put("k", "v", 1) is False


def test_bounded_result_cache_thread_safety():
    cache = BoundedResultCache(max_entries=8, max_bytes=1024)
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            for i in range(100):
                key = f"k_{tid}_{i % 12}"
                cache.put(key, i, 16)
                _ = cache.get(key)
                st = cache.stats()
                assert st["entries"] <= 8
                assert st["bytes"] <= 1024
        except BaseException as ex:
            errors.append(ex)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
    assert not errors


def test_benchmark_cold_vs_warm():
    calls = 0

    def work() -> int:
        nonlocal calls
        calls += 1
        time.sleep(0.015 if calls == 1 else 0.001)
        return calls

    report = benchmark_cold_vs_warm(work, warm_runs=3)
    assert calls == 4
    assert report["cold"]["wall_ms"] >= 0.0
    assert report["cold"]["cpu_ms"] >= 0.0
    assert report["warm"]["runs"] == 3
    assert len(report["warm"]["samples_ms"]) == 3
    assert report["warm"]["min_ms"] <= report["warm"]["median_ms"] <= report["warm"]["max_ms"]
    assert report["speedup_ratio"] is not None
    assert report["speedup_ratio"] > 0

    # warm_runs=0 edge case
    zero_report = benchmark_cold_vs_warm(lambda: 1, warm_runs=0)
    assert zero_report["warm"]["runs"] == 0
    assert zero_report["warm"]["samples_ms"] == []
    assert zero_report["warm"]["mean_ms"] is None
    assert zero_report["speedup_ratio"] is None


def test_benchmark_cold_vs_warm_preserves_preactive_tracemalloc():
    started_here = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_here = True
    try:
        report = benchmark_cold_vs_warm(lambda: bytearray(256), warm_runs=1)
        assert tracemalloc.is_tracing() is True
        assert report["cold"]["peak_mem_kb"] is None
    finally:
        if started_here and tracemalloc.is_tracing():
            tracemalloc.stop()
