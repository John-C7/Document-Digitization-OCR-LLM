"""Performance profiling, bounded LRU caching, and cold/warm benchmarks (Section 12)."""
from __future__ import annotations

import hashlib
import json
import statistics
import threading
import time
import tracemalloc
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StageProfile:
    stage: str
    wall_ms: float
    cpu_ms: float
    peak_mem_kb: float | None = None


@dataclass
class PageProfile:
    page_index: int
    total_ms: float
    peak_mem_kb: float | None
    stages: list[StageProfile] = field(default_factory=list)
    cold_start: bool = False
    cache_stats: dict[str, Any] | None = None


class StageProfiler:
    """Collects per-stage wall time, CPU time, and optional peak memory for one page."""

    def __init__(self, page_index: int = 0, *, cold_start: bool = False) -> None:
        self.page_index = page_index
        self.cold_start = cold_start
        self._stages: list[StageProfile] = []
        self._cache_stats: dict[str, Any] | None = None

    def set_cache_stats(self, stats: dict[str, Any]) -> None:
        self._cache_stats = dict(stats)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started_tracer = False
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            started_tracer = True
        t0 = time.perf_counter()
        c0 = time.process_time()
        peak_kb: float | None = None
        try:
            yield
        finally:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            cpu_ms = round((time.process_time() - c0) * 1000.0, 3)
            if started_tracer:
                try:
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    peak_kb = round(peak_bytes / 1024.0, 2)
                finally:
                    tracemalloc.stop()
            self._stages.append(StageProfile(stage=name, wall_ms=wall_ms, cpu_ms=cpu_ms, peak_mem_kb=peak_kb))

    def record(self, name: str, wall_ms: float, cpu_ms: float = 0.0, peak_mem_kb: float | None = None) -> None:
        self._stages.append(
            StageProfile(
                stage=name,
                wall_ms=round(float(wall_ms), 3),
                cpu_ms=round(float(cpu_ms), 3),
                peak_mem_kb=None if peak_mem_kb is None else round(float(peak_mem_kb), 2),
            )
        )

    def finish(self) -> PageProfile:
        total_ms = round(sum(s.wall_ms for s in self._stages), 3)
        mem_samples = [s.peak_mem_kb for s in self._stages if s.peak_mem_kb is not None]
        peak_mem_kb = max(mem_samples) if mem_samples else None
        return PageProfile(
            page_index=self.page_index,
            total_ms=total_ms,
            peak_mem_kb=peak_mem_kb,
            stages=list(self._stages),
            cold_start=self.cold_start,
            cache_stats=dict(self._cache_stats) if self._cache_stats is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.finish())


def make_cache_key(payload: bytes, options: dict[str, Any] | None = None) -> str:
    """Return a deterministic SHA-256 hex digest for raw input bytes and canonical options."""
    canonical = json.dumps(options or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)
    digest.update(canonical)
    return digest.hexdigest()


class BoundedResultCache:
    """Thread-safe LRU cache bounded by both entry count and total byte budget."""

    def __init__(self, max_entries: int = 16, max_bytes: int = 64 * 1024 * 1024) -> None:
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._current_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry[0]

    def put(self, key: str, value: Any, size_bytes: int) -> bool:
        size = int(size_bytes)
        if size < 0:
            raise ValueError("size_bytes must be non-negative.")
        if self._max_entries <= 0 or size > self._max_bytes:
            return False
        with self._lock:
            if key in self._entries:
                _, old_size = self._entries.pop(key)
                self._current_bytes -= old_size
            while self._entries and (
                len(self._entries) >= self._max_entries or self._current_bytes + size > self._max_bytes
            ):
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._current_bytes -= evicted_size
                self._evictions += 1
            self._entries[key] = (value, size)
            self._current_bytes += size
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "entries": len(self._entries),
                "bytes": self._current_bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
            }


def benchmark_cold_vs_warm(fn: Callable[[], Any], *, warm_runs: int = 3) -> dict[str, Any]:
    """Run `fn` once as a cold measurement and `warm_runs` times for warm latency stats."""
    started_tracer = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracer = True
    cold_t0 = time.perf_counter()
    cold_c0 = time.process_time()
    cold_peak_kb: float | None = None
    try:
        fn()
    finally:
        cold_wall_ms = round((time.perf_counter() - cold_t0) * 1000.0, 3)
        cold_cpu_ms = round((time.process_time() - cold_c0) * 1000.0, 3)
        if started_tracer:
            try:
                _, peak_bytes = tracemalloc.get_traced_memory()
                cold_peak_kb = round(peak_bytes / 1024.0, 2)
            finally:
                tracemalloc.stop()

    n_warm = max(0, int(warm_runs))
    samples_ms: list[float] = []
    for _ in range(n_warm):
        t0 = time.perf_counter()
        fn()
        samples_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))

    if samples_ms:
        mean_ms: float | None = round(statistics.fmean(samples_ms), 3)
        min_ms: float | None = min(samples_ms)
        max_ms: float | None = max(samples_ms)
        median_ms: float | None = round(statistics.median(samples_ms), 3)
        speedup_ratio: float | None = round(cold_wall_ms / mean_ms, 3) if mean_ms > 0 else None
    else:
        mean_ms = None
        min_ms = None
        max_ms = None
        median_ms = None
        speedup_ratio = None

    return {
        "cold": {
            "wall_ms": cold_wall_ms,
            "cpu_ms": cold_cpu_ms,
            "peak_mem_kb": cold_peak_kb,
        },
        "warm": {
            "runs": n_warm,
            "samples_ms": samples_ms,
            "mean_ms": mean_ms,
            "min_ms": min_ms,
            "max_ms": max_ms,
            "median_ms": median_ms,
        },
        "speedup_ratio": speedup_ratio,
    }
