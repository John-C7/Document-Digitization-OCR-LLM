"""Page-level multi-process parallelism (SC-018-03).

Processes multi-page documents across up to 2 worker processes with partitioned ORT/Paddle/OMP
thread counts (e.g. 2 workers x 2 intra-op threads on 4-core/8-thread CPUs). Avoids intra-page
tiling or seam cuts and replays Tier-4 `SessionLexiconCollector` / `WriterProfile` updates
deterministically in page order after workers finish.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from .cache import SessionLexiconCollector, WriterProfile
from .config import settings
from .jobs import Cancelled
from .pipeline import PageResult, Progress, RunOptions, _noop, run_page

log = logging.getLogger("docdigitize.parallel_pages")

_ENV_FORWARD_KEYS = (
    "HTR_MODELS_DIR",
    "ONNX_DET_MODEL_PATH",
    "DOCDIGITIZE_READER_PRECISION",
    "FAST_DETECTOR",
    "PADDLE_DET_MODEL",
    "PADDLE_REC_MODEL",
    "BEAM_LEXICON_RESCORE",
    "BEAM_LEXICON_MARGIN",
    "BEAM_LEXICON_PENALTY",
    "OCR_CACHE_ENABLED",
    "OCR_CACHE_DIR",
)


def available_ram_mb() -> float:
    """Return available physical RAM in MiB, or a conservative high fallback if unavailable."""
    try:
        import psutil

        return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def choose_page_workers(
    num_pages: int,
    requested: int | None = None,
    *,
    min_ram_mb: int = 1536,
    max_cap: int = 2,
) -> int:
    """Select safe worker process count respecting page count, explicit cap, and free RAM."""
    if num_pages < 2:
        return 1
    req = requested if requested is not None else int(getattr(settings, "page_workers", 1))
    if req <= 1:
        return 1
    avail = available_ram_mb()
    if avail > 0.0 and avail < float(min_ram_mb):
        log.info("Free RAM %.0f MB < %d MB; keeping page_workers=1", avail, min_ram_mb)
        return 1
    return max(1, min(int(max_cap), int(num_pages), int(req)))


def _threads_per_worker(num_workers: int) -> int:
    logical = os.cpu_count() or 4
    # On a 4-physical-core / 8-thread CPU with 2 workers, allocate 2 threads per worker.
    physical_est = max(1, logical // 2) if logical >= 4 else logical
    return max(1, physical_est // max(1, num_workers))


def _init_page_worker(threads_per_worker: int, env_map: dict[str, str]) -> None:
    """Top-level picklable worker initializer configuring thread budgets and model paths."""
    for key, val in env_map.items():
        if val:
            os.environ[key] = val
    t_str = str(max(1, int(threads_per_worker)))
    os.environ["DOCDIGITIZE_ORT_THREADS"] = t_str
    os.environ["CRNN_LINE_WORKERS"] = "1"
    os.environ["PADDLE_CPU_THREADS"] = t_str
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"


def _run_single_page_worker(index: int, bgr: np.ndarray, opts: RunOptions) -> PageResult:
    """Top-level picklable per-page entry point executed inside a worker process."""
    return run_page(index, bgr, opts)


def _replay_writer_observations(
    pages: list[PageResult],
    *,
    session_lexicon: SessionLexiconCollector | None,
    writer_profile: WriterProfile | None,
) -> None:
    active_writer: WriterProfile | None = writer_profile
    if active_writer is None and isinstance(session_lexicon, WriterProfile):
        active_writer = session_lexicon
    for page in pages:
        if session_lexicon is not None:
            session_lexicon.observe_lines(page.lines)
        if active_writer is not None and active_writer is not session_lexicon:
            active_writer.observe_lines(page.lines)
        if active_writer is not None:
            paired_total = 0
            paired_agreed = 0
            for rl in page.lines:
                hc = rl.hypotheses.get("crnn")
                hp = rl.hypotheses.get("paddle")
                if hc and hp and hc.text.strip() and hp.text.strip():
                    paired_total += 1
                    if hc.text.strip().casefold() == hp.text.strip().casefold():
                        paired_agreed += 1
            if paired_total:
                active_writer.record_page_agreement(total_lines=paired_total, agreed_lines=paired_agreed)
    if active_writer is not None and active_writer.cache is not None:
        try:
            active_writer.save()
        except Exception:
            log.exception("writer profile %s was not saved after parallel replay", active_writer.writer_id)


def run_pages(
    pages_bgr: list[np.ndarray],
    opts: RunOptions,
    *,
    progress: Progress = _noop,
    cancel_check: Callable[[], None] | None = None,
    session_lexicon: SessionLexiconCollector | None = None,
    writer_profile: WriterProfile | None = None,
    max_workers: int | None = None,
) -> list[PageResult]:
    """Process pages sequentially or across a bounded `ProcessPoolExecutor` with RAM safety."""
    if not pages_bgr:
        return []
    req_workers = max_workers if max_workers is not None else opts.page_workers
    eff_workers = choose_page_workers(len(pages_bgr), req_workers)

    if eff_workers <= 1:
        return [
            run_page(
                i,
                img,
                opts,
                progress,
                cancel_check=cancel_check,
                session_lexicon=session_lexicon,
                writer_profile=writer_profile,
            )
            for i, img in enumerate(pages_bgr)
        ]

    if cancel_check is not None:
        cancel_check()

    env_map: dict[str, str] = {k: os.environ[k] for k in _ENV_FORWARD_KEYS if k in os.environ}
    threads = _threads_per_worker(eff_workers)
    results_by_idx: dict[int, PageResult] = {}

    pool = ProcessPoolExecutor(
        max_workers=eff_workers,
        initializer=_init_page_worker,
        initargs=(threads, env_map),
    )
    cancelled = False
    try:
        futures: dict[Any, int] = {}
        for i, img in enumerate(pages_bgr):
            if cancel_check is not None:
                cancel_check()
            fut = pool.submit(_run_single_page_worker, i, img, opts)
            futures[fut] = i
        for fut in as_completed(futures):
            if cancel_check is not None:
                cancel_check()
            res = fut.result()
            results_by_idx[res.index] = res
            progress("page", "done", {"page": res.index, "lines": len(res.lines), "detector": res.detector})
    except Cancelled:
        cancelled = True
        for f in futures:
            f.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not cancelled:
            pool.shutdown(wait=True)

    ordered = [results_by_idx[i] for i in range(len(pages_bgr))]
    _replay_writer_observations(
        ordered,
        session_lexicon=session_lexicon,
        writer_profile=writer_profile,
    )
    return ordered
