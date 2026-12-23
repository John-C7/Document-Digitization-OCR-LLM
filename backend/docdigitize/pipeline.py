"""The digitization pipeline: preprocess -> detect lines -> read with every engine -> ROVER.

LLM correction is a separate step (correct.py) so it can be run, re-run or compared on a finished
run without repeating OCR. `run_page` reports progress through a callback; api.py streams it.
"""
from __future__ import annotations

import logging
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from . import coherence, engines, rover, structure, tables
from .config import DEFAULT_WEIGHTS, settings
from .errors import InputError
from .imaging import ImageQualityReport, Prepared, PreprocessOptions, preprocess
from .layout import (
    DetectionReport,
    ProjectionFallbackDetector,
    group_lines,
    safe_crop_box,
    segments_from_boxes,
    validate_lines,
)
from .model import ConsensusLine, Hypothesis, Line, Token
from .profiling import StageProfiler

log = logging.getLogger("docdigitize.pipeline")

Progress = Callable[[str, str, dict], None]   # (stage, status "start"|"done"|"skip", details)


@dataclass
class RunOptions:
    preprocess: PreprocessOptions = field(default_factory=PreprocessOptions)
    engines: list[str] = field(default_factory=lambda: list(DEFAULT_WEIGHTS))
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    run_zero_weight: bool = False  # set True to load/run engines even when their weight is 0.0
    detector: str = "auto"         # auto | paddle | htr | projection
    crop_pad: int = 4
    flag_below: float = rover.FLAG_BELOW
    analyze_structure: bool = True
    detect_tables: bool = False
    max_workers: int | None = None
    profile: bool = False
    coherence_rescore: bool = False
    coherence_backend: str = "ngram"
    coherence_lambda: float = 0.35
    coherence_lock_threshold: float = 0.85
    coherence_min_delta: float = 0.15
    multiview_retry_below: float | None = None


@dataclass
class PageResult:
    index: int
    width: int
    height: int
    skew_deg: float
    detector: str
    lines: list[ConsensusLine]
    timings_ms: dict[str, float]
    prepared: Prepared
    detection_report: DetectionReport | None = None
    quality: ImageQualityReport | None = None
    applied_stages: list[str] = field(default_factory=list)
    structure: dict | None = None
    tables: list[dict] = field(default_factory=list)
    profile: dict | None = None
    coherence_edits: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text)


@lru_cache(maxsize=1)
def lexicon() -> frozenset[str]:
    p = settings.lexicon_path
    if not p.exists():
        return frozenset()
    return frozenset(w.strip().casefold() for w in p.read_text(encoding="utf-8", errors="ignore").split())


def _noop(stage: str, status: str, details: dict) -> None:
    pass


def detect_lines(prep: Prepared, *, detector: str = "auto") -> tuple[list[Line], str]:
    if detector == "projection":
        return ProjectionFallbackDetector().detect(prep), "Projection fallback"
    if detector in ("auto", "paddle"):
        paddle = engines.get("paddle")
        if paddle and paddle.ensure_loaded():
            return paddle.detect(prep), paddle.label + " det"
        if detector == "paddle":
            raise InputError("PaddleOCR detector is not available.")
    if detector in ("auto", "htr"):
        crnn = engines.get("crnn")
        if crnn and crnn.ensure_loaded():  # fallback: the HTR word detector, words clustered into lines
            return group_lines(segments_from_boxes(crnn.detect_words(prep.enhanced))), "HTR word detector"
        if detector == "htr":
            raise InputError("HTR word detector is not available.")
    if detector == "auto":
        return ProjectionFallbackDetector().detect(prep), "Projection fallback"
    raise InputError(f"Unknown detector: {detector!r}.")


def _nfc_hypothesis(engine_name: str, hyp: Hypothesis) -> Hypothesis:
    text = unicodedata.normalize("NFC", hyp.text) if hyp.text else ""
    tokens = [
        Token(text=unicodedata.normalize("NFC", tok.text), conf=tok.conf, box=tok.box)
        if tok.text
        else tok
        for tok in hyp.tokens
    ]
    alternatives = [
        (unicodedata.normalize("NFC", alt_text), float(alt_score))
        for alt_text, alt_score in hyp.alternatives
    ]
    return Hypothesis(
        engine=engine_name,
        text=text,
        conf=hyp.conf,
        tokens=tokens,
        ms=hyp.ms,
        alternatives=alternatives,
    )


def _profile_stage(profiler: StageProfiler | None, name: str):
    return profiler.stage(name) if profiler is not None else nullcontext()


def run_page(index: int, bgr, opts: RunOptions, progress: Progress = _noop,
             cancel_check: Callable[[], None] | None = None) -> PageResult:
    def _check() -> None:
        if cancel_check is not None:
            cancel_check()

    profiler = StageProfiler(page_index=index) if opts.profile else None
    timings: dict[str, float] = {}
    _check()
    t = time.perf_counter()
    progress("preprocess", "start", {"page": index})
    with _profile_stage(profiler, "preprocess"):
        prep = preprocess(bgr, opts.preprocess)
    timings["preprocess"] = (time.perf_counter() - t) * 1000
    progress("preprocess", "done", {"page": index, "ms": round(timings["preprocess"]), "skew_deg": prep.skew_deg})

    _check()
    t = time.perf_counter()
    progress("detect", "start", {"page": index})
    with _profile_stage(profiler, "detect"):
        lines, detector = detect_lines(prep) if opts.detector == "auto" else detect_lines(prep, detector=opts.detector)
        h, w = prep.gray.shape[:2]
        all_boxes = [line.box for line in lines]
        detection_report = validate_lines(lines, w, h, prep.gray)
        flags_by_line: dict[int, list[str]] = {}
        for issue in detection_report.issues:
            if issue.line_id is not None:
                flags_by_line.setdefault(issue.line_id, [])
                if issue.kind not in flags_by_line[issue.line_id]:
                    flags_by_line[issue.line_id].append(issue.kind)
        for line in lines:
            line.crop_box = safe_crop_box(line.box, all_boxes, w, h, pad=opts.crop_pad)
            line.flags = flags_by_line.get(line.id, [])
        page_structure = None
        if opts.analyze_structure and lines:
            lines, page_structure = structure.order_lines(lines, w, h, page_index=index)
            for ro_idx, line in enumerate(lines):
                line.region_id = page_structure.line_regions.get(line.id)
                line.reading_order = ro_idx
    timings["detect"] = (time.perf_counter() - t) * 1000
    progress("detect", "done", {"page": index, "ms": round(timings["detect"]), "lines": len(lines), "detector": detector})

    wanted = []
    for e in dict.fromkeys(opts.engines):
        if not engines.get(e):
            continue
        if opts.weights.get(e, 1.0) <= 0.0 and not opts.run_zero_weight:
            progress(f"read:{e}", "skip", {"page": index, "reason": "weight is 0"})
            continue
        wanted.append(e)
    hyps: dict[str, list[Hypothesis]] = {}

    def read(name: str, *, use_stage_profiler: bool = False) -> tuple[str, list[Hypothesis] | None, float]:
        _check()
        eng = engines.get(name)
        progress(f"read:{name}", "start", {"page": index})
        if not eng.ensure_loaded():
            progress(f"read:{name}", "skip", {"page": index, "reason": eng.error})
            return name, None, 0.0
        _check()
        t0 = time.perf_counter()
        if use_stage_profiler and profiler is not None:
            with profiler.stage(f"read:{name}"):
                raw_out = eng.read(prep, lines) if lines else []
        else:
            raw_out = eng.read(prep, lines) if lines else []
        ms = (time.perf_counter() - t0) * 1000
        _check()
        # Pad missing hypothesis slots and NFC-normalize text/tokens to keep engines aligned and comparable.
        normalized = [
            _nfc_hypothesis(name, raw_out[i]) if i < len(raw_out) else Hypothesis(engine=name, text="", conf=None)
            for i in range(len(lines))
        ]
        if len(raw_out) < len(lines):
            log.warning("engine %s returned %d hypotheses for %d lines; padded missing slots", name, len(raw_out), len(lines))
        elif len(raw_out) > len(lines):
            log.warning("engine %s returned %d hypotheses for %d lines; truncated extra slots", name, len(raw_out), len(lines))
        progress(f"read:{name}", "done", {"page": index, "ms": round(ms)})
        return name, normalized, ms

    configured_workers = opts.max_workers if opts.max_workers is not None else settings.max_ocr_workers
    effective_workers = max(1, min(len(wanted), configured_workers)) if wanted else 1
    if effective_workers <= 1:
        for name in wanted:
            _check()
            name, out, ms = read(name, use_stage_profiler=True)
            _check()
            if out is not None:
                hyps[name] = out
                timings[f"read:{name}"] = ms
    else:
        # tracemalloc is process-global, so record worker timings without starting/stopping it concurrently.
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            for name, out, ms in pool.map(read, wanted):
                _check()
                if out is not None:
                    hyps[name] = out
                    timings[f"read:{name}"] = ms
                    if profiler is not None:
                        profiler.record(f"read:{name}", ms)

    _check()
    t = time.perf_counter()
    progress("rover", "start", {"page": index})
    with _profile_stage(profiler, "rover"):
        case_aware = {name: engines.get(name).case_aware for name in hyps}
        result_lines = []
        for i, line in enumerate(lines):
            _check()
            per_line = {name: hs[i] for name, hs in hyps.items()}
            words = rover.vote(per_line, opts.weights, case_aware, lexicon(), flag_below=opts.flag_below)
            rover.sentence_case_fix(words, case_aware)
            conf = sum(w.conf for w in words) / len(words) if words else 0.0
            result_lines.append(ConsensusLine(id=line.id, box=line.box, quad=line.quad, hypotheses=per_line,
                                              words=words, text=" ".join(w.text for w in words), conf=round(conf, 3),
                                              region_id=line.region_id, reading_order=line.reading_order))
    timings["rover"] = (time.perf_counter() - t) * 1000
    progress("rover", "done", {"page": index, "ms": round(timings["rover"])})

    if opts.multiview_retry_below is not None and result_lines and hyps:
        def _needs_retry(rl: ConsensusLine, threshold: float) -> bool:
            if rl.conf < threshold:
                return True
            if len(rl.hypotheses) == 1:
                only_hyp = next(iter(rl.hypotheses.values()))
                if only_hyp.conf is not None and only_hyp.conf < threshold:
                    return True
            return False

        low_idxs = [i for i, rl in enumerate(result_lines) if _needs_retry(rl, opts.multiview_retry_below)]
        if low_idxs:
            _check()
            t_mv = time.perf_counter()
            progress("multiview_retry", "start", {"page": index, "lines": len(low_idxs)})
            with _profile_stage(profiler, "multiview_retry"):
                import cv2

                alt_enhanced = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(prep.normalized)
                alt_binary = cv2.adaptiveThreshold(
                    alt_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
                )
                alt_prep = Prepared(
                    original=prep.original,
                    color=prep.color,
                    gray=prep.gray,
                    normalized=prep.normalized,
                    enhanced=alt_enhanced,
                    binary=alt_binary,
                    skew_deg=prep.skew_deg,
                    stages=dict(prep.stages),
                    applied_stages=list(prep.applied_stages),
                    quality=prep.quality,
                    views=dict(prep.views),
                )
                low_lines = [lines[i] for i in low_idxs]
                updated_idxs: set[int] = set()
                for name in list(hyps):
                    _check()
                    eng = engines.get(name)
                    if eng is None:
                        continue
                    try:
                        retry_out = eng.read(alt_prep, low_lines)
                    except Exception as ex:
                        log.warning("multiview retry failed for engine %s: %s", name, ex)
                        continue
                    _check()
                    for pos, li in enumerate(low_idxs):
                        if pos >= len(retry_out):
                            continue
                        cand = _nfc_hypothesis(name, retry_out[pos])
                        orig = hyps[name][li]
                        if (
                            cand.text
                            and cand.conf is not None
                            and orig.conf is not None
                            and cand.conf > orig.conf
                        ):
                            hyps[name][li] = cand
                            updated_idxs.add(li)
                if updated_idxs:
                    case_aware = {name: engines.get(name).case_aware for name in hyps}
                    for li in sorted(updated_idxs):
                        per_line = {name: hs[li] for name, hs in hyps.items()}
                        words = rover.vote(per_line, opts.weights, case_aware, lexicon(), flag_below=opts.flag_below)
                        rover.sentence_case_fix(words, case_aware)
                        conf = sum(wd.conf for wd in words) / len(words) if words else 0.0
                        line = lines[li]
                        result_lines[li] = ConsensusLine(
                            id=line.id, box=line.box, quad=line.quad, hypotheses=per_line,
                            words=words, text=" ".join(wd.text for wd in words), conf=round(conf, 3),
                            region_id=line.region_id, reading_order=line.reading_order,
                        )
            timings["multiview_retry"] = (time.perf_counter() - t_mv) * 1000
            progress("multiview_retry", "done", {"page": index, "ms": round(timings["multiview_retry"])})

    coherence_edits: list[dict] = []
    if opts.coherence_rescore:
        _check()
        t_coh = time.perf_counter()
        progress("coherence", "start", {"page": index})
        with _profile_stage(profiler, "coherence"):
            result_lines, raw_edits = coherence.rescore_lines(
                result_lines,
                backend=opts.coherence_backend,
                lam=opts.coherence_lambda,
                lock_threshold=opts.coherence_lock_threshold,
                min_delta=opts.coherence_min_delta,
                lexicon=lexicon(),
            )
            coherence_edits = [asdict(e) for e in raw_edits]
        timings["coherence"] = (time.perf_counter() - t_coh) * 1000
        progress("coherence", "done", {"page": index, "ms": round(timings["coherence"]), "edits": len(coherence_edits)})

    page_tables: list[dict] = []
    if opts.detect_tables:
        _check()
        t_tbl = time.perf_counter()
        progress("tables", "start", {"page": index})
        with _profile_stage(profiler, "tables"):
            detected = tables.detect_tables(prep.gray, lines=lines, page_w=w, page_h=h)
            _check()
            if detected:
                associated = tables.associate_lines_to_tables(detected, result_lines)
                page_tables = [tables.table_to_dict(tbl) for tbl in associated]
        timings["tables"] = (time.perf_counter() - t_tbl) * 1000
        progress("tables", "done", {"page": index, "ms": round(timings["tables"]), "tables": len(page_tables)})
    return PageResult(index=index, width=w, height=h, skew_deg=prep.skew_deg, detector=detector,
                      lines=result_lines, timings_ms={k: round(v, 1) for k, v in timings.items()}, prepared=prep,
                      detection_report=detection_report, quality=prep.quality,
                      applied_stages=list(prep.applied_stages),
                      structure=structure.structure_to_dict(page_structure) if page_structure is not None else None,
                      tables=page_tables,
                      profile=profiler.to_dict() if profiler is not None else None,
                      coherence_edits=coherence_edits)
