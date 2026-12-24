"""The digitization pipeline: preprocess -> detect lines -> read with every engine -> ROVER.

LLM correction is a separate step (correct.py) so it can be run, re-run or compared on a finished
run without repeating OCR. `run_page` reports progress through a callback; api.py streams it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np

from . import coherence, engines, rover, structure, tables
from .cache import (
    CacheStats,
    LocalScanCache,
    SessionLexiconCollector,
    deserialize_hypotheses,
    deserialize_lines,
    get_cache,
    is_static_region_candidate,
    make_tier1_key,
    make_tier3_key,
    serialize_hypotheses,
    serialize_lines,
)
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
    bypass_cache: bool = False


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
    cache_stats: dict[str, Any] | None = None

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


def _array_digest(arr: np.ndarray) -> bytes:
    header = f"{arr.shape}|{arr.dtype}|".encode()
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.digest()


def _engine_fingerprint(eng: object, name: str) -> tuple[str, str, dict[str, Any]]:
    version = str(getattr(eng, "version", "") or "")
    engine_key = f"{name}:{version}"
    model_hash = str(getattr(eng, "model_hash", None) or getattr(eng, "model", "") or "")
    decode_opts: dict[str, Any] = {
        "case_aware": bool(getattr(eng, "case_aware", True)),
        "decoder": getattr(eng, "decoder", None),
        "beam_width": getattr(eng, "beam_width", None),
        "granularity": getattr(eng, "granularity", None),
        "input_height": getattr(eng, "input_height", None),
        "top_k_beams": getattr(eng, "top_k_beams", None),
        "kenlm_path": getattr(eng, "kenlm_path", None) or None,
        "kenlm_alpha": getattr(eng, "kenlm_alpha", None),
        "kenlm_beta": getattr(eng, "kenlm_beta", None),
    }
    return engine_key, model_hash, decode_opts


def _prepare_detector_for_sig(detector_name: str) -> None:
    """Ensure the detector engine is loaded before computing its Tier 1 fingerprint."""
    if detector_name in ("auto", "paddle"):
        paddle = engines.get("paddle")
        if paddle is not None and paddle.ensure_loaded():
            return
        if detector_name == "paddle":
            return
    if detector_name in ("auto", "htr"):
        crnn = engines.get("crnn")
        if crnn is not None:
            crnn.ensure_loaded()


def _detector_model_sig(detector_name: str) -> str:
    payload: dict[str, Any] = {
        "detector": detector_name,
        "paddle_det_model": settings.paddle_det_model,
        "paddle_rec_model": settings.paddle_rec_model,
        "paddle_det_limit_side_len": settings.paddle_det_limit_side_len,
        "paddle_det_limit_type": settings.paddle_det_limit_type,
    }
    if detector_name in ("auto", "paddle"):
        paddle = engines.get("paddle")
        if paddle is not None and getattr(paddle, "state", None) == "ready":
            payload["paddle_version"] = str(getattr(paddle, "version", "") or "")
            payload["paddle_model"] = str(getattr(paddle, "model_hash", None) or getattr(paddle, "model", "") or "")
    if detector_name in ("auto", "htr"):
        crnn = engines.get("crnn")
        if crnn is not None and getattr(crnn, "state", None) == "ready":
            payload["crnn_version"] = str(getattr(crnn, "version", "") or "")
            payload["crnn_model"] = str(getattr(crnn, "model_hash", None) or getattr(crnn, "model", "") or "")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _tier2_allowed_for_engine(name: str, eng: object) -> bool:
    """Disallow Tier 2 static-region caching for HTR-only / case-unaware engines (e.g. CRNN)."""
    return name != "crnn" and bool(getattr(eng, "case_aware", True))


def _crop_line_gray(gray: np.ndarray, line: Line) -> np.ndarray | None:
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = line.crop_box if line.crop_box is not None else line.box
    x0 = max(0, min(w, int(x0)))
    y0 = max(0, min(h, int(y0)))
    x1 = max(x0, min(w, int(x1)))
    y1 = max(y0, min(h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return gray[y0:y1, x0:x1]


def _coherence_cache_key(
    lines: list[ConsensusLine],
    opts: RunOptions,
    sess_lex: frozenset[str] | None,
) -> str:
    line_sig = []
    cands = []
    for line in lines:
        words_sig = []
        for w in line.words:
            words_sig.append({
                "t": w.text,
                "c": round(float(w.conf), 6),
                "f": bool(w.flagged),
                "v": dict(sorted((k, v) for k, v in (w.votes or {}).items())),
                "rc": dict(sorted((k, v) for k, v in (w.raw_confs or {}).items())),
            })
        crnn_hyp = (line.hypotheses or {}).get("crnn")
        alts = [[a, float(s)] for a, s in crnn_hyp.alternatives] if crnn_hyp and crnn_hyp.alternatives else []
        line_sig.append({"id": line.id, "words": words_sig})
        cands.append({"id": line.id, "alts": alts})
    if sess_lex:
        cands.append({"session_lexicon": sorted(sess_lex)})
    return make_tier3_key(
        json.dumps(line_sig, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        cands,
        model_id=opts.coherence_backend,
        preset="coherence",
        mode=f"{opts.coherence_lambda}:{opts.coherence_lock_threshold}:{opts.coherence_min_delta}",
        prompt_version="coherence-v1",
    )


def _apply_coherence_edits(lines: list[ConsensusLine], edits: list[dict[str, Any]]) -> list[ConsensusLine]:
    by_line: dict[int, list[dict[str, Any]]] = {}
    for edit in edits:
        by_line.setdefault(int(edit["line_id"]), []).append(edit)
    out: list[ConsensusLine] = []
    for line in lines:
        new_words = [
            replace(
                w,
                votes=dict(w.votes),
                support=list(w.support),
                raw_confs=dict(w.raw_confs),
                flag_reasons=list(w.flag_reasons),
            )
            for w in line.words
        ]
        for edit in by_line.get(line.id, ()):
            wi = int(edit["word_idx"])
            if 0 <= wi < len(new_words):
                new_words[wi].text = str(edit["replacement"])
        out.append(
            ConsensusLine(
                id=line.id,
                box=line.box,
                quad=line.quad,
                hypotheses=dict(line.hypotheses),
                words=new_words,
                text=" ".join(w.text for w in new_words),
                conf=line.conf,
                region_id=line.region_id,
                reading_order=line.reading_order,
            )
        )
    return out


def run_page(
    index: int,
    bgr,
    opts: RunOptions,
    progress: Progress = _noop,
    cancel_check: Callable[[], None] | None = None,
    cache: LocalScanCache | None = None,
    session_lexicon: SessionLexiconCollector | None = None,
) -> PageResult:
    def _check() -> None:
        if cancel_check is not None:
            cancel_check()

    page_stats = CacheStats()
    if opts.bypass_cache:
        active_cache: LocalScanCache | None = None
    elif cache is not None:
        active_cache = cache if cache.enabled else None
    else:
        default_cache = get_cache()
        active_cache = default_cache if default_cache.enabled else None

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
    det_cached = False
    with _profile_stage(profiler, "detect"):
        det_key: str | None = None
        if active_cache is not None:
            _prepare_detector_for_sig(opts.detector)
            det_key = make_tier1_key(
                _array_digest(prep.color),
                {"detector": opts.detector, "preprocess": asdict(opts.preprocess)},
                engine_name=f"detect:{opts.detector}",
                model_artifact_sha256=_detector_model_sig(opts.detector),
                decode_opts={},
            )
            det_hit = active_cache.get_tier1(det_key, stats=page_stats)
            if det_hit is not None:
                lines, detector = deserialize_lines(det_hit[0])
                det_cached = True
        if not det_cached:
            t_det_call = time.perf_counter()
            lines, detector = detect_lines(prep) if opts.detector == "auto" else detect_lines(prep, detector=opts.detector)
            det_call_ms = (time.perf_counter() - t_det_call) * 1000
            if active_cache is not None:
                det_key = make_tier1_key(
                    _array_digest(prep.color),
                    {"detector": opts.detector, "preprocess": asdict(opts.preprocess)},
                    engine_name=f"detect:{opts.detector}",
                    model_artifact_sha256=_detector_model_sig(opts.detector),
                    decode_opts={},
                )
                active_cache.put_tier1(det_key, serialize_lines(lines, detector), compute_ms=det_call_ms)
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
    progress("detect", "done", {"page": index, "ms": round(timings["detect"]), "lines": len(lines), "detector": detector, "cached": det_cached})

    wanted = []
    for e in dict.fromkeys(opts.engines):
        if not engines.get(e):
            continue
        if opts.weights.get(e, 1.0) <= 0.0 and not opts.run_zero_weight:
            progress(f"read:{e}", "skip", {"page": index, "reason": "weight is 0"})
            continue
        wanted.append(e)
    hyps: dict[str, list[Hypothesis]] = {}

    prep_digest = (_array_digest(prep.color) + _array_digest(prep.enhanced)) if active_cache is not None else b""
    lines_sig = [
        {
            "id": line.id,
            "box": list(line.box),
            "crop_box": list(line.crop_box) if line.crop_box is not None else None,
            "quad": line.quad,
            "segments": line.segments,
        }
        for line in lines
    ] if active_cache is not None else []

    def read(name: str, *, use_stage_profiler: bool = False) -> tuple[str, list[Hypothesis] | None, float]:
        _check()
        eng = engines.get(name)
        progress(f"read:{name}", "start", {"page": index})
        if not eng.ensure_loaded():
            progress(f"read:{name}", "skip", {"page": index, "reason": eng.error})
            return name, None, 0.0
        _check()
        t0 = time.perf_counter()
        if not lines:
            progress(f"read:{name}", "done", {"page": index, "ms": 0})
            return name, [], 0.0

        eng_key: str | None = None
        eng_name_ver = ""
        model_hash = ""
        decode_opts: dict[str, Any] = {}
        if active_cache is not None:
            eng_name_ver, model_hash, decode_opts = _engine_fingerprint(eng, name)
            eng_key = make_tier1_key(
                prep_digest,
                {"preprocess": asdict(opts.preprocess), "lines": lines_sig, "crop_pad": opts.crop_pad},
                engine_name=eng_name_ver,
                model_artifact_sha256=model_hash,
                decode_opts=decode_opts,
            )
            t1_hit = active_cache.get_tier1(eng_key, stats=page_stats)
            if t1_hit is not None:
                normalized = deserialize_hypotheses(t1_hit[0])
                ms = (time.perf_counter() - t0) * 1000
                progress(f"read:{name}", "done", {"page": index, "ms": round(ms), "cached": True, "cache_tier": 1})
                return name, normalized, ms

        # Tier 2 strictly verified static-template / boilerplate region lookup
        # (never applied to HTR-only engines such as CRNN).
        tier2_enabled = active_cache is not None and _tier2_allowed_for_engine(name, eng)
        tier2_hits: dict[int, Hypothesis] = {}
        line_crops: dict[int, np.ndarray] = {}
        if tier2_enabled and active_cache is not None:
            for li, line in enumerate(lines):
                _check()
                crop = _crop_line_gray(prep.gray, line)
                if crop is None or line.flags:
                    continue
                if not is_static_region_candidate(crop):
                    continue
                line_crops[li] = crop
                t2_hit = active_cache.get_tier2(
                    crop,
                    line.box,
                    w,
                    h,
                    engine_name=eng_name_ver,
                    model_artifact_sha256=model_hash,
                    decode_opts=decode_opts,
                    is_static=True,
                    stats=page_stats,
                )
                if t2_hit is not None:
                    restored = deserialize_hypotheses(t2_hit[0])
                    if restored:
                        tier2_hits[li] = restored[0]

        if len(tier2_hits) == len(lines):
            normalized = [tier2_hits[i] for i in range(len(lines))]
            ms = (time.perf_counter() - t0) * 1000
            if active_cache is not None and eng_key is not None:
                active_cache.put_tier1(eng_key, serialize_hypotheses(normalized), compute_ms=ms)
            progress(f"read:{name}", "done", {"page": index, "ms": round(ms), "cached": True, "cache_tier": 2})
            return name, normalized, ms

        missed_idxs = [i for i in range(len(lines)) if i not in tier2_hits]
        missed_lines = [lines[i] for i in missed_idxs] if tier2_hits else lines
        t_call = time.perf_counter()
        if use_stage_profiler and profiler is not None:
            with profiler.stage(f"read:{name}"):
                raw_out = eng.read(prep, missed_lines)
        else:
            raw_out = eng.read(prep, missed_lines)
        call_ms = (time.perf_counter() - t_call) * 1000
        ms = (time.perf_counter() - t0) * 1000
        _check()
        # Pad missing hypothesis slots and NFC-normalize text/tokens to keep engines aligned and comparable.
        missed_norm = [
            _nfc_hypothesis(name, raw_out[pos]) if pos < len(raw_out) else Hypothesis(engine=name, text="", conf=None)
            for pos in range(len(missed_lines))
        ]
        if len(raw_out) < len(missed_lines):
            log.warning("engine %s returned %d hypotheses for %d lines; padded missing slots", name, len(raw_out), len(missed_lines))
        elif len(raw_out) > len(missed_lines):
            log.warning("engine %s returned %d hypotheses for %d lines; truncated extra slots", name, len(raw_out), len(missed_lines))

        if tier2_hits:
            normalized = []
            missed_map = dict(zip(missed_idxs, missed_norm))
            for i in range(len(lines)):
                normalized.append(tier2_hits[i] if i in tier2_hits else missed_map[i])
        else:
            normalized = missed_norm

        if active_cache is not None:
            # Recompute fingerprint after read() in case a custom engine populates metadata lazily.
            eng_name_ver, model_hash, decode_opts = _engine_fingerprint(eng, name)
            eng_key = make_tier1_key(
                prep_digest,
                {"preprocess": asdict(opts.preprocess), "lines": lines_sig, "crop_pad": opts.crop_pad},
                engine_name=eng_name_ver,
                model_artifact_sha256=model_hash,
                decode_opts=decode_opts,
            )
            active_cache.put_tier1(eng_key, serialize_hypotheses(normalized), compute_ms=call_ms)
            if tier2_enabled:
                per_line_ms = call_ms / max(1, len(missed_lines))
                for li, hyp in zip(missed_idxs, missed_norm):
                    _check()
                    crop = line_crops.get(li)
                    if crop is None:
                        continue
                    if hyp.conf is None or hyp.conf < 0.90:
                        continue
                    if hyp.tokens and any(tok.conf is None or tok.conf < 0.90 for tok in hyp.tokens):
                        continue
                    if is_static_region_candidate(crop, hyp.text):
                        active_cache.put_tier2(
                            crop,
                            lines[li].box,
                            w,
                            h,
                            serialize_hypotheses([hyp]),
                            engine_name=eng_name_ver,
                            model_artifact_sha256=model_hash,
                            decode_opts=decode_opts,
                            compute_ms=hyp.ms if hyp.ms > 0 else per_line_ms,
                            is_static=True,
                        )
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
    sess_lex = session_lexicon.lexicon() if session_lexicon is not None else None
    if opts.coherence_rescore:
        _check()
        t_coh = time.perf_counter()
        progress("coherence", "start", {"page": index})
        coh_cached = False
        with _profile_stage(profiler, "coherence"):
            coh_key: str | None = None
            if active_cache is not None:
                coh_key = _coherence_cache_key(result_lines, opts, sess_lex)
                t3_hit = active_cache.get_tier3(coh_key, stats=page_stats)
                if t3_hit is not None:
                    coherence_edits = json.loads(t3_hit[0])
                    result_lines = _apply_coherence_edits(result_lines, coherence_edits)
                    coh_cached = True
            if not coh_cached:
                t_coh_call = time.perf_counter()
                result_lines, raw_edits = coherence.rescore_lines(
                    result_lines,
                    backend=opts.coherence_backend,
                    lam=opts.coherence_lambda,
                    lock_threshold=opts.coherence_lock_threshold,
                    min_delta=opts.coherence_min_delta,
                    lexicon=lexicon(),
                    session_lexicon=sess_lex,
                )
                coh_call_ms = (time.perf_counter() - t_coh_call) * 1000
                coherence_edits = [asdict(e) for e in raw_edits]
                if active_cache is not None and coh_key is not None:
                    active_cache.put_tier3(
                        coh_key,
                        json.dumps(coherence_edits, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                        compute_ms=coh_call_ms,
                        metadata={"backend": opts.coherence_backend},
                    )
        timings["coherence"] = (time.perf_counter() - t_coh) * 1000
        progress("coherence", "done", {"page": index, "ms": round(timings["coherence"]), "edits": len(coherence_edits), "cached": coh_cached})

    if session_lexicon is not None:
        session_lexicon.observe_lines(result_lines)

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

    cache_stats_dict = page_stats.to_dict()
    if profiler is not None:
        profiler.set_cache_stats(cache_stats_dict)
    return PageResult(index=index, width=w, height=h, skew_deg=prep.skew_deg, detector=detector,
                      lines=result_lines, timings_ms={k: round(v, 1) for k, v in timings.items()}, prepared=prep,
                      detection_report=detection_report, quality=prep.quality,
                      applied_stages=list(prep.applied_stages),
                      structure=structure.structure_to_dict(page_structure) if page_structure is not None else None,
                      tables=page_tables,
                      profile=profiler.to_dict() if profiler is not None else None,
                      coherence_edits=coherence_edits,
                      cache_stats=cache_stats_dict)
