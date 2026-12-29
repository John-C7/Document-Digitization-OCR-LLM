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

from . import coherence, engines, lexicon_post, onnx_det, router, rover, structure, tables
from .cache import (
    CacheStats,
    LocalScanCache,
    SessionLexiconCollector,
    WriterProfile,
    deserialize_hypotheses,
    deserialize_lines,
    get_cache,
    is_static_region_candidate,
    make_tier1_key,
    make_tier3_key,
    serialize_hypotheses,
    serialize_lines,
)
from .config import DEFAULT_WEIGHTS, effective_weights, settings
from .errors import InputError
from .imaging import ImageQualityReport, Prepared, PreprocessOptions, preprocess
from .jobs import Cancelled
from .layout import (
    DetectionReport,
    ProjectionFallbackDetector,
    _axis_quad,
    group_lines,
    is_single_line_strip,
    reject_edge_marks,
    rescue_missing_lines,
    safe_crop_box,
    segments_from_boxes,
    validate_lines,
    validate_lines_fallback_reason,
)
from .model import ConsensusLine, Hypothesis, Line, Token
from .profiling import StageProfiler

log = logging.getLogger("docdigitize.pipeline")

# Part of every Tier 1 key. Raise it when detection or text handling (textnorm.py) changes what an
# engine's stored result would look like, so results cached by older code are not reused.
READ_VERSION = "3"

Progress = Callable[[str, str, dict], None]   # (stage, status "start"|"done"|"skip", details)


@dataclass
class RunOptions:
    preprocess: PreprocessOptions = field(default_factory=PreprocessOptions)
    engines: list[str] = field(default_factory=lambda: list(DEFAULT_WEIGHTS))
    weights: dict[str, float] | None = None
    run_zero_weight: bool = False  # set True to load/run engines even when their weight is 0.0
    detector: str = "auto"         # auto | paddle | htr | htr_det | onnx_db | projection
    routing_mode: str = "all"      # all | cascade
    cascade_conf_thresh: float = 0.90
    cascade_word_conf_thresh: float = 0.70
    cascade_margin_thresh: float = 0.03
    crop_pad: int = 4
    flag_below: float = rover.FLAG_BELOW
    analyze_structure: bool = True
    detect_tables: bool = False
    max_workers: int | None = None
    page_workers: int | None = None
    profile: bool = False
    coherence_rescore: bool = False
    coherence_backend: str = "ngram"
    coherence_lambda: float = 0.35
    coherence_lock_threshold: float = 0.85
    coherence_min_delta: float = 0.15
    dictionary_postprocess: bool = False
    dictionary_scope: str = "uncertain"  # uncertain | all
    multiview_retry_below: float | None = None
    bypass_cache: bool = False
    writer_id: str | None = None

    @property
    def crnn_votes(self) -> bool:
        """Whether this run reads with the CRNN. If not, it is not loaded and must not affect the run."""
        return "crnn" in self.engines and ((self.weights or {}).get("crnn", 1.0) > 0.0 or self.run_zero_weight)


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


def _single_line_strip_line(prep: Prepared) -> Line:
    h, w = prep.gray.shape[:2]
    quad = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
    seg = {"box": (0, 0, w, h), "quad": quad, "text": "", "score": None, "words": []}
    return Line(id=0, box=(0, 0, w, h), quad=quad, segments=[seg])


def _try_onnx_db_detect(prep: Prepared) -> tuple[list[Line] | None, str | None]:
    """Cached native ONNX Runtime DBNet detector (PP-OCRv6_small_det primary), with RapidOCR fallback."""
    if onnx_det.resolve_onnx_det_path() is not None:
        try:
            segs, det_name = onnx_det.detect_segments_onnx(prep.color)
            if not segs:
                return [], det_name
            segs, _ = reject_edge_marks(segs, prep.gray)
            return group_lines(segs), det_name
        except Exception as ex:
            log.warning("native onnx_det failed: %s", ex)
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
    except Exception:
        return None, "rapidocr_unavailable"
    try:
        engine = RapidOCR()
        dt_boxes, _ = engine(prep.color, use_det=True, use_cls=False, use_rec=False)
        if not dt_boxes:
            return [], None
        segs = []
        for poly in dt_boxes:
            arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            xs, ys = arr[:, 0], arr[:, 1]
            box = (int(np.floor(xs.min())), int(np.floor(ys.min())), int(np.ceil(xs.max())), int(np.ceil(ys.max())))
            segs.append({"box": box, "quad": arr.tolist(), "text": "", "score": None, "words": []})
        segs, _ = reject_edge_marks(segs, prep.gray)
        return group_lines(segs), None
    except Exception as ex:
        log.warning("optional onnx_db detector failed: %s", ex)
        return None, f"onnx_db_error:{type(ex).__name__}"


def _is_line_mode(crnn: object | None) -> bool:
    """True for a CRNN that reads whole, cased lines and so needs no word boxes from Paddle."""
    return (
        crnn is not None
        and getattr(crnn, "granularity", "word") == "line"
        and bool(getattr(crnn, "case_aware", False))
    )


def detect_lines(
    prep: Prepared,
    *,
    detector: str = "auto",
    detect_only: bool = False,
    line_mode_fast: bool = True,
) -> tuple[list[Line], str]:
    # The fast paths below are for runs that read with a line-mode CRNN; others keep Paddle's detection.
    fast = detector == "auto" and line_mode_fast and _is_line_mode(engines.get("crnn"))
    # SC-012-01: Single-line strip short-circuit before any 2D neural detector. Only when the choice
    # is ours, and never for the v1 word-mode CRNN, which reads the word boxes Paddle finds.
    if fast and is_single_line_strip(prep):
        return [_single_line_strip_line(prep)], "single_line_fastpath"

    eff_detector = detector
    if detector == "auto":
        cfg_fast = str(getattr(settings, "fast_detector", "auto") or "auto").lower()
        if cfg_fast in ("onnx_db", "htr_det", "projection", "paddle"):
            eff_detector = cfg_fast

    h, w = prep.gray.shape[:2]

    def _with_fallback(cand_lines: list[Line], label: str) -> tuple[list[Line], str]:
        reason = validate_lines_fallback_reason(cand_lines, w, h, prep.gray)
        if reason is None:
            return cand_lines, label
        paddle = engines.get("paddle")
        if paddle and paddle.ensure_loaded():
            log.info("Fast detector %s fell back to %s (%s)", label, paddle.label, reason)
            fb_lines = (
                paddle.detect_only(prep)
                if detect_only and hasattr(paddle, "detect_only")
                else paddle.detect(prep)
            )
            return fb_lines, f"{paddle.label} det (fallback:{reason})"
        return cand_lines, f"{label} (unverified:{reason})"

    if eff_detector == "projection":
        lines = ProjectionFallbackDetector().detect(prep)
        if detector == "auto":
            return _with_fallback(lines, "Projection fallback")
        return lines, "Projection fallback"

    if eff_detector == "onnx_db":
        cand_lines, det_label = _try_onnx_db_detect(prep)
        if cand_lines is not None:
            label = f"ONNX {det_label}" if det_label and "unavailable" not in det_label and "error" not in det_label else "ONNX DBNet det"
            if detector == "auto":
                return _with_fallback(cand_lines, label)
            return cand_lines, label
        if detector == "onnx_db":
            log.warning("onnx_db detector unavailable (%s); falling back", det_label)

    if eff_detector in ("htr", "htr_det"):
        crnn = engines.get("crnn")
        if crnn and crnn.ensure_loaded():
            cand_lines = group_lines(segments_from_boxes(crnn.detect_words(prep.enhanced)))
            if detector == "auto":
                return _with_fallback(cand_lines, "HTR word detector")
            return cand_lines, "HTR word detector"
        if detector in ("htr", "htr_det"):
            raise InputError("HTR word detector is not available.")

    # SC-012-02/03: When line-mode CRNN is active (no need for Paddle word boxes), run
    # quality-gated fast CPU tiers before expensive PaddlePaddle DBNet:
    #   single_line_fastpath -> optional onnx_db -> projection -> htr_det -> paddle fallback.
    if eff_detector == "auto":
        crnn_auto = engines.get("crnn")
        if fast and crnn_auto is not None:
            cand_onnx, det_label = _try_onnx_db_detect(prep)
            if cand_onnx is not None:
                reason = validate_lines_fallback_reason(cand_onnx, w, h, prep.gray)
                if reason is None:
                    label = f"ONNX {det_label}" if det_label and "unavailable" not in det_label and "error" not in det_label else "ONNX DBNet det"
                    return cand_onnx, label
            proj_lines = ProjectionFallbackDetector().detect(prep)
            proj_reason = validate_lines_fallback_reason(proj_lines, w, h, prep.gray)
            if proj_lines and proj_reason is None:
                return proj_lines, "Projection fastpath"
            if crnn_auto.ensure_loaded():
                try:
                    raw_boxes = crnn_auto.detect_words(prep.enhanced)
                    htr_lines = group_lines(segments_from_boxes(raw_boxes))
                    htr_reason = validate_lines_fallback_reason(htr_lines, w, h, prep.gray)
                    if htr_lines and htr_reason is None:
                        return htr_lines, "HTR word detector"
                    fb_reason = htr_reason or proj_reason or "fast_det_empty"
                except Exception as ex:
                    fb_reason = f"htr_det_error:{type(ex).__name__}"
            else:
                fb_reason = proj_reason or "no_fast_det"
            paddle = engines.get("paddle")
            if paddle and paddle.ensure_loaded():
                log.info("Fast detectors fell back to %s (%s)", paddle.label, fb_reason)
                fb_lines = (
                    paddle.detect_only(prep)
                    if detect_only and hasattr(paddle, "detect_only")
                    else paddle.detect(prep)
                )
                return fb_lines, f"{paddle.label} det (fallback:{fb_reason})"
            if proj_lines:
                return proj_lines, f"Projection fallback (unverified:{fb_reason})"

    if eff_detector in ("auto", "paddle"):
        paddle = engines.get("paddle")
        if paddle and paddle.ensure_loaded():
            if detect_only and hasattr(paddle, "detect_only"):
                return paddle.detect_only(prep), paddle.label + " det_only"
            return paddle.detect(prep), paddle.label + " det"
        if detector == "paddle":
            raise InputError("PaddleOCR detector is not available.")

    if detector == "auto":
        crnn = engines.get("crnn")
        if crnn and crnn.ensure_loaded():
            return group_lines(segments_from_boxes(crnn.detect_words(prep.enhanced))), "HTR word detector"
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
        beam_margin=hyp.beam_margin,
        beam_margin_scale=hyp.beam_margin_scale,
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
        "read_version": READ_VERSION,
        "case_aware": bool(getattr(eng, "case_aware", True)),
        "decoder": getattr(eng, "decoder", None),
        "beam_width": getattr(eng, "beam_width", None),
        "granularity": getattr(eng, "granularity", None),
        "input_height": getattr(eng, "input_height", None),
        "top_k_beams": getattr(eng, "top_k_beams", None),
        "beam_lexicon_rescore": bool(getattr(eng, "beam_lexicon_rescore", False)),
        "beam_lexicon_margin": getattr(eng, "beam_lexicon_margin", None) if getattr(eng, "beam_lexicon_rescore", False) else None,
        "beam_lexicon_penalty": getattr(eng, "beam_lexicon_penalty", None) if getattr(eng, "beam_lexicon_rescore", False) else None,
        "language_model": eng.language_model_summary() if hasattr(eng, "language_model_summary") else None,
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
    resolved_onnx_det = onnx_det.resolve_onnx_det_path()
    payload: dict[str, Any] = {
        "detector": detector_name,
        "fast_detector": str(getattr(settings, "fast_detector", "auto") or "auto").lower(),
        "onnx_det_model_path": str(resolved_onnx_det) if resolved_onnx_det is not None else "",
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
        prompt_version="coherence-v2",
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


def _pad_cell_crop(crop: np.ndarray, pad_x: int, pad_y: int) -> np.ndarray:
    if crop.size == 0:
        return crop
    if crop.ndim == 2:
        border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]])
        fill: float | tuple[float, ...] = float(np.median(border)) if border.size else 255.0
    else:
        border = np.concatenate([crop[0, :, :], crop[-1, :, :], crop[:, 0, :], crop[:, -1, :]], axis=0)
        fill = tuple(float(v) for v in np.median(border, axis=0)) if border.size else (255.0, 255.0, 255.0)
    import cv2

    return cv2.copyMakeBorder(crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=fill)


def _strip_border_residue(gray_crop: np.ndarray, page_bg: float) -> np.ndarray:
    """Erase thin residual gridlines sitting within 2 px of cell borders."""
    if gray_crop.size == 0 or gray_crop.shape[0] < 8 or gray_crop.shape[1] < 8:
        return gray_crop
    out = gray_crop.copy()
    h, w = out.shape[:2]
    dark = out < (page_bg - 35.0)
    for y in (0, 1, h - 2, h - 1):
        if float(dark[y, :].mean()) > 0.65:
            out[y, :] = int(min(255, round(page_bg)))
    for x in (0, 1, w - 2, w - 1):
        if float(dark[:, x].mean()) > 0.65:
            out[:, x] = int(min(255, round(page_bg)))
    return out


def _read_bordered_table_cells(
    prep: Prepared,
    bordered_tables: list[tables.Table],
    wanted: list[str],
    eff_weights: dict[str, float],
    lex: frozenset[str],
    writer_lex: frozenset[str],
    cancel_check: Callable[[], None],
    *,
    first_line_id: int = 0,
    flag_below: float = 0.6,
) -> list[list[ConsensusLine]]:
    """Run active OCR engines + ROVER on every text row of each non-empty bordered table cell.

    Fills `cell.text` / `cell.conf` / `cell.line_ids` and returns, per table, one ConsensusLine per
    text row, so review, metrics and every line-based export see the table's words too.
    """
    out: list[list[ConsensusLine]] = [[] for _ in bordered_tables]
    if not bordered_tables or not wanted:
        return out
    gray_src = prep.normalized if prep.normalized is not None and prep.normalized.size > 0 else prep.gray
    col_src = prep.color if prep.color is not None and prep.color.size > 0 else gray_src
    h, w = gray_src.shape[:2]
    page_bg = float(np.percentile(gray_src, 90)) if gray_src.size else 255.0

    # One item per text row: (table index, cell, page box of the ink, page origin of the crop, gray, colour).
    items: list[tuple[int, tables.TableCell, tuple[int, int, int, int], tuple[int, int], np.ndarray, np.ndarray]] = []
    for ti, tbl in enumerate(bordered_tables):
        for cell in tbl.cells:
            if cell.manual_edit:
                continue
            ix0, iy0, ix1, iy1 = tables.inset_cell_box(cell.box, w, h)
            cell_gray = _strip_border_residue(gray_src[iy0:iy1, ix0:ix1], page_bg)
            ink_mask = cell_gray < (page_bg - 35.0)
            if cell_gray.size == 0 or float(ink_mask.mean()) <= 0.002:
                cell.text = ""
                cell.conf = 1.0
                continue
            cw_c = cell_gray.shape[1]
            for ty0, ty1 in tables.cell_text_rows(ink_mask):
                xs_i = np.flatnonzero(ink_mask[ty0:ty1].any(axis=0))
                tx0 = max(0, int(xs_i[0]) - 2)
                tx1 = min(cw_c, int(xs_i[-1]) + 3)
                pad_x = max(18, (ty1 - ty0) // 3)
                pad_y = max(10, (ty1 - ty0) // 5)
                # Use clean normalized grayscale for cell OCR so CLAHE noise doesn't confuse narrow digits.
                p_gray = _pad_cell_crop(cell_gray[ty0:ty1, tx0:tx1], pad_x, pad_y)
                p_col = _pad_cell_crop(col_src[iy0 + ty0 : iy0 + ty1, ix0 + tx0 : ix0 + tx1], pad_x, pad_y)
                page_box = (ix0 + tx0, iy0 + ty0, ix0 + tx1, iy0 + ty1)
                items.append((ti, cell, page_box, (page_box[0] - pad_x, page_box[1] - pad_y), p_gray, p_col))

    if not items:
        return out

    per_cell_hyps: list[dict[str, Hypothesis]] = [{} for _ in items]
    case_aware: dict[str, bool] = {}
    failure: Exception | None = None

    for name in wanted:
        cancel_check()
        eng = engines.get(name)
        if eng is None or not eng.ensure_loaded():
            continue
        case_aware[name] = bool(getattr(eng, "case_aware", True))
        try:
            if name == "paddle" and getattr(eng, "_rec", None) is not None:
                from .engines.textnorm import detokenize_tokens

                crops = [it[5] for it in items]
                with eng._lock:
                    rec_results = list(eng._rec.predict(crops))
                for ci, r in enumerate(rec_results):
                    raw_text = r["rec_text"][0] if isinstance(r["rec_text"], (tuple, list)) else r["rec_text"]
                    txt = str(raw_text).strip()
                    sc = float(r["rec_score"]) if r.get("rec_score") is not None else None
                    tokens = detokenize_tokens([Token(tok, sc) for tok in txt.split()]) if txt else []
                    per_cell_hyps[ci][name] = _nfc_hypothesis(
                        name, Hypothesis(name, " ".join(t.text for t in tokens), sc, tokens)
                    )
            else:
                for ci, (_ti, _cell, _box, _origin, p_gray, p_col) in enumerate(items):
                    cancel_check()
                    ch, cw = p_gray.shape[:2]
                    quad = [[0.0, 0.0], [float(cw), 0.0], [float(cw), float(ch)], [0.0, float(ch)]]
                    c_prep = Prepared(
                        original=p_col,
                        color=p_col,
                        gray=p_gray,
                        normalized=p_gray,
                        enhanced=p_gray,
                        binary=p_gray,
                    )
                    c_line = Line(
                        id=ci,
                        box=(0, 0, cw, ch),
                        quad=quad,
                        segments=[{"box": (0, 0, cw, ch), "quad": quad, "text": "", "score": None, "words": []}],
                    )
                    res = eng.read(c_prep, [c_line])
                    if res:
                        per_cell_hyps[ci][name] = _nfc_hypothesis(name, res[0])
        except Cancelled:
            raise
        except Exception as ex:
            failure = ex
            log.warning("bordered table cell OCR failed for engine %s: %s", name, ex)

    # The table's own lines were taken out of the page, so losing every engine here would silently
    # lose the text: fail the page, as a failed line read does.
    if failure is not None and not any(per_cell_hyps):
        raise failure

    rows_of: dict[int, list[ConsensusLine]] = {}
    for ci, (ti, cell, box, origin, _pg, _pc) in enumerate(items):
        hyps_map = per_cell_hyps[ci]
        if not hyps_map:
            continue
        words = rover.vote(
            hyps_map,
            eff_weights,
            case_aware,
            lex,
            flag_below=flag_below,
            writer_lexicon=writer_lex,
        )
        for wd in words:
            if wd.box is not None:  # crop coordinates -> page coordinates, inside the row
                bx0, by0, bx1, by1 = wd.box
                wd.box = (
                    min(box[2], max(box[0], bx0 + origin[0])), min(box[3], max(box[1], by0 + origin[1])),
                    min(box[2], max(box[0], bx1 + origin[0])), min(box[3], max(box[1], by1 + origin[1])),
                )
        row = ConsensusLine(
            id=first_line_id + ci,
            box=box,
            quad=_axis_quad(box),
            hypotheses=hyps_map,
            words=words,
            text=" ".join(wd.text for wd in words),
            conf=round(sum(wd.conf for wd in words) / len(words), 3) if words else 0.0,
        )
        out[ti].append(row)
        rows_of.setdefault(id(cell), []).append(row)
        cell.line_ids.append(row.id)
        cell.text = "\n".join(r.text for r in rows_of[id(cell)] if r.text)
        confs = [wd.conf for r in rows_of[id(cell)] for wd in r.words]
        cell.conf = round(sum(confs) / len(confs), 3) if confs else None
    return out


def run_page(
    index: int,
    bgr,
    opts: RunOptions,
    progress: Progress = _noop,
    cancel_check: Callable[[], None] | None = None,
    cache: LocalScanCache | None = None,
    session_lexicon: SessionLexiconCollector | None = None,
    writer_profile: WriterProfile | None = None,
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

    # The CRNN's mode (whole lines or words) decides the default weights and the detector, and is
    # only known once it has loaded.
    _check()
    crnn_eng = engines.get("crnn") if opts.crnn_votes else None
    if crnn_eng is not None:
        crnn_eng.ensure_loaded()
    use_detect_only = opts.routing_mode == "cascade" and _is_line_mode(crnn_eng)

    def _detect_key() -> str:
        return make_tier1_key(
            _array_digest(prep.color),
            {"detector": opts.detector, "preprocess": asdict(opts.preprocess)},
            engine_name=f"detect:{opts.detector}",
            model_artifact_sha256=_detector_model_sig(opts.detector),
            decode_opts={
                "detect_only": use_detect_only,
                "crnn_votes": opts.crnn_votes,
                "detect_tables": opts.detect_tables,
                "read_version": READ_VERSION,
            },
        )

    _check()
    bordered_tables: list[tables.Table] = []
    if opts.detect_tables:
        with _profile_stage(profiler, "tables_bordered"):
            bordered_tables = tables.detect_bordered_tables(prep.gray)
    bordered_table_boxes = [tb.box for tb in bordered_tables]

    t = time.perf_counter()
    progress("detect", "start", {"page": index})
    det_cached = False
    rescued_count = 0
    with _profile_stage(profiler, "detect"):
        if active_cache is not None:
            _prepare_detector_for_sig(opts.detector)
            det_hit = active_cache.get_tier1(_detect_key(), stats=page_stats)
            if det_hit is not None:
                lines, detector = deserialize_lines(det_hit[0])
                det_cached = True
        if not det_cached:
            t_det_call = time.perf_counter()
            if use_detect_only:
                lines, detector = (
                    detect_lines(prep, detect_only=True)
                    if opts.detector == "auto"
                    else detect_lines(prep, detector=opts.detector, detect_only=True)
                )
            else:
                det_kw: dict[str, Any] = {} if opts.detector == "auto" else {"detector": opts.detector}
                if not opts.crnn_votes and _is_line_mode(engines.get("crnn")):  # loaded by another run
                    det_kw["line_mode_fast"] = False
                lines, detector = detect_lines(prep, **det_kw)
            # SC-016-02: Ruling-blind missing-line rescue in uncovered margins and interior gaps.
            t_rescue = time.perf_counter()
            lines, rescued_count = rescue_missing_lines(lines, prep, table_boxes=bordered_table_boxes or None)
            if rescued_count > 0:
                timings["line_rescue"] = (time.perf_counter() - t_rescue) * 1000
                detector = f"{detector} (+{rescued_count} rescued)"
            det_call_ms = (time.perf_counter() - t_det_call) * 1000
            if active_cache is not None:
                active_cache.put_tier1(_detect_key(), serialize_lines(lines, detector), compute_ms=det_call_ms)
        # SC-016-03: Exclude raw full-line boxes overlapping detected bordered tables so cell OCR handles them cleanly.
        if bordered_table_boxes and lines:
            filtered = [
                ln for ln in lines
                if not any(tables.line_overlaps_table(ln.box, tb) for tb in bordered_table_boxes)
            ]
            if len(filtered) != len(lines):
                lines = [
                    Line(
                        id=idx,
                        box=ln.box,
                        quad=ln.quad,
                        segments=ln.segments,
                        crop_box=ln.crop_box,
                        flags=list(ln.flags),
                    )
                    for idx, ln in enumerate(filtered)
                ]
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

    eff_weights = effective_weights(opts.weights, crnn_eng)
    wanted = []
    for e in dict.fromkeys(opts.engines):
        if not engines.get(e):
            continue
        if eff_weights.get(e, 1.0) <= 0.0 and not opts.run_zero_weight:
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
        read_kw = {"cancel_check": _check} if getattr(eng, "supports_cancel", False) else {}
        if use_stage_profiler and profiler is not None:
            with profiler.stage(f"read:{name}"):
                raw_out = eng.read(prep, missed_lines, **read_kw)
        else:
            raw_out = eng.read(prep, missed_lines, **read_kw)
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

    # Resolve active Tier-4 profile (explicit > ephemeral per-page/session fallback).
    active_writer: WriterProfile | None = writer_profile
    if active_writer is None and isinstance(session_lexicon, WriterProfile):
        active_writer = session_lexicon
    writer_lex_now = active_writer.lexicon() if active_writer is not None else frozenset()
    writer_bigrams_now = active_writer.bigrams() if active_writer is not None else frozenset()
    writer_confusions_now = active_writer.confusions() if active_writer is not None else {}

    def _cascade_accept(
        line: Line,
        hyp: Hypothesis,
        lex: frozenset[str],
        writer_lex: frozenset[str],
    ) -> bool:
        if line.flags or not hyp.text.strip():
            return False
        tight = active_writer.cascade_tightened() if active_writer is not None else False
        eff_conf = max(0.0, opts.cascade_conf_thresh - (0.04 if tight else 0.0))
        eff_word = max(0.0, opts.cascade_word_conf_thresh - (0.04 if tight else 0.0))
        eff_margin = max(0.0, opts.cascade_margin_thresh - (0.03 if tight else 0.0))
        if hyp.conf is None or hyp.conf < eff_conf:
            return False
        if hyp.tokens and any(tok.conf is None or tok.conf < eff_word for tok in hyp.tokens):
            return False
        if hyp.beam_margin_scale == "acoustic" and hyp.beam_margin is not None:
            if hyp.beam_margin < eff_margin:
                return False
        elif hyp.beam_margin_scale == "acoustic" and hyp.beam_margin is None and len(hyp.alternatives) >= 2:
            # Distinct alternatives absent -> okay; present with None margin -> be conservative
            return False
        for tok in hyp.tokens:
            core = tok.text.strip(".,;:!?\"'()[]{}")
            if not core:
                continue
            if any(c.isdigit() for c in core):
                return False
            if len(core) >= 3 and core.isalpha():
                low = core.casefold()
                if low not in lex and low not in writer_lex:
                    return False
                if low not in lex and low in writer_lex:
                    page_stats.add(tier4_lexicon_boosts=1)
        return True

    can_cascade = (
        opts.routing_mode == "cascade"
        and "crnn" in wanted
        and "paddle" in wanted
        and _is_line_mode(crnn_eng)
        and bool(lines)
    )
    if can_cascade:
        _check()
        t_rtr = time.perf_counter()
        route_decs = router.classify_page_lines(prep.gray, lines, crop_pad=opts.crop_pad)
        timings["router_ms"] = (time.perf_counter() - t_rtr) * 1000
        printed_only_idxs = [i for i, d in enumerate(route_decs) if d.route == "printed_only"]
        non_printed_idxs = [i for i, d in enumerate(route_decs) if d.route != "printed_only"]
        force_ensemble_idxs = {i for i, d in enumerate(route_decs) if d.route == "ensemble"}

        crnn_by_idx: dict[int, Hypothesis] = {}
        crnn_ok = False
        if not printed_only_idxs:
            # All lines run CRNN -> keep full-page Tier-1 cache path.
            _, crnn_out, crnn_ms = read("crnn", use_stage_profiler=True)
            _check()
            if crnn_out is not None:
                crnn_by_idx = {i: crnn_out[i] for i in range(len(crnn_out))}
                timings["read:crnn"] = crnn_ms
                crnn_ok = True
        elif non_printed_idxs:
            # Partial CRNN run: DO NOT cache under full-page Tier-1 CRNN key!
            if crnn_eng is not None and crnn_eng.ensure_loaded():
                t_c = time.perf_counter()
                progress("read:crnn", "start", {"page": index})
                np_lines = [lines[i] for i in non_printed_idxs]
                read_kw = {"cancel_check": _check} if getattr(crnn_eng, "supports_cancel", False) else {}
                c_raw = crnn_eng.read(prep, np_lines, **read_kw)
                _check()
                for pos, li in enumerate(non_printed_idxs):
                    if pos < len(c_raw):
                        crnn_by_idx[li] = _nfc_hypothesis("crnn", c_raw[pos])
                timings["read:crnn"] = (time.perf_counter() - t_c) * 1000
                progress("read:crnn", "done", {"page": index, "ms": round(timings["read:crnn"]), "partial": True})
                crnn_ok = True
        else:
            # Every line classified printed_only -> skip CRNN completely!
            timings["read:crnn"] = 0.0
            progress("read:crnn", "skip", {"page": index, "reason": "printed_only"})
            crnn_ok = True

        if crnn_ok:
            hyps["crnn"] = [
                crnn_by_idx[i] if i in crnn_by_idx else Hypothesis("crnn", "", None, [])
                for i in range(len(lines))
            ]
            lex_now = lexicon()
            session_words = session_lexicon.lexicon() if session_lexicon is not None else frozenset()
            accept_lex = writer_lex_now | session_words
            htr_only_idxs: list[int] = []
            ensemble_idxs: list[int] = []
            for i in non_printed_idxs:
                ch = crnn_by_idx.get(i)
                if i not in force_ensemble_idxs and ch is not None and _cascade_accept(lines[i], ch, lex_now, accept_lex):
                    htr_only_idxs.append(i)
                else:
                    ensemble_idxs.append(i)
            paddle_idxs = sorted(printed_only_idxs + ensemble_idxs)
            skipped = len(printed_only_idxs) + len(htr_only_idxs)
            timings["routed_printed_only"] = len(printed_only_idxs)
            timings["routed_htr_only"] = len(htr_only_idxs)
            timings["routed_ensemble"] = len(ensemble_idxs)
            timings["cascade_skip_ratio"] = round(skipped / max(1, len(lines)), 4)
            if paddle_idxs:
                paddle_eng = engines.get("paddle")
                if paddle_eng is not None and paddle_eng.ensure_loaded():
                    t_p = time.perf_counter()
                    p_lines = [lines[i] for i in paddle_idxs]
                    p_raw: list[Hypothesis] | None = None
                    try:
                        if hasattr(paddle_eng, "read_lines"):
                            p_raw = paddle_eng.read_lines(prep, p_lines)
                        else:
                            p_raw = paddle_eng.read(prep, p_lines)
                    except Cancelled:
                        raise
                    except Exception as ex:
                        # The CRNN has already read non-printed lines: keep the run, without Paddle's vote.
                        log.exception("paddle failed on %d cascade lines; keeping the CRNN reading", len(p_lines))
                        progress("read:paddle", "skip", {"page": index, "reason": f"{type(ex).__name__}: {ex}"})
                    _check()
                    if p_raw is not None:
                        p_map = {
                            pi: _nfc_hypothesis("paddle", p_raw[pos])
                            for pos, pi in enumerate(paddle_idxs)
                            if pos < len(p_raw)
                        }
                        # NOTE (SC-012-05 / SC-018-01): Do NOT cache partial Paddle hypotheses under full-page Tier 1 key!
                        hyps["paddle"] = [
                            p_map[i] if i in p_map else Hypothesis("paddle", "", None, [])
                            for i in range(len(lines))
                        ]
                        timings["read:paddle"] = (time.perf_counter() - t_p) * 1000
            else:
                # Every line accepted by HTR-only: skip Paddle rec entirely!
                hyps["paddle"] = [Hypothesis("paddle", "", None, []) for _ in lines]
                timings["read:paddle"] = 0.0
            # Run any remaining engines (e.g. tesseract/easyocr if explicitly enabled)
            for name in wanted:
                if name in ("crnn", "paddle"):
                    continue
                _check()
                name, out, ms = read(name, use_stage_profiler=True)
                _check()
                if out is not None:
                    hyps[name] = out
                    timings[f"read:{name}"] = ms
        else:
            can_cascade = False

    if not can_cascade:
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
            words = rover.vote(
                per_line,
                eff_weights,
                case_aware,
                lexicon(),
                flag_below=opts.flag_below,
                writer_lexicon=writer_lex_now,
            )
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
                        words = rover.vote(
                per_line,
                eff_weights,
                case_aware,
                lexicon(),
                flag_below=opts.flag_below,
                writer_lexicon=writer_lex_now,
            )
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
                    session_lexicon=sess_lex or (writer_lex_now if writer_lex_now else None),
                    writer_bigrams=writer_bigrams_now or None,
                    writer_confusions=writer_confusions_now or None,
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

    if opts.dictionary_postprocess:
        _check()
        t_dict = time.perf_counter()
        progress("dictionary", "start", {"page": index})
        with _profile_stage(profiler, "dictionary"):
            result_lines, raw_dict_edits = lexicon_post.correct_lines_dictionary(
                result_lines,
                scope=opts.dictionary_scope,
                lock_threshold=opts.coherence_lock_threshold,
                lexicon=lexicon(),
                session_lexicon=sess_lex or (writer_lex_now if writer_lex_now else None),
                writer_bigrams=writer_bigrams_now or None,
            )
            dict_edits = [asdict(e) for e in raw_dict_edits]
            coherence_edits.extend(dict_edits)
        timings["dictionary"] = (time.perf_counter() - t_dict) * 1000
        progress("dictionary", "done", {"page": index, "ms": round(timings["dictionary"]), "edits": len(dict_edits)})

    if session_lexicon is not None:
        session_lexicon.observe_lines(result_lines)
    if active_writer is not None and active_writer is not session_lexicon:
        active_writer.observe_lines(result_lines)
    if active_writer is not None:
        # Track line-level agreement where both crnn and paddle ran for adaptive cascade (SC-013-05).
        paired_total = 0
        paired_agreed = 0
        for rl in result_lines:
            hc = rl.hypotheses.get("crnn")
            hp = rl.hypotheses.get("paddle")
            if hc and hp and hc.text.strip() and hp.text.strip():
                paired_total += 1
                if hc.text.strip().casefold() == hp.text.strip().casefold():
                    paired_agreed += 1
        if paired_total:
            active_writer.record_page_agreement(total_lines=paired_total, agreed_lines=paired_agreed)
        if active_writer.cache is not None:
            try:
                active_writer.save()
            except Exception:  # learning is optional: it must not cost the user the page
                log.exception("writer profile %s was not saved", active_writer.writer_id)
        page_stats.add(writer_profile_words=len(active_writer.lexicon()))

    page_tables: list[dict] = []
    if opts.detect_tables:
        _check()
        t_tbl = time.perf_counter()
        progress("tables", "start", {"page": index})
        with _profile_stage(profiler, "tables"):
            cell_rows: list[list[ConsensusLine]] = []
            if bordered_tables:
                cell_rows = _read_bordered_table_cells(
                    prep,
                    bordered_tables,
                    wanted,
                    eff_weights,
                    lexicon(),
                    writer_lex_now,
                    _check,
                    first_line_id=max((ln.id for ln in result_lines), default=-1) + 1,
                    flag_below=opts.flag_below,
                )
            _check()
            merged_tables: list[tables.Table] = list(bordered_tables)
            borderless = tables.detect_borderless_tables(lines, w, h)
            if borderless:
                new_borderless = [
                    bt for bt in borderless
                    if not any(tables._box_iou(bt.box, existing.box) > 0.3 for existing in merged_tables)
                ]
                if new_borderless:
                    associated_bl = tables.associate_lines_to_tables(new_borderless, result_lines)
                    merged_tables.extend(associated_bl)
            if merged_tables:
                reindexed = tables._reindex_tables(merged_tables)
                for tbl in reindexed:
                    before_count = sum(1 for ln in result_lines if ln.box[1] < tbl.box[1])
                    tbl.reading_order = before_count
                page_tables = [tables.table_to_dict(tbl) for tbl in reindexed]
            # The cells' text rows join the page's lines where their table sits.
            prose = list(result_lines)
            for tbl, rows in sorted(zip(bordered_tables, cell_rows), key=lambda tr: -tr[0].box[1]):
                at = sum(1 for ln in prose if ln.box[1] < tbl.box[1])
                result_lines[at:at] = rows
            if any(cell_rows) and any(ln.reading_order is not None for ln in prose):
                for ro_idx, ln in enumerate(result_lines):
                    ln.reading_order = ro_idx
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
