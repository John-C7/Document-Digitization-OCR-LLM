"""The digitization pipeline: preprocess -> detect lines -> read with every engine -> ROVER.

LLM correction is a separate step (correct.py) so it can be run, re-run or compared on a finished
run without repeating OCR. `run_page` reports progress through a callback; api.py streams it.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

from . import engines, rover
from .config import DEFAULT_WEIGHTS, settings
from .errors import InputError
from .imaging import Prepared, PreprocessOptions, preprocess
from .layout import group_lines, segments_from_boxes
from .model import ConsensusLine, Hypothesis, Line

Progress = Callable[[str, str, dict], None]   # (stage, status "start"|"done"|"skip", details)


@dataclass
class RunOptions:
    preprocess: PreprocessOptions = field(default_factory=PreprocessOptions)
    engines: list[str] = field(default_factory=lambda: list(DEFAULT_WEIGHTS))
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    run_zero_weight: bool = False  # set True to load/run engines even when their weight is 0.0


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


def detect_lines(prep: Prepared) -> tuple[list[Line], str]:
    paddle = engines.get("paddle")
    if paddle and paddle.ensure_loaded():
        return paddle.detect(prep), paddle.label + " det"
    crnn = engines.get("crnn")
    if crnn and crnn.ensure_loaded():  # fallback: the HTR word detector, words clustered into lines
        return group_lines(segments_from_boxes(crnn.detect_words(prep.enhanced))), "HTR word detector"
    raise InputError("No text detector is available. Install PaddleOCR (make install) or the CRNN weights (make models).")


def run_page(index: int, bgr, opts: RunOptions, progress: Progress = _noop,
             cancel_check: Callable[[], None] | None = None) -> PageResult:
    def _check() -> None:
        if cancel_check is not None:
            cancel_check()

    timings: dict[str, float] = {}
    _check()
    t = time.perf_counter()
    progress("preprocess", "start", {"page": index})
    prep = preprocess(bgr, opts.preprocess)
    timings["preprocess"] = (time.perf_counter() - t) * 1000
    progress("preprocess", "done", {"page": index, "ms": round(timings["preprocess"]), "skew_deg": prep.skew_deg})

    _check()
    t = time.perf_counter()
    progress("detect", "start", {"page": index})
    lines, detector = detect_lines(prep)
    timings["detect"] = (time.perf_counter() - t) * 1000
    progress("detect", "done", {"page": index, "ms": round(timings["detect"]), "lines": len(lines), "detector": detector})

    wanted = []
    for e in opts.engines:
        if not engines.get(e):
            continue
        if opts.weights.get(e, 1.0) <= 0.0 and not opts.run_zero_weight:
            progress(f"read:{e}", "skip", {"page": index, "reason": "weight is 0"})
            continue
        wanted.append(e)
    hyps: dict[str, list[Hypothesis]] = {}

    def read(name: str) -> tuple[str, list[Hypothesis] | None, float]:
        _check()
        eng = engines.get(name)
        progress(f"read:{name}", "start", {"page": index})
        if not eng.ensure_loaded():
            progress(f"read:{name}", "skip", {"page": index, "reason": eng.error})
            return name, None, 0.0
        _check()
        t0 = time.perf_counter()
        out = eng.read(prep, lines) if lines else []
        ms = (time.perf_counter() - t0) * 1000
        _check()
        progress(f"read:{name}", "done", {"page": index, "ms": round(ms)})
        return name, out, ms

    with ThreadPoolExecutor(max_workers=max(1, len(wanted))) as pool:
        for name, out, ms in pool.map(read, wanted):
            _check()
            if out is not None:
                hyps[name] = out
                timings[f"read:{name}"] = ms

    _check()
    t = time.perf_counter()
    progress("rover", "start", {"page": index})
    case_aware = {name: engines.get(name).case_aware for name in hyps}
    result_lines = []
    for i, line in enumerate(lines):
        _check()
        per_line = {name: hs[i] for name, hs in hyps.items()}
        words = rover.vote(per_line, opts.weights, case_aware, lexicon())
        rover.sentence_case_fix(words, case_aware)
        conf = sum(w.conf for w in words) / len(words) if words else 0.0
        result_lines.append(ConsensusLine(id=line.id, box=line.box, quad=line.quad, hypotheses=per_line,
                                          words=words, text=" ".join(w.text for w in words), conf=round(conf, 3)))
    timings["rover"] = (time.perf_counter() - t) * 1000
    progress("rover", "done", {"page": index, "ms": round(timings["rover"])})
    h, w = bgr.shape[:2]
    return PageResult(index=index, width=w, height=h, skew_deg=prep.skew_deg, detector=detector,
                      lines=result_lines, timings_ms={k: round(v, 1) for k, v in timings.items()}, prepared=prep)
