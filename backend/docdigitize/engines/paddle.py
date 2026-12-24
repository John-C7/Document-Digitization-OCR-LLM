"""PP-OCRv6 (PaddleOCR 3.7): the line detector for every engine, and the strongest reader.

PaddleOCR 3.x replaced the 2.x API: `PaddleOCR(show_log=..., use_angle_cls=...)` and `.ocr(cls=...)`
are gone, which is why v2's `PaddleOCR(..., show_log=False)` raised and Paddle silently dropped
out of the ensemble. 3.x uses `.predict()` and returns `rec_texts`, `rec_scores`, `rec_polys` and,
with `return_word_box=True`, per-word regions that the CRNN reads word by word.

Models (medium tier by default; set PADDLE_DET_MODEL / PADDLE_REC_MODEL for small or tiny):
    PP-OCRv6_medium_det / PP-OCRv6_medium_rec   34.5M params, best accuracy
    PP-OCRv6_small_det  / PP-OCRv6_small_rec    ~4x faster on CPU, a few CER points worse
"""
from __future__ import annotations

import os
import sys

import numpy as np

from ..config import settings
from ..imaging import Prepared, crop_quad
from ..layout import group_lines, quad_box
from ..model import Hypothesis, Line, Token
from .base import Engine
from .textnorm import detokenize_tokens, glue_punctuation, join_contractions


class PaddleEngine(Engine):
    name = "paddle"
    label = "PP-OCRv6"
    description = "PaddleOCR 3.7 text detection + recognition (PP-OCRv6)"

    def _load(self) -> None:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        import paddleocr
        from paddleocr import PaddleOCR

        common_kwargs: dict = {}
        if sys.platform == "win32" and "PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT" not in os.environ:
            # PaddlePaddle 3.3.1's PIR oneDNN executor crashes on Windows x86-64 CPUs
            # (ConvertPirAttribute2RuntimeAttribute unsupported ArrayAttribute<DoubleAttribute>).
            common_kwargs["enable_mkldnn"] = False
        if settings.paddle_cpu_threads is not None and settings.paddle_cpu_threads > 0:
            common_kwargs["cpu_threads"] = settings.paddle_cpu_threads

        det_kwargs: dict = {}
        if settings.paddle_det_limit_side_len is not None and settings.paddle_det_limit_side_len > 0:
            det_kwargs["text_det_limit_side_len"] = settings.paddle_det_limit_side_len
        limit_type = settings.paddle_det_limit_type.strip().lower()
        if limit_type in ("min", "max"):
            det_kwargs["text_det_limit_type"] = limit_type
        elif limit_type:
            import logging

            logging.getLogger(__name__).warning(
                "Ignoring invalid PADDLE_DET_LIMIT_TYPE=%r (expected 'min' or 'max').",
                settings.paddle_det_limit_type,
            )

        self._ocr = PaddleOCR(
            text_detection_model_name=settings.paddle_det_model,
            text_recognition_model_name=settings.paddle_rec_model,
            use_doc_orientation_classify=False,  # pages are upright after EXIF + deskew
            use_doc_unwarping=False,             # UVDoc unwarping bends handwriting baselines
            use_textline_orientation=False,
            return_word_box=True,
            **det_kwargs,
            **common_kwargs,
        )
        # Reuse predictors already owned by PaddleOCR's pipeline
        # instead of loading second TextDetection / TextRecognition models.
        pipeline = getattr(self._ocr, "paddlex_pipeline", None)
        self._det = getattr(pipeline, "text_det_model", None) if pipeline is not None else None
        rec_model = getattr(pipeline, "text_rec_model", None) if pipeline is not None else None
        if rec_model is not None:
            self._rec = rec_model
        else:
            from paddleocr import TextRecognition

            self._rec = TextRecognition(
                model_name=settings.paddle_rec_model,  # for re-reading collapsed lines
                **common_kwargs,
            )
        self.version = paddleocr.__version__
        self.model = f"{settings.paddle_det_model} + {settings.paddle_rec_model}"

    def detect_only(self, prep: Prepared) -> list[Line]:
        """Run text detection ONLY (no recognition) for decoupled cascade routing."""
        det_model = getattr(self, "_det", None)
        if det_model is None:
            return self.detect(prep)
        with self._lock:
            results = list(det_model.predict(prep.color))
        if not results:
            return []
        res = results[0]
        polys = res.get("dt_polys")
        if polys is None:
            polys = res.get("rec_polys") or []
        segments = []
        for poly in polys:
            quad = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if quad.shape[0] < 4:
                continue
            segments.append({
                "box": quad_box(quad),
                "quad": quad.tolist(),
                "text": "",
                "score": None,
                "words": [],
            })
        return group_lines(segments)

    def _recognize_crop(self, prep: Prepared, seg: dict) -> tuple[str, float | None]:
        """Recognize a single line segment crop via ``self._rec`` with collapsed-line retry."""
        crop = crop_quad(prep.color, np.asarray(seg["quad"], dtype=np.float32), pad=4)
        if crop.size == 0 or crop.shape[0] <= 2 or crop.shape[1] <= 2:
            return "", None
        with self._lock:
            res = list(self._rec.predict([crop]))
        if not res:
            return "", None
        r = res[0]
        raw_text = r["rec_text"][0] if isinstance(r["rec_text"], (tuple, list)) else r["rec_text"]
        text = str(raw_text).strip()
        score = float(r["rec_score"]) if r.get("rec_score") is not None else None
        probe = {"box": seg["box"], "quad": seg["quad"], "text": text, "score": score or 0.0, "words": []}
        if collapsed(probe):
            self._reread_in_chunks(prep, probe)
            text = str(probe.get("text", text)).strip()
            score = float(probe["score"]) if probe.get("score") is not None else score
        return text, score

    def read_lines(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        """Recognize ONLY the specified lines using batched ``self._rec.predict``."""
        if not lines:
            return []
        crops: list[np.ndarray] = []
        valid_idxs: list[int] = []
        for idx, line in enumerate(lines):
            crop = crop_quad(prep.color, np.asarray(line.quad, dtype=np.float32), pad=4)
            if crop.size > 0 and crop.shape[0] > 2 and crop.shape[1] > 2:
                crops.append(crop)
                valid_idxs.append(idx)
        rec_map: dict[int, tuple[str, float | None]] = {}
        if crops:
            with self._lock:
                results = list(self._rec.predict(crops))
            for idx, r in zip(valid_idxs, results):
                raw_text = r["rec_text"][0] if isinstance(r["rec_text"], (tuple, list)) else r["rec_text"]
                text = str(raw_text).strip()
                score = float(r["rec_score"]) if r.get("rec_score") is not None else None
                probe = {
                    "box": lines[idx].box,
                    "quad": lines[idx].quad,
                    "text": text,
                    "score": score or 0.0,
                    "words": [],
                }
                if collapsed(probe):
                    self._reread_in_chunks(prep, probe)
                    text = str(probe.get("text", text)).strip()
                    score = float(probe["score"]) if probe.get("score") is not None else score
                rec_map[idx] = (text, score)

        out: list[Hypothesis] = []
        for idx, _line in enumerate(lines):
            text, score = rec_map.get(idx, ("", None))
            if not text:
                out.append(Hypothesis(self.name, "", None, []))
                continue
            tokens = detokenize_tokens([Token(w, score) for w in text.split()])
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), score, tokens))
        return out

    def detect(self, prep: Prepared) -> list[Line]:
        """Find the text lines (and read them: detection and recognition are one predict call)."""
        with self._lock:
            res = self._ocr.predict(prep.color)[0]
        segments = []
        words_all = res.get("text_word") or []
        regions_all = res.get("text_word_region") or []
        for i, (text, score, poly) in enumerate(zip(res["rec_texts"], res["rec_scores"], res["rec_polys"])):
            quad = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            words: list[tuple[str, tuple]] = []
            if i < len(words_all):
                raw_words = [
                    (w.strip(), quad_box(np.asarray(region, dtype=np.float32)))
                    for w, region in zip(words_all[i], regions_all[i])
                    if w.strip()
                ]
                glued = glue_punctuation(raw_words)
                joined = join_contractions([Token(w, float(score), box) for w, box in glued])
                words = [(t.text, t.box) for t in joined]
            seg = {"box": quad_box(quad), "quad": quad.tolist(), "text": text.strip(),
                   "score": float(score), "words": words}
            if collapsed(seg):
                self._reread_in_chunks(prep, seg)
            segments.append(seg)
        h, w = prep.color.shape[:2]
        if not segments and w / h > 3 and (prep.gray < 160).mean() > 0.002:
            # Nothing detected on what looks like a single cropped line (the detector can miss a
            # line that touches the image edges): read the whole strip.
            seg = {"box": (0, 0, w, h), "quad": [[0, 0], [w, 0], [w, h], [0, h]], "text": "", "score": 0.0,
                   "words": [], "whole_image": True}
            self._reread_in_chunks(prep, seg)
            segments.append(seg)
        return group_lines([s for s in segments if s["text"] or s["words"]])

    def _reread_in_chunks(self, prep: Prepared, seg: dict) -> None:
        """Re-read a collapsed line in pieces cut at the widest gaps between words."""
        crop = crop_quad(prep.color, np.asarray(seg["quad"]), pad=4)
        chunks = [crop[:, x0:x1] for x0, x1 in split_at_gaps(crop)]
        if not chunks:
            return
        texts, scores = [], []
        with self._lock:
            results = list(self._rec.predict(chunks))
        for r in results:
            raw_text = r["rec_text"][0] if isinstance(r["rec_text"], (tuple, list)) else r["rec_text"]
            text = raw_text.strip()
            if text:
                texts.append(text)
                scores.append(float(r["rec_score"]))
        if texts and len(" ".join(texts)) > len(seg["text"]):
            seg["text"] = " ".join(texts)
            seg["score"] = float(np.mean(scores))
            seg["words"] = []  # word regions belonged to the collapsed reading
            seg["rechunked"] = True

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        """Join pre-recognized segments, or call ``_rec.predict`` on empty short-circuited lines."""
        out: list[Hypothesis] = []
        need_rec_idxs: list[int] = []
        for i, line in enumerate(lines):
            has_text = any(s.get("text") or s.get("words") for s in line.segments)
            if not has_text:
                need_rec_idxs.append(i)

        if need_rec_idxs and len(need_rec_idxs) == len(lines) and getattr(self, "_rec", None) is not None:
            return self.read_lines(prep, lines)

        rec_fallback = (
            dict(zip(need_rec_idxs, self.read_lines(prep, [lines[i] for i in need_rec_idxs])))
            if need_rec_idxs and getattr(self, "_rec", None) is not None
            else {}
        )
        for i, line in enumerate(lines):
            if i in rec_fallback:
                out.append(rec_fallback[i])
                continue
            tokens = [Token(w, s["score"], box) for s in line.segments for w, box in s["words"]]
            if not tokens:  # no word regions: split the segment text and share its score
                tokens = [Token(w, s["score"]) for s in line.segments for w in s["text"].split()]
            tokens = join_contractions(tokens)
            scores = [s["score"] for s in line.segments if s["score"] is not None]
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens),
                                  float(np.mean(scores)) if scores else None, tokens))
        return out


def collapsed(seg: dict) -> bool:
    """True when the recogniser returned far too little text for the width of the line.

    PP-OCRv6_medium_rec sometimes reads a whole, clearly written IAM line as "[" or "T" (11 of 100
    test lines), while the same line cut in two reads fine. Handwriting has about two characters
    per line-height of width; under 0.6 means the reading collapsed.
    """
    x0, y0, x1, y1 = seg["box"]
    aspect = (x1 - x0) / max(1, y1 - y0)
    return aspect > 3 and len(seg["text"]) < 0.6 * aspect


def split_at_gaps(crop: np.ndarray, max_aspect: float = 6.0, pad: int = 6) -> list[tuple[int, int]]:
    """Column ranges of at most ~max_aspect line-heights, cut in the middle of inter-word gaps.

    Internal boundaries get a small horizontal padding (`pad` px) so slanted cursive strokes are
    not clipped mid-letter; `eff_target` reserves room so padded chunks still fit `max_aspect`.
    """
    import cv2

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    cols = ink.sum(axis=0)
    h, w = gray.shape
    empty = cols <= max(1, 0.01 * h)
    gaps, start = [], None  # (centre, width) of each run of empty columns
    for x, e in enumerate(empty):
        if e and start is None:
            start = x
        elif not e and start is not None:
            gaps.append(((start + x) // 2, x - start))
            start = None
    if start is not None:
        gaps.append(((start + w) // 2, w - start))
    target = int(max_aspect * h)
    pad = max(0, pad)
    eff_target = max(8, target - 2 * pad) if pad else target
    stop_limit = max(8, target - pad) if pad else target
    cuts, left = [], 0
    while w - left > (stop_limit if left > 0 else target):
        window = [g for g in gaps if left + 0.4 * eff_target < g[0] <= left + eff_target]
        cut = max(window, key=lambda g: g[1])[0] if window else left + eff_target
        cuts.append(cut)
        left = cut
    edges = [0, *cuts, w]
    ranges = []
    for a, b in zip(edges, edges[1:]):
        if b - a <= 4:
            continue
        pa = max(0, a - pad) if a > 0 else 0
        pb = min(w, b + pad) if b < w else w
        ranges.append((pa, pb))
    return ranges
