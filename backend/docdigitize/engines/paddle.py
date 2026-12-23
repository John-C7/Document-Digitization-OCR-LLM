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
        # Reuse the recognition predictor already owned by PaddleOCR's pipeline
        # instead of loading a second TextRecognition model (~10.7s extra startup).
        pipeline = getattr(self._ocr, "paddlex_pipeline", None)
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
        """The text came with detection: join each line's segments left to right."""
        out = []
        for line in lines:
            tokens = [Token(w, s["score"], box) for s in line.segments for w, box in s["words"]]
            if not tokens:  # no word regions: split the segment text and share its score
                tokens = [Token(w, s["score"]) for s in line.segments for w in s["text"].split()]
            tokens = join_contractions(tokens)
            scores = [s["score"] for s in line.segments if s["score"] is not None]
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens),
                                  float(np.mean(scores)) if scores else None, tokens))
        return out


_SUFFIXES = {"t", "s", "d", "m", "ll", "re", "ve"}
_OPEN_PUNCT = frozenset("([{\u201c\u2018")
_CLOSE_PUNCT = frozenset(",.;:!?)]}\u201d\u2019")


def _merge_boxes(a: tuple | None, b: tuple | None) -> tuple | None:
    if a and b:
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
    return a or b


def glue_punctuation(items: list[tuple[str, tuple | None]]) -> list[tuple[str, tuple | None]]:
    """Attach split opening punctuation to the next word and closing punctuation to the previous.

    Straight quotes (\" and ') open when not currently inside a matching quote and another token
    follows, and close otherwise.
    """
    cleaned = [(text.strip(), box) for text, box in items if text.strip()]
    words: list[tuple[str, tuple | None]] = []
    pending: list[tuple[str, tuple | None]] = []
    in_dquote = False
    in_squote = False
    n = len(cleaned)
    for idx, (s, box) in enumerate(cleaned):
        is_punct = not any(c.isalnum() for c in s)
        if not is_punct:
            if pending:
                prefix = "".join(p for p, _ in pending)
                pbox = box
                for _, pb in pending:
                    pbox = _merge_boxes(pb, pbox)
                words.append((prefix + s, pbox))
                pending.clear()
            else:
                words.append((s, box))
            continue

        has_next = idx + 1 < n
        next_s = cleaned[idx + 1][0] if has_next else ""
        next_is_close = bool(next_s) and all(c in _CLOSE_PUNCT for c in next_s)
        is_split_apostrophe = (
            s in ("'", "\u2019")
            and bool(words)
            and words[-1][0][-1:].isalnum()
            and has_next
            and _is_contraction_suffix(next_s)
        )
        if all(c in _OPEN_PUNCT for c in s):
            pending.append((s, box))
        elif all(c == '"' for c in s):
            if words and (in_dquote or not has_next or next_is_close):
                prev, pb = words[-1]
                words[-1] = (prev + s, _merge_boxes(pb, box))
                in_dquote = False
            else:
                pending.append((s, box))
                in_dquote = True
        elif all(c == "'" for c in s):
            if is_split_apostrophe:
                prev, pb = words[-1]
                words[-1] = (prev + s, _merge_boxes(pb, box))
            elif words and (in_squote or not has_next or next_is_close):
                prev, pb = words[-1]
                words[-1] = (prev + s, _merge_boxes(pb, box))
                in_squote = False
            else:
                pending.append((s, box))
                in_squote = True
        elif words:
            prev, pb = words[-1]
            words[-1] = (prev + s, _merge_boxes(pb, box))
        else:
            pending.append((s, box))

    if pending:
        if words and all(c in {'"', "'"} for p, _ in pending for c in p):
            suffix = "".join(p for p, _ in pending)
            prev, pb = words[-1]
            for _, pbox in pending:
                pb = _merge_boxes(pb, pbox)
            words[-1] = (prev + suffix, pb)
        else:
            words.extend(pending)
    return words


_CLOSE_PUNCT_STR = "".join(_CLOSE_PUNCT)


def _is_contraction_suffix(text: str) -> bool:
    core = text.rstrip(_CLOSE_PUNCT_STR)
    return bool(core) and core.casefold() in _SUFFIXES


def join_contractions(tokens: list[Token]) -> list[Token]:
    """PP-OCRv6 writes "can' t" and "we' ve" with a space after the apostrophe. Joining them back
    took WER on the bundled samples from 34.6% to 24.0% (eval/RESULTS.md)."""
    out: list[Token] = []
    for t in tokens:
        if out and out[-1].text.endswith(("'", "\u2019")) and _is_contraction_suffix(t.text) and len(out[-1].text) > 1:
            prev = out[-1]
            out[-1] = Token(prev.text + t.text, prev.conf, _merge_boxes(prev.box, t.box))
        elif (
            out
            and out[-1].text[-1:].isalnum()
            and t.text.startswith(("'", "\u2019"))
            and _is_contraction_suffix(t.text[1:])
        ):
            prev = out[-1]
            out[-1] = Token(prev.text + t.text, prev.conf, _merge_boxes(prev.box, t.box))
        else:
            out.append(t)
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
