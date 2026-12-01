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

        self._ocr = PaddleOCR(
            text_detection_model_name=settings.paddle_det_model,
            text_recognition_model_name=settings.paddle_rec_model,
            use_doc_orientation_classify=False,  # pages are upright after EXIF + deskew
            use_doc_unwarping=False,             # UVDoc unwarping bends handwriting baselines
            use_textline_orientation=False,
            return_word_box=True,
            **common_kwargs,
        )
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
                for w, region in zip(words_all[i], regions_all[i]):
                    if not w.strip():
                        continue
                    box = quad_box(np.asarray(region, dtype=np.float32))
                    if words and not any(c.isalnum() for c in w):
                        # word regions split punctuation off ("dark", ";"); the line text doesn't
                        # ("dark;"). Glue it back so words match what was written.
                        prev, pb = words[-1]
                        words[-1] = (prev + w.strip(), (pb[0], min(pb[1], box[1]), max(pb[2], box[2]), max(pb[3], box[3])))
                    else:
                        words.append((w.strip(), box))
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
        texts, scores = [], []
        with self._lock:
            for x0, x1 in split_at_gaps(crop):
                r = self._rec.predict([crop[:, x0:x1]])[0]
                if r["rec_text"].strip():
                    texts.append(r["rec_text"].strip())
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


def join_contractions(tokens: list[Token]) -> list[Token]:
    """PP-OCRv6 writes "can' t" and "we' ve" with a space after the apostrophe. Joining them back
    took WER on the bundled samples from 34.6% to 24.0% (eval/RESULTS.md)."""
    out: list[Token] = []
    for t in tokens:
        if out and out[-1].text.endswith(("'", "\u2019")) and t.text.casefold() in _SUFFIXES and len(out[-1].text) > 1:
            prev = out[-1]
            box = None
            if prev.box and t.box:
                box = (min(prev.box[0], t.box[0]), min(prev.box[1], t.box[1]), max(prev.box[2], t.box[2]), max(prev.box[3], t.box[3]))
            out[-1] = Token(prev.text + t.text, prev.conf, box or prev.box)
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


def split_at_gaps(crop: np.ndarray, max_aspect: float = 6.0) -> list[tuple[int, int]]:
    """Column ranges of at most ~max_aspect line-heights, cut in the middle of inter-word gaps."""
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
    target = int(max_aspect * h)
    cuts, left = [], 0
    while w - left > target:
        window = [g for g in gaps if left + 0.4 * target < g[0] <= left + target]
        cut = max(window, key=lambda g: g[1])[0] if window else left + target
        cuts.append(cut)
        left = cut
    edges = [0, *cuts, w]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a > 4]
