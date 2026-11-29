"""EasyOCR (CRAFT + CRNN, PyTorch) as a line recogniser.

v2 called `readtext()` on the whole page, which returns one entry per word or phrase, and joined
them with newlines, so "lines" from EasyOCR were really words. Here it only *recognises* the line
crops the shared detector found (`recognize()`), so its output lines up with the other engines.
"""
from __future__ import annotations

import numpy as np

from ..imaging import Prepared, crop_quad
from ..model import Hypothesis, Line, Token
from .base import Engine


class EasyOCREngine(Engine):
    name = "easyocr"
    label = "EasyOCR"
    description = "EasyOCR English recogniser on each detected line"

    def _load(self) -> None:
        import easyocr

        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.version = easyocr.__version__
        self.model = "english_g2"

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        out = []
        for line in lines:
            crop = crop_quad(prep.normalized, np.asarray(line.quad), pad=6)
            h, w = crop.shape[:2]
            res = self._reader.recognize(crop, horizontal_list=[[0, w, 0, h]], free_list=[], detail=1)
            text = " ".join(r[1].strip() for r in res if r[1].strip())
            conf = float(np.mean([r[2] for r in res])) if res else None
            out.append(Hypothesis(self.name, text, conf, [Token(t, conf) for t in text.split()]))
        return out
