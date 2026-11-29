"""Tesseract 5 (LSTM), one line at a time (--psm 7) on the binarised page.

Line crops are scaled to 40 px high first. Tesseract's LSTM expects print-sized text (x-height
around 20 px); on a 130 px handwritten line it returned nothing at all for most of sample_2, and
scaling took its CER there from 0.70 to 0.34.

Tesseract was built for print. It is the weakest reader of handwriting here and carries the
smallest weight, but its errors are unlike the neural engines' errors, which is what voting needs.
"""
from __future__ import annotations

import shutil

import cv2
import numpy as np

from ..config import settings
from ..imaging import Prepared, crop_quad
from ..model import Hypothesis, Line, Token
from .base import Engine

LINE_HEIGHT = 40


class TesseractEngine(Engine):
    name = "tesseract"
    label = "Tesseract 5"
    description = "Tesseract LSTM, single-line mode on the binarised page"

    def _load(self) -> None:
        import pytesseract

        cmd = settings.tesseract_cmd or shutil.which("tesseract")
        if not cmd:
            raise RuntimeError("tesseract binary not found (brew install tesseract / apt install tesseract-ocr)")
        pytesseract.pytesseract.tesseract_cmd = cmd
        self._pt = pytesseract
        self.version = str(pytesseract.get_tesseract_version())
        self.model = "eng (LSTM), --psm 7"

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        out = []
        for line in lines:
            crop = crop_quad(prep.binary, np.asarray(line.quad), pad=10)
            f = LINE_HEIGHT / max(1, crop.shape[0])
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
            data = self._pt.image_to_data(crop, config="--psm 7 --oem 1", output_type=self._pt.Output.DICT)
            tokens = [Token(t.strip(), float(c) / 100) for t, c in zip(data["text"], data["conf"])
                      if t.strip() and float(c) >= 0]
            conf = float(np.mean([t.conf for t in tokens])) if tokens else None
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), conf, tokens))
        return out
