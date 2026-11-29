"""The project's own CRNN-CTC handwriting reader (HTRPipeline, trained on IAM words).

It reads one *word* image at a time and its alphabet is capitals, digits, ' and - only
(models/reader.json), so its output is upper case. That is why v2's CER for it looked terrible
(84%) even when the words were right: CER is case-sensitive. The engine is marked case-unaware;
ROVER compares words case-insensitively and takes the spelling's case from a case-aware engine.

Word boxes come from PP-OCRv6's word regions. When Paddle is off, the HTR word detector finds them.
"""
from __future__ import annotations

import numpy as np

from ..config import settings
from ..imaging import Prepared, crop_quad
from ..model import Hypothesis, Line, Token
from .base import Engine


class CRNNEngine(Engine):
    name = "crnn"
    label = "Custom CRNN-CTC"
    case_aware = False
    description = "Project CRNN-CTC word reader trained on IAM (best-path decoding)"

    def _load(self) -> None:
        from htr_pipeline.reader import _load_model, read
        from htr_pipeline.reader.ctc import PrefixTree

        _load_model()  # load reader.onnx now, so missing weights switch this engine off here, not mid-run
        self._read_word = read
        self._tree = None
        if settings.lexicon_path.exists():
            words = settings.lexicon_path.read_text(encoding="utf-8", errors="ignore").split()
            self._tree = PrefixTree([w.upper() for w in words if w.isalpha()])
        self.version = "htr-pipeline 1.2"
        self.model = "reader.onnx (IAM words, 42 symbols)"

    def detect_words(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        from htr_pipeline.word_detector import detect

        return [(int(d.aabb.xmin), int(d.aabb.ymin), int(d.aabb.xmax), int(d.aabb.ymax))
                for d in detect(gray, 0.4, 1)]

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        out = []
        page = prep.enhanced
        for line in lines:
            boxes = [box for seg in line.segments for _, box in seg["words"]]
            tokens = []
            if boxes:
                for (x0, y0, x1, y1) in boxes:
                    x0, y0 = max(0, x0 - 3), max(0, y0 - 3)
                    word = page[y0:y1 + 3, x0:x1 + 3]
                    if word.size and word.shape[0] > 4 and word.shape[1] > 4:
                        text = self._read_word(word, "best_path", None).strip()
                        if text:
                            tokens.append(Token(text, None, (x0, y0, x1, y1)))
            else:
                crop = crop_quad(page, np.asarray(line.quad), pad=4)
                for (x0, y0, x1, y1) in sorted(self.detect_words(crop)):
                    text = self._read_word(crop[y0:y1, x0:x1], "best_path", None).strip()
                    if text:
                        tokens.append(Token(text))
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), None, tokens))
        return out
