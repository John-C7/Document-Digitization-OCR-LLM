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


def _is_punct_only_box(text: str, box: tuple[int, int, int, int]) -> bool:
    """True for detector boxes that are trivially tiny or contain only punctuation."""
    x0, y0, x1, y1 = box
    if (x1 - x0) <= 4 or (y1 - y0) <= 4:
        return True
    stripped = text.strip()
    if stripped and not any(c.isalnum() for c in stripped):
        return True
    return False


class CRNNEngine(Engine):
    name = "crnn"
    label = "Custom CRNN-CTC"
    case_aware = False
    description = "Project CRNN-CTC word reader trained on IAM (best-path decoding)"

    def __init__(self, decoder: str = "best_path") -> None:
        super().__init__()
        self.decoder = decoder
        self._tree = None
        self._read_word = None
        self._default_read = None
        self._session = None
        self._chars: list[str] = []
        self._transform = None

    def _load(self) -> None:
        from htr_pipeline.reader import _load_model, read, transform

        self._session, self._chars = _load_model()  # load reader.onnx now, so missing weights switch this engine off here, not mid-run
        self._transform = transform
        self._read_word = read
        self._default_read = read
        self._tree = None
        if self.decoder == "word_beam_search" and settings.lexicon_path.exists():
            from htr_pipeline.reader.ctc import PrefixTree

            words = settings.lexicon_path.read_text(encoding="utf-8", errors="ignore").split()
            self._tree = PrefixTree([w.upper() for w in words if w.isalpha()])
        self.version = "htr-pipeline 1.2"
        self.model = "reader.onnx (IAM words, 42 symbols)"

    def _infer_word(self, word: np.ndarray) -> tuple[str, float | None]:
        if self._session is not None and self._transform is not None and self._read_word is self._default_read:
            from htr_pipeline.reader.ctc import ctc_best_path_with_conf, ctc_single_word_beam_search

            img = self._transform(word)[None, None].astype(np.float32)
            probs = self._session.run(None, {"input": img})[0]
            if self.decoder == "best_path":
                text, conf = ctc_best_path_with_conf(probs, self._chars)[0]
                return text.strip(), conf
            text = ctc_single_word_beam_search(probs, self._chars, 25, self._tree)[0]
            return text.strip(), None
        return self._read_word(word, self.decoder, self._tree).strip(), None

    def detect_words(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        from htr_pipeline.word_detector import detect

        return [(int(d.aabb.xmin), int(d.aabb.ymin), int(d.aabb.xmax), int(d.aabb.ymax))
                for d in detect(gray, 0.4, 1)]

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        out = []
        page = prep.enhanced
        for line in lines:
            words_with_boxes = [(w, box) for seg in line.segments for w, box in seg["words"]]
            tokens = []
            if words_with_boxes:
                for text_hint, (x0, y0, x1, y1) in words_with_boxes:
                    if _is_punct_only_box(text_hint, (x0, y0, x1, y1)):
                        continue
                    x0, y0 = max(0, x0 - 3), max(0, y0 - 3)
                    word = page[y0:y1 + 3, x0:x1 + 3]
                    if word.size and word.shape[0] > 4 and word.shape[1] > 4:
                        text, conf = self._infer_word(word)
                        if text:
                            tokens.append(Token(text, conf, (x0, y0, x1, y1)))
            else:
                crop = crop_quad(page, np.asarray(line.quad), pad=4)
                for (x0, y0, x1, y1) in sorted(self.detect_words(crop)):
                    if _is_punct_only_box("", (x0, y0, x1, y1)):
                        continue
                    word = crop[y0:y1, x0:x1]
                    if word.size and word.shape[0] > 4 and word.shape[1] > 4:
                        text, conf = self._infer_word(word)
                        if text:
                            tokens.append(Token(text, conf))
            confs = [t.conf for t in tokens if t.conf is not None]
            hyp_conf = float(np.mean(confs)) if confs else None
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), hyp_conf, tokens))
        return out
