"""The project's own CRNN-CTC handwriting reader (HTRPipeline, trained on IAM words).

It reads one *word* image at a time and its alphabet is capitals, digits, ' and - only
(models/reader.json), so its output is upper case. That is why v2's CER for it looked terrible
(84%) even when the words were right: CER is case-sensitive. The engine is marked case-unaware;
ROVER compares words case-insensitively and takes the spelling's case from a case-aware engine.

Word boxes come from PP-OCRv6's word regions. When Paddle is off, the HTR word detector finds them.
"""
from __future__ import annotations

import inspect
import logging
import unicodedata
from pathlib import Path

import numpy as np

from ..config import settings
from ..imaging import Prepared, crop_quad
from ..model import Hypothesis, Line, Token
from .base import Engine

log = logging.getLogger("docdigitize.engines.crnn")

_MAX_ASPECT_RATIO = 20.0
_MIN_WORD_DIM = 4


def _is_punct_only_box(text: str, box: tuple[int, int, int, int]) -> bool:
    """True for detector boxes that are trivially tiny or contain only punctuation."""
    x0, y0, x1, y1 = box
    if (x1 - x0) <= _MIN_WORD_DIM or (y1 - y0) <= _MIN_WORD_DIM:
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

    def __init__(
        self,
        decoder: str = "best_path",
        *,
        lexicon_path: Path | None = None,
        use_gpu: bool | None = None,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.lexicon_path = Path(lexicon_path) if lexicon_path is not None else None
        self.use_gpu = use_gpu
        self.model_hash: str | None = None
        self.providers: list[str] = []
        self.architecture: str = "crnn_ctc"
        self.model_version: str = "1.2"
        self.input_height: int = 48
        self._meta: dict = {}
        self._tree = None
        self._read_word = None
        self._default_read = None
        self._session = None
        self._chars: list[str] = []
        self._transform = None

    def _load(self) -> None:
        import importlib

        reader_mod = importlib.import_module("htr_pipeline.reader")

        _load_model = reader_mod._load_model
        sig = inspect.signature(_load_model)
        if "use_gpu" in sig.parameters:
            self._session, self._chars = _load_model(use_gpu=self.use_gpu)
        else:
            self._session, self._chars = _load_model()
        self._transform = reader_mod.transform
        self._read_word = reader_mod.read
        self._default_read = reader_mod.read

        meta_fn = getattr(reader_mod, "_load_model_meta", None)
        if callable(meta_fn):
            try:
                sig_meta = inspect.signature(meta_fn)
                raw_meta = meta_fn(use_gpu=self.use_gpu) if "use_gpu" in sig_meta.parameters else meta_fn()
                self._meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            except Exception:
                self._meta = {}
        else:
            self._meta = {}

        self.case_aware = any(c.islower() for c in self._chars)
        self.architecture = str(self._meta.get("architecture") or "crnn_ctc")
        self.model_version = str(self._meta.get("version") or "1.2")
        try:
            self.input_height = int(self._meta.get("input_height") or 48)
        except (TypeError, ValueError):
            self.input_height = 48

        sha_fn = getattr(reader_mod, "model_sha256", None)
        self.model_hash = sha_fn() if callable(sha_fn) else None

        get_providers = getattr(self._session, "get_providers", None)
        if callable(get_providers):
            self.providers = list(get_providers())
        else:
            select_fn = getattr(reader_mod, "_select_providers", None)
            self.providers = list(select_fn(self.use_gpu)) if callable(select_fn) else []

        self._tree = None
        if self.decoder == "word_beam_search":
            self._ensure_prefix_tree()

        self.version = f"htr-pipeline {self.model_version}"
        symbol_count = len(self._chars) or 42
        case_tag = "mixed-case" if self.case_aware else "upper-only"
        if self.model_hash:
            self.model = (
                f"reader.onnx ({self.architecture}, {symbol_count} symbols, {case_tag}, "
                f"sha256:{self.model_hash[:8]})"
            )
        else:
            self.model = f"reader.onnx ({self.architecture}, {symbol_count} symbols, {case_tag})"

    def _ensure_prefix_tree(self):
        if self._tree is not None:
            return self._tree
        lex_path = self.lexicon_path if self.lexicon_path is not None else settings.lexicon_path
        if lex_path.exists():
            from htr_pipeline.reader.ctc import PrefixTree

            words = lex_path.read_text(encoding="utf-8", errors="ignore").split()
            if self.case_aware:
                variants: set[str] = set()
                for w in words:
                    if w.isalpha():
                        variants.add(w.lower())
                        variants.add(w.title())
                        variants.add(w.upper())
                self._tree = PrefixTree(sorted(variants))
            else:
                self._tree = PrefixTree([w.upper() for w in words if w.isalpha()])
        return self._tree

    def vocab_summary(self) -> dict:
        """Return structured metadata describing the loaded CRNN alphabet and runtime."""
        return {
            "size": len(self._chars),
            "case_aware": bool(self.case_aware),
            "architecture": self.architecture,
            "version": self.model_version,
            "input_height": self.input_height,
            "has_lowercase": any(c.islower() for c in self._chars),
            "has_uppercase": any(c.isupper() for c in self._chars),
            "has_digits": any(c.isdigit() for c in self._chars),
            "punctuation": [c for c in self._chars if not c.isalnum() and not c.isspace()],
            "symbols": list(self._chars),
            "model_hash": self.model_hash,
            "decoder": self.decoder,
            "providers": list(self.providers),
        }

    def _valid_word_crop(self, word: np.ndarray | None, *, warn: bool = True) -> bool:
        if word is None or word.size == 0 or word.ndim < 2:
            return False
        h, w = word.shape[0], word.shape[1]
        if h <= _MIN_WORD_DIM or w <= _MIN_WORD_DIM:
            return False
        aspect = w / h
        if warn and aspect > _MAX_ASPECT_RATIO:
            log.warning("CRNN received ultra-wide word crop (%dx%d, aspect=%.1f); letting guarded transform handle it", w, h, aspect)
        return True

    def _infer_word(self, word: np.ndarray, *, _validated: bool = False) -> tuple[str, float | None]:
        if not _validated and not self._valid_word_crop(word):
            return "", None
        if self._session is not None and self._transform is not None and self._read_word is self._default_read:
            from htr_pipeline.reader.ctc import ctc_best_path_with_conf, ctc_single_word_beam_search

            img = self._transform(word)[None, None].astype(np.float32)
            probs = self._session.run(None, {"input": img})[0]
            if self.decoder == "best_path":
                text, conf = ctc_best_path_with_conf(probs, self._chars)[0]
                return unicodedata.normalize("NFC", text.strip()), conf
            if self.decoder == "word_beam_search":
                text = ctc_single_word_beam_search(probs, self._chars, 25, self._tree)[0]
                return unicodedata.normalize("NFC", text.strip()), None
            raise ValueError(f"Unknown CRNN decoder: {self.decoder!r}")
        text = self._read_word(word, self.decoder, self._tree)
        return unicodedata.normalize("NFC", text.strip()), None

    def compare_decoders(self, word: np.ndarray, *, prefix_tree=None) -> dict[str, dict]:
        """Run both greedy best-path and word beam search on a single word crop."""
        if self._session is None or self._transform is None or not self._valid_word_crop(word):
            return {
                "best_path": {"text": None, "conf": None},
                "word_beam_search": {"text": None, "conf": None},
            }
        from htr_pipeline.reader.ctc import ctc_best_path_with_conf, ctc_single_word_beam_search

        tree = prefix_tree if prefix_tree is not None else self._ensure_prefix_tree()
        img = self._transform(word)[None, None].astype(np.float32)
        probs = self._session.run(None, {"input": img})[0]
        bp_text, bp_conf = ctc_best_path_with_conf(probs, self._chars)[0]
        bs_text = ctc_single_word_beam_search(probs, self._chars, 25, tree)[0]
        return {
            "best_path": {"text": unicodedata.normalize("NFC", bp_text.strip()), "conf": bp_conf},
            "word_beam_search": {"text": unicodedata.normalize("NFC", bs_text.strip()), "conf": None},
        }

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
                    if self._valid_word_crop(word):
                        text, conf = self._infer_word(word, _validated=True)
                        if text:
                            tokens.append(Token(text, conf, (x0, y0, x1, y1)))
            else:
                crop = crop_quad(page, np.asarray(line.quad), pad=4)
                for (x0, y0, x1, y1) in sorted(self.detect_words(crop)):
                    if _is_punct_only_box("", (x0, y0, x1, y1)):
                        continue
                    word = crop[y0:y1, x0:x1]
                    if self._valid_word_crop(word):
                        text, conf = self._infer_word(word, _validated=True)
                        if text:
                            tokens.append(Token(text, conf))
            confs = [t.conf for t in tokens if t.conf is not None]
            hyp_conf = float(np.mean(confs)) if confs else None
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), hyp_conf, tokens))
        return out
