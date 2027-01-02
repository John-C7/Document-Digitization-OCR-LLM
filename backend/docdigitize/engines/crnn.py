"""The project's own CRNN-CTC handwriting reader (HTRPipeline, trained on IAM words).

It reads one *word* image at a time and its alphabet is capitals, digits, ' and - only
(models/reader.json), so its output is upper case. That is why v2's CER for it looked terrible
(84%) even when the words were right: CER is case-sensitive. The engine is marked case-unaware;
ROVER compares words case-insensitively and takes the spelling's case from a case-aware engine.

Word boxes come from PP-OCRv6's word regions. When Paddle is off, the HTR word detector finds them.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..config import settings
from ..detok import lm_tokens
from ..imaging import Prepared, crop_quad
from ..model import Hypothesis, Line, Token
from .base import Engine
from .textnorm import detokenize_text, detokenize_tokens, parse_semver_major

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
    supports_cancel = True   # read() takes a cancel_check and calls it between lines and batches
    label = "Custom CRNN-CTC"
    case_aware = False
    description = "Project CRNN-CTC word reader trained on IAM (best-path decoding)"

    def __init__(
        self,
        decoder: str | None = None,
        *,
        lexicon_path: Path | None = None,
        use_gpu: bool | None = None,
        beam_width: int = 10,
        top_k_beams: int | None = None,
        kenlm_path: str | Path | None = None,
        kenlm_alpha: float | None = None,
        kenlm_beta: float | None = None,
        beam_lexicon_rescore: bool | None = None,
        beam_lexicon_margin: float | None = None,
        beam_lexicon_penalty: float | None = None,
    ) -> None:
        super().__init__()
        self._decoder_explicit = decoder is not None
        self._top_k_explicit = top_k_beams is not None
        self.decoder = decoder if decoder is not None else "best_path"
        self.lexicon_path = Path(lexicon_path) if lexicon_path is not None else None
        self.use_gpu = use_gpu
        self.beam_width: int = int(beam_width)
        self.top_k_beams = max(1, int(top_k_beams)) if top_k_beams is not None else 1
        self.spaced_punctuation: bool = False
        self._kenlm_path_override = str(kenlm_path) if kenlm_path is not None else None
        self._kenlm_alpha_override = float(kenlm_alpha) if kenlm_alpha is not None else None
        self._kenlm_beta_override = float(kenlm_beta) if kenlm_beta is not None else None
        self.kenlm_path: str = (
            self._kenlm_path_override
            if self._kenlm_path_override is not None
            else getattr(settings, "crnn_kenlm_path", "")
        )
        self.kenlm_alpha: float = (
            self._kenlm_alpha_override
            if self._kenlm_alpha_override is not None
            else float(getattr(settings, "crnn_kenlm_alpha", 0.5))
        )
        self.kenlm_beta: float = (
            self._kenlm_beta_override
            if self._kenlm_beta_override is not None
            else float(getattr(settings, "crnn_kenlm_beta", 1.0))
        )
        self.beam_lexicon_rescore: bool = (
            bool(beam_lexicon_rescore)
            if beam_lexicon_rescore is not None
            else bool(getattr(settings, "beam_lexicon_rescore", True))
        )
        self.beam_lexicon_margin: float = (
            float(beam_lexicon_margin)
            if beam_lexicon_margin is not None
            else float(getattr(settings, "beam_lexicon_margin", 4.0))
        )
        self.beam_lexicon_penalty: float = (
            float(beam_lexicon_penalty)
            if beam_lexicon_penalty is not None
            else float(getattr(settings, "beam_lexicon_penalty", 5.0))
        )
        self._beam_lexicon_cache: frozenset[str] | None = None
        self.model_hash: str | None = None
        self.providers: list[str] = []
        self.architecture: str = "crnn_ctc"
        self.model_version: str = "1.2"
        self.input_height: int = 48
        self.granularity: str = "word"
        self.temperature: float | None = None
        self._meta: dict = {}
        self._tree = None
        self._read_word = None
        self._default_read = None
        self._session = None
        self._parallel_session = None
        self._chars: list[str] = []
        self._transform = None
        self._lm = None
        self.lm_error: str | None = None  # why a configured language model is not in use

    def _load_language_model(self) -> None:
        """Load the configured model, or fall back to the plain beam and record why (SC-014-07)."""
        self._lm = None
        self.lm_error = None
        if not self.kenlm_path or self.decoder != "prefix_beam_search":
            return
        from htr_pipeline.reader.lm import ArpaModel

        try:
            self._lm = ArpaModel(self.kenlm_path)
        except (OSError, ValueError, KeyError, IndexError) as ex:
            self.lm_error = f"{type(ex).__name__}: {ex}"
            log.warning("CRNN language model not loaded (%s); reading without it", self.lm_error)

    def _lm_beams(self, probs: np.ndarray, top_k: int) -> tuple[list[tuple[str, float]], str, float | None]:
        """Beams in the language model's order with their own acoustic scores, the raw winning text, and the
        margin over every surviving beam: the acoustic runner-up may not be in the model's top ones."""
        from htr_pipeline.reader.lm import ctc_lm_beam_search

        beams = ctc_lm_beam_search(
            probs, self._chars, self._lm,
            alpha=self.kenlm_alpha, beta=self.kenlm_beta,
            beam_width=max(25, top_k, self.beam_width), top_k=max(25, top_k, self.beam_width),
            split_words=lm_tokens,
        )[0]
        kept = [b for b in beams if b.text.strip()]
        norm = [(unicodedata.normalize("NFC", b.text.strip()), b.acoustic) for b in kept]
        if not norm:
            return [], "", None
        return norm[:top_k], kept[0].text.strip(), self._acoustic_margin(norm)

    def _resolve_kenlm_meta(self, reader_mod) -> None:
        meta: dict = {}
        meta_dir: Path | None = None
        model_path_fn = getattr(reader_mod, "model_path", None)
        if callable(model_path_fn):
            try:
                p = Path(model_path_fn("reader.json"))
                if p.is_file():
                    meta_dir = p.parent
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        meta = raw
            except Exception:
                meta = {}
                meta_dir = None
        if self._kenlm_path_override is not None:
            self.kenlm_path = self._kenlm_path_override
        elif isinstance(meta.get("kenlm_path"), str) and meta["kenlm_path"].strip():
            raw_kp = Path(meta["kenlm_path"].strip())
            if not raw_kp.is_absolute() and meta_dir is not None:
                self.kenlm_path = str((meta_dir / raw_kp).resolve())
            else:
                self.kenlm_path = str(raw_kp)
        else:
            self.kenlm_path = getattr(settings, "crnn_kenlm_path", "")

        if self._kenlm_alpha_override is not None:
            self.kenlm_alpha = self._kenlm_alpha_override
        elif isinstance(meta.get("kenlm_alpha"), (int, float)) and not isinstance(meta["kenlm_alpha"], bool):
            self.kenlm_alpha = float(meta["kenlm_alpha"])
        else:
            self.kenlm_alpha = float(getattr(settings, "crnn_kenlm_alpha", 0.5))

        if self._kenlm_beta_override is not None:
            self.kenlm_beta = self._kenlm_beta_override
        elif isinstance(meta.get("kenlm_beta"), (int, float)) and not isinstance(meta["kenlm_beta"], bool):
            self.kenlm_beta = float(meta["kenlm_beta"])
        else:
            self.kenlm_beta = float(getattr(settings, "crnn_kenlm_beta", 1.0))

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

        raw_granularity = str(self._meta.get("granularity") or "word").strip().lower()
        self.granularity = "line" if raw_granularity == "line" else "word"
        self.spaced_punctuation = self._resolve_spaced_punctuation()
        if self.granularity == "line" and self.case_aware:
            if not self._decoder_explicit:
                self.decoder = "prefix_beam_search"
            if not self._top_k_explicit and self.decoder == "prefix_beam_search":
                self.top_k_beams = 5

        raw_temp = self._meta.get("temperature")
        if raw_temp is not None and not isinstance(raw_temp, bool):
            try:
                parsed_temp = float(raw_temp)
                self.temperature = parsed_temp if math.isfinite(parsed_temp) else None
            except (TypeError, ValueError):
                self.temperature = None
        else:
            self.temperature = None

        loaded_file = str(self._meta.get("loaded_model_file") or "reader.onnx")
        sha_fn = getattr(reader_mod, "model_sha256", None)
        if callable(sha_fn):
            try:
                sha_params = inspect.signature(sha_fn).parameters
            except (TypeError, ValueError):
                sha_params = {}
            self.model_hash = sha_fn(use_gpu=self.use_gpu) if "use_gpu" in sha_params else sha_fn()
        else:
            self.model_hash = None
        if not self.model_hash:
            model_path_fn = getattr(reader_mod, "model_path", None)
            if callable(model_path_fn):
                import hashlib

                digest = hashlib.sha256()
                hashed_any = False
                for fname in (loaded_file, "reader.json"):
                    try:
                        fpath = Path(model_path_fn(fname))
                        if fpath.is_file():
                            digest.update(fname.encode("utf-8"))
                            digest.update(fpath.read_bytes())
                            hashed_any = True
                    except Exception:
                        pass
                if hashed_any:
                    self.model_hash = digest.hexdigest()

        self._resolve_kenlm_meta(reader_mod)
        self._load_language_model()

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
                f"{loaded_file} ({self.architecture}, {symbol_count} symbols, {case_tag}, "
                f"sha256:{self.model_hash[:8]})"
            )
        else:
            self.model = f"{loaded_file} ({self.architecture}, {symbol_count} symbols, {case_tag})"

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
            "granularity": self.granularity,
            "temperature": self.temperature,
            "model_file": str(self._meta.get("loaded_model_file") or "reader.onnx"),
            "has_lowercase": any(c.islower() for c in self._chars),
            "has_uppercase": any(c.isupper() for c in self._chars),
            "has_digits": any(c.isdigit() for c in self._chars),
            "punctuation": [c for c in self._chars if not c.isalnum() and not c.isspace()],
            "symbols": list(self._chars),
            "model_hash": self.model_hash,
            "decoder": self.decoder,
            "language_model": self.language_model_summary(),
            "providers": list(self.providers),
        }

    def _run(self, batch: np.ndarray) -> np.ndarray:
        from htr_pipeline.reader import run_model

        return run_model(self._session, batch)

    def language_model_summary(self) -> dict:
        return {
            "active": self._lm is not None,
            "sha256": self._lm.sha256 if self._lm is not None else None,
            "alpha": self.kenlm_alpha if self._lm is not None else None,
            "beta": self.kenlm_beta if self._lm is not None else None,
            "error": self.lm_error,
        }

    def _call_transform(self, img: np.ndarray) -> np.ndarray:
        """Call ``self._transform`` forwarding ``target_height`` when supported."""
        try:
            params = inspect.signature(self._transform).parameters
            accepts_target_height = (
                "target_height" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_target_height = False
        if accepts_target_height:
            return self._transform(img, target_height=self.input_height)
        return self._transform(img)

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

    def _infer_word_with_alts(
        self,
        word: np.ndarray,
        *,
        _validated: bool = False,
    ) -> tuple[str, float | None, list[tuple[str, float]]]:
        if not _validated and not self._valid_word_crop(word):
            return "", None, []
        if self._session is not None and self._transform is not None and self._read_word is self._default_read:
            from htr_pipeline.reader.ctc import (
                ctc_best_path_with_conf,
                ctc_prefix_beam_search,
                ctc_single_word_beam_search,
            )

            img = self._call_transform(word)[None, None].astype(np.float32)
            probs = self._run(img)
            if self.decoder == "best_path":
                text, conf = ctc_best_path_with_conf(probs, self._chars)[0]
                return unicodedata.normalize("NFC", text.strip()), conf, []
            if self.decoder == "word_beam_search":
                text = ctc_single_word_beam_search(probs, self._chars, 25, self._tree)[0]
                return unicodedata.normalize("NFC", text.strip()), None, []
            if self.decoder == "prefix_beam_search":
                eff_top_k = max(self.top_k_beams, 5) if self._lm is not None else self.top_k_beams
                if self._lm is not None:
                    norm_beams, _raw, _margin = self._lm_beams(probs, eff_top_k)
                    if not norm_beams:
                        return "", None, []
                    top_text, top_lp = norm_beams[0]
                    return top_text, float(min(1.0, max(0.0, math.exp(top_lp)))), norm_beams
                if self.top_k_beams > 1:
                    beams = ctc_prefix_beam_search(
                        probs,
                        self._chars,
                        beam_width=max(self.beam_width, self.top_k_beams),
                        return_top_k=self.top_k_beams,
                    )[0]
                    norm_beams = [
                        (unicodedata.normalize("NFC", t.strip()), float(s))
                        for t, s in beams
                        if t.strip()
                    ]
                    if not norm_beams:
                        return "", None, []
                    top_text, top_lp = norm_beams[0]
                    top_conf = float(min(1.0, max(0.0, math.exp(top_lp))))
                    return top_text, top_conf, norm_beams
                text, conf = ctc_prefix_beam_search(
                    probs, self._chars, beam_width=self.beam_width, return_top_k=1
                )[0]
                return unicodedata.normalize("NFC", text.strip()), conf, []
            raise ValueError(f"Unknown CRNN decoder: {self.decoder!r}")
        text = self._read_word(word, self.decoder, self._tree)
        return unicodedata.normalize("NFC", text.strip()), None, []

    def _infer_word(self, word: np.ndarray, *, _validated: bool = False) -> tuple[str, float | None]:
        text, conf, _ = self._infer_word_with_alts(word, _validated=_validated)
        return text, conf

    def _build_line_alternatives(
        self,
        tokens: list[Token],
        word_alts: list[list[tuple[str, float]]],
        *,
        limit: int | None = None,
    ) -> list[tuple[str, float]]:
        if not tokens or not any(word_alts):
            return []
        eff_limit = max(1, limit if limit is not None else self.top_k_beams)
        base_words = [t.text for t in tokens]
        base_scores = [
            alts[0][1] if alts else (math.log(max(1e-6, t.conf)) if t.conf is not None else -0.5)
            for t, alts in zip(tokens, word_alts)
        ]
        mean_base = sum(base_scores) / len(base_scores)
        seen: set[str] = set()
        candidates: list[tuple[str, float]] = []

        primary = " ".join(base_words)
        seen.add(primary)
        candidates.append((primary, float(mean_base)))

        # Single-word substitution beams preserve word count so coherence rescoring aligns cleanly.
        for wi, alts in enumerate(word_alts):
            base_s = base_scores[wi]
            for alt_text, alt_score in alts:
                if not alt_text or " " in alt_text or alt_text == base_words[wi]:
                    continue
                alt_words = list(base_words)
                alt_words[wi] = alt_text
                line_text = " ".join(alt_words)
                if line_text in seen:
                    continue
                seen.add(line_text)
                line_score = mean_base + (alt_score - base_s) / len(base_scores)
                candidates.append((line_text, float(line_score)))

        candidates.sort(key=lambda kv: kv[1], reverse=True)
        return candidates[:eff_limit]

    def _resolve_spaced_punctuation(self) -> bool:
        """Resolve whether the loaded model emits IAM-style spaced punctuation tokens."""
        explicit = self._meta.get("spaced_punctuation")
        if isinstance(explicit, bool):
            return explicit
        if explicit is not None:
            return bool(explicit)
        return self.granularity == "line" and parse_semver_major(self.model_version) < 4

    @staticmethod
    def _compute_beam_margin(norm_beams: list[tuple[str, float]]) -> float | None:
        """Compute top1 - top2 normalized score gap ignoring whitespace-only duplicate beams."""
        if not norm_beams:
            return None
        top1_text, top1_score = norm_beams[0]
        top1_key = " ".join(top1_text.split())
        for alt_text, alt_score in norm_beams[1:]:
            if " ".join(alt_text.split()) != top1_key:
                return float(max(0.0, top1_score - alt_score))
        return None

    @staticmethod
    def _acoustic_margin(norm_beams: list[tuple[str, float]]) -> float | None:
        """Gap between the chosen text and the best other text; 0 when the language model overruled it."""
        chosen = " ".join(norm_beams[0][0].split())
        others = [s for t, s in norm_beams[1:] if " ".join(t.split()) != chosen]
        return max(0.0, norm_beams[0][1] - max(others)) if others else None

    def _infer_line_with_details(
        self,
        crop: np.ndarray,
        line_box: tuple[int, int, int, int],
    ) -> tuple[str, float | None, list[Token], list[tuple[str, float]], float | None, str | None]:
        """Recognize an entire line crop returning text, conf, tokens, beams, beam_margin, beam_margin_scale."""
        if crop is None or crop.size == 0 or crop.ndim < 2:
            return "", None, [], [], None, None
        h, w = crop.shape[0], crop.shape[1]
        if h <= _MIN_WORD_DIM or w <= _MIN_WORD_DIM:
            return "", None, [], [], None, None

        if self._session is not None and self._transform is not None and self._read_word is self._default_read:
            img = self._call_transform(crop)[None, None].astype(np.float32)
            probs = self._run(img)
            return self._decode_line_probs(probs, line_box)

        lx0, ly0, lx1, ly1 = line_box
        bx0, bx1 = min(int(lx0), int(lx1)), max(int(lx0), int(lx1))
        by0, by1 = min(int(ly0), int(ly1)), max(int(ly0), int(ly1))
        by1 = max(by0 + 1, by1)
        line_w = max(1, bx1 - bx0)

        raw_text = self._read_word(crop, self.decoder, self._tree)
        text = unicodedata.normalize("NFC", raw_text.strip())
        if not text:
            return "", None, [], [], None, None
        total_chars = max(1, len(text))
        tokens: list[Token] = []
        for m in re.finditer(r"\S+", text):
            wx0 = min(bx0 + int(line_w * (m.start() / total_chars)), max(bx0, bx0 + line_w - 1))
            wx1 = min(bx0 + line_w, max(wx0 + 1, bx0 + int(line_w * (m.end() / total_chars))))
            tokens.append(Token(m.group(0), None, (wx0, by0, wx1, by1)))
        if self.spaced_punctuation:
            tokens = detokenize_tokens(tokens)
        return " ".join(t.text for t in tokens), None, tokens, [], None, None

    def _get_beam_lexicon(self) -> frozenset[str]:
        if self._beam_lexicon_cache is None:
            lex_path = self.lexicon_path if self.lexicon_path is not None else settings.lexicon_path
            if lex_path.exists():
                self._beam_lexicon_cache = frozenset(
                    w.strip().casefold()
                    for w in lex_path.read_text(encoding="utf-8", errors="ignore").split()
                    if w.strip()
                )
            else:
                self._beam_lexicon_cache = frozenset()
        return self._beam_lexicon_cache

    def _decode_line_probs(
        self,
        probs: np.ndarray,
        line_box: tuple[int, int, int, int],
    ) -> tuple[str, float | None, list[Token], list[tuple[str, float]], float | None, str | None]:
        """Decode a single (T, 1, C) CTC output tensor into tokens, beam margin, and normalized alts."""
        from htr_pipeline.reader.ctc import (
            ctc_best_path_with_spans,
            ctc_prefix_beam_search,
        )

        lx0, ly0, lx1, ly1 = line_box
        bx0, bx1 = min(int(lx0), int(lx1)), max(int(lx0), int(lx1))
        by0, by1 = min(int(ly0), int(ly1)), max(int(ly0), int(ly1))
        by1 = max(by0 + 1, by1)
        line_w = max(1, bx1 - bx0)
        total_t = max(1, int(probs.shape[0]))

        def _proportional_tokens(text: str, conf: float | None) -> list[Token]:
            total_chars = max(1, len(text))
            toks: list[Token] = []
            for m in re.finditer(r"\S+", text):
                word = m.group(0)
                wx0 = min(bx0 + int(line_w * (m.start() / total_chars)), max(bx0, bx0 + line_w - 1))
                wx1 = min(bx0 + line_w, max(wx0 + 1, bx0 + int(line_w * (m.end() / total_chars))))
                toks.append(Token(word, conf, (wx0, by0, wx1, by1)))
            return toks

        def _spans_to_tokens(spans: list[tuple[str, float, int, int]]) -> list[Token]:
            toks: list[Token] = []
            for word, word_conf, start_t, end_t in spans:
                norm_word = unicodedata.normalize("NFC", word.strip())
                if not norm_word:
                    continue
                wx0 = min(bx0 + int(line_w * (start_t / total_t)), max(bx0, bx0 + line_w - 1))
                wx1 = min(bx0 + line_w, max(wx0 + 1, bx0 + int(line_w * (end_t / total_t))))
                toks.append(Token(norm_word, word_conf, (wx0, by0, wx1, by1)))
            return toks

        def _maybe_detok_tokens(toks: list[Token]) -> list[Token]:
            return detokenize_tokens(toks) if self.spaced_punctuation else toks

        def _maybe_detok_beams(beams: list[tuple[str, float]]) -> list[tuple[str, float]]:
            if not self.spaced_punctuation:
                return beams
            out: list[tuple[str, float]] = []
            for bt, bs in beams:
                dt = detokenize_text(bt)
                if dt:
                    out.append((dt, bs))
            return out

        if self.decoder in ("best_path", "word_beam_search"):
            if self.decoder == "word_beam_search":
                log.warning("CRNN line granularity does not support single-word beam search; using ctc_best_path_with_spans")
            _raw_text, line_conf, spans = ctc_best_path_with_spans(probs, self._chars)[0]
            tokens = _maybe_detok_tokens(_spans_to_tokens(spans))
            text = " ".join(t.text for t in tokens)
            if not tokens:
                return "", None, [], [], None, None
            return text, line_conf, tokens, [], None, "acoustic"

        if self.decoder == "prefix_beam_search":
            eff_top_k = max(self.top_k_beams, 5) if self._lm is not None else self.top_k_beams
            if self._lm is not None:
                from htr_pipeline.reader.lm import ctc_align

                norm_beams, raw_text, margin = self._lm_beams(probs, eff_top_k)
                if not norm_beams:
                    return "", None, [], [], None, "acoustic"
                top_text, top_lp = norm_beams[0]
                line_conf = float(min(1.0, max(0.0, math.exp(top_lp))))
                # Word confidences come from the chosen text, not from the greedy one it may have replaced.
                aligned = ctc_align(probs, self._chars, raw_text)
                tokens = _spans_to_tokens(aligned[1]) if aligned else _proportional_tokens(top_text, line_conf)
                tokens = _maybe_detok_tokens(tokens)
                return (
                    " ".join(t.text for t in tokens), line_conf, tokens, _maybe_detok_beams(norm_beams),
                    margin, "acoustic",
                )
            if self.top_k_beams > 1 or (self.beam_lexicon_rescore and self.granularity == "line" and self.case_aware):
                if self.beam_lexicon_rescore and self.granularity == "line" and self.case_aware:
                    from htr_pipeline.reader.ctc import (
                        ctc_prefix_beam_search_raw_top_k,
                        rescore_beams_near_tie_lexicon,
                    )

                    eff_bw = max(self.beam_width, self.top_k_beams, 20)
                    raw_beams = ctc_prefix_beam_search_raw_top_k(
                        probs, self._chars, beam_width=eff_bw, top_k=eff_bw
                    )[0]
                    rescored = rescore_beams_near_tie_lexicon(
                        raw_beams,
                        self._get_beam_lexicon(),
                        margin=self.beam_lexicon_margin,
                        oov_penalty=self.beam_lexicon_penalty,
                    )
                    norm_beams = [
                        (unicodedata.normalize("NFC", t.strip()), float(norm_lp))
                        for t, _raw_lp, norm_lp in rescored[: max(self.top_k_beams, 5)]
                        if t.strip()
                    ]
                else:
                    beams = ctc_prefix_beam_search(
                        probs,
                        self._chars,
                        beam_width=max(self.beam_width, self.top_k_beams),
                        return_top_k=self.top_k_beams,
                    )[0]
                    norm_beams = [
                        (unicodedata.normalize("NFC", t.strip()), float(s))
                        for t, s in beams
                        if t.strip()
                    ]
                if not norm_beams:
                    return "", None, [], [], None, "acoustic"
                top_text, top_lp = norm_beams[0]
                # ctc_prefix_beam_search_top_k already returns length-normalized log-prob;
                # do NOT divide by length a second time!
                line_conf = float(min(1.0, max(0.0, math.exp(top_lp))))
                margin = self._compute_beam_margin(norm_beams)
                bp_text, _bp_conf, bp_spans = ctc_best_path_with_spans(probs, self._chars)[0]
                bp_norm = " ".join(unicodedata.normalize("NFC", bp_text.strip()).split())
                top_norm = " ".join(top_text.split())
                if bp_norm == top_norm and bp_spans:
                    tokens = _spans_to_tokens(bp_spans)
                else:
                    tokens = _proportional_tokens(top_text, line_conf)
                tokens = _maybe_detok_tokens(tokens)
                detok_beams = _maybe_detok_beams(norm_beams)
                return " ".join(t.text for t in tokens), line_conf, tokens, detok_beams, margin, "acoustic"
            raw_text, line_conf = ctc_prefix_beam_search(
                probs, self._chars, beam_width=self.beam_width, return_top_k=1
            )[0]
            text = unicodedata.normalize("NFC", raw_text.strip())
            if not text:
                return "", None, [], [], None, "acoustic"
            bp_text, _bp_conf, bp_spans = ctc_best_path_with_spans(probs, self._chars)[0]
            if " ".join(unicodedata.normalize("NFC", bp_text.strip()).split()) == " ".join(text.split()) and bp_spans:
                tokens = _spans_to_tokens(bp_spans)
            else:
                tokens = _proportional_tokens(text, line_conf)
            tokens = _maybe_detok_tokens(tokens)
            return " ".join(t.text for t in tokens), line_conf, tokens, [], None, "acoustic"

        raise ValueError(f"Unknown CRNN decoder: {self.decoder!r}")

    def _infer_line_with_alts(
        self,
        crop: np.ndarray,
        line_box: tuple[int, int, int, int],
    ) -> tuple[str, float | None, list[Token], list[tuple[str, float]]]:
        """Recognize an entire line crop in a single forward pass with optional beams."""
        text, line_conf, tokens, alts, _margin, _scale = self._infer_line_with_details(crop, line_box)
        return text, line_conf, tokens, alts

    def _infer_line(
        self,
        crop: np.ndarray,
        line_box: tuple[int, int, int, int],
    ) -> tuple[str, float | None, list[Token]]:
        """Recognize an entire line crop in a single forward pass with proportional word boxes."""
        text, line_conf, tokens, _ = self._infer_line_with_alts(crop, line_box)
        return text, line_conf, tokens

    def compare_decoders(self, word: np.ndarray, *, prefix_tree=None) -> dict[str, dict]:
        """Run greedy best-path, word beam search, and prefix beam search on a single crop."""
        if self._session is None or self._transform is None or not self._valid_word_crop(word):
            return {
                "best_path": {"text": None, "conf": None},
                "word_beam_search": {"text": None, "conf": None},
                "prefix_beam_search": {"text": None, "conf": None},
            }
        from htr_pipeline.reader.ctc import (
            ctc_best_path_with_conf,
            ctc_prefix_beam_search,
            ctc_single_word_beam_search,
        )

        tree = prefix_tree if prefix_tree is not None else self._ensure_prefix_tree()
        img = self._call_transform(word)[None, None].astype(np.float32)
        probs = self._run(img)
        bp_text, bp_conf = ctc_best_path_with_conf(probs, self._chars)[0]
        bs_text = ctc_single_word_beam_search(probs, self._chars, 25, tree)[0]
        pbs_text, pbs_conf = ctc_prefix_beam_search(probs, self._chars, beam_width=self.beam_width)[0]
        return {
            "best_path": {"text": unicodedata.normalize("NFC", bp_text.strip()), "conf": bp_conf},
            "word_beam_search": {"text": unicodedata.normalize("NFC", bs_text.strip()), "conf": None},
            "prefix_beam_search": {"text": unicodedata.normalize("NFC", pbs_text.strip()), "conf": pbs_conf},
        }

    def detect_words(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        from htr_pipeline.word_detector import detect

        return [(int(d.aabb.xmin), int(d.aabb.ymin), int(d.aabb.xmax), int(d.aabb.ymax))
                for d in detect(gray, 0.4, 1)]

    def _line_crop(self, page: np.ndarray, line: Line, all_boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
        """Crop a line with safe extra horizontal margin so slanted cursive strokes aren't clipped."""
        line_h = max(1, line.box[3] - line.box[1])
        pad_x = min(10, max(6, int(0.08 * line_h)))
        pad_y = 4
        from ..layout import quad_angle_deg, safe_crop_box

        angle = abs(quad_angle_deg(line.quad)) if line.quad and len(line.quad) >= 2 else 0.0
        if angle < 0.5:
            h, w = page.shape[:2]
            x0, y0, x1, y1 = safe_crop_box(line.box, all_boxes, w, h, pad=pad_y, pad_x=pad_x, pad_y=pad_y)
            return page[y0:y1, x0:x1].copy()
        return crop_quad(page, np.asarray(line.quad), pad=pad_y, pad_x=pad_x, pad_y=pad_y)

    def _resolve_line_workers(self, num_chunks: int) -> int:
        """Select concurrent CPU line worker count coordinated with DOCDIGITIZE_ORT_THREADS."""
        if num_chunks < 3 or self.providers != ["CPUExecutionProvider"] or self._lm is not None:
            return 1
        raw = os.environ.get("CRNN_LINE_WORKERS")
        if raw is not None and raw.strip() != "":
            try:
                configured = max(0, int(raw.strip()))
            except ValueError:
                configured = 0
        else:
            configured = max(0, int(getattr(settings, "crnn_line_workers", 0)))
        if configured == 1:
            return 1
        try:
            from htr_pipeline import reader as reader_mod

            budget = int(reader_mod._resolve_ort_threads())
        except Exception:
            logical = os.cpu_count() or 4
            budget = max(1, min(4, logical // 2 if logical >= 4 else logical))
        cap = min(configured, budget) if configured > 1 else budget
        workers = min(cap, num_chunks)
        return workers if workers >= 2 else 1

    def _get_parallel_session(self):
        """Return a shared 1-thread, non-spinning CPU ORT session for concurrent line reading."""
        if self._parallel_session is not None:
            return self._parallel_session
        try:
            import onnxruntime as ort

            if not isinstance(self._session, ort.InferenceSession):
                return None
            from htr_pipeline import reader as reader_mod

            self._parallel_session = reader_mod._load_parallel_cpu_session()
            return self._parallel_session
        except Exception as ex:
            log.warning("Parallel CPU reader session unavailable (%s); reading sequentially", ex)
            return None

    def _read_lines_batched(
        self,
        prep: Prepared,
        lines: list[Line],
        *,
        batch_size: int | None = None,
        cancel_check=None,
    ) -> list[Hypothesis]:
        """Batched line inference over lines whose model input has exactly the same shape.

        The network's attention, GroupNorm and squeeze-excite layers see the whole width and the
        ONNX graph has no padding mask, so padding a line would change its reading (SC-012-04).
        When multiple shape chunks are present on CPU, dispatches them widest-first across a
        bounded thread pool sharing a single 1-thread non-spinning ORT session (SC-018-07).
        """
        if not lines:
            return []
        eff_batch = max(1, int(batch_size if batch_size is not None else getattr(settings, "crnn_batch_size", 8)))
        page = prep.enhanced
        all_boxes = [ln.box for ln in lines]
        results: list[Hypothesis | None] = [None] * len(lines)

        can_batch = (
            eff_batch > 1
            and self._session is not None
            and self._transform is not None
            and self._read_word is self._default_read
        )
        if not can_batch:
            for idx, line in enumerate(lines):
                if cancel_check is not None:
                    cancel_check()
                crop = self._line_crop(page, line, all_boxes)
                text, hyp_conf, tokens, alternatives, margin, scale = self._infer_line_with_details(crop, line.box)
                results[idx] = Hypothesis(
                    self.name, text, hyp_conf, tokens,
                    alternatives=alternatives, beam_margin=margin, beam_margin_scale=scale,
                )
            return [r for r in results if r is not None]

        by_shape: dict[tuple[int, ...], list[tuple[int, Line, np.ndarray]]] = {}
        for idx, line in enumerate(lines):
            if cancel_check is not None:
                cancel_check()
            crop = self._line_crop(page, line, all_boxes)
            if crop is None or crop.size == 0 or crop.ndim < 2 or crop.shape[0] <= _MIN_WORD_DIM or crop.shape[1] <= _MIN_WORD_DIM:
                continue
            arr = self._call_transform(crop).astype(np.float32)
            by_shape.setdefault(arr.shape, []).append((idx, line, arr))

        if callable(getattr(self._session, "get_modelmeta", None)):  # an ONNX Runtime session
            from htr_pipeline.reader import is_single_line

            if is_single_line(self._session):  # a line-mode export takes no batches (SC-022-03)
                eff_batch = 1

        chunks: list[list[tuple[int, Line, np.ndarray]]] = []
        for shape in sorted(by_shape):
            same_shape = by_shape[shape]
            for start in range(0, len(same_shape), eff_batch):
                chunks.append(same_shape[start : start + eff_batch])

        line_workers = self._resolve_line_workers(len(chunks))
        parallel_sess = self._get_parallel_session() if line_workers >= 2 else None
        if line_workers >= 2 and parallel_sess is not None:
            from htr_pipeline.reader import run_model

            if self.beam_lexicon_rescore:
                self._get_beam_lexicon()
            # Widest-first (LPT) dispatch avoids tail stragglers on wide lines.
            dispatch = sorted(chunks, key=lambda ch: (-ch[0][2].shape[1], ch[0][0]))
            cancel_event = threading.Event()

            def _run_chunk(chunk: list[tuple[int, Line, np.ndarray]]) -> list[tuple[int, Hypothesis]]:
                if cancel_event.is_set():
                    return []
                batch = np.stack([arr for _idx, _line, arr in chunk])[:, None]
                probs_batch = run_model(parallel_sess, batch)
                out_items: list[tuple[int, Hypothesis]] = []
                for bi, (idx, line, _arr) in enumerate(chunk):
                    if cancel_event.is_set():
                        return out_items
                    text, hyp_conf, tokens, alternatives, margin, scale = self._decode_line_probs(
                        probs_batch[:, bi : bi + 1, :], line.box
                    )
                    out_items.append((
                        idx,
                        Hypothesis(
                            self.name, text, hyp_conf, tokens,
                            alternatives=alternatives, beam_margin=margin, beam_margin_scale=scale,
                        ),
                    ))
                return out_items

            pool = ThreadPoolExecutor(max_workers=line_workers)
            futures = []
            aborted = False
            try:
                for chunk in dispatch:
                    if cancel_check is not None:
                        cancel_check()
                    futures.append(pool.submit(_run_chunk, chunk))
                for fut in as_completed(futures):
                    if cancel_check is not None:
                        cancel_check()
                    for idx, hyp in fut.result():
                        results[idx] = hyp
            except BaseException:
                aborted = True
                cancel_event.set()
                for f in futures:
                    f.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            finally:
                if not aborted:
                    pool.shutdown(wait=True)
        else:
            for chunk in chunks:
                if cancel_check is not None:
                    cancel_check()
                batch = np.stack([arr for _idx, _line, arr in chunk])[:, None]
                probs_batch = self._run(batch)
                for bi, (idx, line, _arr) in enumerate(chunk):
                    text, hyp_conf, tokens, alternatives, margin, scale = self._decode_line_probs(
                        probs_batch[:, bi : bi + 1, :], line.box
                    )
                    results[idx] = Hypothesis(
                        self.name, text, hyp_conf, tokens,
                        alternatives=alternatives, beam_margin=margin, beam_margin_scale=scale,
                    )

        return [
            r if r is not None else Hypothesis(self.name, "", None, [])
            for r in results
        ]

    def read(self, prep: Prepared, lines: list[Line], cancel_check=None) -> list[Hypothesis]:
        with self._lock:
            return self._read(prep, lines, cancel_check=cancel_check)

    def _read(self, prep: Prepared, lines: list[Line], cancel_check=None) -> list[Hypothesis]:
        if self.granularity == "line":
            return self._read_lines_batched(prep, lines, cancel_check=cancel_check)
        out = []
        page = prep.enhanced
        for line in lines:
            if cancel_check is not None:
                cancel_check()
            words_with_boxes = [(w, box) for seg in line.segments for w, box in seg["words"]]
            tokens = []
            word_alts: list[list[tuple[str, float]]] = []
            if words_with_boxes:
                for text_hint, (x0, y0, x1, y1) in words_with_boxes:
                    if _is_punct_only_box(text_hint, (x0, y0, x1, y1)):
                        continue
                    x0, y0 = max(0, x0 - 3), max(0, y0 - 3)
                    word = page[y0:y1 + 3, x0:x1 + 3]
                    if self._valid_word_crop(word):
                        text, conf, alts = self._infer_word_with_alts(word, _validated=True)
                        if text:
                            tokens.append(Token(text, conf, (x0, y0, x1, y1)))
                            word_alts.append(alts)
            else:
                crop = crop_quad(page, np.asarray(line.quad), pad=4)
                for (x0, y0, x1, y1) in sorted(self.detect_words(crop)):
                    if _is_punct_only_box("", (x0, y0, x1, y1)):
                        continue
                    word = crop[y0:y1, x0:x1]
                    if self._valid_word_crop(word):
                        text, conf, alts = self._infer_word_with_alts(word, _validated=True)
                        if text:
                            tokens.append(Token(text, conf))
                            word_alts.append(alts)
            confs = [t.conf for t in tokens if t.conf is not None]
            hyp_conf = float(np.mean(confs)) if confs else None
            eff_top_k = max(self.top_k_beams, 5) if self._lm is not None else self.top_k_beams
            alternatives = (
                self._build_line_alternatives(tokens, word_alts, limit=eff_top_k)
                if self.decoder == "prefix_beam_search" and (self.top_k_beams > 1 or self._lm is not None)
                else []
            )
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), hyp_conf, tokens, alternatives=alternatives))
        return out
