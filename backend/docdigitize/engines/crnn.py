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
import re
import unicodedata
from pathlib import Path

import numpy as np

from ..config import settings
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
        self._chars: list[str] = []
        self._transform = None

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

        sha_fn = getattr(reader_mod, "model_sha256", None)
        self.model_hash = sha_fn() if callable(sha_fn) else None
        if not self.model_hash:
            model_path_fn = getattr(reader_mod, "model_path", None)
            if callable(model_path_fn):
                import hashlib

                digest = hashlib.sha256()
                hashed_any = False
                for fname in ("reader.onnx", "reader.json"):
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
            "granularity": self.granularity,
            "temperature": self.temperature,
            "has_lowercase": any(c.islower() for c in self._chars),
            "has_uppercase": any(c.isupper() for c in self._chars),
            "has_digits": any(c.isdigit() for c in self._chars),
            "punctuation": [c for c in self._chars if not c.isalnum() and not c.isspace()],
            "symbols": list(self._chars),
            "model_hash": self.model_hash,
            "decoder": self.decoder,
            "providers": list(self.providers),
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
                ctc_kenlm_beam_search,
                ctc_prefix_beam_search,
                ctc_single_word_beam_search,
            )

            img = self._call_transform(word)[None, None].astype(np.float32)
            probs = self._session.run(None, {"input": img})[0]
            if self.decoder == "best_path":
                text, conf = ctc_best_path_with_conf(probs, self._chars)[0]
                return unicodedata.normalize("NFC", text.strip()), conf, []
            if self.decoder == "word_beam_search":
                text = ctc_single_word_beam_search(probs, self._chars, 25, self._tree)[0]
                return unicodedata.normalize("NFC", text.strip()), None, []
            if self.decoder == "prefix_beam_search":
                eff_top_k = max(self.top_k_beams, 5) if self.kenlm_path else self.top_k_beams
                if self.kenlm_path:
                    beams = ctc_kenlm_beam_search(
                        probs,
                        self._chars,
                        kenlm_path=self.kenlm_path,
                        alpha=self.kenlm_alpha,
                        beta=self.kenlm_beta,
                        beam_width=max(25, eff_top_k),
                        top_k=eff_top_k,
                    )[0]
                    norm_beams = [
                        (unicodedata.normalize("NFC", t.strip()), float(s))
                        for t, s in beams
                        if t.strip()
                    ]
                    if not norm_beams:
                        return "", None, []
                    top_text = norm_beams[0][0]
                    # Do not coerce LM-fused KenLM scores (which can exceed 0 or differ in scale)
                    # into acoustic confidence; use greedy acoustic peak confidence only if text matches.
                    bp_text, bp_conf = ctc_best_path_with_conf(probs, self._chars)[0]
                    top_conf = bp_conf if unicodedata.normalize("NFC", bp_text.strip()) == top_text else None
                    return top_text, top_conf, norm_beams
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
            probs = self._session.run(None, {"input": img})[0]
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

    def _decode_line_probs(
        self,
        probs: np.ndarray,
        line_box: tuple[int, int, int, int],
    ) -> tuple[str, float | None, list[Token], list[tuple[str, float]], float | None, str | None]:
        """Decode a single (T, 1, C) CTC output tensor into tokens, beam margin, and normalized alts."""
        from htr_pipeline.reader.ctc import (
            ctc_best_path_with_spans,
            ctc_kenlm_beam_search,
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
            eff_top_k = max(self.top_k_beams, 5) if self.kenlm_path else self.top_k_beams
            if self.kenlm_path:
                beams = ctc_kenlm_beam_search(
                    probs,
                    self._chars,
                    kenlm_path=self.kenlm_path,
                    alpha=self.kenlm_alpha,
                    beta=self.kenlm_beta,
                    beam_width=max(25, eff_top_k, self.beam_width),
                    top_k=eff_top_k,
                )[0]
                norm_beams = [
                    (unicodedata.normalize("NFC", t.strip()), float(s))
                    for t, s in beams
                    if t.strip()
                ]
                if not norm_beams:
                    return "", None, [], [], None, "kenlm_fused"
                top_text = norm_beams[0][0]
                margin = self._compute_beam_margin(norm_beams)
                bp_text, bp_conf, bp_spans = ctc_best_path_with_spans(probs, self._chars)[0]
                bp_norm = " ".join(unicodedata.normalize("NFC", bp_text.strip()).split())
                top_norm = " ".join(top_text.split())
                if bp_norm == top_norm and bp_spans:
                    line_conf = bp_conf
                    tokens = _spans_to_tokens(bp_spans)
                else:
                    line_conf = None
                    tokens = _proportional_tokens(top_text, line_conf)
                tokens = _maybe_detok_tokens(tokens)
                detok_beams = _maybe_detok_beams(norm_beams)
                return " ".join(t.text for t in tokens), line_conf, tokens, detok_beams, margin, "kenlm_fused"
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
        probs = self._session.run(None, {"input": img})[0]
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

    def _read_lines_batched(
        self,
        prep: Prepared,
        lines: list[Line],
        *,
        batch_size: int | None = None,
        cancel_check=None,
    ) -> list[Hypothesis]:
        """Width-bucketed batched line inference preserving exact per-line numerical parity."""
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

        # Prepare transformed tensors and sort by width for minimal padding per bucket.
        prepared_items: list[tuple[int, Line, np.ndarray, int]] = []
        for idx, line in enumerate(lines):
            if cancel_check is not None:
                cancel_check()
            crop = self._line_crop(page, line, all_boxes)
            if crop is None or crop.size == 0 or crop.ndim < 2 or crop.shape[0] <= _MIN_WORD_DIM or crop.shape[1] <= _MIN_WORD_DIM:
                results[idx] = Hypothesis(self.name, "", None, [])
                continue
            arr = self._call_transform(crop).astype(np.float32)
            prepared_items.append((idx, line, arr, int(arr.shape[1])))

        prepared_items.sort(key=lambda item: item[3])
        for start in range(0, len(prepared_items), eff_batch):
            if cancel_check is not None:
                cancel_check()
            bucket = prepared_items[start : start + eff_batch]
            if len(bucket) == 1:
                idx, line, arr, _w = bucket[0]
                probs = self._session.run(None, {"input": arr[None, None]})[0]
                text, hyp_conf, tokens, alternatives, margin, scale = self._decode_line_probs(probs, line.box)
                results[idx] = Hypothesis(
                    self.name, text, hyp_conf, tokens,
                    alternatives=alternatives, beam_margin=margin, beam_margin_scale=scale,
                )
                continue
            max_h = max(int(item[2].shape[0]) for item in bucket)
            max_w = max(item[3] for item in bucket)
            # Align padded width up to multiple of 4 (CNN width stride)
            pad_w = max_w + ((4 - max_w % 4) % 4)
            # Pad with transformed background value (0.5 / white border matching transform()).
            batch = np.zeros((len(bucket), 1, max_h, pad_w), dtype=np.float32)
            for bi, (_idx, _line, arr, w) in enumerate(bucket):
                h = int(arr.shape[0])
                fill_val = float(arr[:, -1].mean()) if w > 0 else 0.0
                if pad_w > w:
                    batch[bi, 0, :h, w:] = fill_val
                batch[bi, 0, :h, :w] = arr
            probs_batch = self._session.run(None, {"input": batch})[0]
            total_t_batch = max(1, int(probs_batch.shape[0]))
            for bi, (idx, line, _arr, w) in enumerate(bucket):
                # Slice valid timesteps proportional to unpadded width.
                valid_t = max(1, min(total_t_batch, int(round(total_t_batch * (w / float(pad_w))))))
                item_probs = probs_batch[:valid_t, bi : bi + 1, :]
                text, hyp_conf, tokens, alternatives, margin, scale = self._decode_line_probs(item_probs, line.box)
                results[idx] = Hypothesis(
                    self.name, text, hyp_conf, tokens,
                    alternatives=alternatives, beam_margin=margin, beam_margin_scale=scale,
                )

        return [
            r if r is not None else Hypothesis(self.name, "", None, [])
            for r in results
        ]

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        if self.granularity == "line":
            return self._read_lines_batched(prep, lines)
        out = []
        page = prep.enhanced
        for line in lines:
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
            eff_top_k = max(self.top_k_beams, 5) if self.kenlm_path else self.top_k_beams
            alternatives = (
                self._build_line_alternatives(tokens, word_alts, limit=eff_top_k)
                if self.decoder == "prefix_beam_search" and (self.top_k_beams > 1 or bool(self.kenlm_path))
                else []
            )
            out.append(Hypothesis(self.name, " ".join(t.text for t in tokens), hyp_conf, tokens, alternatives=alternatives))
        return out
