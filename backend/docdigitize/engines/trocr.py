"""Optional pretrained Transformer HTR engine (TrOCR via HuggingFace transformers).

Not enabled by default so startup stays fast and PyTorch/transformers remain optional.
Activate by setting `ENGINES=paddle,crnn,trocr` (and optionally `TROCR_MODEL=...`).
"""
from __future__ import annotations

import logging
import unicodedata

import cv2
import numpy as np

from ..config import settings
from ..imaging import Prepared, crop_quad
from ..model import Hypothesis, Line, Token
from .base import Engine

log = logging.getLogger("docdigitize.engines.trocr")


def _select_device(torch_mod, use_gpu: bool | None = None) -> str:
    want_gpu = settings.use_gpu if use_gpu is None else bool(use_gpu)
    if want_gpu:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            return "cuda"
        backends = getattr(torch_mod, "backends", None)
        mps = getattr(backends, "mps", None) if backends is not None else None
        if mps is not None and mps.is_available():
            return "mps"
    return "cpu"


class TrOCREngine(Engine):
    name = "trocr"
    label = "TrOCR Handwritten"
    case_aware = True
    description = "Pretrained VisionEncoderDecoder Transformer for handwritten lines (optional)"

    def __init__(
        self,
        model_name: str | None = None,
        *,
        max_new_tokens: int | None = None,
        use_gpu: bool | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name or settings.trocr_model
        self.max_new_tokens = int(max_new_tokens if max_new_tokens is not None else settings.trocr_max_new_tokens)
        self.use_gpu = use_gpu
        self._processor = None
        self._model = None
        self._torch = None
        self._device = "cpu"

    def _load(self) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._torch = torch
        self._device = _select_device(torch, use_gpu=self.use_gpu)
        self._processor = TrOCRProcessor.from_pretrained(self.model_name)
        model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
        model.to(self._device)
        model.eval()
        self._model = model
        self.version = "transformers"
        self.model = f"{self.model_name} ({self._device})"

    def _crop_to_pil(self, bgr: np.ndarray):
        from PIL import Image

        if bgr.ndim == 2:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        elif bgr.shape[2] == 4:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _mean_token_conf(self, scores) -> float | None:
        if not scores or self._torch is None:
            return None
        probs: list[float] = []
        for step_logits in scores:
            step_probs = self._torch.softmax(step_logits, dim=-1)
            peak = float(step_probs.max(dim=-1).values[0].item())
            if np.isfinite(peak):
                probs.append(peak)
        return float(np.mean(probs)) if probs else None

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        out: list[Hypothesis] = []
        if self._processor is None or self._model is None or self._torch is None:
            return [Hypothesis(self.name, "", None, []) for _ in lines]

        for line in lines:
            crop = crop_quad(prep.color, np.asarray(line.quad), pad=4)
            if crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
                out.append(Hypothesis(self.name, "", None, []))
                continue

            image = self._crop_to_pil(crop)
            pixel_values = self._processor(images=image, return_tensors="pt").pixel_values
            if hasattr(pixel_values, "to"):
                pixel_values = pixel_values.to(self._device)

            with self._torch.no_grad():
                generated = self._model.generate(
                    pixel_values,
                    max_new_tokens=self.max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            sequences = getattr(generated, "sequences", generated)
            scores = getattr(generated, "scores", None)
            decoded_list = self._processor.batch_decode(sequences, skip_special_tokens=True)
            raw_text = decoded_list[0] if decoded_list else ""
            text = unicodedata.normalize("NFC", raw_text.strip())
            conf = self._mean_token_conf(scores)
            tokens = [Token(word, conf) for word in text.split()] if text else []
            out.append(Hypothesis(self.name, text, conf, tokens))
        return out
