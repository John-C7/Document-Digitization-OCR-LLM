import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import onnxruntime as ort

from ..model_files import model_path

from .ctc import (
    PrefixTree,
    ctc_best_path,
    ctc_best_path_with_spans as ctc_best_path_with_spans,
    ctc_prefix_beam_search,
    ctc_prefix_beam_search_top_k,
    ctc_single_word_beam_search,
)

__all__ = [
    'PrefixTree',
    'ctc_best_path',
    'ctc_best_path_with_spans',
    'ctc_prefix_beam_search',
    'ctc_prefix_beam_search_top_k',
    'ctc_single_word_beam_search',
    'model_sha256',
    'read',
    'run_model',
    'transform',
]

_GPU_PROVIDERS = (
    'CUDAExecutionProvider',
    'DmlExecutionProvider',
    'ROCMExecutionProvider',
)
_MAX_TRANSFORM_WIDTH = 2048


def _select_providers(use_gpu: Optional[bool] = None) -> list[str]:
    """Select ONNX Runtime execution providers with CPU fallback."""
    if use_gpu is None:
        raw = os.environ.get('DOCDIGITIZE_USE_GPU', '').strip().lower()
        use_gpu = raw in ('1', 'true', 'yes', 'on')

    if not use_gpu:
        return ['CPUExecutionProvider']

    try:
        available = list(ort.get_available_providers())
    except Exception:
        return ['CPUExecutionProvider']

    selected = [p for p in _GPU_PROVIDERS if p in available]
    if 'CPUExecutionProvider' not in selected:
        selected.append('CPUExecutionProvider')
    return selected


def model_sha256(path: Optional[Union[str, Path]] = None) -> Optional[str]:
    """Return SHA-256 hex digest of a model file, or None if unavailable."""
    try:
        target = Path(path) if path is not None else Path(model_path('reader.onnx'))
        if not target.is_file():
            return None
        digest = hashlib.sha256()
        with target.open('rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


@lru_cache(maxsize=2)
def _load_bundle_for_providers(providers: tuple[str, ...]):
    """Load ONNX session and full reader.json metadata once per resolved provider tuple."""
    ort_session = ort.InferenceSession(str(model_path('reader.onnx')),
                                       providers=list(providers))
    with open(model_path('reader.json'), encoding='utf-8') as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        meta = {'chars': list(meta)}
    return ort_session, meta


def _load_model_for_providers(providers: tuple[str, ...]):
    """Loads model and character list once per resolved provider tuple."""
    ort_session, meta = _load_bundle_for_providers(providers)
    return ort_session, meta['chars']


def _load_model_meta(use_gpu: Optional[bool] = None) -> dict:
    """Return full reader.json metadata dict (chars, architecture, version, case_aware, ...)."""
    _, meta = _load_bundle_for_providers(tuple(_select_providers(use_gpu=use_gpu)))
    return dict(meta)


def _load_model(use_gpu: Optional[bool] = None):
    """Loads model and model metadata on first use (not at import, so the package imports without weights)."""
    return _load_model_for_providers(tuple(_select_providers(use_gpu=use_gpu)))


def transform(img: np.ndarray, target_height: int = 48) -> np.ndarray:
    """Bring image into suitable shape for the model."""
    padding = 32

    if img is None or img.size == 0 or img.ndim < 2 or img.shape[0] <= 0 or img.shape[1] <= 0:
        return np.full((target_height, padding), 0.5, dtype=np.float64)

    if img.ndim == 3:
        if img.shape[2] == 1:
            img = img[:, :, 0]
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # compute shape of target image
    fh = target_height / img.shape[0]
    f = min(fh, 2)
    h = target_height
    w_scaled = math.ceil(img.shape[1] * f)
    if w_scaled > _MAX_TRANSFORM_WIDTH:
        f = max(1e-6, _MAX_TRANSFORM_WIDTH / img.shape[1])
        w_scaled = _MAX_TRANSFORM_WIDTH
    w = w_scaled + (4 - w_scaled) % 4
    w += padding

    # create target image
    res = 255 * np.ones((h, w), dtype=np.uint8)

    # copy image into target image
    if round(img.shape[0] * f) < 1 or round(img.shape[1] * f) < 1:
        new_w = max(1, min(w, int(round(img.shape[1] * f))))
        new_h = max(1, min(h, int(round(img.shape[0] * f))))
        resized = cv2.resize(img, dsize=(new_w, new_h))
    else:
        resized = cv2.resize(img, dsize=None, fx=f, fy=f)
    if resized.shape[0] > h or resized.shape[1] > w:
        new_h = max(1, min(h, resized.shape[0]))
        new_w = max(1, min(w, resized.shape[1]))
        resized = cv2.resize(resized, dsize=(new_w, new_h))
    th = max(0, (res.shape[0] - resized.shape[0]) // 2)
    tw = max(0, (res.shape[1] - resized.shape[1]) // 2)
    res[th:resized.shape[0] + th, tw:resized.shape[1] + tw] = resized

    return res / 255 - 0.5



def run_model(session, batch: np.ndarray, padding_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """CTC output (T, B, C) for a (B, 1, H, W) batch, for models with and without a padding mask input.

    ``padding_mask`` is (B, W // 4), True on padding. Without it the whole width is taken as valid. A model
    that has no mask input cannot ignore padding, so giving it one with padding is an error.
    """
    get_inputs = getattr(session, 'get_inputs', None)
    names = [i.name for i in get_inputs()] if callable(get_inputs) else ['input']
    feed = {'input': batch}
    if 'key_padding_mask' in names:
        if padding_mask is None:
            padding_mask = np.zeros((batch.shape[0], batch.shape[3] // 4), dtype=bool)
        feed['key_padding_mask'] = padding_mask
    elif padding_mask is not None and padding_mask.any():
        raise ValueError('this reader model cannot ignore padding')
    return session.run(None, feed)[0]


def read(
    img: np.ndarray,
    decoder: str,
    prefix_tree: Optional[PrefixTree] = None,
    *,
    target_height: Optional[int] = None,
    beam_width: int = 10,
) -> str:
    """Recognizes text in image."""
    session, chars = _load_model()
    if target_height is not None:
        resolved_height = int(target_height)
    else:
        try:
            resolved_height = int(_load_model_meta().get('input_height', 48) or 48)
        except Exception:
            resolved_height = 48

    img = transform(img, target_height=resolved_height)
    img = img[None, None].astype(np.float32)
    output = run_model(session, img)

    if decoder == 'best_path':
        text = ctc_best_path(output, chars)[0]
    elif decoder == 'word_beam_search':
        text = ctc_single_word_beam_search(output, chars, 25, prefix_tree)[0]
    elif decoder == 'prefix_beam_search':
        text = ctc_prefix_beam_search(output, chars, beam_width=beam_width)[0][0]
    else:
        raise Exception(
            'Unknown decoder. Available: "best_path", "word_beam_search", and "prefix_beam_search".'
        )

    return text
