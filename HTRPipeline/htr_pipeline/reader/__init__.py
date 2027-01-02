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
    'is_single_line',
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
_VALID_PRECISIONS = ('auto', 'int8', 'fp32')
_MAX_TRANSFORM_WIDTH = 2048


def _resolve_reader_precision(precision: Optional[str] = None) -> str:
    """Resolve reader precision policy from explicit argument or DOCDIGITIZE_READER_PRECISION."""
    raw = precision if precision is not None else os.environ.get('DOCDIGITIZE_READER_PRECISION', 'auto')
    normalized = str(raw or 'auto').strip().lower()
    if normalized in _VALID_PRECISIONS:
        return normalized
    return 'auto'


def _safe_int8_name(meta: dict) -> Optional[str]:
    raw = meta.get('int8_model')
    if not isinstance(raw, str):
        return None
    name = raw.strip()
    if not name:
        return None
    candidate = Path(name)
    if candidate.is_absolute() or '..' in candidate.parts:
        return None
    return name


def _resolve_reader_model_path(
    providers: tuple[str, ...],
    meta: dict,
    meta_path: Path,
    precision: Optional[str] = None,
) -> Path:
    """Choose the ONNX model file to load for the given providers, metadata, and precision policy."""
    resolved_precision = _resolve_reader_precision(precision)
    use_int8 = (
        resolved_precision == 'int8'
        or (resolved_precision == 'auto' and providers == ('CPUExecutionProvider',))
    )
    if use_int8:
        int8_name = _safe_int8_name(meta)
        if int8_name is not None:
            sibling = meta_path.parent / int8_name
            if sibling.is_file():
                return sibling
            try:
                located = Path(model_path(int8_name))
                if located.is_file():
                    return located
            except FileNotFoundError:
                pass
    sibling_fp32 = meta_path.parent / 'reader.onnx'
    if sibling_fp32.is_file():
        return sibling_fp32
    return Path(model_path('reader.onnx'))


def _read_reader_meta(meta_path: Path) -> dict:
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        return {'chars': list(meta)}
    return dict(meta)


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


def model_sha256(
    path: Optional[Union[str, Path]] = None,
    *,
    use_gpu: Optional[bool] = None,
    precision: Optional[str] = None,
) -> Optional[str]:
    """Return SHA-256 hex digest of a model file, or None if unavailable."""
    try:
        if path is not None:
            target = Path(path)
        else:
            try:
                meta_path = Path(model_path('reader.json'))
                meta = _read_reader_meta(meta_path)
                providers = tuple(_select_providers(use_gpu=use_gpu))
                target = _resolve_reader_model_path(providers, meta, meta_path, precision=precision)
            except Exception:
                target = Path(model_path('reader.onnx'))
        if not target.is_file():
            return None
        digest = hashlib.sha256()
        with target.open('rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _default_cpu_ort_threads() -> int:
    """Estimate physical cores (capped at 4) so ORT doesn't spin across hyperthreads on laptops."""
    logical = os.cpu_count() or 4
    physical_est = logical // 2 if logical >= 4 else logical
    return max(1, min(4, physical_est))


def _resolve_ort_threads(ort_threads: Optional[int] = None) -> int:
    """Resolve ORT intra-op thread count from explicit arg or DOCDIGITIZE_ORT_THREADS."""
    if ort_threads is not None:
        val = int(ort_threads)
        return val if val > 0 else _default_cpu_ort_threads()
    raw = os.environ.get('DOCDIGITIZE_ORT_THREADS', '').strip()
    if not raw:
        return _default_cpu_ort_threads()
    try:
        val = int(raw)
        return val if val > 0 else _default_cpu_ort_threads()
    except ValueError:
        return _default_cpu_ort_threads()


def _build_session_options(
    ort_threads: int,
    allow_spinning: Optional[bool] = None,
) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.inter_op_num_threads = 1
    if ort_threads > 0:
        opts.intra_op_num_threads = ort_threads
    if allow_spinning is not None:
        opts.add_session_config_entry(
            'session.intra_op.allow_spinning', '1' if allow_spinning else '0'
        )
    return opts


@lru_cache(maxsize=8)
def _load_bundle_cached(
    providers: tuple[str, ...],
    resolved_precision: str,
    ort_threads: int = 0,
    allow_spinning: Optional[bool] = None,
):
    """Load ONNX session and full reader.json metadata once per provider/precision/thread config."""
    meta_path = Path(model_path('reader.json'))
    meta = _read_reader_meta(meta_path)
    resolved_model_path = _resolve_reader_model_path(
        providers, meta, meta_path, precision=resolved_precision
    )
    meta['loaded_model_file'] = resolved_model_path.name
    meta['loaded_model_path'] = str(resolved_model_path)
    sess_opts = _build_session_options(ort_threads, allow_spinning=allow_spinning)
    ort_session = ort.InferenceSession(
        str(resolved_model_path), sess_options=sess_opts, providers=list(providers)
    )
    return ort_session, meta


def _load_parallel_cpu_session(precision: Optional[str] = None):
    """Return a cached shared CPU session tuned for concurrent line execution (1 thread, no spinning)."""
    ort_session, _meta = _load_bundle_cached(
        ('CPUExecutionProvider',),
        _resolve_reader_precision(precision),
        ort_threads=1,
        allow_spinning=False,
    )
    return ort_session


def _load_bundle_for_providers(
    providers: tuple[str, ...],
    precision: Optional[str] = None,
    ort_threads: Optional[int] = None,
):
    """Load ONNX session and full reader.json metadata once per resolved provider tuple, precision, and threads."""
    return _load_bundle_cached(
        providers,
        _resolve_reader_precision(precision),
        _resolve_ort_threads(ort_threads),
    )


_load_bundle_for_providers.cache_clear = _load_bundle_cached.cache_clear  # type: ignore[attr-defined]


def _load_model_for_providers(providers: tuple[str, ...], precision: Optional[str] = None):
    """Loads model and character list once per resolved provider tuple."""
    ort_session, meta = _load_bundle_for_providers(providers, precision=precision)
    return ort_session, meta['chars']


def _load_model_meta(use_gpu: Optional[bool] = None, precision: Optional[str] = None) -> dict:
    """Return full reader.json metadata dict (chars, architecture, version, case_aware, ...)."""
    _, meta = _load_bundle_for_providers(tuple(_select_providers(use_gpu=use_gpu)), precision=precision)
    return dict(meta)


def _load_model(use_gpu: Optional[bool] = None, precision: Optional[str] = None):
    """Loads model and model metadata on first use (not at import, so the package imports without weights)."""
    return _load_model_for_providers(tuple(_select_providers(use_gpu=use_gpu)), precision=precision)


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



def is_single_line(session) -> bool:
    """True for a line-mode export, whose file says it reads one unpadded line at a time."""
    get_meta = getattr(session, 'get_modelmeta', None)
    return callable(get_meta) and get_meta().custom_metadata_map.get('input_mode') == 'single_line'


def run_model(session, batch: np.ndarray, padding_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """CTC output (T, B, C) for a (B, 1, H, W) batch, for models with and without a padding mask input.

    ``padding_mask`` is (B, W // 4), True on padding. Without it the whole width is taken as valid. A model
    that has no mask input cannot ignore padding, so giving it one with padding is an error. A line-mode model
    takes one line and no padding.
    """
    if is_single_line(session):
        if batch.shape[0] != 1:
            raise ValueError(f'this reader model takes one line at a time, not {batch.shape[0]}')
        if padding_mask is not None and padding_mask.any():
            raise ValueError('this reader model cannot ignore padding')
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
