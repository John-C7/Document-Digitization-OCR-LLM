"""Engine registry. Order matters only for display."""
from __future__ import annotations

from ..config import settings
from .base import Engine
from .crnn import CRNNEngine
from .easyocr_engine import EasyOCREngine
from .paddle import PaddleEngine
from .tesseract import TesseractEngine

_ALL = {cls.name: cls for cls in (PaddleEngine, CRNNEngine, TesseractEngine, EasyOCREngine)}
REGISTRY: dict[str, Engine] = {name: _ALL[name]() for name in settings.engines if name in _ALL}


def get(name: str) -> Engine | None:
    return REGISTRY.get(name)


def statuses() -> list[dict]:
    return [e.status() for e in REGISTRY.values()]
