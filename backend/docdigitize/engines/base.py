"""The engine contract and the registry.

An engine reads lines that the detector has already found. It never decides where the lines are;
that is what makes the readings comparable (see layout.py).

Engines load lazily and independently: a missing Tesseract binary or a failed EasyOCR download
switches that one engine off, and /api/health says why, instead of the whole server failing.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import ClassVar

from ..imaging import Prepared
from ..model import Hypothesis, Line

log = logging.getLogger("docdigitize.engines")


class Engine:
    name: ClassVar[str]
    label: ClassVar[str]
    case_aware: ClassVar[bool] = True   # False for the CRNN, which only knows capitals
    description: ClassVar[str] = ""
    supports_cancel: ClassVar[bool] = False   # True when read() accepts a cancel_check callable

    def __init__(self) -> None:
        self.state = "idle"             # idle | loading | ready | unavailable
        self.error: str | None = None
        self.version = ""
        self.model = ""
        self.load_ms = 0.0
        self._lock = threading.RLock()  # reentrant: read() calls _read(), which may call read_lines()/_reread_in_chunks()

    def ensure_loaded(self) -> bool:
        with self._lock:
            if self.state in ("ready", "unavailable"):
                return self.state == "ready"
            self.state = "loading"
            t = time.perf_counter()
            try:
                self._load()
                self.state = "ready"
            except Exception as ex:  # any import/model failure disables just this engine
                self.state, self.error = "unavailable", f"{type(ex).__name__}: {ex}"
                log.warning("engine %s unavailable: %s", self.name, self.error)
            self.load_ms = (time.perf_counter() - t) * 1000
            return self.state == "ready"

    def read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        """One hypothesis per line, in the same order. Empty text when the engine reads nothing."""
        with self._lock:
            return self._read(prep, lines)

    def status(self) -> dict:
        return {"name": self.name, "label": self.label, "state": self.state, "error": self.error,
                "version": self.version, "model": self.model, "case_aware": self.case_aware,
                "description": self.description, "load_ms": round(self.load_ms)}

    # -- for subclasses
    def _load(self) -> None:
        raise NotImplementedError

    def _read(self, prep: Prepared, lines: list[Line]) -> list[Hypothesis]:
        raise NotImplementedError


def timed(engine: str, fn):
    t = time.perf_counter()
    h: Hypothesis = fn()
    h.engine, h.ms = engine, (time.perf_counter() - t) * 1000
    return h
