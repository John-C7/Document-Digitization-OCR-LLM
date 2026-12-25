"""Token-level view of the shared detokenizer (``docdigitize.detok``) for the OCR engines.

The rules live in ``detok.py`` only; this module applies them to tokens with boxes and confidences.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Iterable

from .. import detok
from ..model import Box, Token

_SEMVER_MAJOR_RE = re.compile(r"^\s*v?(\d+)")


def parse_semver_major(version: str | None) -> int:
    """Parse major integer version from strings like ``'3.0'``, ``'v10.2-rc1'``.

    Returns ``0`` when missing or unparseable. Always compare parsed ints, never strings,
    so ``parse_semver_major('10.0') >= 4`` is True.
    """
    if not version:
        return 0
    m = _SEMVER_MAJOR_RE.match(str(version))
    return int(m.group(1)) if m else 0


def _merge_boxes(a: Box | None, b: Box | None) -> Box | None:
    if a and b:
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
    return a or b


def _avg_conf(values: Iterable[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return (sum(finite) / len(finite)) if finite else None


def _apply(tokens: list[Token], rule: Callable[[str], str]) -> list[Token]:
    """Glue tokens where ``rule`` removes the space between them. Boxes are merged and the confidence is
    the mean over all parts, each weighing the same. Empty tokens are dropped."""
    kept = [t for t in tokens if t.text and t.text.strip()]
    parts = [unicodedata.normalize("NFC", t.text).split() for t in kept]
    flags = iter(detok.join_flags([w for ws in parts for w in ws], rule))
    groups: list[tuple[str, Box | None, list[float | None]]] = []
    for tok, words in zip(kept, parts):
        word_flags = [next(flags) for _ in words]
        text = words[0] + "".join(w if glued else f" {w}" for w, glued in zip(words[1:], word_flags[1:]))
        if word_flags[0]:
            prev_text, prev_box, confs = groups[-1]
            groups[-1] = (prev_text + text, _merge_boxes(prev_box, tok.box), [*confs, tok.conf])
        else:
            groups.append((text, tok.box, [tok.conf]))
    return [Token(text, _avg_conf(confs), box) for text, box, confs in groups]


def glue_punctuation(items: list[tuple[str, Box | None]]) -> list[tuple[str, Box | None]]:
    """``detokenize_tokens`` for plain (text, box) pairs."""
    return [(t.text, t.box) for t in detokenize_tokens([Token(text, None, box) for text, box in items])]


def join_contractions(tokens: list[Token]) -> list[Token]:
    """Join split contractions like ``"can' t"`` or ``"can 't"``, averaging finite confidences."""
    return _apply(tokens, detok.join_contractions)


def detokenize_tokens(tokens: list[Token]) -> list[Token]:
    """Glue spaced punctuation, quotes and contractions, tracking merged boxes and confidences."""
    return _apply(tokens, detok.detokenize)


def detokenize_text(text: str) -> str:
    return detok.detokenize(text)
