"""Shared, pure, idempotent punctuation and contraction detokenizer for OCR engines.

Aligns token-level engine outputs (PP-OCRv6, IAM-trained HTR v3 line-mode Conformer) with
natural English punctuation matching ``eval/fetch_iam_lines.py:detokenize()``.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable

from ..model import Box, Token

_SUFFIXES = frozenset({"t", "s", "d", "m", "ll", "re", "ve"})
_OPEN_PUNCT = frozenset("([{\u201c\u2018")
_CLOSE_PUNCT = frozenset(",.;:!?)]}\u201d\u2019")
# A token made only of these belongs to the word before it. Any other symbol (& + = / * < > | # $ ...)
# is a word of its own: "Smith & Sons", "a + b = c".
_GLUE_TO_PREVIOUS = _CLOSE_PUNCT | frozenset("%\u2026\"'")
_CLOSE_PUNCT_STR = "".join(_CLOSE_PUNCT)
_DASH_ONLY_RE = re.compile(r"^[-\u2013\u2014]+$")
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


def _is_contraction_suffix(text: str) -> bool:
    core = text.rstrip(_CLOSE_PUNCT_STR)
    return bool(core) and core.casefold() in _SUFFIXES


def _is_dash_only(text: str) -> bool:
    return bool(_DASH_ONLY_RE.match(text))


class _Group:
    """A word being assembled. Keeps every part's confidence, so the mean weighs all parts equally."""

    __slots__ = ("text", "box", "confs")

    def __init__(self, tok: Token) -> None:
        self.text, self.box, self.confs = tok.text, tok.box, [tok.conf]

    def add(self, text: str, box: Box | None, confs: list[float | None]) -> None:
        self.text += text
        self.box = _merge_boxes(self.box, box)
        self.confs = self.confs + confs

    def add_token(self, tok: Token) -> None:
        self.add(tok.text, tok.box, [tok.conf])

    def token(self) -> Token:
        return Token(self.text, _avg_conf(self.confs), self.box)


def _glue(tokens: list[Token]) -> list[_Group]:
    """Attach split opening punctuation to the next word and closing punctuation to the previous.

    Standalone dashes (``-``, ``--``, ``---`` and en/em dashes) and symbols such as ``&`` or ``+``
    stay words of their own, so ``"yes --- no"`` and ``"a + b"`` keep their tokens.
    """
    cleaned = [
        Token(unicodedata.normalize("NFC", t.text.strip()), t.conf, t.box)
        for t in tokens
        if t.text and t.text.strip()
    ]
    words: list[_Group] = []
    pending: list[Token] = []
    in_dquote = False
    in_squote = False
    n = len(cleaned)

    for idx, tok in enumerate(cleaned):
        s = tok.text
        if _is_dash_only(s):
            words.extend(_Group(p) for p in pending)
            pending.clear()
            words.append(_Group(tok))
            continue

        has_next = idx + 1 < n
        next_s = cleaned[idx + 1].text if has_next else ""
        next_is_close = bool(next_s) and all(c in _CLOSE_PUNCT for c in next_s)
        is_split_apostrophe = (
            s in ("'", "\u2019")
            and bool(words)
            and words[-1].text[-1:].isalnum()
            and has_next
            and _is_contraction_suffix(next_s)
        )
        if all(c in _OPEN_PUNCT for c in s):
            pending.append(tok)
        elif all(c == '"' for c in s):
            if words and (in_dquote or not has_next or next_is_close):
                words[-1].add_token(tok)
                in_dquote = False
            else:
                pending.append(tok)
                in_dquote = True
        elif all(c == "'" for c in s):
            if is_split_apostrophe:
                words[-1].add_token(tok)
            elif words and (in_squote or not has_next or next_is_close):
                words[-1].add_token(tok)
                in_squote = False
            else:
                pending.append(tok)
                in_squote = True
        elif all(c in _GLUE_TO_PREVIOUS for c in s):
            if words:
                words[-1].add_token(tok)
            else:
                pending.append(tok)
        else:
            parts = [*pending, tok]
            pending.clear()
            group = _Group(parts[0])
            for part in parts[1:]:
                group.add_token(part)
            words.append(group)

    if words and all(c in "\"'" for p in pending for c in p.text):
        for p in pending:
            words[-1].add_token(p)
    else:
        words.extend(_Group(p) for p in pending)
    return words


def _join_contractions(groups: list[_Group]) -> list[_Group]:
    out: list[_Group] = []
    for g in groups:
        prev = out[-1].text if out else ""
        split_after_apostrophe = (
            len(prev) > 1 and prev.endswith(("'", "\u2019")) and _is_contraction_suffix(g.text)
        )
        split_before_apostrophe = (
            prev[-1:].isalnum() and g.text.startswith(("'", "\u2019")) and _is_contraction_suffix(g.text[1:])
        )
        if split_after_apostrophe or split_before_apostrophe:
            out[-1].add(g.text, g.box, g.confs)
        else:
            out.append(g)
    return out


def glue_punctuation(items: list[tuple[str, Box | None]]) -> list[tuple[str, Box | None]]:
    """Backwards-compatible tuple wrapper over token-level punctuation gluing."""
    return [(g.text, g.box) for g in _glue([Token(text, None, box) for text, box in items])]


def join_contractions(tokens: list[Token]) -> list[Token]:
    """Join split contractions like ``"can' t"`` or ``"can 't"`` averaging finite confidences."""
    return [g.token() for g in _join_contractions([_Group(t) for t in tokens])]


def detokenize_tokens(tokens: list[Token]) -> list[Token]:
    """Idempotently glue spaced punctuation and contractions while tracking merged boxes/confs.

    Preserves standalone dashes and symbols, decimals, currency, ratios/times, URLs, emails,
    ellipses, hyphens, and possessive apostrophes.
    """
    return [g.token() for g in _join_contractions(_glue(tokens))]


def detokenize_text(text: str) -> str:
    """Idempotent string wrapper over ``detokenize_tokens()``."""
    raw = unicodedata.normalize("NFC", text).split()
    if not raw:
        return ""
    tokens = detokenize_tokens([Token(w) for w in raw])
    return " ".join(t.text for t in tokens)
