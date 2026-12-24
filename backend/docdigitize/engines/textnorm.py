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


def _merge_tokens(tokens: list[Token]) -> Token:
    text = "".join(t.text for t in tokens)
    box: Box | None = None
    for t in tokens:
        box = _merge_boxes(box, t.box)
    return Token(text=text, conf=_avg_conf(t.conf for t in tokens), box=box)


def _merge_two(prev: Token, curr: Token) -> Token:
    return Token(
        text=prev.text + curr.text,
        conf=_avg_conf((prev.conf, curr.conf)),
        box=_merge_boxes(prev.box, curr.box),
    )


def _glue_tokens(tokens: list[Token]) -> list[Token]:
    """Attach split opening punctuation to the next word and closing punctuation to the previous.

    Guards standalone dashes (``-``, ``--``, ``---`` and en/em dashes) so ``"yes --- no"`` stays
    three tokens. Tracks weighted mean of finite confidences across merged tokens.
    """
    cleaned = [
        Token(unicodedata.normalize("NFC", t.text.strip()), t.conf, t.box)
        for t in tokens
        if t.text and t.text.strip()
    ]
    words: list[tuple[Token, list[float | None]]] = []
    pending: list[Token] = []
    in_dquote = False
    in_squote = False
    n = len(cleaned)

    def _append_to_last(tok: Token) -> None:
        prev_tok, prev_confs = words[-1]
        confs = prev_confs + [tok.conf]
        words[-1] = (
            Token(prev_tok.text + tok.text, _avg_conf(confs), _merge_boxes(prev_tok.box, tok.box)),
            confs,
        )

    for idx, tok in enumerate(cleaned):
        s = tok.text
        is_punct = not any(c.isalnum() for c in s)
        if not is_punct:
            if pending:
                merged = _merge_tokens(pending + [tok])
                confs = [p.conf for p in pending] + [tok.conf]
                words.append((merged, confs))
                pending.clear()
            else:
                words.append((tok, [tok.conf]))
            continue

        # Preserve standalone hyphens/dashes as separate tokens (e.g., "yes --- no", "a - b").
        if _is_dash_only(s):
            if pending:
                for p in pending:
                    words.append((p, [p.conf]))
                pending.clear()
            words.append((tok, [tok.conf]))
            continue

        has_next = idx + 1 < n
        next_s = cleaned[idx + 1].text if has_next else ""
        next_is_close = bool(next_s) and all(c in _CLOSE_PUNCT for c in next_s)
        is_split_apostrophe = (
            s in ("'", "\u2019")
            and bool(words)
            and words[-1][0].text[-1:].isalnum()
            and has_next
            and _is_contraction_suffix(next_s)
        )
        if all(c in _OPEN_PUNCT for c in s):
            pending.append(tok)
        elif all(c == '"' for c in s):
            if words and (in_dquote or not has_next or next_is_close):
                _append_to_last(tok)
                in_dquote = False
            else:
                pending.append(tok)
                in_dquote = True
        elif all(c == "'" for c in s):
            if is_split_apostrophe:
                _append_to_last(tok)
            elif words and (in_squote or not has_next or next_is_close):
                _append_to_last(tok)
                in_squote = False
            else:
                pending.append(tok)
                in_squote = True
        elif words:
            _append_to_last(tok)
        else:
            pending.append(tok)

    if pending:
        if words and all(c in {'"', "'"} for p in pending for c in p.text):
            for p in pending:
                _append_to_last(p)
        else:
            for p in pending:
                words.append((p, [p.conf]))
    return [tok for tok, _ in words]


def glue_punctuation(items: list[tuple[str, Box | None]]) -> list[tuple[str, Box | None]]:
    """Backwards-compatible tuple wrapper over token-level punctuation gluing."""
    tokens = _glue_tokens([Token(text, None, box) for text, box in items])
    return [(t.text, t.box) for t in tokens]


def join_contractions(tokens: list[Token]) -> list[Token]:
    """Join split contractions like ``"can' t"`` or ``"can 't"`` averaging finite confidences."""
    out: list[tuple[Token, list[float | None]]] = []
    for t in tokens:
        if (
            out
            and out[-1][0].text.endswith(("'", "\u2019"))
            and _is_contraction_suffix(t.text)
            and len(out[-1][0].text) > 1
        ):
            prev_tok, prev_confs = out[-1]
            confs = prev_confs + [t.conf]
            out[-1] = (
                Token(prev_tok.text + t.text, _avg_conf(confs), _merge_boxes(prev_tok.box, t.box)),
                confs,
            )
        elif (
            out
            and out[-1][0].text[-1:].isalnum()
            and t.text.startswith(("'", "\u2019"))
            and _is_contraction_suffix(t.text[1:])
        ):
            prev_tok, prev_confs = out[-1]
            confs = prev_confs + [t.conf]
            out[-1] = (
                Token(prev_tok.text + t.text, _avg_conf(confs), _merge_boxes(prev_tok.box, t.box)),
                confs,
            )
        else:
            out.append((t, [t.conf]))
    return [tok for tok, _ in out]


def detokenize_tokens(tokens: list[Token]) -> list[Token]:
    """Idempotently glue spaced punctuation and contractions while tracking merged boxes/confs.

    Preserves standalone dashes, decimals, currency, ratios/times, URLs, emails, ellipses,
    hyphens, and possessive apostrophes.
    """
    if not tokens:
        return []
    # Track exact per-constituent confidence list across both passes so a 3-token contraction
    # ("don" + "'" + "t") averages all 3 finite confidences equally instead of ((c0+c1)/2 + c2)/2.
    cleaned = [
        Token(unicodedata.normalize("NFC", t.text.strip()), t.conf, t.box)
        for t in tokens
        if t.text and t.text.strip()
    ]
    if not cleaned:
        return []

    # Step 1: glue punctuation while recording constituent indices.
    indexed_groups: list[tuple[str, Box | None, list[float | None]]] = []
    pending: list[Token] = []
    in_dquote = False
    in_squote = False
    n = len(cleaned)

    def _append_group(tok: Token) -> None:
        txt, bx, cfs = indexed_groups[-1]
        indexed_groups[-1] = (txt + tok.text, _merge_boxes(bx, tok.box), cfs + [tok.conf])

    for idx, tok in enumerate(cleaned):
        s = tok.text
        is_punct = not any(c.isalnum() for c in s)
        if not is_punct:
            if pending:
                txt = "".join(p.text for p in pending) + s
                bx = tok.box
                for p in pending:
                    bx = _merge_boxes(p.box, bx)
                cfs = [p.conf for p in pending] + [tok.conf]
                indexed_groups.append((txt, bx, cfs))
                pending.clear()
            else:
                indexed_groups.append((s, tok.box, [tok.conf]))
            continue

        if _is_dash_only(s):
            if pending:
                for p in pending:
                    indexed_groups.append((p.text, p.box, [p.conf]))
                pending.clear()
            indexed_groups.append((s, tok.box, [tok.conf]))
            continue

        has_next = idx + 1 < n
        next_s = cleaned[idx + 1].text if has_next else ""
        next_is_close = bool(next_s) and all(c in _CLOSE_PUNCT for c in next_s)
        is_split_apostrophe = (
            s in ("'", "\u2019")
            and bool(indexed_groups)
            and indexed_groups[-1][0][-1:].isalnum()
            and has_next
            and _is_contraction_suffix(next_s)
        )
        if all(c in _OPEN_PUNCT for c in s):
            pending.append(tok)
        elif all(c == '"' for c in s):
            if indexed_groups and (in_dquote or not has_next or next_is_close):
                _append_group(tok)
                in_dquote = False
            else:
                pending.append(tok)
                in_dquote = True
        elif all(c == "'" for c in s):
            if is_split_apostrophe:
                _append_group(tok)
            elif indexed_groups and (in_squote or not has_next or next_is_close):
                _append_group(tok)
                in_squote = False
            else:
                pending.append(tok)
                in_squote = True
        elif indexed_groups:
            _append_group(tok)
        else:
            pending.append(tok)

    if pending:
        if indexed_groups and all(c in {'"', "'"} for p in pending for c in p.text):
            for p in pending:
                _append_group(p)
        else:
            for p in pending:
                indexed_groups.append((p.text, p.box, [p.conf]))

    # Step 2: join contractions keeping exact constituent confidences.
    merged: list[tuple[str, Box | None, list[float | None]]] = []
    for txt, bx, cfs in indexed_groups:
        if (
            merged
            and merged[-1][0].endswith(("'", "\u2019"))
            and _is_contraction_suffix(txt)
            and len(merged[-1][0]) > 1
        ):
            ptxt, pbx, pcfs = merged[-1]
            merged[-1] = (ptxt + txt, _merge_boxes(pbx, bx), pcfs + cfs)
        elif (
            merged
            and merged[-1][0][-1:].isalnum()
            and txt.startswith(("'", "\u2019"))
            and _is_contraction_suffix(txt[1:])
        ):
            ptxt, pbx, pcfs = merged[-1]
            merged[-1] = (ptxt + txt, _merge_boxes(pbx, bx), pcfs + cfs)
        else:
            merged.append((txt, bx, cfs))

    return [Token(txt, _avg_conf(cfs), bx) for txt, bx, cfs in merged]


def detokenize_text(text: str) -> str:
    """Idempotent string wrapper over ``detokenize_tokens()``."""
    raw = unicodedata.normalize("NFC", text).split()
    if not raw:
        return ""
    tokens = detokenize_tokens([Token(w) for w in raw])
    return " ".join(t.text for t in tokens)
