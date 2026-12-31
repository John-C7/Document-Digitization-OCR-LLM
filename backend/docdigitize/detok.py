"""The one punctuation joiner (SC-014-03), shared by training labels, the runtime and the evaluation.

IAM writes punctuation as separate tokens (``affairs . The``, ``don ' t``) and so do readers trained on
it. ``detokenize`` joins it the way it is written on a page (``affairs. The``, ``don't``). It only ever
removes spaces, so ``join_flags`` can tell token-level callers which tokens were glued together.

Standard library only: ``models/htr_datasets.py`` and ``eval/`` import this file without the app's
dependencies installed.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

# A token made only of these belongs to the word before it. Other symbols (& + = / * < > | # $ and
# dashes) are words of their own: "Smith & Sons", "a + b = c", "yes --- no".
_CLOSERS = ".,;:?!)\\]}\u2026\u201d\u2019"
_OPENERS = "(\\[{\u201c\u2018"
_SUFFIX = r"(?:s|t|d|m|ll|re|ve)"
_SUFFIX_UPPER = r"(?:S|T|D|M|LL|RE|VE)"
_WORD_END = rf"(?=$|[\s\"'{_CLOSERS}])"

_CLOSE_RE = re.compile(rf" (?=[{_CLOSERS}]+[\"']*(?: |$))")
_PERCENT_RE = re.compile(rf"(?<=\d) (?=%[{_CLOSERS}\"']*(?: |$))")
_OPEN_RE = re.compile(rf"(?<=[{_OPENERS}]) ")
# "don ' t", "don' t" and "don 't". An upper-case suffix needs an upper-case word ("DON ' T"), so an
# opening quote before a one-letter word ("shouted ' M is missing '") is left to the quote rules.
_CONTRACTION_RES = tuple(
    re.compile(rf"(?<={before}) ?(['\u2019]) ?({suffix}){_WORD_END}")
    for before, suffix in (("[^\\W_]", _SUFFIX), ("[A-Z0-9]", _SUFFIX_UPPER))
)
_NOT_RE = re.compile(r"(?<=[^\W_]) (?=n['\u2019]t\b)", re.IGNORECASE)


def _join_quotes(text: str, q: str) -> str:
    """Attach spaced quote tokens to the word they open or close, leaving apostrophes inside or at the
    end of words ("don't", "Peasants'") alone."""
    other_q = "'" if q == '"' else '"'
    pattern = re.compile(
        rf"(?:(?<=^)|(?<=[\s{_OPENERS}{other_q}])){re.escape(q)}(?=$|\s|[{_CLOSERS}{other_q}]+(?:\s|$))"
    )
    matches = [m.start() for m in pattern.finditer(text)]
    if not matches:
        return text

    closes: list[tuple[int, bool]] = []
    opened = saw_close = False
    for k, pos in enumerate(matches):
        before = text[:pos].rstrip(" ")
        prev_char = before[-1:]
        after = text[pos + 1:].lstrip(" ")
        next_char = after[:1]
        has_more = k + 1 < len(matches)
        close = (
            opened
            or not next_char
            or next_char in ".,;:?!)]}\u2026"
            or (has_more and after.startswith(q) and prev_char != "" and prev_char in ".?!")
            or (prev_char != "" and prev_char in ".?!" and not has_more and not saw_close)
            or (prev_char == "," and next_char.islower())
            # an unpaired quote after a plural is a possessive: "Peasants ' Revolt"
            or (q == "'" and prev_char in ("s", "S") and before[-2:-1].isalpha() and (len(matches) - k) % 2 == 1)
        )
        closes.append((pos, close))
        opened = not close
        saw_close = saw_close or close

    chars = list(text)
    for pos, close in reversed(closes):
        space = pos - 1 if close else pos + 1
        if 0 <= space < len(chars) and chars[space] == " ":
            del chars[space]
    return "".join(chars)


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def join_contractions(text: str) -> str:
    """Only the contraction rules: "can ' t", "can' t" and "can 't" become "can't"."""
    text = _clean(text)
    for pattern in _CONTRACTION_RES:
        text = pattern.sub(r"\1\2", text)
    return _NOT_RE.sub("", text)


def _join_once(text: str) -> str:
    text = _CLOSE_RE.sub("", text)
    text = _PERCENT_RE.sub("", text)
    text = join_contractions(_OPEN_RE.sub("", text))
    return _join_quotes(_join_quotes(text, '"'), "'")


def detokenize(text: str) -> str:
    """Join spaced punctuation, quotes and contractions. Idempotent; natural text is unchanged."""
    text = _clean(text)
    while (joined := _join_once(text)) != text:  # each round removes a space, so this ends
        text = joined
    return text


_OPEN_SPLIT_SET = frozenset("\"" + "'" + _OPENERS)
_CLOSE_SPLIT_SET = frozenset("\"" + "'" + _CLOSERS)
_MARK_RE = re.compile(r"\.{2,}|.")


def split_punctuation(text: str) -> str:
    """The reverse view, for scoring only: ``(word,`` becomes ``( word ,``.

    Only punctuation at the ends of a word is split off. Whatever is inside it stays: apostrophes,
    decimals, times, codes, addresses. A run of dots is one mark.
    """
    out: list[str] = []
    for word in unicodedata.normalize("NFC", text).split():
        n = len(word)
        i = 0
        while i < n and word[i] in _OPEN_SPLIT_SET:
            i += 1
        j = n
        while j > i and word[j - 1] in _CLOSE_SPLIT_SET:
            j -= 1
        if i == j:  # nothing but punctuation
            out += _MARK_RE.findall(word)
        else:
            out += [*word[:i], word[i:j], *_MARK_RE.findall(word[j:])]
    return " ".join(out)


_INNER_APOSTROPHE_RE = re.compile(r"(?<=[^\W_])(['\u2019])(?=[^\W_])")


def lm_tokens(text: str) -> list[str]:
    """Words as the language model counts them: ``split_punctuation`` and apostrophes on their own.

    ``don't`` and IAM's ``don ' t`` give the same tokens, so one model serves readers with either spacing.
    """
    return _INNER_APOSTROPHE_RE.sub(r" \1 ", split_punctuation(text)).split()


def join_flags(words: list[str], rule: Callable[[str], str] = detokenize) -> list[bool]:
    """For each word (non-empty, NFC, no spaces inside): does ``rule`` glue it to the word before it?"""
    joined = rule(" ".join(words))
    flags: list[bool] = []
    at = 0
    for i, word in enumerate(words):
        glued = i > 0 and joined[at:at + 1] != " "
        if i > 0 and not glued:
            at += 1
        flags.append(glued)
        at += len(word)
    return flags
