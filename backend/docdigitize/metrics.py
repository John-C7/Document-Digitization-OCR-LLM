"""CER and WER, raw and normalised.

Raw: exact characters, the strict number. Normalised: case-folded, punctuation removed, whitespace
collapsed. HTR papers report both because engines differ in alphabet (the CRNN has no lower case),
and a reader should be able to see whether a gain came from spelling or from capitalisation.

Line breaks count as spaces: a page read correctly but wrapped differently isn't an error.
"""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz.distance import Levenshtein

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTES)
    return re.sub(r"\s+", " ", text).strip()


def normalized(text: str) -> str:
    text = canonical(text).casefold()
    text = re.sub(r"[^\w\s']|_", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # keep apostrophes inside words (don't, it's)
    return re.sub(r"\s+", " ", text).strip()


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    return Levenshtein.distance(r, h) / len(r)


def score(ref: str, hyp: str) -> dict:
    r, h = canonical(ref), canonical(hyp)
    rn, hn = normalized(ref), normalized(hyp)
    return {"cer": round(cer(r, h), 4), "wer": round(wer(r, h), 4),
            "cer_norm": round(cer(rn, hn), 4), "wer_norm": round(wer(rn, hn), 4),
            "ref_chars": len(r), "ref_words": len(r.split())}


def pooled(pairs: list[tuple[str, str]]) -> dict:
    """Corpus-level rates: total edits / total reference length (not the mean of per-line rates,
    which over-weights short lines)."""
    edits = {"c": 0, "w": 0, "cn": 0, "wn": 0}
    length = {"c": 0, "w": 0, "cn": 0, "wn": 0}
    for ref, hyp in pairs:
        r, h, rn, hn = canonical(ref), canonical(hyp), normalized(ref), normalized(hyp)
        for k, a, b in (("c", r, h), ("w", r.split(), h.split()), ("cn", rn, hn), ("wn", rn.split(), hn.split())):
            edits[k] += Levenshtein.distance(a, b)
            length[k] += len(a)

    def rate(k: str) -> float:
        return round(edits[k] / length[k], 4) if length[k] else 0.0

    return {"cer": rate("c"), "wer": rate("w"), "cer_norm": rate("cn"), "wer_norm": rate("wn"),
            "ref_chars": length["c"], "ref_words": length["w"], "items": len(pairs)}
