"""CER and WER, raw and normalised.

Raw: exact characters, the strict number. Normalised: case-folded, punctuation removed, whitespace
collapsed. HTR papers report both because engines differ in alphabet (the CRNN has no lower case),
and a reader should be able to see whether a gain came from spelling or from capitalisation.

Line breaks count as spaces: a page read correctly but wrapped differently isn't an error.
"""
from __future__ import annotations

import math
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


def _bin_calibration(confs: list[float], correct: list[bool], n_bins: int = 10) -> tuple[list[int], list[float], list[float]]:
    if len(confs) != len(correct):
        raise ValueError("confs and correct must have the same length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    counts = [0] * n_bins
    sum_conf = [0.0] * n_bins
    sum_ok = [0.0] * n_bins
    for c, ok in zip(confs, correct):
        raw = float(c)
        if not math.isfinite(raw):
            raise ValueError(f"confs entries must be finite, got {c!r}")
        p = max(0.0, min(1.0, raw))
        idx = min(n_bins - 1, int(p * n_bins))
        counts[idx] += 1
        sum_conf[idx] += p
        sum_ok[idx] += int(bool(ok))
    return counts, sum_conf, sum_ok


def reliability_diagram(confs: list[float], correct: list[bool], n_bins: int = 10) -> list[dict]:
    """Compute equal-width confidence bins with average confidence, accuracy, and abs gap."""
    counts, sum_conf, sum_ok = _bin_calibration(confs, correct, n_bins=n_bins)
    bins: list[dict] = []
    for i in range(n_bins):
        cnt = counts[i]
        if cnt:
            avg_c = sum_conf[i] / cnt
            acc = sum_ok[i] / cnt
            gap = abs(acc - avg_c)
        else:
            avg_c = acc = gap = 0.0
        bins.append({
            "bin_low": round(i / n_bins, 4),
            "bin_high": round((i + 1) / n_bins, 4),
            "count": cnt,
            "avg_conf": round(avg_c, 4),
            "accuracy": round(acc, 4),
            "gap": round(gap, 4),
        })
    return bins


def expected_calibration_error(confs: list[float], correct: list[bool], n_bins: int = 10) -> float:
    """Weighted average |accuracy - avg_conf| across equal-width confidence bins."""
    counts, sum_conf, sum_ok = _bin_calibration(confs, correct, n_bins=n_bins)
    if not confs:
        return 0.0
    total = len(confs)
    ece = sum(abs(sum_ok[i] / counts[i] - sum_conf[i] / counts[i]) * counts[i] for i in range(n_bins) if counts[i])
    return round(ece / total, 4)


def brier_score(confs: list[float], correct: list[bool]) -> float:
    """Mean squared error between predicted confidence in [0, 1] and binary correctness."""
    if len(confs) != len(correct):
        raise ValueError("confs and correct must have the same length")
    if not confs:
        return 0.0
    sq_err = 0.0
    for c, ok in zip(confs, correct):
        raw = float(c)
        if not math.isfinite(raw):
            raise ValueError(f"confs entries must be finite, got {c!r}")
        sq_err += (max(0.0, min(1.0, raw)) - (1.0 if ok else 0.0)) ** 2
    return round(sq_err / len(confs), 4)


def review_metrics(flagged: list[bool], wrong: list[bool]) -> dict:
    """Evaluate how effectively flagging captures errors while minimizing review burden."""
    if len(flagged) != len(wrong):
        raise ValueError("flagged and wrong must have the same length")
    total = len(flagged)
    flagged_count = sum(1 for f in flagged if f)
    wrong_count = sum(1 for w in wrong if w)
    caught = sum(1 for f, w in zip(flagged, wrong) if f and w)
    remaining_errors = wrong_count - caught
    unflagged_count = total - flagged_count
    return {
        "total": total,
        "flagged_count": flagged_count,
        "wrong_count": wrong_count,
        "flagged_pct": round(flagged_count / total, 4) if total else 0.0,
        "error_recall": round(caught / wrong_count, 4) if wrong_count else 0.0,
        "error_precision": round(caught / flagged_count, 4) if flagged_count else 0.0,
        "remaining_errors": remaining_errors,
        "high_conf_errors": remaining_errors,
        "high_conf_error_rate": round(remaining_errors / unflagged_count, 4) if unflagged_count else 0.0,
    }
