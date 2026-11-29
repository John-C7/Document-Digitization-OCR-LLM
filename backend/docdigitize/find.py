"""Searching run text (spec 010): case-, accent- and quote-insensitive, with a snippet.

Matching happens on a folded copy of the text, and every folded character remembers which
original character it came from, so the snippet shows the text as written ("Station’s") even
though the query matched on "station's".
"""
from __future__ import annotations

import unicodedata

from .errors import InputError

MAX_QUERY = 100
SNIPPET = 120
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-"})


def fold(text: str) -> tuple[str, list[int]]:
    """The folded text, and for each folded character the index of the original one."""
    chars: list[str] = []
    origin: list[int] = []
    for i, c in enumerate(text):
        for f in unicodedata.normalize("NFKD", c.translate(_QUOTES)):
            if unicodedata.combining(f):
                continue
            for g in f.casefold():
                chars.append(g)
                origin.append(i)
    return "".join(chars), origin


def check_query(q: str | None) -> str:
    q = " ".join((q or "").split())
    if len(q) > MAX_QUERY:
        raise InputError(f"A search is at most {MAX_QUERY} characters.")
    return q


def search(text: str, q: str) -> dict | None:
    """None when `q` isn't in `text`; else the hit count and a snippet around the first hit."""
    flat = " ".join(text.split())            # line and page breaks read as spaces
    folded, origin = fold(flat)
    needle = fold(q)[0]
    if not needle:
        return None
    first = folded.find(needle)
    if first < 0:
        return None
    hits, at = 0, first
    while at >= 0:
        hits += 1
        at = folded.find(needle, at + len(needle))
    start, end = origin[first], origin[first + len(needle) - 1] + 1
    room = max(0, SNIPPET - (end - start)) // 2
    before, after = flat[max(0, start - room):start], flat[end:end + room]
    if start - room > 0:
        before = "…" + before[before.find(" ") + 1:] if " " in before else "…" + before
    if end + room < len(flat):
        after = after[:after.rfind(" ")] + "…" if " " in after else after + "…"
    return {"hits": hits, "match": {"before": before, "hit": flat[start:end], "after": after}}
