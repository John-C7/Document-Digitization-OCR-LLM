"""ROVER: Recognizer Output Voting Error Reduction (Fiscus, 1997), per detected line.

1. Align. The hypotheses of one line are aligned into a word transition network: a list of slots,
   where each slot holds every engine's word for that position, or None ("no word here").
   Alignment is progressive: each new hypothesis is aligned (Needleman-Wunsch) to the network so
   far, comparing words case-insensitively by normalised edit similarity.
2. Vote. Each engine adds weight × (α + (1-α) × its confidence) to the word it wrote, or a fixed
   null-confidence vote for "no word". The highest score wins; if "no word" wins, the slot is
   dropped. Counting the null votes is what stops one engine's hallucinated word from appearing in
   the output; v2 ignored them, so every insertion by any engine survived.
3. Case. Words are compared case-insensitively; the spelling shown comes from the best case-aware
   engine that wrote the winning word, so the all-caps CRNN can win a vote without shouting.

Confidence is the winning share of the vote mass in the slot (0..1), reported as measured:
nothing is clamped or rounded up. That is what the studio colours, and what decides which words
constrained correction may touch.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from .model import Hypothesis, Token, Word

ALPHA = 0.5          # how much an engine's own confidence modulates its vote
NULL_CONF = 0.6      # confidence assigned to a "no word here" vote
DEFAULT_CONF = 0.7   # for engines that report no confidence (the CRNN)
GAP = -0.7           # alignment gap penalty
FLAG_BELOW = 0.6     # words under this confidence are flagged for review / constrained correction
LEXICON_BONUS = 1.5  # dictionary words count 1.5x when engines disagree on a spelling (see vote)
_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
_EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)
_CONTRACTION = re.compile(r"^([a-z]+)'(t|s|d|m|ll|re|ve)$")


def key(word: str) -> str:
    """Voting key: case-insensitive, ignoring leading/trailing punctuation ("Dark;" == "dark")."""
    k = _PUNCT.sub("", word).casefold()
    return k or word


def in_lexicon(k: str, lexicon: frozenset[str] | set[str]) -> bool:
    """A real word: in the dictionary, or a contraction of one ("don't", "it'll", "we've")."""
    if len(k) < 2:
        return False
    if k.isalpha():
        return k in lexicon
    m = _CONTRACTION.match(k)
    return bool(m) and (m.group(1) in lexicon or m.group(1) in ("don", "won", "can", "isn", "didn", "wasn"))


def similarity(a: str, b: str) -> float:
    return Levenshtein.normalized_similarity(key(a), key(b))


def align(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Global alignment of two word sequences. Returns index pairs; None marks a gap."""
    n, m = len(ref), len(hyp)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = i * GAP
    for j in range(1, m + 1):
        score[0][j] = j * GAP
    sim = [[2 * similarity(ref[i], hyp[j]) - 1 for j in range(m)] for i in range(n)]  # -1..1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score[i][j] = max(score[i - 1][j - 1] + sim[i - 1][j - 1],
                              score[i - 1][j] + GAP, score[i][j - 1] + GAP)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(score[i][j] - (score[i - 1][j - 1] + sim[i - 1][j - 1])) < 1e-9:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and abs(score[i][j] - (score[i - 1][j] + GAP)) < 1e-9:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


@dataclass
class _Slot:
    tokens: dict[str, Token | None]

    def representative(self, weights: dict[str, float]) -> str:
        present = [(weights.get(e, 1.0), t.text) for e, t in self.tokens.items() if t is not None]
        return max(present)[1] if present else ""


def build_network(hyps: dict[str, Hypothesis], weights: dict[str, float]) -> list[_Slot]:
    order = sorted(hyps, key=lambda e: -weights.get(e, 1.0))  # strongest engine is the backbone
    slots: list[_Slot] = []
    seen: list[str] = []
    for engine in order:
        tokens = hyps[engine].tokens or [Token(w, hyps[engine].conf) for w in hyps[engine].text.split()]
        if not slots:
            slots = [_Slot({engine: t}) for t in tokens]
        else:
            reps = [s.representative(weights) for s in slots]
            merged: list[_Slot] = []
            for si, ti in align(reps, [t.text for t in tokens]):
                if si is not None:
                    slot = slots[si]
                    slot.tokens[engine] = tokens[ti] if ti is not None else None
                    merged.append(slot)
                else:  # this engine saw a word nobody before it did: earlier engines vote "none"
                    merged.append(_Slot({**{e: None for e in seen}, engine: tokens[ti]}))
            slots = merged
        seen.append(engine)
    for slot in slots:  # engines that read nothing at all on this line vote "none" everywhere
        for e in hyps:
            slot.tokens.setdefault(e, None)
    return slots


def _strength(engine: str, tok: Token | None, weights: dict[str, float]) -> float:
    conf = DEFAULT_CONF if tok is None or tok.conf is None else max(0.0, min(1.0, tok.conf))
    return weights.get(engine, 1.0) * (ALPHA + (1 - ALPHA) * conf)


def vote(hyps: dict[str, Hypothesis], weights: dict[str, float], case_aware: dict[str, bool],
         lexicon: frozenset[str] | set[str] = frozenset(), lexicon_bonus: float = LEXICON_BONUS) -> list[Word]:
    """Consensus words for one line.

    Lexicon assistance: when engines disagree on a word, a candidate that is a dictionary word
    (or a contraction of one) has its score multiplied by `lexicon_bonus`. It is how the CRNN's
    "ATTENTION" beats PP-OCRv6's "attentian". The bonus never applies against "no word here":
    it picks between spellings, it doesn't let an engine insert a word. eval/ searches it with the weights.
    """
    live = {e: h for e, h in hyps.items() if weights.get(e, 1.0) > 0}
    if not live:
        return []
    words: list[Word] = []
    for slot in build_network(live, weights):
        scores: dict[str, float] = defaultdict(float)
        backers: dict[str, list[tuple[str, Token]]] = defaultdict(list)
        null = 0.0
        for engine, tok in slot.tokens.items():
            if tok is None or not tok.text.strip():
                null += weights.get(engine, 1.0) * NULL_CONF
                continue
            k = key(tok.text)
            scores[k] += _strength(engine, tok, weights)
            backers[k].append((engine, tok))
        if not scores:
            continue
        raw_best = max(scores.values())
        if null > raw_best:
            continue  # most of the vote says there is no word here
        boosted = {k: v * (lexicon_bonus if lexicon and len(scores) > 1 and in_lexicon(k, lexicon) else 1.0)
                   for k, v in scores.items()}
        best = max(boosted, key=lambda k: boosted[k])
        total = sum(scores.values()) + null
        surface = _surface(backers[best], slot, weights, case_aware)
        conf = scores[best] / total if total else 0.0
        box = next((t.box for _, t in sorted(backers[best], key=lambda b: -weights.get(b[0], 1.0)) if t.box), None)
        words.append(Word(text=surface, conf=round(conf, 3),
                          votes={e: (t.text if t else None) for e, t in slot.tokens.items()},
                          support=sorted(e for e, _ in backers[best]), box=box,
                          flagged=conf < FLAG_BELOW))
    return words


def _surface(backers: list[tuple[str, Token]], slot: _Slot, weights: dict[str, float],
             case_aware: dict[str, bool]) -> str:
    """How to spell the winning word: case and edge punctuation from the best case-aware engine."""
    aware = [(weights.get(e, 1.0), t.text) for e, t in backers if case_aware.get(e, True)]
    others = [(weights.get(e, 1.0), t.text) for e, t in slot.tokens.items()
              if t is not None and case_aware.get(e, True)]
    pattern = max(others)[1] if others else ""
    if aware:
        text = max(aware)[1]
    else:
        # Only case-unaware engines wrote this word: borrow the case pattern of the slot's best
        # case-aware token (even if spelled differently), else lower case.
        text = max((weights.get(e, 1.0), t.text) for e, t in backers)[1]
        p_core = _EDGES.match(pattern).group(2)
        if p_core[:1].isupper() and not p_core.isupper():
            text = text[:1].upper() + text[1:].lower()
        elif p_core.isupper() and len(p_core) > 1:
            text = text.upper()
        else:
            text = text.lower()
    # The CRNN has no punctuation and Tesseract often drops it: keep the comma PP-OCRv6 saw.
    lead, core, trail = _EDGES.match(text).groups()
    p_lead, _, p_trail = _EDGES.match(pattern).groups() if pattern else ("", "", "")
    return (lead or p_lead) + core + (trail or p_trail)


def sentence_case_fix(words: list[Word], case_aware: dict[str, bool]) -> None:
    """Capitalise a lower-case word that only case-unaware engines backed when it follows a full
    stop. (A line start is not a sentence start in handwriting, so the first word is left alone.)"""
    for prev, w in zip(words, words[1:]):
        if all(not case_aware.get(e, True) for e in w.support) and w.text[:1].islower() \
                and prev.text.endswith((".", "!", "?")):
            w.text = w.text[:1].upper() + w.text[1:]
