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
from dataclasses import dataclass, field

from rapidfuzz.distance import Levenshtein

from .model import Hypothesis, Token, Word

ALPHA = 0.5          # how much an engine's own confidence modulates its vote
NULL_CONF = 0.6      # confidence assigned to a "no word here" vote
DEFAULT_CONF = 0.7   # for engines that report no confidence (the CRNN)
GAP = -0.45          # alignment gap penalty (2 * GAP = -0.9 > -1.0 so 0-sim substitutions lose to gaps)
FLAG_BELOW = 0.6     # words under this confidence are flagged for review / constrained correction
LEXICON_BONUS = 2.0  # dictionary words count 2.0x when engines disagree on a spelling (see vote)
MERGE_SIM = 0.80     # min similarity to treat a 1-to-2 / 2-to-1 span as a split/merge
MERGE_GAIN = 0.15    # merged similarity must beat the best single-token similarity by this much
_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
_EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)
_CONTRACTION = re.compile(r"^([a-z]+)'(t|s|d|m|ll|re|ve)$")
_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm_apo(word: str) -> str:
    return word.replace("\u2019", "'")


def key(word: str) -> str:
    """Voting key: case-insensitive, ignoring leading/trailing punctuation ("Dark;" == "dark")."""
    k = _PUNCT.sub("", _norm_apo(word)).casefold()
    return k or word


def in_lexicon(k: str, lexicon: frozenset[str] | set[str]) -> bool:
    """A real word: in the dictionary, a contraction of one ("don't"), or a hyphenated compound."""
    if len(k) < 2:
        return False
    if k.isalpha():
        return k in lexicon
    if "-" in k:
        parts = k.split("-")
        return all(len(p) >= 2 and in_lexicon(p, lexicon) for p in parts)
    m = _CONTRACTION.match(k)
    return bool(m) and (m.group(1) in lexicon or m.group(1) in ("don", "won", "can", "isn", "didn", "wasn"))


def _lexicon_factor(k: str, lexicon: frozenset[str] | set[str], lexicon_bonus: float) -> float:
    """Scaled lexicon multiplier: full bonus for 4+ char words, gentler for 2-3 char strings."""
    if not lexicon or lexicon_bonus == 1.0:
        return 1.0
    if " " in k:
        return min(_lexicon_factor(p, lexicon, lexicon_bonus) for p in k.split())
    if not in_lexicon(k, lexicon):
        return 1.0
    n = len(k)
    if n >= 4:
        return lexicon_bonus
    scale = 0.25 if n == 2 else 0.4
    return 1.0 + (lexicon_bonus - 1.0) * scale


def _has_internal_cap(text: str) -> bool:
    core = _EDGES.match(text).group(2)
    return any(c.isupper() for c in core[1:]) and not core.isupper()


def _is_proper_noun_candidate(backers: list[tuple[str, Token]], case_aware: dict[str, bool],
                              mid_sentence: bool, slot: _Slot | None = None) -> bool:
    for e, tok in backers:
        if not case_aware.get(e, True):
            continue
        parts = slot.parts.get(e, (tok,)) if slot is not None else (tok,)
        for part in parts:
            core = _EDGES.match(_norm_apo(part.text)).group(2)
            if not core or core.isupper():
                continue
            if _has_internal_cap(core):
                return True
            if mid_sentence and core[:1].isupper() and len(core) >= 2:
                return True
    return False


def similarity(a: str, b: str) -> float:
    return Levenshtein.normalized_similarity(key(a), key(b))


def _merge_norm(text: str) -> str:
    return _ALNUM.sub("", key(text))


def _is_split_merge(a1: str, a2: str, b: str) -> bool:
    n1, n2, nb = _merge_norm(a1), _merge_norm(a2), _merge_norm(b)
    if not n1 or not n2 or not nb:
        return False
    merged = n1 + n2
    sim_merged = Levenshtein.normalized_similarity(merged, nb)
    if sim_merged == 1.0:
        return True
    if sim_merged < MERGE_SIM:
        return False
    best_single = max(similarity(a1, b), similarity(a2, b))
    return sim_merged > best_single + MERGE_GAIN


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
        elif j > 0 and abs(score[i][j] - (score[i][j - 1] + GAP)) < 1e-9:
            pairs.append((None, j - 1))
            j -= 1
        else:
            pairs.append((i - 1, None))
            i -= 1
    pairs.reverse()
    return pairs


def _join_tokens(a: Token, b: Token) -> Token:
    confs = [c for c in (a.conf, b.conf) if c is not None]
    conf = sum(confs) / len(confs) if confs else None
    if a.box and b.box:
        box = (min(a.box[0], b.box[0]), min(a.box[1], b.box[1]),
               max(a.box[2], b.box[2]), max(a.box[3], b.box[3]))
    else:
        box = a.box or b.box
    return Token(f"{a.text} {b.text}", conf, box)


@dataclass
class _Slot:
    tokens: dict[str, Token | None]
    parts: dict[str, tuple[Token, ...]] = field(default_factory=dict)

    def representative(self, weights: dict[str, float]) -> str:
        present = [(weights.get(e, 1.0), t.text) for e, t in self.tokens.items() if t is not None]
        return max(present)[1] if present else ""


def _merge_slots(s1: _Slot, s2: _Slot, seen: list[str]) -> _Slot:
    tokens: dict[str, Token | None] = {}
    parts: dict[str, tuple[Token, ...]] = {}
    for e in seen:
        t1, t2 = s1.tokens.get(e), s2.tokens.get(e)
        if t1 is not None and t2 is not None:
            tokens[e] = _join_tokens(t1, t2)
            parts[e] = s1.parts.get(e, (t1,)) + s2.parts.get(e, (t2,))
        elif t1 is not None:
            tokens[e] = t1
            if e in s1.parts:
                parts[e] = s1.parts[e]
        elif t2 is not None:
            tokens[e] = t2
            if e in s2.parts:
                parts[e] = s2.parts[e]
        else:
            tokens[e] = None
    return _Slot(tokens, parts)


def _token_key(engine: str, tok: Token, slot: _Slot) -> str:
    parts = slot.parts.get(engine)
    if parts:
        return " ".join(key(p.text) for p in parts)
    return key(tok.text)


def build_network(hyps: dict[str, Hypothesis], weights: dict[str, float]) -> list[_Slot]:
    order = sorted(hyps, key=lambda e: -weights.get(e, 1.0))  # strongest engine is the backbone
    slots: list[_Slot] = []
    seen: list[str] = []
    for engine in order:
        raw_tokens = hyps[engine].tokens or [Token(w, hyps[engine].conf) for w in hyps[engine].text.split()]
        tokens = [t for t in raw_tokens if t.text.strip()]
        if not slots:
            slots = [_Slot({engine: t}) for t in tokens]
        else:
            reps = [s.representative(weights) for s in slots]
            pairs = align(reps, [t.text for t in tokens])
            merged: list[_Slot] = []
            idx = 0
            while idx < len(pairs):
                if idx + 1 < len(pairs):
                    si1, ti1 = pairs[idx]
                    si2, ti2 = pairs[idx + 1]
                    # 2-to-1 merge: two existing slots vs one token
                    if si1 is not None and si2 is not None and (ti1 is None) != (ti2 is None):
                        ti = ti1 if ti1 is not None else ti2
                        if _is_split_merge(reps[si1], reps[si2], tokens[ti].text):
                            slot = _merge_slots(slots[si1], slots[si2], seen)
                            slot.tokens[engine] = tokens[ti]
                            merged.append(slot)
                            idx += 2
                            continue
                    # 1-to-2 split: one existing slot vs two tokens
                    if ti1 is not None and ti2 is not None and (si1 is None) != (si2 is None):
                        si = si1 if si1 is not None else si2
                        if _is_split_merge(tokens[ti1].text, tokens[ti2].text, reps[si]):
                            slot = slots[si]
                            t1, t2 = tokens[ti1], tokens[ti2]
                            slot.tokens[engine] = _join_tokens(t1, t2)
                            slot.parts[engine] = (t1, t2)
                            merged.append(slot)
                            idx += 2
                            continue
                si, ti = pairs[idx]
                if si is not None:
                    slot = slots[si]
                    slot.tokens[engine] = tokens[ti] if ti is not None else None
                    merged.append(slot)
                else:  # this engine saw a word nobody before it did: earlier engines vote "none"
                    merged.append(_Slot({**{e: None for e in seen}, engine: tokens[ti]}))
                idx += 1
            slots = merged
        seen.append(engine)
    for slot in slots:  # record None for engines missing from this slot (e.g. empty on this line)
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
    (or a contraction of one) has its score multiplied by `lexicon_bonus` (scaled down for 2-3
    char strings, and skipped when digits or capitalized proper-noun candidates are competing).
    The bonus never applies against "no word here": it picks between spellings, it doesn't let
    an engine insert a word.
    """
    live = {e: h for e, h in hyps.items() if weights.get(e, 1.0) > 0}
    if not live:
        return []
    slots = build_network(live, weights)
    # Exclude engines that read nothing on this line from casting NULL_CONF votes everywhere.
    active = {e for s in slots for e, tok in s.tokens.items() if tok is not None and tok.text.strip()}
    words: list[Word] = []
    for slot in slots:
        scores: dict[str, float] = defaultdict(float)
        backers: dict[str, list[tuple[str, Token]]] = defaultdict(list)
        null = 0.0
        for engine, tok in slot.tokens.items():
            if engine not in active:
                continue
            if tok is None or not tok.text.strip():
                null += weights.get(engine, 1.0) * NULL_CONF
                continue
            k = _token_key(engine, tok, slot)
            scores[k] += _strength(engine, tok, weights)
            backers[k].append((engine, tok))
        if not scores:
            continue
        non_null = sum(scores.values())
        if null > non_null:
            continue  # most of the vote mass says there is no word here
        mid_sentence = bool(words) and not words[-1].text.rstrip("\"'”’)]").endswith((".", "!", "?"))
        has_digit = any(any(c.isdigit() for c in c_k) for c_k in scores)
        has_proper = any(
            not all(in_lexicon(p, lexicon) for p in c_k.split())
            and _is_proper_noun_candidate(backers[c_k], case_aware, mid_sentence, slot)
            for c_k in scores
        ) if lexicon else False
        use_lexicon = bool(lexicon) and len(scores) > 1 and lexicon_bonus != 1.0 and not has_digit and not has_proper
        boosted = {k: v * (_lexicon_factor(k, lexicon, lexicon_bonus) if use_lexicon else 1.0)
                   for k, v in scores.items()}
        best = max(boosted, key=lambda k: boosted[k])
        total = non_null + null
        conf = round(scores[best] / total if total else 0.0, 3)
        votes = {e: (t.text if t else None) for e, t in slot.tokens.items()}
        support = sorted(e for e, _ in backers[best])
        part_lists = [slot.parts.get(e, (t,)) for e, t in backers[best]]
        n_parts = len(part_lists[0])
        if n_parts > 1 and all(len(pl) == n_parts for pl in part_lists):
            for pi in range(n_parts):
                sub_backers = [(e, pl[pi]) for (e, _), pl in zip(backers[best], part_lists)]
                sub_slot = _Slot({e: t for e, t in sub_backers})
                surface = _surface(sub_backers, sub_slot, weights, case_aware)
                box = next((t.box for _, t in sorted(sub_backers, key=lambda b: -weights.get(b[0], 1.0)) if t.box), None)
                words.append(Word(text=surface, conf=conf, votes=votes, support=support, box=box,
                                  flagged=conf < FLAG_BELOW))
        else:
            surface = _surface(backers[best], slot, weights, case_aware)
            box = next((t.box for _, t in sorted(backers[best], key=lambda b: -weights.get(b[0], 1.0)) if t.box), None)
            words.append(Word(text=surface, conf=conf, votes=votes, support=support, box=box,
                              flagged=conf < FLAG_BELOW))
    return words


def _apply_case(text: str, pattern: str) -> str:
    """Transfer case from `pattern` onto `text`, preserving internal capitals."""
    if not pattern:
        return text.lower()
    if pattern.isupper() and len(pattern) > 1:
        return text.upper()
    if pattern.islower():
        return text.lower()
    has_internal_upper = any(c.isupper() for c in pattern[1:])
    if not has_internal_upper:
        if pattern[:1].isupper():
            return text[:1].upper() + text[1:].lower()
        return text.lower()
    p_cf, t_cf = pattern.casefold(), text.casefold()
    if len(p_cf) != len(pattern) or len(t_cf) != len(text):
        return text[:1].upper() + text[1:].lower() if pattern[:1].isupper() else text.lower()
    out = list(text.lower())
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(p_cf, t_cf):
        if tag in ("equal", "replace"):
            for pi, ti in zip(range(i1, i2), range(j1, j2)):
                if pattern[pi].isupper() and not (pi > 0 and pattern[pi - 1].isspace() and " " not in text):
                    out[ti] = out[ti].upper()
    return "".join(out)


def _surface(backers: list[tuple[str, Token]], slot: _Slot, weights: dict[str, float],
             case_aware: dict[str, bool]) -> str:
    """How to spell the winning word: case from the best case-aware engine, edge punctuation only
    from backers that read the winning word (matching normalized form)."""
    aware = [(weights.get(e, 1.0), _norm_apo(t.text)) for e, t in backers if case_aware.get(e, True)]
    others = [(weights.get(e, 1.0), _norm_apo(t.text)) for e, t in slot.tokens.items()
              if t is not None and case_aware.get(e, True)]
    pattern = max(others)[1] if others else ""
    if aware:
        text = max(aware)[1]
    else:
        # Only case-unaware engines wrote this word: borrow the case pattern of the slot's best
        # case-aware token (even if spelled differently), else lower case.
        text = _norm_apo(max((weights.get(e, 1.0), t.text) for e, t in backers)[1])
        p_core = _EDGES.match(pattern).group(2) if pattern else ""
        text = _apply_case(text, p_core)
    lead, core, trail = _EDGES.match(text).groups()
    # Preserve standalone "I" when capitalized by any backing engine.
    if core.casefold() == "i" and any(_EDGES.match(_norm_apo(t.text)).group(2) == "I" for _, t in backers):
        core = "I"
    # Copy edge punctuation only from backers that read the winning word (matching normalized form).
    win_key = key(core)
    matching = sorted(((weights.get(e, 1.0), _norm_apo(t.text)) for e, t in backers if key(t.text) == win_key),
                      key=lambda x: -x[0])
    if not lead:
        lead = next((m.group(1) for _, bt in matching if (m := _EDGES.match(bt)) and m.group(1)), "")
    if not trail:
        trail = next((m.group(3) for _, bt in matching if (m := _EDGES.match(bt)) and m.group(3)), "")
    return lead + core + trail


def sentence_case_fix(words: list[Word], case_aware: dict[str, bool]) -> None:
    """Capitalise a lower-case word that only case-unaware engines backed when it follows a full
    stop. (A line start is not a sentence start in handwriting, so the first word is left alone.)"""
    for prev, w in zip(words, words[1:]):
        if all(not case_aware.get(e, True) for e in w.support) and w.text[:1].islower() \
                and prev.text.endswith((".", "!", "?")):
            w.text = w.text[:1].upper() + w.text[1:]
