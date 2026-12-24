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

import math
import re
from collections import defaultdict
from collections.abc import Callable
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
_ORDINAL = re.compile(r"^\d+(?:st|nd|rd|th)$", re.I)
_BENIGN_ALNUM = re.compile(
    r"^(?:\d{4}s|\d+(?:st|nd|rd|th|px|mm|cm|km|kg|mg|gb|mb|kb|tb|hz|khz|mhz|ghz|am|pm|hr|hrs|min|sec|deg|ft|in|lb|lbs|oz|ml|d)|[vV]\d+(?:\.\d+)*|[A-Za-z]\d{1,2})$",
    re.I,
)
_REPEATED_PUNCT = re.compile(r"([,;:])\1+|(?<!\.)\.\.(?!\.)|\.{4,}")
_INTERNAL_PUNCT = re.compile(r"[A-Za-z][,;:!?][A-Za-z]")
_REASON_WEIGHTS = {
    "engine_disagreement": 0.20,
    "suspicious_chars": 0.25,
    "unilateral_insertion": 0.20,
    "oov": 0.12,
    "unlikely_boundary": 0.15,
    "low_confidence": 0.10,
}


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


def _known_word(k: str, lexicon: frozenset[str] | set[str], writer_lexicon: frozenset[str] | set[str]) -> bool:
    return k in writer_lexicon or in_lexicon(k, lexicon)


def _lexicon_factor(
    k: str,
    lexicon: frozenset[str] | set[str],
    lexicon_bonus: float,
    writer_lexicon: frozenset[str] | set[str] = frozenset(),
) -> float:
    """Scaled lexicon multiplier: full bonus for 4+ char words, gentler for 2-3 char strings.

    A word this writer is known to use counts the same as a dictionary word.
    """
    if not (lexicon or writer_lexicon) or lexicon_bonus == 1.0:
        return 1.0
    if " " in k:
        return min(_lexicon_factor(p, lexicon, lexicon_bonus, writer_lexicon) for p in k.split())
    if not _known_word(k, lexicon, writer_lexicon):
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
        tokens = [
            Token(stripped, t.conf, t.box) if t.text != stripped else t
            for t in raw_tokens
            if (stripped := t.text.strip())
        ]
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


def _strength(
    engine: str,
    tok: Token | None,
    weights: dict[str, float],
    engine_calibrators: dict[str, Callable[[float], float]] | None = None,
) -> float:
    raw = DEFAULT_CONF if tok is None or tok.conf is None else max(0.0, min(1.0, tok.conf))
    if engine_calibrators and engine in engine_calibrators:
        try:
            cal = float(engine_calibrators[engine](raw))
            conf = max(0.0, min(1.0, cal)) if math.isfinite(cal) else raw
        except Exception:
            conf = raw
    else:
        conf = raw
    return weights.get(engine, 1.0) * (ALPHA + (1 - ALPHA) * conf)


def _beam_corroborated_keys(
    hyps: dict[str, Hypothesis],
    *,
    delta: float,
    primary_engine: str = "crnn",
) -> frozenset[str]:
    """Collect normalized word keys appearing in alternative CTC beams within ``delta`` of top-1."""
    primary = hyps.get(primary_engine)
    if primary is None or not primary.alternatives or len(primary.alternatives) < 2:
        return frozenset()
    top_score = float(primary.alternatives[0][1])
    keys: set[str] = set()
    for alt_text, alt_score in primary.alternatives[1:]:
        if top_score - float(alt_score) <= delta:
            for tok in alt_text.split():
                k = key(tok)
                if k:
                    keys.add(k)
    return frozenset(keys)


def _build_annotated_word(
    surface: str,
    conf: float,
    votes: dict[str, str | None],
    active_votes: dict[str, str | None],
    raw_confs: dict[str, float | None],
    active_raw_confs: dict[str, float | None],
    support: list[str],
    box,
    lexicon: frozenset[str] | set[str],
    flag_below: float,
) -> Word:
    w = Word(text=surface, conf=conf, votes=votes, support=support, box=box, flagged=conf < flag_below)
    active_view = Word(text=surface, conf=conf, votes=active_votes, support=support, box=box, flagged=w.flagged)
    ann = annotate_word(active_view, lexicon, flag_below=flag_below, raw_confs=active_raw_confs)
    w.raw_confs = raw_confs
    w.agreement = ann["agreement"]
    w.calibrated_conf = ann["calibrated_conf"]
    w.flag_reasons = ann["flag_reasons"]
    w.risk_score = ann["risk_score"]
    return w


def vote(
    hyps: dict[str, Hypothesis],
    weights: dict[str, float],
    case_aware: dict[str, bool],
    lexicon: frozenset[str] | set[str] = frozenset(),
    lexicon_bonus: float = LEXICON_BONUS,
    flag_below: float = FLAG_BELOW,
    *,
    engine_calibrators: dict[str, Callable[[float], float]] | None = None,
    beam_corrob_bonus: float = 1.0,
    beam_corrob_delta: float = 0.5,
    writer_lexicon: frozenset[str] | set[str] = frozenset(),
) -> list[Word]:
    """Consensus words for one line.

    Lexicon assistance: when engines disagree on a word, a candidate that is a dictionary word
    (or a contraction of one) has its score multiplied by `lexicon_bonus` (scaled down for 2-3
    char strings, and skipped when digits or capitalized proper-noun candidates are competing).
    The bonus never applies against "no word here": it picks between spellings, it doesn't let
    an engine insert a word. Words in `writer_lexicon` get the same bonus, so a writer's own
    vocabulary is not overridden by the dictionary and never costs a dictionary word its bonus.
    """
    live = {e: h for e, h in hyps.items() if weights.get(e, 1.0) > 0}
    if not live:
        return []
    slots = build_network(live, weights)
    # Exclude engines that read nothing on this line from casting NULL_CONF votes everywhere.
    active = {e for s in slots for e, tok in s.tokens.items() if tok is not None and tok.text.strip()}
    corrob_keys = (
        _beam_corroborated_keys(live, delta=beam_corrob_delta)
        if beam_corrob_bonus > 1.0
        else frozenset()
    )
    known_words = bool(lexicon) or bool(writer_lexicon)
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
            scores[k] += _strength(engine, tok, weights, engine_calibrators=engine_calibrators)
            backers[k].append((engine, tok))
        if not scores:
            continue
        non_null = sum(scores.values())
        if null > non_null:
            continue  # most of the vote mass says there is no word here
        mid_sentence = bool(words) and not words[-1].text.rstrip("\"'”’)]").endswith((".", "!", "?"))
        has_digit = any(any(c.isdigit() for c in c_k) for c_k in scores)
        has_proper = any(
            not all(_known_word(p, lexicon, writer_lexicon) for p in c_k.split())
            and _is_proper_noun_candidate(backers[c_k], case_aware, mid_sentence, slot)
            for c_k in scores
        ) if known_words else False
        use_lexicon = (
            known_words
            and len(scores) > 1
            and lexicon_bonus != 1.0
            and not has_digit
            and not has_proper
        )
        boosted = {}
        for k, v in scores.items():
            mult = _lexicon_factor(k, lexicon, lexicon_bonus, writer_lexicon) if use_lexicon else 1.0
            if len(scores) > 1 and corrob_keys and k in corrob_keys:
                # Only boost competing candidates corroborated by alternative beams (never unilateral insertions).
                if "crnn" not in {e for e, _ in backers[k]}:
                    mult *= beam_corrob_bonus
            boosted[k] = v * mult
        best = max(boosted, key=lambda k: boosted[k])
        total = non_null + null
        conf = round(scores[best] / total if total else 0.0, 3)
        votes = {e: (t.text if t else None) for e, t in slot.tokens.items()}
        raw_confs = {
            e: (None if t is None or t.conf is None or not math.isfinite(float(t.conf)) else round(float(t.conf), 4))
            for e, t in slot.tokens.items()
        }
        active_votes = {e: votes[e] for e in active if e in votes}
        active_raw_confs = {e: raw_confs[e] for e in active if e in raw_confs}
        support = sorted(e for e, _ in backers[best])
        part_lists = [slot.parts.get(e, (t,)) for e, t in backers[best]]
        n_parts = len(part_lists[0])

        if n_parts > 1 and all(len(pl) == n_parts for pl in part_lists):
            for pi in range(n_parts):
                sub_backers = [(e, pl[pi]) for (e, _), pl in zip(backers[best], part_lists)]
                sub_slot = _Slot({e: t for e, t in sub_backers})
                surface = _surface(sub_backers, sub_slot, weights, case_aware)
                box = next((t.box for _, t in sorted(sub_backers, key=lambda b: -weights.get(b[0], 1.0)) if t.box), None)
                words.append(_build_annotated_word(
                    surface, conf, votes, active_votes, raw_confs, active_raw_confs,
                    support, box, lexicon, flag_below,
                ))
        else:
            surface = _surface(backers[best], slot, weights, case_aware)
            box = next((t.box for _, t in sorted(backers[best], key=lambda b: -weights.get(b[0], 1.0)) if t.box), None)
            words.append(_build_annotated_word(
                surface, conf, votes, active_votes, raw_confs, active_raw_confs,
                support, box, lexicon, flag_below,
            ))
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


# ---------------------------------------------------------------------------
# Uncertainty, flagging, and confidence calibration diagnostics (Sections 3–4)
# ---------------------------------------------------------------------------

def word_agreement(votes: dict[str, str | None], support: list[str]) -> float:
    """Fraction of engines in `votes` that agree with the winning word (0..1; 0.0 if empty).

    Distinguishes raw vote agreement from calibrated correctness probability.
    """
    if not votes:
        return 0.0
    agree = len(set(support) & votes.keys())
    return round(agree / len(votes), 4)


def _has_suspicious_chars(text: str) -> bool:
    if "\ufffd" in text:
        return True
    if _REPEATED_PUNCT.search(text):
        return True
    core = _EDGES.match(_norm_apo(text)).group(2)
    if not core:
        return False
    for part in core.split("-"):
        has_alpha = any(c.isalpha() for c in part)
        has_digit = any(c.isdigit() for c in part)
        if has_alpha and has_digit and not _ORDINAL.match(part) and not _BENIGN_ALNUM.match(part):
            return True
    return False


def _has_unlikely_boundary(text: str) -> bool:
    core = _EDGES.match(_norm_apo(text)).group(2)
    if not core:
        return False
    if len(core) >= 22 and "-" not in core:
        return True
    if _INTERNAL_PUNCT.search(core):
        return True
    if "''" in core or core.count("'") >= 3:
        return True
    return False


def flag_word_reasons(
    word: Word,
    lexicon: frozenset[str] | set[str],
    *,
    flag_below: float = FLAG_BELOW,
    raw_confs: dict[str, float | None] | None = None,
    agreement: float | None = None,
) -> list[str]:
    """Return a sorted, deterministic list of review/uncertainty reason codes for `word`."""
    del raw_confs  # reserved for future per-engine calibration thresholds
    reasons: set[str] = set()
    if word.conf < flag_below:
        reasons.add("low_confidence")
    non_null_keys = {key(v) for v in word.votes.values() if v is not None and v.strip()}
    if len(non_null_keys) >= 2 or (agreement is not None and agreement < 0.7):
        reasons.add("engine_disagreement")
    k = key(word.text)
    core_word = _EDGES.match(_norm_apo(word.text)).group(2)
    looks_proper_noun = len(core_word) >= 2 and core_word[:1].isupper() and core_word[1:].islower()
    if lexicon and len(k) >= 3 and k.isalpha() and not looks_proper_noun and not in_lexicon(k, lexicon):
        reasons.add("oov")
    if _has_suspicious_chars(word.text):
        reasons.add("suspicious_chars")
    if len(word.support) == 1 and any(v is None for v in word.votes.values()):
        reasons.add("unilateral_insertion")
    if _has_unlikely_boundary(word.text):
        reasons.add("unlikely_boundary")
    return sorted(reasons)


def word_risk_score(word: Word, reasons: list[str], *, doc_importance: float = 1.0) -> float:
    """0..1 risk-aware review prioritization score combining confidence, reasons, and importance."""
    raw = float(word.conf)
    if not math.isfinite(raw):
        raise ValueError(f"word.conf must be finite, got {word.conf!r}")
    imp = float(doc_importance)
    if not math.isfinite(imp):
        raise ValueError(f"doc_importance must be finite, got {doc_importance!r}")
    conf = max(0.0, min(1.0, raw))
    base = 0.5 * (1.0 - conf)
    penalty = sum(_REASON_WEIGHTS.get(r, 0.05) for r in set(reasons))
    importance = max(0.0, imp)
    return round(max(0.0, min(1.0, (base + penalty) * importance)), 4)


def calibrate_confidence(raw_conf: float, temperature: float = 1.0, bias: float = 0.0) -> float:
    """Platt / temperature logit scaling mapping raw confidence to calibrated probability."""
    raw = float(raw_conf)
    t = float(temperature)
    b = float(bias)
    if not math.isfinite(raw):
        raise ValueError(f"raw_conf must be finite, got {raw_conf!r}")
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if not math.isfinite(b):
        raise ValueError(f"bias must be finite, got {bias!r}")
    p = max(1e-6, min(1.0 - 1e-6, raw))
    logit = math.log(p / (1.0 - p))
    scaled = (logit + b) / t
    if scaled >= 0.0:
        z = math.exp(-scaled)
        out = 1.0 / (1.0 + z)
    else:
        z = math.exp(scaled)
        out = z / (1.0 + z)
    return round(out, 4)


def fit_temperature(confs: list[float], correct: list[bool]) -> float:
    """Fit temperature `t` in [0.2, 5.0] minimizing binary log-loss (NLL) on a validation set."""
    if len(confs) != len(correct):
        raise ValueError("confs and correct must have the same length")
    for c in confs:
        if not math.isfinite(float(c)):
            raise ValueError(f"confs entries must be finite, got {c!r}")
    if not confs or all(correct) or not any(correct):
        return 1.0
    logits = [
        math.log(p / (1.0 - p))
        for p in (max(1e-6, min(1.0 - 1e-6, float(c))) for c in confs)
    ]
    ys = [1.0 if ok else 0.0 for ok in correct]

    def nll(t: float) -> float:
        total = 0.0
        for lg, y in zip(logits, ys):
            s = lg / t
            total += max(s, 0.0) - s * y + math.log1p(math.exp(-abs(s)))
        return total / len(ys)

    lo, hi = 0.2, 5.0
    step = 0.05
    best_t = 1.0
    best_loss = nll(best_t)
    grid_t = lo
    while grid_t <= hi + 1e-9:
        loss = nll(grid_t)
        if loss < best_loss:
            best_loss = loss
            best_t = grid_t
        grid_t += step
    for _ in range(3):
        span = step
        step = span / 5.0
        start = max(lo, best_t - span)
        end = min(hi, best_t + span)
        cand = start
        while cand <= end + 1e-9:
            loss = nll(cand)
            if loss < best_loss:
                best_loss = loss
                best_t = cand
            cand += step
    return round(max(lo, min(hi, best_t)), 4)


def annotate_word(
    word: Word,
    lexicon: frozenset[str] | set[str],
    *,
    flag_below: float = FLAG_BELOW,
    raw_confs: dict[str, float | None] | None = None,
    temperature: float = 1.0,
    bias: float = 0.0,
    doc_importance: float = 1.0,
) -> dict:
    """Compute diagnostics dict for a `Word` without mutating it (for Step 3 integration)."""
    agreement = word_agreement(word.votes, word.support)
    reasons = flag_word_reasons(
        word,
        lexicon,
        flag_below=flag_below,
        raw_confs=raw_confs,
        agreement=agreement,
    )
    cal_conf = calibrate_confidence(word.conf, temperature=temperature, bias=bias)
    risk = word_risk_score(word, reasons, doc_importance=doc_importance)
    return {
        "raw_confs": dict(raw_confs) if raw_confs is not None else {},
        "agreement": agreement,
        "calibrated_conf": cal_conf,
        "flag_reasons": reasons,
        "risk_score": risk,
    }


# ---------------------------------------------------------------------------
# Opt-in experimental ensemble methods (for controlled ablations)
# ---------------------------------------------------------------------------

def adaptive_weights(
    base_weights: dict[str, float],
    quality_report: object | None = None,
) -> dict[str, float]:
    """Conservatively adjust engine weights based on image quality flags/metrics."""
    out = {k: max(0.0, float(v)) for k, v in base_weights.items()}
    if quality_report is None:
        return out

    degradations = 0
    for attr in ("is_blurry", "blurry", "is_noisy", "noisy", "low_contrast", "uneven_illumination"):
        if bool(getattr(quality_report, attr, False)):
            degradations += 1

    if degradations == 0:
        kw_groups = (
            ("blur",),
            ("noise", "noisy"),
            ("uneven", "illumination", "shadow"),
            ("contrast",),
        )
        for list_attr in ("warnings", "issues"):
            items = getattr(quality_report, list_attr, None)
            if items and isinstance(items, (list, tuple, set, frozenset)):
                joined = " ".join(str(x).lower() for x in items)
                for group in kw_groups:
                    if any(kw in joined for kw in group):
                        degradations += 1

    if degradations <= 0:
        return out

    if out.get("crnn", 0.0) > 0.0:
        boost = min(0.12, 0.04 * degradations)
        paddle_w = out.get("paddle", 0.0)
        cap = paddle_w if paddle_w > 0.0 else out["crnn"] + boost
        out["crnn"] = round(min(max(out["crnn"], cap), out["crnn"] + boost), 4)
    damp = 0.85 ** min(degradations, 3)
    for weaker in ("tesseract", "easyocr"):
        if out.get(weaker, 0.0) > 0.0:
            out[weaker] = round(max(0.0, out[weaker] * damp), 4)
    return out


def correlate_discount(
    weights: dict[str, float],
    hyps: dict[str, Hypothesis],
) -> dict[str, float]:
    """Discount engines whose normalized line text is > 0.95 similar to a higher-weighted engine."""
    out = {k: max(0.0, float(v)) for k, v in weights.items()}
    active = sorted(
        (e for e in hyps if out.get(e, 0.0) > 0.0),
        key=lambda e: (-out.get(e, 0.0), e),
    )
    kept_norms: list[str] = []
    for e in active:
        norm_text = " ".join(key(w) for w in hyps[e].text.split())
        if not norm_text:
            continue
        if any(Levenshtein.normalized_similarity(norm_text, kn) > 0.95 for kn in kept_norms):
            out[e] = round(out[e] * 0.5, 4)
        else:
            kept_norms.append(norm_text)
    return out


def _align_chars(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Global Needleman-Wunsch character alignment; None marks a gap."""
    gap = -0.5
    n, m = len(ref), len(hyp)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = i * gap
    for j in range(1, m + 1):
        score[0][j] = j * gap
    ref_cf = [c.casefold() for c in ref]
    hyp_cf = [c.casefold() for c in hyp]
    for i in range(1, n + 1):
        rc = ref_cf[i - 1]
        row_prev = score[i - 1]
        row = score[i]
        for j in range(1, m + 1):
            hc = hyp_cf[j - 1]
            if rc == hc:
                sub = 1.0
            elif rc.isspace() and hc.isspace():
                sub = 0.0
            else:
                sub = -0.8
            diag = row_prev[j - 1] + sub
            up = row_prev[j] + gap
            left = row[j - 1] + gap
            row[j] = max(diag, up, left)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            rc, hc = ref_cf[i - 1], hyp_cf[j - 1]
            sub = 1.0 if rc == hc else (0.0 if rc.isspace() and hc.isspace() else -0.8)
            if abs(score[i][j] - (score[i - 1][j - 1] + sub)) < 1e-9:
                pairs.append((i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if j > 0 and abs(score[i][j] - (score[i][j - 1] + gap)) < 1e-9:
            pairs.append((None, j - 1))
            j -= 1
        else:
            pairs.append((i - 1, None))
            i -= 1
    pairs.reverse()
    return pairs


def vote_char_consensus(
    hyps: dict[str, Hypothesis],
    weights: dict[str, float],
    case_aware: dict[str, bool],
    lexicon: frozenset[str] | set[str] = frozenset(),
) -> str:
    """Character-level progressive Needleman-Wunsch alignment and weighted majority vote."""
    del lexicon  # kept in signature for ablation parity with vote()
    live = {
        e: _norm_apo(h.text).strip()
        for e, h in hyps.items()
        if weights.get(e, 1.0) > 0.0 and _norm_apo(h.text).strip()
    }
    if not live:
        return ""
    order = sorted(live, key=lambda e: (-weights.get(e, 1.0), e))
    slots: list[dict[str, str | None]] = []
    seen: list[str] = []
    for engine in order:
        chars = list(live[engine])
        if not slots:
            slots = [{engine: ch} for ch in chars]
        else:
            reps = [
                max(
                    ((weights.get(e, 1.0), ch) for e, ch in s.items() if ch is not None),
                    key=lambda x: x[0],
                )[1]
                for s in slots
            ]
            pairs = _align_chars(reps, chars)
            merged: list[dict[str, str | None]] = []
            for si, ti in pairs:
                if si is not None:
                    slot = slots[si]
                    slot[engine] = chars[ti] if ti is not None else None
                    merged.append(slot)
                else:
                    merged.append({**{e: None for e in seen}, engine: chars[ti]})
            slots = merged
        seen.append(engine)

    eng_conf = {
        e: (DEFAULT_CONF if hyps[e].conf is None else max(0.0, min(1.0, float(hyps[e].conf))))
        for e in order
    }
    out_chars: list[str] = []
    for slot in slots:
        scores: dict[str, float] = defaultdict(float)
        backers: dict[str, list[tuple[str, str]]] = defaultdict(list)
        null = 0.0
        for e in order:
            ch = slot.get(e)
            w = weights.get(e, 1.0)
            if ch is None:
                null += w * NULL_CONF
            else:
                ck = ch.casefold()
                scores[ck] += w * (ALPHA + (1.0 - ALPHA) * eng_conf[e])
                backers[ck].append((e, ch))
        if not scores or null > sum(scores.values()):
            continue
        best_k = max(scores, key=lambda k: (scores[k], k))
        aware_backers = [
            (weights.get(e, 1.0), ch) for e, ch in backers[best_k] if case_aware.get(e, True)
        ]
        if aware_backers:
            out_chars.append(max(aware_backers, key=lambda x: x[0])[1])
        else:
            aware_others = [
                (weights.get(e, 1.0), slot[e])
                for e in order
                if slot.get(e) is not None and case_aware.get(e, True)
            ]
            if aware_others and best_k.isalpha():
                pat = max(aware_others, key=lambda x: x[0])[1]
                out_chars.append(best_k.upper() if pat.isupper() else best_k)
            else:
                out_chars.append(best_k)
    return re.sub(r"\s+", " ", "".join(out_chars)).strip()
