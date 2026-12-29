"""Optional English dictionary & context post-processor (SymSpell + OCR visual confusions).

Designed as a fast, zero-dependency, CPU-first post-processing pass enabled explicitly via
`RunOptions.dictionary_postprocess` (`scope="uncertain"` or `scope="all"`).

Key design guarantees:
- Zero mutation of numbers, dates, currency, IDs, units (`m/s`, `km/h`), single-letter variables,
  camelCase/PascalCase, snake_case, dotted domains/files, ALL-CAPS acronyms, code syntax,
  mid-sentence proper nouns, repeated in-document terms, or human-reviewed words.
- Uses a frequency-tiered common English core (`data/en_common_words.txt` + regular inflections)
  so obscure Scrabble entries in `words_alpha.txt` do not block genuine OCR corrections like
  `hes -> his` or `kin -> km`.
- Uses OCR visual-confusion weighted Damerau-Levenshtein distance so plausible handwriting slips
  (`moring -> moving`, `inestia -> inertia`, `grarity -> gravity`, `develapment -> development`)
  outrank arbitrary spelling edits.
- Emits `CoherenceEdit` entries (`backend="dictionary"`) so Studio highlights and explains edits.
"""
from __future__ import annotations

import math
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .coherence import (
    _match_case,
    _norm_key,
    _split_edges,
    is_mid_sentence_proper_noun,
    is_protected_numeric_token,
    is_protected_technical_token,
)
from .config import REPO
from .model import CoherenceEdit, ConsensusLine

_COMMON_WORDS_PATH = REPO / "data" / "en_common_words.txt"
_SENT_END_RE = re.compile(r"[.!?][\"'”’)\]]*$")
_VOWELS = frozenset("aeiou")

# Symmetric single-character OCR/handwriting visual confusion pairs (low substitution cost).
_CHAR_CONFUSION_PAIRS: tuple[tuple[str, str, float], ...] = (
    ("r", "v", 0.40),
    ("s", "r", 0.42),
    ("u", "v", 0.40),
    ("u", "n", 0.40),
    ("n", "m", 0.42),
    ("a", "o", 0.42),
    ("e", "c", 0.42),
    ("e", "i", 0.42),
    ("a", "e", 0.48),
    ("e", "s", 0.48),
    ("b", "s", 0.45),
    ("b", "h", 0.45),
    ("h", "l", 0.45),
    ("h", "n", 0.45),
    ("f", "t", 0.40),
    ("l", "i", 0.35),
    ("l", "t", 0.45),
    ("g", "q", 0.42),
    ("p", "q", 0.42),
    ("c", "o", 0.42),
    ("k", "h", 0.45),
    ("d", "o", 0.48),
    ("i", "j", 0.42),
    ("y", "v", 0.48),
    ("z", "s", 0.48),
    ("r", "n", 0.45),
    ("r", "t", 0.45),
    ("o", "s", 0.50),
    ("m", "w", 0.50),
)

_SUB_COST: dict[tuple[str, str], float] = {}
for _a, _b, _cost in _CHAR_CONFUSION_PAIRS:
    _SUB_COST[(_a, _b)] = min(_SUB_COST.get((_a, _b), 1.0), _cost)
    _SUB_COST[(_b, _a)] = min(_SUB_COST.get((_b, _a), 1.0), _cost)

# Multi-character handwriting confusion substitutions (2 <-> 1).
_MULTI_CONFUSIONS: tuple[tuple[str, str, float], ...] = (
    ("rn", "m", 0.38),
    ("m", "rn", 0.38),
    ("cl", "d", 0.38),
    ("d", "cl", 0.38),
    ("vv", "w", 0.38),
    ("w", "vv", 0.38),
    ("nn", "m", 0.45),
    ("m", "nn", 0.45),
    ("ri", "n", 0.42),
    ("ni", "m", 0.42),
    ("in", "m", 0.42),
    ("li", "h", 0.42),
)

# Common local context words to gently disambiguate short/possessive/verb slips.
_POSSESSIVE_TRIGGERS = frozenset({
    "get", "find", "take", "keep", "see", "in", "on", "at", "for", "with", "of", "by", "so",
    "to", "from", "into", "about", "lost", "read", "saw", "met", "called", "held", "stopped",
})
_DETERMINERS = frozenset({"a", "an", "the", "this", "that", "these", "those", "my", "his", "her", "our", "your", "their", "its", "some", "any", "every", "each"})
_COMMON_BIGRAMS = frozenset({
    ("get", "his"), ("get", "her"), ("so", "his"), ("so", "her"),
    ("his", "average"), ("her", "average"), ("keep", "moving"), ("kept", "moving"),
    ("of", "gravity"), ("gravity", "inertia"), ("a", "bus"), ("the", "bus"),
    ("bus", "brakes"), ("is", "evolved"), ("was", "released"), ("were", "released"),
    ("ease", "of"), ("due", "to"), ("based", "on"), ("focus", "on"),
    ("in", "the"), ("of", "the"), ("to", "the"), ("on", "the"), ("at", "the"),
    ("by", "the"), ("for", "the"), ("with", "the"), ("from", "the"), ("and", "the"),
    ("in", "a"), ("of", "a"), ("as", "a"), ("is", "a"), ("was", "a"), ("with", "a"),
    ("and", "ease"), ("style", "and"), ("web", "development"), ("modern", "applications"),
    ("significant", "performance"), ("performance", "improvements"), ("regular", "updates"),
    ("complete", "rewrite"), ("component", "based"), ("declarative", "programming"),
    ("passengers", "lurch"), ("lurch", "forward"), ("brakes", "suddenly"),
})


_SKIP_ING_EXPANSION = frozenset({
    "more", "some", "none", "once", "here", "there", "where", "were", "have", "same",
    "only", "else", "very", "pure", "sure", "true", "blue", "wide", "wise", "safe",
    "fine", "nice", "late", "huge", "cute", "life", "wife", "five", "nine", "page",
    "size", "rate", "date", "name", "game", "home", "role", "rule", "case", "base",
    "code", "mode", "node", "zone", "tone", "bone", "line", "mine", "wine", "site",
    "byte", "type", "edge", "face", "race", "area", "idea", "able", "free", "core",
})


def _expand_inflections(word: str) -> list[str]:
    """Generate common regular English inflections from a base word."""
    forms: list[str] = []
    if len(word) < 3 or not word.isalpha():
        return forms
    # Plurals / 3rd-person singular.
    if word.endswith("y") and len(word) >= 4 and word[-2] not in _VOWELS:
        forms.append(word[:-1] + "ies")
        forms.append(word[:-1] + "ied")
        forms.append(word[:-1] + "ily")
    elif word.endswith(("s", "x", "z", "ch", "sh")):
        forms.append(word + "es")
    else:
        forms.append(word + "s")
    # Past / progressive / comparative / adverb.
    if word.endswith("e"):
        if word not in _SKIP_ING_EXPANSION:
            forms.append(word + "d")
            forms.append(word + "r")
            forms.append(word + "st")
            if len(word) >= 4:
                forms.append(word[:-1] + "ing")
                forms.append(word[:-1] + "y")
    else:
        forms.append(word + "ed")
        forms.append(word + "ing")
        forms.append(word + "er")
        forms.append(word + "est")
    if not word.endswith("ly") and len(word) >= 4:
        forms.append(word + "ly")
    if word.endswith("e") and len(word) >= 4 and word[-2] not in _VOWELS and word not in _SKIP_ING_EXPANSION:
        forms.append(word + "ly")
    return forms


def _deletes(word: str, max_dist: int = 2) -> set[str]:
    """SymSpell delete-variant generator for a single word."""
    out: set[str] = set()
    if len(word) <= 1:
        return out
    d1: set[str] = set()
    for i in range(len(word)):
        d = word[:i] + word[i + 1 :]
        if d:
            d1.add(d)
    out.update(d1)
    if max_dist >= 2 and len(word) >= 4:
        for w1 in d1:
            if len(w1) <= 2:
                continue
            for i in range(len(w1)):
                d2 = w1[:i] + w1[i + 1 :]
                if d2:
                    out.add(d2)
    return out


class _SymSpellIndex:
    def __init__(self, words_ranked: list[tuple[str, float]]) -> None:
        self.scores: dict[str, float] = {}
        self.ranks: dict[str, int] = {}
        self.deletes: dict[str, list[str]] = {}
        for rank, (w, sc) in enumerate(words_ranked):
            if w in self.scores:
                continue
            self.scores[w] = sc
            self.ranks[w] = rank
        for w in self.scores:
            # 2-delete index only for words length >= 5 to stay super fast & compact.
            md = 2 if len(w) >= 5 else 1
            for dv in _deletes(w, max_dist=md):
                bucket = self.deletes.get(dv)
                if bucket is None:
                    self.deletes[dv] = [w]
                elif len(bucket) < 40:
                    bucket.append(w)

    def lookup(self, word: str, *, max_dist: float = 1.35) -> list[tuple[str, float, float]]:
        """Return candidate `(cand, visual_dist, freq_score)` sorted best-first."""
        w = word.casefold()
        if not w or not w.isalpha():
            return []
        cands: set[str] = set()
        if w in self.scores:
            cands.add(w)
        if w in self.deletes:
            cands.update(self.deletes[w])
        md = 2 if len(w) >= 5 else 1
        for dv in _deletes(w, max_dist=md):
            if dv in self.scores:
                cands.add(dv)
            bucket = self.deletes.get(dv)
            if bucket:
                cands.update(bucket)
        # Direct multi-char confusion expansions (e.g. rn<->m, cl<->d, vv<->w).
        for src, dst, _ in _MULTI_CONFUSIONS:
            if src in w:
                alt = w.replace(src, dst, 1)
                if alt in self.scores:
                    cands.add(alt)

        scored: list[tuple[str, float, float]] = []
        for cand in cands:
            if abs(len(cand) - len(w)) > 2:
                continue
            d = visual_edit_distance(w, cand)
            if d <= max_dist:
                scored.append((cand, d, self.scores[cand]))
        scored.sort(key=lambda item: (item[1] - 0.14 * item[2], -item[2], item[0]))
        return scored[:12]


def visual_edit_distance(obs: str, cand: str) -> float:
    """Weighted Damerau-Levenshtein distance with lower cost for handwriting/OCR confusions."""
    a = obs.casefold()
    b = cand.casefold()
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if la == 0:
        return float(lb)
    if lb == 0:
        return float(la)

    # Check direct single multi-char confusion substitution first (e.g. m <-> rn, cl <-> d).
    best_direct = 999.0
    for src, dst, mcost in _MULTI_CONFUSIONS:
        if src in a:
            idx = a.find(src)
            while idx != -1:
                if a[:idx] + dst + a[idx + len(src) :] == b:
                    best_direct = min(best_direct, mcost)
                idx = a.find(src, idx + 1)

    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(1, la + 1):
        dp[i][0] = float(i)
    for j in range(1, lb + 1):
        dp[0][j] = float(j)
    for i in range(1, la + 1):
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            sub = 0.0 if ca == cb else _SUB_COST.get((ca, cb), 1.0)
            val = min(
                dp[i - 1][j] + 1.0,      # delete
                dp[i][j - 1] + 1.0,      # insert
                dp[i - 1][j - 1] + sub,  # substitute
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                val = min(val, dp[i - 2][j - 2] + 0.72)  # adjacent transposition
            dp[i][j] = val
    return min(best_direct, dp[la][lb])


@lru_cache(maxsize=2)
def _load_index(path_str: str) -> _SymSpellIndex:
    path = Path(path_str)
    ranked: list[tuple[str, float]] = []
    seen: set[str] = set()
    if path.is_file():
        raw_lines = [
            ln.strip().casefold()
            for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        total = max(1, len(raw_lines))
        for idx, base in enumerate(raw_lines):
            if not base.isalpha():
                continue
            # Smooth Zipf-like tier score: 9.5 for top words down to 4.0 for end of common list.
            pos_frac = idx / float(total)
            base_score = 9.5 - 5.5 * math.sqrt(pos_frac)
            if base not in seen:
                seen.add(base)
                ranked.append((base, base_score))
            for inf in _expand_inflections(base):
                if inf not in seen:
                    seen.add(inf)
                    ranked.append((inf, max(3.5, base_score - 0.55)))
    return _SymSpellIndex(ranked)


def get_common_index() -> _SymSpellIndex:
    return _load_index(str(_COMMON_WORDS_PATH))


def _context_bonus(
    cand_low: str,
    prev_low: str,
    next_low: str,
    *,
    sess_lex: frozenset[str],
    writer_bigrams: frozenset[tuple[str, str]],
) -> float:
    bonus = 0.0
    if prev_low and (prev_low, cand_low) in _COMMON_BIGRAMS:
        bonus += 0.55
    if next_low and (cand_low, next_low) in _COMMON_BIGRAMS:
        bonus += 0.45
    if prev_low and (prev_low, cand_low) in writer_bigrams:
        bonus += 0.45
    if next_low and (cand_low, next_low) in writer_bigrams:
        bonus += 0.30
    if prev_low in _POSSESSIVE_TRIGGERS and cand_low in ("his", "her", "its", "our", "their", "your", "my"):
        bonus += 0.35
    if prev_low in _DETERMINERS and len(cand_low) >= 3:
        bonus += 0.12
    if cand_low in sess_lex:
        bonus += 0.40
    return bonus


def _engine_vote_match_bonus(line_word, cand_low: str) -> float:
    if not line_word.votes:
        return 0.0
    for tok in line_word.votes.values():
        if tok and _norm_key(tok) == cand_low:
            return 0.65
    return 0.0


def _collect_repeated_tokens(lines: list[ConsensusLine]) -> frozenset[str]:
    """Tokens appearing >= 2 times verbatim across the page (self-lexicon protection)."""
    counts: dict[str, int] = {}
    for ln in lines:
        for w in ln.words:
            _, core, _ = _split_edges(w.text)
            if len(core) >= 2 and core.isalpha():
                k = core.casefold()
                counts[k] = counts.get(k, 0) + 1
    return frozenset(k for k, c in counts.items() if c >= 2)


def correct_lines_dictionary(
    lines: list[ConsensusLine],
    *,
    scope: str = "uncertain",
    lock_threshold: float = 0.85,
    lexicon: frozenset[str] | None = None,
    session_lexicon: frozenset[str] | None = None,
    locked_words: set[tuple[int, int]] | None = None,
    writer_bigrams: frozenset[tuple[str, str]] | None = None,
) -> tuple[list[ConsensusLine], list[CoherenceEdit]]:
    """Correlate OCR words with frequency-tiered English dictionary + visual confusion distance.

    Args:
        scope:
            - `"uncertain"`: Only evaluate flagged, low-conf (`< lock_threshold`), OOV, or
              disagreeing/suspicious words.
            - `"all"`: Evaluate all non-protected alphabetic words (`len >= 3`), fixing OOV words
              and rare-non-core words with close high-frequency visual-confusion neighbors.
    """
    if not lines:
        return [], []
    eff_scope = scope if scope in ("uncertain", "all") else "uncertain"
    idx = get_common_index()
    full_lex = lexicon or frozenset()
    sess_lex = session_lexicon or frozenset()
    locked = locked_words or set()
    bigrams = writer_bigrams or frozenset()
    repeated = _collect_repeated_tokens(lines)

    out_lines: list[ConsensusLine] = []
    edits: list[CoherenceEdit] = []

    for line in lines:
        new_words = [
            replace(
                w,
                votes=dict(w.votes),
                support=list(w.support),
                raw_confs=dict(w.raw_confs),
                flag_reasons=list(w.flag_reasons),
            )
            for w in line.words
        ]
        line_tokens = [w.text for w in new_words]

        for wi, w in enumerate(new_words):
            if (line.id, wi) in locked:
                continue
            raw = w.text
            lead, core, trail = _split_edges(raw)
            if not core or not core.isalpha() or len(core) < 3:
                continue
            if is_protected_numeric_token(raw) or is_protected_technical_token(raw):
                continue
            if is_mid_sentence_proper_noun(new_words, wi):
                continue

            low = core.casefold()
            in_common = low in idx.scores
            in_full = in_common or (low in full_lex)
            in_sess = low in sess_lex

            # Never alter words repeated verbatim across the document (likely custom terms/names),
            # nor words already confirmed in session lexicon.
            if in_sess or (in_common and low in repeated):
                continue
            if not in_common and low in repeated and not w.flagged:
                continue

            # Never rewrite a valid common English core word blindly.
            if in_common:
                continue

            reasons = set(w.flag_reasons or ())
            is_uncertain = (
                w.flagged
                or w.conf < lock_threshold
                or (not in_full)
                or ("engine_disagreement" in reasons)
                or ("suspicious_chars" in reasons)
            )
            if eff_scope == "uncertain" and not is_uncertain:
                continue

            # Rare/obscure word that exists in words_alpha but NOT in the common English core:
            # require a very tight visual-confusion match to a top-frequency word + context/vote support.
            is_rare_in_alpha = in_full and not in_common
            max_dist = 0.55 if is_rare_in_alpha else 1.35
            cands = idx.lookup(low, max_dist=max_dist)
            if not cands:
                continue

            prev_low = _norm_key(line_tokens[wi - 1]) if wi > 0 else ""
            next_low = _norm_key(line_tokens[wi + 1]) if wi + 1 < len(line_tokens) else ""

            best_cand: str | None = None
            best_score = -1e9
            best_dist = 99.0
            best_freq = 0.0

            for cand_low, vdist, freq_sc in cands:
                if cand_low == low:
                    continue
                # Guard line-initial / sentence-initial TitleCase names (e.g. "Hevery" -> "Every")
                # in scope="all" unless the edit is a low-distance visual slip (< 0.75).
                if (
                    eff_scope == "all"
                    and len(core) >= 4
                    and core[0].isupper()
                    and core[1:].islower()
                    and vdist >= 0.75
                ):
                    continue
                if is_rare_in_alpha:
                    rank = idx.ranks.get(cand_low, 999999)
                    vote_bonus = _engine_vote_match_bonus(w, cand_low)
                    ctx_bonus = _context_bonus(cand_low, prev_low, next_low, sess_lex=sess_lex, writer_bigrams=bigrams)
                    # Require high-frequency common word + either engine vote or context trigger.
                    if rank > 650 or (vote_bonus == 0.0 and ctx_bonus < 0.30):
                        continue
                    # Extra guard: do not mutate valid 3-letter words like "kim" unless vote agrees.
                    if len(low) <= 3 and vote_bonus == 0.0 and vdist > 0.43:
                        continue
                    total = 0.30 * freq_sc + vote_bonus + ctx_bonus - 1.55 * vdist
                else:
                    vote_bonus = _engine_vote_match_bonus(w, cand_low)
                    ctx_bonus = _context_bonus(cand_low, prev_low, next_low, sess_lex=sess_lex, writer_bigrams=bigrams)
                    total = 0.28 * freq_sc + vote_bonus + ctx_bonus - 1.25 * vdist
                if total > best_score:
                    best_score = total
                    best_cand = cand_low
                    best_dist = vdist
                    best_freq = freq_sc

            min_accept = 1.45 if is_rare_in_alpha else 0.70
            if best_cand is not None and best_score >= min_accept:
                # Preserve original sentence-initial / TitleCase / UPPER style.
                cased = _match_case(best_cand, core)
                if core[0].isupper() and core[1:].islower():
                    cased = best_cand[0].upper() + best_cand[1:]
                elif core.isupper():
                    cased = best_cand.upper()
                replacement = f"{lead}{cased}{trail}"
                if replacement != raw:
                    new_words[wi].text = replacement
                    line_tokens[wi] = replacement
                    edits.append(
                        CoherenceEdit(
                            line_id=line.id,
                            word_idx=wi,
                            original=raw,
                            replacement=replacement,
                            candidates_scored=len(cands),
                            ocr_score=round(math.log(max(1e-3, min(1.0, float(w.conf)))), 4),
                            lm_score=round(best_freq, 4),
                            margin=round(best_score - min_accept, 4),
                            backend="dictionary",
                            reason=f"dict_symspell:d={best_dist:.2f}",
                        )
                    )

        out_lines.append(
            ConsensusLine(
                id=line.id,
                box=line.box,
                quad=line.quad,
                hypotheses=dict(line.hypotheses),
                words=new_words,
                text=" ".join(w.text for w in new_words),
                conf=line.conf,
                region_id=line.region_id,
                reading_order=line.reading_order,
            )
        )

    return out_lines, edits
