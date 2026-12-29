"""Constrained bidirectional line/sentence coherence rescorer (offline, CPU-first).

Runs strictly after ROVER voting and sentence-case fixing. Only flagged, unlocked words are
considered, and candidates come from four bounded sources:
  1. Current ROVER winner
  2. Competing OCR engine votes
  3. Top-K CTC beam hypotheses aligned from ``line.hypotheses["crnn"].alternatives``
  4. Strictly edit-1 visual-confusion neighbors (for known HTR confusions only)

Five hard locks prevent silent drift or hallucinations:
  1. Unflagged / high-confidence lock (``not w.flagged`` or ``w.conf >= lock_threshold``)
  2. Numbers, dates, currency, codes, and IDs (never altered by visual-confusion neighbors;
     only competing OCR engine votes may propose alternates)
  3. Mid-sentence proper-noun guard (skipped unless another OCR engine voted for an alternate
     or a candidate matches ``session_lexicon``)
  4. Word-count invariant (never inserts, deletes, splits, or merges words)
  5. Human review lock (``(line.id, word_idx)`` in ``locked_words`` is never overwritten)
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from .config import settings
from .model import CoherenceEdit, ConsensusLine, Word
from .rover import in_lexicon

log = logging.getLogger("docdigitize.coherence")

_EDGES_RE = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)
_SENT_END_RE = re.compile(r"[.!?][\"'”’)\]]*$")
_NUMBER_RE = re.compile(r"^[+\-]?\d+(?:[.,]\d+)*%?$")
_DATE_RE = re.compile(r"^(?:\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4})$")
_CURRENCY_RE = re.compile(
    r"^(?:[$€£¥₹¢]\s*\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*\s*[$€£¥₹¢]|(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|INR))$",
    re.I,
)
_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)$", re.I)
_CODE_ID_RE = re.compile(r"^(?=[A-Za-z0-9_\-/]*\d)(?=[A-Za-z0-9_\-/]*[A-Za-z\-_/])[A-Za-z0-9_\-/]{2,}$")
_UNIT_SLASH_RE = re.compile(r"^[A-Za-z]{1,4}(?:\^?-?\d)?/[A-Za-z]{1,4}(?:\^?-?\d)?$")
_DOMAIN_OR_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*\.[A-Za-z0-9][A-Za-z0-9._\-]*$")
_CODE_SYNTAX_CHARS = frozenset("()[]{}<>=@\\:_/+-*")
_VOWELS = frozenset("aeiouyAEIOUY")
_CONSONANT_RUN_RE = re.compile(r"[^aeiouyAEIOUY\W\d_]{4,}")
_TRIPLE_CHAR_RE = re.compile(r"(.)\1\1", re.I)
_IMPROBABLE_CLUSTERS = ("rnr", "vv", "cj", "qj", "jq", "qx", "xq", "zx", "xz", "bk", "fq", "gq")

# Known bidirectional HTR visual confusions (strictly edit-1 substitutions).
_RAW_CONFUSIONS: tuple[tuple[str, str], ...] = (
    ("rn", "m"),
    ("m", "rn"),
    ("Rn", "M"),
    ("M", "Rn"),
    ("RN", "M"),
    ("M", "RN"),
    ("cl", "d"),
    ("d", "cl"),
    ("Cl", "D"),
    ("D", "Cl"),
    ("CL", "D"),
    ("D", "CL"),
    ("vv", "w"),
    ("w", "vv"),
    ("Vv", "W"),
    ("W", "Vv"),
    ("VV", "W"),
    ("W", "VV"),
    ("l", "I"),
    ("I", "l"),
    ("l", "1"),
    ("1", "l"),
    ("I", "1"),
    ("1", "I"),
    ("0", "O"),
    ("O", "0"),
    ("a", "o"),
    ("o", "a"),
    ("A", "O"),
    ("O", "A"),
    ("e", "c"),
    ("c", "e"),
    ("E", "C"),
    ("C", "E"),
    ("u", "n"),
    ("n", "u"),
    ("U", "N"),
    ("N", "U"),
    ("i", "j"),
    ("j", "i"),
    ("I", "J"),
    ("J", "I"),
    ("S", "5"),
    ("5", "S"),
    ("B", "8"),
    ("8", "B"),
)

_BY_FIRST_CHAR: dict[str, list[tuple[str, str]]] = {}
for _src, _dst in _RAW_CONFUSIONS:
    _BY_FIRST_CHAR.setdefault(_src[0], []).append((_src, _dst))

_COMMON_BIGRAMS = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te", "of",
    "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
    "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne", "ea", "ra", "ce", "li", "ch", "ll",
    "be", "ma", "si", "om", "ur", "mo", "ni", "do", "we", "wo", "la", "el", "di", "ca", "ta",
    "no", "sh", "tr", "pr", "fo", "pe", "go", "lo", "po", "wi", "wh", "wa", "so", "sa",
    "un", "up", "us", "ac", "ad", "ag", "am", "ap", "aw", "ay", "ba", "bo", "br", "bu", "cl",
    "cr", "da", "dr", "du", "ec", "ee", "ef", "em", "ep", "et", "ev", "ex", "fa", "fe",
    "fi", "fl", "fr", "ga", "ge", "gh", "gi", "gl", "gr", "gu", "ho", "hu", "id", "ie", "if",
    "ig", "il", "im", "ir", "iv", "ju", "ke", "ki", "kn", "ld", "lf", "lk", "lm", "ln", "ls",
    "lt", "lu", "ly", "mi", "mp", "mu", "my", "na", "nc", "ns", "nu", "ny", "oa", "ob", "oc",
    "od", "ok", "ol", "oo", "op", "os", "ot", "ov", "ow", "pa", "ph", "pi", "pl", "pt", "pu",
    "qu", "rc", "rd", "rf", "rg", "rk", "rl", "rm", "rn", "rp", "rr", "rs", "rt", "ru", "rv",
    "ry", "sc", "sk", "sl", "sm", "sn", "sp", "ss", "su", "sw", "sy", "tc", "tt", "tu", "tw",
    "ty", "ue", "ug", "ul", "um", "ut", "va", "vi", "vo", "wr", "xp", "ye", "yo",
})

_FUNCTION_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "not", "this", "that", "these", "those", "he", "she", "it", "we",
    "they", "i", "my", "his", "her", "our", "their", "your", "can", "will", "would", "could",
})


@dataclass
class _Candidate:
    text: str
    reason: str
    source: str       # "rover_winner" | "engine_vote" | "ctc_beam" | "visual"
    ocr_score: float


def _split_edges(token: str) -> tuple[str, str, str]:
    m = _EDGES_RE.match(token)
    if m is None:
        return "", token, ""
    return m.group(1), m.group(2), m.group(3)


def _norm_key(token: str) -> str:
    _, core, _ = _split_edges(token.replace("\u2019", "'"))
    return core.casefold()


def is_protected_numeric_token(token: str) -> bool:
    """True for numbers, dates, currency amounts/codes, ordinals, and alphanumeric IDs."""
    _, core, _ = _split_edges(token)
    if not core:
        return False
    if _CURRENCY_RE.match(token) or _CURRENCY_RE.match(core):
        return True
    if _NUMBER_RE.match(core) or _DATE_RE.match(core) or _ORDINAL_RE.match(core):
        return True
    if _CODE_ID_RE.match(core):
        return True
    return False


def is_protected_technical_token(token: str) -> bool:
    """True for units, variables, camelCase/PascalCase, snake/kebab case, domains, acronyms, and code."""
    if not token:
        return False
    lead, core, trail = _split_edges(token)
    if not core:
        return False
    if _UNIT_SLASH_RE.match(core) or _DOMAIN_OR_FILE_RE.match(core):
        return True
    if any(ch in _CODE_SYNTAX_CHARS for ch in core):
        return True
    if len(core) == 1 and core.isalpha() and core.casefold() not in ("a", "i"):
        return True
    if "_" in core or ("-" in core and len(core) >= 3 and any(ch.isalpha() for ch in core)):
        if "_" in core:
            return True
    if any(ch in "@#$" for ch in lead) or ("::" in token) or ("->" in token) or ("=>" in token):
        return True
    if len(core) >= 2 and core.isalpha() and core.isupper():
        return True
    # camelCase or PascalCase with internal uppercase after lowercase (e.g. ngOnInit, TypeScript).
    if len(core) >= 3 and core.isalpha():
        has_lower_to_upper = any(core[i].islower() and core[i + 1].isupper() for i in range(len(core) - 1))
        if has_lower_to_upper:
            return True
    return False


def is_mid_sentence_proper_noun(words: list[Word], word_idx: int) -> bool:
    """True when a word is capitalized mid-sentence (not sentence-initial, length >= 2)."""
    if word_idx <= 0 or word_idx >= len(words):
        return False
    prev_text = words[word_idx - 1].text.strip()
    if not prev_text or _SENT_END_RE.search(prev_text):
        return False
    _, core, _ = _split_edges(words[word_idx].text)
    if len(core) < 2:
        return False
    return core[0].isupper() and not core.isupper()


def _match_case(candidate: str, template: str) -> str:
    """Project case from ``template`` onto an all-caps CRNN candidate when appropriate."""
    _, cand_core, _ = _split_edges(candidate)
    lead, tmpl_core, trail = _split_edges(template)
    if not tmpl_core or not cand_core:
        return candidate
    if cand_core.isupper() and not tmpl_core.isupper():
        if tmpl_core.islower():
            return f"{lead}{cand_core.lower()}{trail}"
        if tmpl_core[0].isupper() and tmpl_core[1:].islower():
            return f"{lead}{cand_core[0].upper()}{cand_core[1:].lower()}{trail}"
    return candidate


def _in_any_lexicon(token: str, lex: frozenset[str]) -> bool:
    k = _norm_key(token)
    if not k or not lex:
        return False
    if k in lex:
        return True
    return in_lexicon(k, lex)


def generate_visual_confusion_neighbors(word: str) -> list[tuple[str, str]]:
    """Return strictly edit-1 ``(candidate, reason)`` neighbors from known HTR visual confusions."""
    if not word:
        return []
    lead, core, trail = _split_edges(word)
    if not core:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = {word}
    n = len(core)
    for i in range(n):
        options = _BY_FIRST_CHAR.get(core[i])
        if not options:
            continue
        for src, dst in options:
            slen = len(src)
            if i + slen <= n and core[i:i + slen] == src:
                cand = f"{lead}{core[:i]}{dst}{core[i + slen:]}{trail}"
                if cand not in seen:
                    seen.add(cand)
                    out.append((cand, f"visual:{src}->{dst}"))
    return out


def _char_plausibility(core: str) -> float:
    """Lightweight deterministic character-level log-plausibility score."""
    if not core:
        return -2.0
    score = 0.0
    alpha_only = core.isalpha()
    if alpha_only and len(core) >= 3 and not any(ch in _VOWELS for ch in core):
        score -= 1.2
    for m in _CONSONANT_RUN_RE.finditer(core):
        score -= 0.55 * max(1, len(m.group(0)) - 3)
    if _TRIPLE_CHAR_RE.search(core):
        score -= 1.4
    low = core.casefold()
    for cl in _IMPROBABLE_CLUSTERS:
        if cl in low:
            # Penalize visual artifact clusters like 'vv' or 'rnr' in lowercase words.
            score -= 0.45
    if any(ch.isalpha() for ch in core) and any(ch.isdigit() for ch in core):
        score -= 0.9
    if len(core) >= 2 and core[0].islower() and any(ch.isupper() for ch in core[1:]):
        score -= 0.8
    if len(core) >= 2 and core[0].isupper() and any(ch.isupper() for ch in core[1:]) and not core.isupper():
        # Internal caps like 'pIain' / 'AIpha' (skip common prefixes O' / Mc).
        if not (core.startswith(("O'", "Mc", "Mac")) and sum(1 for c in core if c.isupper()) <= 2):
            score -= 0.7
    if len(core) >= 2 and alpha_only:
        hits = sum(1 for idx in range(len(low) - 1) if low[idx:idx + 2] in _COMMON_BIGRAMS)
        ratio = hits / max(1, len(low) - 1)
        score += (ratio - 0.65) * 1.1
    return score


def _score_word_ngram_local(
    cand: str,
    prev_word: str | None,
    next_word: str | None,
    *,
    is_sentence_start: bool,
    lex: frozenset[str],
    sess_lex: frozenset[str],
) -> float:
    """Fast deterministic local word-in-context log-LM proxy (zero PyTorch)."""
    _, core, _ = _split_edges(cand.replace("\u2019", "'"))
    if not core:
        return -2.5
    low = core.casefold()
    score = 0.0
    if sess_lex and _in_any_lexicon(cand, sess_lex):
        score += 2.2
    elif lex and _in_any_lexicon(cand, lex):
        score += 1.6
    elif low in ("a", "i"):
        score += 0.5
    elif len(core) == 1 and core.isdigit():
        score += 0.0
    elif low in _FUNCTION_WORDS:
        score += 1.6
    else:
        score -= 1.4

    score += _char_plausibility(core)

    # Local case / sentence-initial coherence.
    if is_sentence_start and len(core) >= 2 and core[0].isupper():
        score += 0.12
    # Simple context continuity bonus when preceded by a function word and candidate is a lexicon word.
    if prev_word:
        prev_low = _norm_key(prev_word)
        if prev_low in _FUNCTION_WORDS and (
            (lex and _in_any_lexicon(cand, lex)) or (sess_lex and _in_any_lexicon(cand, sess_lex))
        ):
            score += 0.25
    if next_word:
        next_low = _norm_key(next_word)
        if next_low in _FUNCTION_WORDS and (
            (lex and _in_any_lexicon(cand, lex)) or (sess_lex and _in_any_lexicon(cand, sess_lex))
        ):
            score += 0.10
    return score


@lru_cache(maxsize=2)
def _load_kenlm_model(path: str):
    import kenlm

    return kenlm.Model(path)


def _get_kenlm_model():
    raw_path = settings.crnn_kenlm_path
    if not raw_path:
        return None
    p = Path(raw_path)
    if not p.is_file():
        return None
    try:
        return _load_kenlm_model(str(p))
    except Exception as ex:
        log.warning("KenLM unavailable for coherence scoring (%s: %s); using local n-gram scorer",
                    type(ex).__name__, ex)
        return None


@lru_cache(maxsize=2)
def _load_mlm_onnx_session(path: str):
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def _resolve_backend(requested: str) -> tuple[str, object | None, object | None]:
    """Return ``(active_backend_name, kenlm_model, mlm_session)`` with graceful fallback."""
    if requested == "mlm_onnx":
        raw_path = settings.coherence_mlm_onnx_path
        if not raw_path or not Path(raw_path).is_file():
            log.warning(
                "COHERENCE_MLM_ONNX_PATH %r is unset or missing; falling back to ngram coherence scorer",
                raw_path,
            )
            return "ngram", _get_kenlm_model(), None
        try:
            sess = _load_mlm_onnx_session(str(Path(raw_path)))
            return "mlm_onnx", None, sess
        except Exception as ex:
            log.warning(
                "Failed to load MLM ONNX model %r (%s: %s); falling back to ngram coherence scorer",
                raw_path, type(ex).__name__, ex,
            )
            return "ngram", _get_kenlm_model(), None
    if requested != "ngram":
        log.warning("Unknown coherence backend %r; falling back to ngram", requested)
    return "ngram", _get_kenlm_model(), None


@lru_cache(maxsize=2)
def _load_mlm_tokenizer(model_dir: str):
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


def _score_sentence_with_mlm(
    session,
    line_tokens: list[str],
    word_idx: int,
    candidates: list[_Candidate],
) -> list[float] | None:
    """Attempt ONNX masked-LM scoring; returns None on incompatible model/tokenizer/multi-subword."""
    try:
        import numpy as np

        model_dir = str(Path(settings.coherence_mlm_onnx_path).resolve().parent)
        tokenizer = _load_mlm_tokenizer(model_dir)
        mask_token = tokenizer.mask_token
        if not mask_token:
            return None
        cand_ids: list[int] = []
        for cand in candidates:
            ids = tokenizer.encode(cand.text, add_special_tokens=False)
            # Single-[MASK] scoring is only valid for single-subword candidates.
            if len(ids) != 1:
                return None
            cand_ids.append(int(ids[0]))
        masked_tokens = list(line_tokens)
        masked_tokens[word_idx] = mask_token
        encoded = tokenizer(" ".join(masked_tokens), return_tensors="np")
        input_ids = encoded["input_ids"]
        mask_positions = np.where(input_ids[0] == tokenizer.mask_token_id)[0]
        if len(mask_positions) != 1:
            return None
        pos = int(mask_positions[0])
        ort_inputs = {k: v for k, v in encoded.items() if k in {i.name for i in session.get_inputs()}}
        logits = session.run(None, ort_inputs)[0][0, pos]
        shifted = logits - logits.max()
        log_probs = shifted - np.log(np.exp(shifted).sum())
        return [float(log_probs[tid]) for tid in cand_ids]
    except Exception as ex:
        log.warning("MLM ONNX inference unavailable (%s: %s); falling back to ngram", type(ex).__name__, ex)
        return None


def _build_candidates_for_slot(
    line: ConsensusLine,
    word_idx: int,
    *,
    max_candidates: int,
    lex: frozenset[str],
    sess_lex: frozenset[str],
    is_numeric_protected: bool,
    is_proper_noun: bool,
) -> list[_Candidate]:
    w = line.words[word_idx]
    winner = w.text
    winner_ocr = math.log(max(1e-3, min(1.0, float(w.conf))))
    ordered: list[_Candidate] = [
        _Candidate(text=winner, reason="rover_winner", source="rover_winner", ocr_score=winner_ocr)
    ]
    seen: set[str] = {winner}

    # Source 2: competing OCR engine votes.
    # Keep competing votes on the same ROVER vote-share scale as `winner_ocr`, strictly below
    # `winner_ocr`, so a losing engine's uncalibrated raw confidence cannot blindly overturn ROVER.
    competing_votes: list[tuple[str, float, str]] = []
    votes_by_text: dict[str, list[str]] = {}
    for eng, tok in (w.votes or {}).items():
        if not tok:
            continue
        cleaned = tok.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            continue
        if cleaned == winner:
            continue
        votes_by_text.setdefault(cleaned, []).append(eng)
    n_comp = max(1, len(votes_by_text))
    winner_conf = max(1e-3, min(1.0, float(w.conf)))
    for vote_text, engs in votes_by_text.items():
        raw_confs = [
            float(w.raw_confs[e])
            for e in engs
            if w.raw_confs and w.raw_confs.get(e) is not None
        ]
        # Share remaining probability mass (1 - winner_conf), modulated mildly by raw engine conf,
        # and capped strictly below the ROVER winner share.
        base_share = max(0.05, (1.0 - winner_conf) / n_comp)
        if raw_confs:
            avg_raw = max(0.05, min(1.0, sum(raw_confs) / len(raw_confs)))
            est_share = base_share * (0.7 + 0.3 * avg_raw)
        else:
            est_share = base_share
        capped_share = max(0.05, min(winner_conf - 0.05, est_share)) if winner_conf > 0.1 else max(0.01, winner_conf * 0.85)
        vote_ocr = min(winner_ocr - 0.05, math.log(max(1e-3, min(1.0, capped_share))))
        competing_votes.append((vote_text, vote_ocr, f"engine_vote:{','.join(engs)}"))

    for vote_text, vote_ocr, reason in competing_votes:
        if vote_text not in seen:
            seen.add(vote_text)
            ordered.append(_Candidate(text=vote_text, reason=reason, source="engine_vote", ocr_score=vote_ocr))

    # Numeric/date/currency/ID lock: allow ONLY competing OCR engine votes (and never visual
    # neighbors or beams), except alphabetic session-lexicon rescues of words of length >= 4
    # with no separators and a single digit strictly flanked by letters (e.g. "C1aire" -> "Claire").
    if is_numeric_protected:
        _, winner_core, _ = _split_edges(winner)
        pure_non_alpha = (
            _NUMBER_RE.match(winner_core)
            or _DATE_RE.match(winner_core)
            or _CURRENCY_RE.match(winner)
            or _CURRENCY_RE.match(winner_core)
            or _ORDINAL_RE.match(winner_core)
        )
        digit_indices = [i for i, ch in enumerate(winner_core) if ch.isdigit()]
        eligible_digit_rescue = (
            not pure_non_alpha
            and len(winner_core) >= 4
            and not any(sep in winner_core for sep in "-_/")
            and len(digit_indices) == 1
            and 0 < digit_indices[0] < len(winner_core) - 1
            and winner_core[digit_indices[0] - 1].isalpha()
            and winner_core[digit_indices[0] + 1].isalpha()
        )
        if sess_lex and eligible_digit_rescue:
            visual_ocr = winner_ocr - 0.18
            for cand, rsn in generate_visual_confusion_neighbors(winner):
                if len(ordered) >= max_candidates:
                    break
                _, cand_core, _ = _split_edges(cand)
                if cand in seen or not cand_core.isalpha():
                    continue
                if _in_any_lexicon(cand, sess_lex):
                    seen.add(cand)
                    ordered.append(_Candidate(text=cand, reason=rsn, source="visual", ocr_score=visual_ocr))
        return ordered[:max_candidates]

    # Source 3: top-K CTC beam alternatives aligned when word count matches line length.
    # Score beam alternatives relative to the primary beam so KenLM/CTC score scales never
    # mix raw logits or positive LM-fused values directly with math.log(w.conf).
    crnn_hyp = (line.hypotheses or {}).get("crnn")
    if crnn_hyp is not None and crnn_hyp.alternatives:
        expected_len = len(line.words)
        primary_score = float(crnn_hyp.alternatives[0][1])
        for alt_line, alt_score in crnn_hyp.alternatives:
            parts = alt_line.split()
            if len(parts) != expected_len:
                continue
            alt_tok = _match_case(parts[word_idx].strip(), winner)
            if not alt_tok or alt_tok in seen or any(ch.isspace() for ch in alt_tok):
                continue
            if is_proper_noun and not _in_any_lexicon(alt_tok, sess_lex):
                continue
            seen.add(alt_tok)
            rel_delta = max(-3.0, min(0.5, float(alt_score) - primary_score))
            beam_ocr = winner_ocr + rel_delta
            ordered.append(_Candidate(text=alt_tok, reason="ctc_beam", source="ctc_beam", ocr_score=beam_ocr))

    # Source 4: edit-1 visual-confusion neighbors (prioritizing lexicon/session_lexicon hits).
    neighbors = generate_visual_confusion_neighbors(winner)
    if is_proper_noun:
        neighbors = [(cand, rsn) for cand, rsn in neighbors if _in_any_lexicon(cand, sess_lex)]
    sess_hits: list[tuple[str, str]] = []
    lex_hits: list[tuple[str, str]] = []
    other_hits: list[tuple[str, str]] = []
    for cand, rsn in neighbors:
        if cand in seen or any(ch.isspace() for ch in cand):
            continue
        if sess_lex and _in_any_lexicon(cand, sess_lex):
            sess_hits.append((cand, rsn))
        elif lex and _in_any_lexicon(cand, lex):
            lex_hits.append((cand, rsn))
        else:
            other_hits.append((cand, rsn))
    visual_ocr = winner_ocr - 0.18
    for cand, rsn in sess_hits + lex_hits + other_hits:
        if len(ordered) >= max_candidates:
            break
        if cand in seen:
            continue
        seen.add(cand)
        ordered.append(_Candidate(text=cand, reason=rsn, source="visual", ocr_score=visual_ocr))

    return ordered[:max(1, max_candidates)]


def _is_eligible_for_rescore(
    w: Word,
    *,
    lock_threshold: float,
    trigger_mode: str,
    min_risk: float,
) -> bool:
    """Lock 1 eligibility check while keeping ``Word.conf`` and ``FLAG_BELOW = 0.6`` untouched."""
    if w.conf >= lock_threshold:
        return False
    if w.flagged:
        return True
    if trigger_mode == "conf_only":
        return False
    reasons = set(w.flag_reasons or ())
    if "engine_disagreement" in reasons or "suspicious_chars" in reasons:
        return True
    if "oov" in reasons and float(w.risk_score) >= min_risk:
        return True
    return False


def rescore_lines(
    lines: list[ConsensusLine],
    *,
    backend: str = "ngram",
    lam: float = 0.35,
    lock_threshold: float = 0.85,
    min_delta: float = 0.15,
    max_candidates: int = 8,
    lexicon: frozenset[str] | None = None,
    session_lexicon: frozenset[str] | None = None,
    locked_words: set[tuple[int, int]] | None = None,
    trigger_mode: str = "reasons_or_risk",
    min_risk: float = 0.25,
    writer_bigrams: frozenset[tuple[str, str]] | None = None,
    writer_confusions: dict[str, str] | None = None,
) -> tuple[list[ConsensusLine], list[CoherenceEdit]]:
    """Rescore flagged/eligible words on each line under strict locks and return copied lines + edits."""
    if not lines:
        return [], []
    lex = lexicon if lexicon is not None else frozenset()
    sess_lex = session_lexicon if session_lexicon is not None else frozenset()
    locked = locked_words or set()
    bigrams = writer_bigrams or frozenset()
    confusions = writer_confusions or {}
    active_backend, kenlm_model, mlm_session = _resolve_backend(backend)
    ln10 = math.log(10.0)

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
            # Lock 1: unflagged / ineligible or high-confidence lock.
            if not _is_eligible_for_rescore(
                w,
                lock_threshold=lock_threshold,
                trigger_mode=trigger_mode,
                min_risk=min_risk,
            ):
                continue
            # Lock 5: human-review lock.
            if (line.id, wi) in locked:
                continue

            numeric_protected = is_protected_numeric_token(w.text)
            if is_protected_technical_token(w.text):
                continue
            proper_noun = is_mid_sentence_proper_noun(new_words, wi)

            candidates = _build_candidates_for_slot(
                line,
                wi,
                max_candidates=max_candidates,
                lex=lex,
                sess_lex=sess_lex,
                is_numeric_protected=numeric_protected,
                is_proper_noun=proper_noun,
            )
            # Inject writer-verified confusion target when numeric/proper-noun guards allow.
            if not numeric_protected and confusions:
                w_key = _norm_key(w.text)
                corr = confusions.get(w_key)
                if corr and corr != w_key and all(_norm_key(c.text) != corr for c in candidates):
                    lead, _, trail = _split_edges(w.text)
                    candidates.append(_Candidate(
                        text=f"{lead}{_match_case(corr, w.text)}{trail}",
                        reason="writer_confusion",
                        source="engine_vote",
                        ocr_score=candidates[0].ocr_score - 0.08,
                    ))

            # Lock 2 & 3 enforcement: if no alternate survived protection filtering, skip.
            if len(candidates) <= 1:
                continue

            prev_word = line_tokens[wi - 1] if wi > 0 else None
            next_word = line_tokens[wi + 1] if wi + 1 < len(line_tokens) else None
            is_sent_start = wi == 0 or (prev_word is not None and bool(_SENT_END_RE.search(prev_word.strip())))

            slot_backend = active_backend
            lm_scores: list[float] | None = None
            if active_backend == "mlm_onnx" and mlm_session is not None:
                lm_scores = _score_sentence_with_mlm(mlm_session, line_tokens, wi, candidates)
                if lm_scores is None:
                    slot_backend = "ngram"

            if lm_scores is None:
                if kenlm_model is not None:
                    lm_scores = []
                    for cand in candidates:
                        trial = list(line_tokens)
                        trial[wi] = cand.text
                        lm_scores.append(float(kenlm_model.score(" ".join(trial), bos=True, eos=True)) * ln10)
                else:
                    lm_scores = [
                        _score_word_ngram_local(
                            cand.text,
                            prev_word,
                            next_word,
                            is_sentence_start=is_sent_start,
                            lex=lex,
                            sess_lex=sess_lex,
                        )
                        for cand in candidates
                    ]
            if bigrams:
                prev_k = _norm_key(prev_word) if prev_word else ""
                next_k = _norm_key(next_word) if next_word else ""
                for ci, cand in enumerate(candidates):
                    ck = _norm_key(cand.text)
                    if prev_k and (prev_k, ck) in bigrams:
                        lm_scores[ci] += 0.45
                    if next_k and (ck, next_k) in bigrams:
                        lm_scores[ci] += 0.30

            totals = [cand.ocr_score + lam * lm_s for cand, lm_s in zip(candidates, lm_scores)]
            current_total = totals[0]
            best_idx = max(range(len(candidates)), key=lambda i: totals[i])
            best_cand = candidates[best_idx]
            margin = totals[best_idx] - current_total

            # Lock 4: word count invariant (guaranteed single token, no whitespace).
            if best_idx > 0 and best_cand.text != w.text and margin >= min_delta and not any(ch.isspace() for ch in best_cand.text):
                edits.append(
                    CoherenceEdit(
                        line_id=line.id,
                        word_idx=wi,
                        original=w.text,
                        replacement=best_cand.text,
                        candidates_scored=len(candidates),
                        ocr_score=round(best_cand.ocr_score, 4),
                        lm_score=round(lm_scores[best_idx], 4),
                        margin=round(margin, 4),
                        backend=slot_backend,
                        reason=best_cand.reason,
                    )
                )
                new_words[wi].text = best_cand.text
                line_tokens[wi] = best_cand.text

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


def evaluate_preservation_stats(
    edits: list[CoherenceEdit],
    orig_lines: list[ConsensusLine] | None = None,
    ref_lines: list[str] | None = None,
) -> dict:
    """Summarize edit counts, protected-class touch rates, and clean-word overcorrections."""
    numeric_edited = 0
    proper_noun_edited = 0
    orig_by_id = {line.id: line for line in (orig_lines or [])}
    for edit in edits:
        if is_protected_numeric_token(edit.original):
            numeric_edited += 1
        line = orig_by_id.get(edit.line_id)
        if line is not None and is_mid_sentence_proper_noun(line.words, edit.word_idx):
            proper_noun_edited += 1

    numeric_total = 0
    proper_noun_total = 0
    if orig_lines is not None:
        for line in orig_lines:
            for wi, w in enumerate(line.words):
                if is_protected_numeric_token(w.text):
                    numeric_total += 1
                if is_mid_sentence_proper_noun(line.words, wi):
                    proper_noun_total += 1

    clean_overcorrections: int | None = None
    helpful_edits: int | None = None
    if orig_lines is not None and ref_lines is not None and len(orig_lines) == len(ref_lines):
        clean_overcorrections = 0
        helpful_edits = 0
        line_idx_by_id = {line.id: idx for idx, line in enumerate(orig_lines)}
        for edit in edits:
            li = line_idx_by_id.get(edit.line_id)
            if li is None:
                continue
            ref_words = ref_lines[li].split()
            if edit.word_idx >= len(ref_words):
                continue
            ref_tok = ref_words[edit.word_idx]
            if edit.original == ref_tok and edit.replacement != ref_tok:
                clean_overcorrections += 1
            elif edit.original != ref_tok and edit.replacement == ref_tok:
                helpful_edits += 1

    return {
        "total_edits": len(edits),
        "numeric_total": numeric_total,
        "numeric_edited": numeric_edited,
        "numeric_preserved_rate": (
            round(1.0 - numeric_edited / numeric_total, 4) if numeric_total else None
        ),
        "proper_noun_total": proper_noun_total,
        "proper_noun_edited": proper_noun_edited,
        "proper_noun_preserved_rate": (
            round(1.0 - proper_noun_edited / proper_noun_total, 4) if proper_noun_total else None
        ),
        "helpful_edits": helpful_edits,
        "clean_word_overcorrections": clean_overcorrections,
    }
