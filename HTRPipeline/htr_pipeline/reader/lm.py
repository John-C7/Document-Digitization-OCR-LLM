"""Word n-gram language model (ARPA text file) and CTC beam search with shallow fusion.

Everything is plain Python, so it works wherever the reader does. A language model here is optional: it
may change which beam wins, but every beam also keeps its own acoustic score, so confidences and margins
still say what the network saw.
"""
import gzip
import hashlib
import math
import re
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np

from .ctc import _NEG_INF, _log_add, _merge_beam, _to_log_probs, _to_probs

_LN10 = math.log(10.0)
_MISSING_UNK = -7.0
# log10 cost of a number or code when the model has no class for it: an uncommon but known word
_CLASS_FALLBACK = -4.0

NUM, CODE = '<num>', '<code>'
_NUM_RE = re.compile(r"[$#~+\-]*\.?\d[\d.,:/\-]*(?:%|st|nd|rd|th|s)?$", re.IGNORECASE)


def word_class(word: str) -> Optional[str]:
    """`<num>` for numbers, dates and times, `<code>` for anything else with a digit and for addresses.

    An n-gram model cannot know such words, so it scores the kind of word and not its spelling.
    """
    if any(ch.isdigit() for ch in word):
        return NUM if _NUM_RE.match(word) else CODE
    if '@' in word[1:-1] or '://' in word or word.lower().startswith('www.'):
        return CODE
    return None


class ArpaModel:
    """Back-off n-gram model. States are tuples of word ids, the empty tuple is "no context"."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if raw[:2] == b'\x1f\x8b':
            raw = gzip.decompress(raw)
        self.vocab: Dict[str, int] = {}
        self.ngrams: Dict[Tuple[int, ...], Tuple[float, float]] = {}
        self.order = 0
        self._parse(raw.decode('utf-8'))
        del raw
        self.unk = self.vocab.get('<unk>', -1)
        if self.unk < 0:
            self.ngrams[(-1,)] = (_MISSING_UNK, 0.0)

    def _parse(self, text: str) -> None:
        n = 0
        finished = False
        for line in text.split('\n'):
            line = line.rstrip('\r')
            if not line:
                continue
            if line[0] == '\\':
                if line == '\\end\\':
                    finished = True
                    break
                m = re.match(r'\\(\d+)-grams:$', line)
                n = int(m.group(1)) if m else 0
                self.order = max(self.order, n)
                continue
            if n == 0:
                continue
            parts = line.split('\t')
            words = parts[1].split(' ')
            if len(words) != n:
                raise ValueError(f'{self.path.name}: bad {n}-gram line {line[:80]!r}')
            if n == 1:
                self.vocab.setdefault(words[0], len(self.vocab))
            unknown = [w for w in words if w not in self.vocab]
            if unknown:
                raise ValueError(f'{self.path.name}: {unknown[0]!r} is in a {n}-gram but not in the 1-grams')
            key = tuple([self.vocab[w] for w in words])
            self.ngrams[key] = (float(parts[0]), float(parts[2]) if len(parts) > 2 else 0.0)
        if not finished or not self.vocab:
            raise ValueError(f'{self.path.name} is not a complete ARPA text file (binary KenLM files are not supported)')

    def score(self, state: Tuple[int, ...], word: str) -> Tuple[float, Tuple[int, ...]]:
        """log10 P(word | state) and the next state."""
        wid = self.vocab.get(word)
        if wid is None:
            cls = word_class(word)
            if cls is not None:
                wid = self.vocab.get(cls)
                if wid is None:
                    return _CLASS_FALLBACK, ()
            else:
                wid = self.unk
        ctx = state[-(self.order - 1):] if self.order > 1 else ()
        backoff = 0.0
        while True:
            key = ctx + (wid,)
            hit = self.ngrams.get(key)
            if hit is not None:
                return backoff + hit[0], (() if wid == self.unk else key[-(self.order - 1):] if self.order > 1 else ())
            if not ctx:
                return backoff + _MISSING_UNK, ()
            backoff += self.ngrams.get(ctx, (0.0, 0.0))[1]
            ctx = ctx[1:]


class LMBeam(NamedTuple):
    text: str
    acoustic: float  # length-normalized CTC log-probability, the scale of ctc_prefix_beam_search_top_k
    fused: float     # acoustic total + alpha * ln P(tokens) + beta * words; only for ranking


def ctc_lm_beam_search(
    predictions: np.ndarray,
    chars: List[str],
    lm: ArpaModel,
    *,
    alpha: float = 0.5,
    beta: float = 1.0,
    beam_width: int = 25,
    top_k: int = 5,
    top_k_chars: int = 10,
    blank_skip_threshold: float = 0.995,
    split_words: Callable[[str], List[str]] = str.split,
) -> List[List[LMBeam]]:
    """CTC prefix beam search with an n-gram model, best fused score first.

    Words are scored once complete (at a space or the end of the line). ``split_words`` turns one written
    word into the model's tokens ("word," -> "word", ","); it affects scoring only, never the text. A line
    is usually the middle of a sentence, so there is no sentence start or end.
    """
    arr = np.asarray(predictions, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f'Expected 3D (T, B, C) predictions, got shape {arr.shape}')
    n_chars = min(arr.shape[2] - 1, len(chars))
    index = {c: i + 1 for i, c in enumerate(chars[:n_chars])}
    log_skip = math.log(max(blank_skip_threshold, 1e-12)) if blank_skip_threshold < 1.0 else math.inf
    word_cache: Dict[Tuple[Tuple[int, ...], str], Tuple[float, Tuple[int, ...]]] = {}

    def add_word(bonus: float, state: Tuple[int, ...], word: str) -> Tuple[float, Tuple[int, ...]]:
        if not word:
            return bonus, state
        key = (state, word)
        if key not in word_cache:
            gained, after = 0.0, state
            for token in split_words(word):
                lp, after = lm.score(after, token)
                gained += alpha * lp * _LN10
                if any(ch.isalnum() for ch in token):  # a bonus for punctuation would reward stray marks
                    gained += beta
            word_cache[key] = (gained, after)
        gained, after = word_cache[key]
        return bonus + gained, after

    results: List[List[LMBeam]] = []
    for b in range(arr.shape[1]):
        log_probs = _to_log_probs(arr[:, b, :])
        beams: Dict[str, List[float]] = {'': [0.0, _NEG_INF]}
        # text -> (score of its finished words, model state, start of the unfinished word)
        context: Dict[str, Tuple[float, Tuple[int, ...], int]] = {'': (0.0, (), 0)}
        for row in log_probs:
            log_blank = float(row[0])
            top = sorted(beams.items(), key=lambda kv: _log_add(*kv[1]) + context[kv[0]][0], reverse=True)[:beam_width]
            curr: Dict[str, List[float]] = {}
            if log_blank >= log_skip:
                for text, (lp_b, lp_nb) in top:
                    _merge_beam(curr, text, _log_add(lp_b, lp_nb) + log_blank, _NEG_INF)
                beams = curr
                continue
            labels = row[1:n_chars + 1]
            best = np.argsort(-labels)[:top_k_chars] if len(labels) <= top_k_chars \
                else np.argpartition(-labels, top_k_chars)[:top_k_chars]
            options = [(chars[i], float(labels[i])) for i in best.tolist() if labels[i] != _NEG_INF]
            for text, (lp_b, lp_nb) in top:
                total = _log_add(lp_b, lp_nb)
                last = text[-1:]
                stay = lp_nb + float(row[index[last]]) if last else _NEG_INF
                _merge_beam(curr, text, total + log_blank, stay)
                for c, lp in options:
                    new = text + c
                    if new not in context:
                        bonus, state, start = context[text]
                        if c == ' ':
                            bonus, state = add_word(bonus, state, text[start:])
                            start = len(new)
                        context[new] = (bonus, state, start)
                    _merge_beam(curr, new, _NEG_INF, (lp_b if c == last else total) + lp)
            beams = curr
            if len(context) > 20000:
                context = {t: context[t] for t in beams}

        scored: List[LMBeam] = []
        for text, lps in beams.items():
            acoustic = _log_add(*lps)
            if acoustic == _NEG_INF:
                continue
            bonus, state, start = context[text]
            bonus, _ = add_word(bonus, state, text[start:])
            scored.append(LMBeam(text, acoustic / max(1, len(text)), acoustic + bonus))
        scored.sort(key=lambda x: x.fused, reverse=True)
        results.append(scored[:max(1, top_k)] or [LMBeam('', 0.0, 0.0)])
    return results


def ctc_align(
    predictions: np.ndarray, chars: List[str], text: str, batch_idx: int = 0,
) -> Optional[Tuple[float, List[Tuple[str, float, int, int]]]]:
    """Best CTC path that spells ``text``: ``(mean peak probability, word spans)``, the same shape and
    scale as ``ctc_best_path_with_spans``. None if the text cannot be written on this many timesteps."""
    index = {c: i + 1 for i, c in enumerate(chars[:predictions.shape[2] - 1])}
    if len(predictions) == 0 or not text.strip() or any(c not in index for c in text):
        return None
    probs = _to_probs(predictions[:, batch_idx, :])
    with np.errstate(divide='ignore'):
        lp = np.log(probs)
    labels = [0]
    for c in text:
        labels += [index[c], 0]
    lab = np.asarray(labels)
    n, steps = len(lab), len(lp)
    can_skip = np.zeros(n, dtype=bool)  # letter to letter without a blank, unless it repeats
    can_skip[3::2] = lab[3::2] != lab[1:-2:2]
    score = np.full(n, _NEG_INF)
    score[:2] = lp[0, lab[:2]]
    back = np.zeros((steps, n), dtype=np.int8)
    for t in range(1, steps):
        one = np.concatenate(([_NEG_INF], score[:-1]))
        two = np.where(can_skip, np.concatenate(([_NEG_INF, _NEG_INF], score[:-2])), _NEG_INF)
        choices = np.stack((score, one, two))
        back[t] = choices.argmax(axis=0)
        score = choices.max(axis=0) + lp[t, lab]
    s = n - 1 if score[n - 1] >= score[n - 2] else n - 2
    if score[s] == _NEG_INF:
        return None
    first, last = [steps] * len(text), [0] * len(text)
    for t in range(steps - 1, -1, -1):
        if s % 2:
            k = s // 2
            first[k] = t
            last[k] = max(last[k], t + 1)
        s -= int(back[t, s])
    peaks = [float(probs[first[k]:last[k], index[c]].max()) for k, c in enumerate(text)]
    spans = []
    for m in re.finditer(r'\S+', text):
        i, j = m.span()
        spans.append((m.group(0), float(np.mean(peaks[i:j])), first[i], last[j - 1]))
    return float(np.mean(peaks)), spans
