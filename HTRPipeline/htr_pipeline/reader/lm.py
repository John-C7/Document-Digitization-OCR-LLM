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

from .ctc import (
    DEFAULT_BEAM_REL_PRUNE,
    DEFAULT_CHAR_REL_PRUNE,
    _NEG_INF,
    _log_add,
    _to_log_probs,
    _to_probs,
)

_LN10 = math.log(10.0)
_MISSING_UNK = -7.0
# log10 cost of a number or code when the model has no class for it: an uncommon but known word
_CLASS_FALLBACK = -4.0

NUM, CODE = '<num>', '<code>'
_NUM_RE = re.compile(r"[$#~+\-]*\.?\d[\d.,:/\-]*(?:%|st|nd|rd|th|s)?$", re.IGNORECASE)
_CODE_SEP_RE = re.compile(r"[A-Za-z0-9][/_][A-Za-z0-9]")
_DOT_CODE_RE = re.compile(r"^[A-Za-z0-9-]+\.(?:[A-Za-z0-9-]+\.)*[A-Za-z][A-Za-z0-9]{1,}$")


def word_class(word: str) -> Optional[str]:
    """`<num>` for numbers, dates and times, `<code>` for codes, units, identifiers and addresses.

    An n-gram model cannot know such words, so it scores the kind of word and not its spelling.
    """
    if any(ch.isdigit() for ch in word):
        return NUM if _NUM_RE.match(word) else CODE
    if '@' in word[1:-1] or '://' in word or word.lower().startswith('www.'):
        return CODE
    if _CODE_SEP_RE.search(word):
        return CODE
    if len(word) >= 2 and any(ch.isupper() for ch in word[1:]) and any(ch.islower() for ch in word):
        return CODE
    if '.' in word and any(ch.islower() for ch in word) and _DOT_CODE_RE.match(word):
        return CODE
    return None


class CharNgramModel:
    """Compact back-off character n-gram model for scoring OOV words (case-folded)."""

    def __init__(self, path: Union[str, Path]):
        import json

        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if raw[:2] == b'\x1f\x8b':
            raw = gzip.decompress(raw)
        data = json.loads(raw.decode('utf-8'))
        self.order: int = int(data['order'])
        self.bos: str = str(data.get('bos', '^'))
        self.eos: str = str(data.get('eos', '$'))
        self.unk_lp: float = float(data.get('unk_lp', -2.5))
        self.ref_mean_lp: float = float(data.get('ref_mean_lp', -1.15))
        self.scale: float = float(data.get('scale', 1.2))
        self.min_delta: float = float(data.get('min_delta', -2.5))
        self.max_delta: float = float(data.get('max_delta', 1.5))
        self.uni: Dict[str, float] = {str(k): float(v) for k, v in data.get('uni', {}).items()}
        self.ngrams: Dict[str, float] = {str(k): float(v) for k, v in data.get('ngrams', {}).items()}
        self.backoff: Dict[str, float] = {str(k): float(v) for k, v in data.get('backoff', {}).items()}
        self._cache: Dict[str, float] = {}

    def mean_log10_prob(self, word: str) -> float:
        """Mean per-character log10 probability of ``word`` (case-folded) with end marker."""
        w = word.casefold()
        if not w:
            return self.unk_lp
        pad = self.bos * (self.order - 1)
        seq = pad + w + self.eos
        total = 0.0
        n_chars = len(w) + 1
        max_ctx = self.order - 1
        ngrams = self.ngrams
        backoff = self.backoff
        uni = self.uni
        unk_lp = self.unk_lp
        for i in range(max_ctx, len(seq)):
            ch = seq[i]
            ctx = seq[i - max_ctx:i]
            bo_acc = 0.0
            lp = None
            while ctx:
                hit = ngrams.get(ctx + ch)
                if hit is not None:
                    lp = bo_acc + hit
                    break
                bo_acc += backoff.get(ctx, -0.4)
                ctx = ctx[1:]
            if lp is None:
                lp = bo_acc + uni.get(ch, unk_lp)
            total += lp
        return total / n_chars

    def oov_delta(self, word: str) -> float:
        """Bounded log10 adjustment relative to ``<unk>`` (positive for plausible words, negative for typos)."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        raw = (self.mean_log10_prob(word) - self.ref_mean_lp) * self.scale
        val = max(self.min_delta, min(self.max_delta, raw))
        if len(self._cache) < 50000:
            self._cache[word] = val
        return val


def _default_char_lm_path(arpa_path: Path) -> Optional[Path]:
    name = arpa_path.name
    for suffix in ('.arpa.gz', '.arpa'):
        if name.endswith(suffix):
            cand = arpa_path.with_name(name[:-len(suffix)] + '.char5.json.gz')
            if cand.is_file():
                return cand
    return None


class ArpaModel:
    """Back-off n-gram model. States are tuples of word ids, the empty tuple is "no context"."""

    def __init__(self, path: Union[str, Path], *, char_lm_path: Optional[Union[str, Path]] = None):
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
        resolved_char = Path(char_lm_path) if char_lm_path is not None else _default_char_lm_path(self.path)
        self.char_lm: Optional[CharNgramModel] = (
            CharNgramModel(resolved_char) if resolved_char is not None and resolved_char.is_file() else None
        )
        if self.char_lm is not None:
            self.sha256 = hashlib.sha256(
                f"{self.sha256}:{self.char_lm.sha256}".encode("utf-8")
            ).hexdigest()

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
        is_oov_alpha = False
        if wid is None:
            cls = word_class(word)
            if cls is not None:
                wid = self.vocab.get(cls)
                if wid is None:
                    return _CLASS_FALLBACK, ()
            else:
                wid = self.unk
                is_oov_alpha = self.char_lm is not None and any(ch.isalpha() for ch in word)
        ctx = state[-(self.order - 1):] if self.order > 1 else ()
        backoff = 0.0
        while True:
            key = ctx + (wid,)
            hit = self.ngrams.get(key)
            if hit is not None:
                lp = backoff + hit[0]
                if is_oov_alpha and self.char_lm is not None:
                    lp = min(-0.01, lp + self.char_lm.oov_delta(word))
                return lp, (() if wid == self.unk else key[-(self.order - 1):] if self.order > 1 else ())
            if not ctx:
                lp = backoff + _MISSING_UNK
                if is_oov_alpha and self.char_lm is not None:
                    lp = min(-0.01, lp + self.char_lm.oov_delta(word))
                return lp, ()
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
    char_rel_prune: Optional[float] = DEFAULT_CHAR_REL_PRUNE,
    beam_rel_prune: Optional[float] = DEFAULT_BEAM_REL_PRUNE,
) -> List[List[LMBeam]]:
    """Fast pruned & blank-run-collapsed CTC prefix beam search with an n-gram model.

    Words are scored once complete (at a space or the end of the line). ``split_words`` turns one written
    word into the model's tokens ("word," -> "word", ","); it affects scoring only, never the text. A line
    is usually the middle of a sentence, so there is no sentence start or end. Set ``char_rel_prune=None``
    and ``beam_rel_prune=None`` to disable relative pruning.
    """
    import heapq

    arr = np.asarray(predictions)
    if arr.ndim != 3:
        raise ValueError(f'Expected 3D (T, B, C) predictions, got shape {arr.shape}')
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)
    num_timesteps, batch_size, num_classes = arr.shape
    eff_beam = max(1, int(beam_width))
    eff_chars = max(1, int(top_k_chars))
    n_chars = min(num_classes - 1, len(chars))
    index = {c: i + 1 for i, c in enumerate(chars[:n_chars])}
    log_skip = math.log(max(blank_skip_threshold, 1e-12)) if blank_skip_threshold < 1.0 else 1.0
    word_cache: Dict[Tuple[Tuple[int, ...], str], Tuple[float, Tuple[int, ...]]] = {}
    _l1p = math.log1p
    _ex = math.exp

    def add_word(bonus: float, state: Tuple[int, ...], word: str) -> Tuple[float, Tuple[int, ...]]:
        if not word:
            return bonus, state
        key = (state, word)
        cached = word_cache.get(key)
        if cached is None:
            gained, after = 0.0, state
            for token in split_words(word):
                lp, after = lm.score(after, token)
                gained += alpha * lp * _LN10
                if any(ch.isalnum() for ch in token):  # a bonus for punctuation would reward stray marks
                    gained += beta
            cached = (gained, after)
            word_cache[key] = cached
        return bonus + cached[0], cached[1]

    def _prune_lm_beams(
        prev_map: Dict[str, List[float]],
        ctx_map: Dict[str, Tuple[float, Tuple[int, ...], int]],
    ) -> List[Tuple[float, float, str, float, float]]:
        scored_items: List[Tuple[float, float, str, float, float]] = []
        best_fused = _NEG_INF
        best_acoustic = _NEG_INF
        for text, (lp_b, lp_nb) in prev_map.items():
            if lp_b == _NEG_INF:
                tot = lp_nb
            elif lp_nb == _NEG_INF:
                tot = lp_b
            elif lp_b > lp_nb:
                tot = lp_b + _l1p(_ex(lp_nb - lp_b))
            else:
                tot = lp_nb + _l1p(_ex(lp_b - lp_nb))
            fused_est = tot + ctx_map[text][0]
            if fused_est > best_fused:
                best_fused = fused_est
            if tot > best_acoustic:
                best_acoustic = tot
            scored_items.append((fused_est, tot, text, lp_b, lp_nb))
        if beam_rel_prune is not None and best_fused > _NEG_INF:
            pr = float(beam_rel_prune)
            fused_cut = best_fused - pr
            ac_cut = best_acoustic - pr
            kept = [item for item in scored_items if item[0] >= fused_cut or item[1] >= ac_cut]
        else:
            kept = scored_items
        if len(kept) > eff_beam:
            return heapq.nlargest(eff_beam, kept, key=lambda item: item[0])
        return kept

    results: List[List[LMBeam]] = []
    for b in range(batch_size):
        if num_timesteps == 0 or n_chars <= 0:
            results.append([LMBeam('', 0.0, 0.0)])
            continue

        log_probs = _to_log_probs(arr[:, b, :n_chars + 1])
        lp_blank_arr = log_probs[:, 0]
        if blank_skip_threshold < 1.0:
            active_indices = np.flatnonzero(lp_blank_arr < log_skip)
        else:
            active_indices = np.arange(num_timesteps, dtype=np.int64)
        n_act = int(active_indices.shape[0])

        act_lp_list: List[List[float]] = []
        row_chars: List[List[Tuple[str, float]]] = []
        if n_act > 0:
            act_lp = log_probs[active_indices]
            act_nb = act_lp[:, 1:n_chars + 1]
            act_lp_list = act_lp.tolist()
            if char_rel_prune is not None:
                act_row_max = act_lp.max(axis=1)
                mask_nb = act_nb >= (act_row_max[:, None] - float(char_rel_prune))
                rows_nz, cols_nz = np.nonzero(mask_nb)
                vals_nz = act_nb[rows_nz, cols_nz].tolist()
                row_chars = [[] for _ in range(n_act)]
                for r_i, c_i, v_i in zip(rows_nz.tolist(), cols_nz.tolist(), vals_nz):
                    if v_i > _NEG_INF:
                        row_chars[r_i].append((chars[c_i], v_i))
                for r_i in range(n_act):
                    cands = row_chars[r_i]
                    if len(cands) > eff_chars:
                        row_chars[r_i] = heapq.nlargest(eff_chars, cands, key=lambda x: x[1])
            else:
                act_nb_list = act_nb.tolist()
                n_avail = int(act_nb.shape[1])
                row_chars = []
                for r_i in range(n_act):
                    nb_row = act_nb[r_i]
                    if n_avail <= eff_chars:
                        offsets = np.argsort(-nb_row)
                    else:
                        part = np.argpartition(-nb_row, eff_chars)[:eff_chars]
                        offsets = part[np.argsort(-nb_row[part])]
                    nb_py = act_nb_list[r_i]
                    items: List[Tuple[str, float]] = []
                    for off in offsets.tolist():
                        lp_c = nb_py[off]
                        if lp_c > _NEG_INF:
                            items.append((chars[off], lp_c))
                    row_chars.append(items)

        beams: Dict[str, List[float]] = {'': [0.0, _NEG_INF]}
        # text -> (score of its finished words, model state, start of the unfinished word)
        context: Dict[str, Tuple[float, Tuple[int, ...], int]] = {'': (0.0, (), 0)}

        t = 0
        act_pos = 0
        while t < num_timesteps:
            if act_pos < n_act and int(active_indices[act_pos]) == t:
                row = act_lp_list[act_pos]
                options = row_chars[act_pos]
                log_blank = row[0]
                act_pos += 1
                t += 1

                top = _prune_lm_beams(beams, context)
                curr: Dict[str, List[float]] = {}
                curr_get = curr.get
                for _fused_est, total, text, lp_b, lp_nb in top:
                    new_lp_b = total + log_blank
                    if text:
                        last = text[-1]
                        last_idx = index.get(last)
                        stay = (lp_nb + row[last_idx]) if (last_idx is not None and lp_nb > _NEG_INF) else _NEG_INF
                    else:
                        last = ''
                        stay = _NEG_INF

                    entry = curr_get(text)
                    if entry is None:
                        curr[text] = [new_lp_b, stay]
                    else:
                        a = entry[0]
                        if new_lp_b > _NEG_INF:
                            entry[0] = (
                                new_lp_b if a == _NEG_INF
                                else (a + _l1p(_ex(new_lp_b - a)) if a > new_lp_b else new_lp_b + _l1p(_ex(a - new_lp_b)))
                            )
                        a = entry[1]
                        if stay > _NEG_INF:
                            entry[1] = (
                                stay if a == _NEG_INF
                                else (a + _l1p(_ex(stay - a)) if a > stay else stay + _l1p(_ex(a - stay)))
                            )

                    base_ctx = context[text]
                    for c, lp in options:
                        base_lp = lp_b if c == last else total
                        if base_lp == _NEG_INF:
                            continue
                        new = text + c
                        if new not in context:
                            if c == ' ':
                                nb_bonus, nb_state = add_word(base_ctx[0], base_ctx[1], text[base_ctx[2]:])
                                context[new] = (nb_bonus, nb_state, len(new))
                            else:
                                context[new] = base_ctx
                        ext_lp_nb = base_lp + lp
                        entry = curr_get(new)
                        if entry is None:
                            curr[new] = [_NEG_INF, ext_lp_nb]
                        else:
                            a = entry[1]
                            entry[1] = (
                                ext_lp_nb if a == _NEG_INF
                                else (a + _l1p(_ex(ext_lp_nb - a)) if a > ext_lp_nb else ext_lp_nb + _l1p(_ex(a - ext_lp_nb)))
                            )
                beams = curr
                if len(context) > 20000:
                    context = {tx: context[tx] for tx in beams}
            else:
                next_t = int(active_indices[act_pos]) if act_pos < n_act else num_timesteps
                sum_blank = float(lp_blank_arr[t:next_t].sum())
                t = next_t
                top = _prune_lm_beams(beams, context)
                beams = {text: [tot + sum_blank, _NEG_INF] for _fe, tot, text, _b, _nb in top}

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


def rescore_beams_with_lm(
    beams_raw: List[Tuple[str, float, float]],
    lm: ArpaModel,
    *,
    alpha: float = 0.35,
    beta: float = 0.0,
    margin: float = 4.0,
    split_words: Callable[[str], List[str]] = str.split,
) -> List[LMBeam]:
    """Re-rank near-tie acoustic beams ``(text, raw_lp, norm_lp)`` using ``lm``.

    Only candidates within ``margin`` nats of ``beams_raw[0][1]`` may replace the acoustic winner.
    Each returned ``LMBeam`` preserves its original length-normalized acoustic score.
    """
    if not beams_raw:
        return []
    best_raw = beams_raw[0][1]
    in_margin: List[LMBeam] = []
    out_of_margin: List[LMBeam] = []
    for idx, (text, raw_lp, norm_lp) in enumerate(beams_raw):
        if idx > 0 and (best_raw - raw_lp) > margin:
            out_of_margin.append(LMBeam(text, float(norm_lp), float(raw_lp)))
            continue
        state: Tuple[int, ...] = ()
        bonus = 0.0
        for word in text.split():
            for token in split_words(word):
                lp, state = lm.score(state, token)
                bonus += alpha * lp * _LN10
                if any(ch.isalnum() for ch in token):
                    bonus += beta
        in_margin.append(LMBeam(text, float(norm_lp), float(raw_lp + bonus)))
    in_margin.sort(key=lambda b: b.fused, reverse=True)
    return in_margin + out_of_margin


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
