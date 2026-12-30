import heapq
import math
from dataclasses import dataclass, field
from itertools import groupby
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

_NEG_INF = float("-inf")
_log1p = math.log1p
_exp = math.exp

DEFAULT_CHAR_REL_PRUNE: float = 6.0
DEFAULT_BEAM_REL_PRUNE: float = 7.0


def _log_add(a: float, b: float) -> float:
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a > b:
        return a + _log1p(_exp(b - a))
    return b + _log1p(_exp(a - b))


def _is_prob_matrix(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    if float(arr.min()) < -1e-5:
        return False
    row_sums = arr.sum(axis=-1)
    return bool(np.all(np.abs(row_sums - 1.0) <= 1.5e-2))


def _to_probs(predictions: np.ndarray) -> np.ndarray:
    """Convert (T, C) probabilities (or raw logits) to probabilities without needless float64 copies."""
    arr = np.asarray(predictions)
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)
    if arr.size == 0:
        return arr
    if _is_prob_matrix(arr):
        return np.clip(arr, 0.0, 1.0)
    work = arr.astype(np.float64, copy=False) if arr.dtype == np.float32 else arr
    shifted = work - np.max(work, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(arr.dtype, copy=False)


def _to_log_probs(predictions: np.ndarray) -> np.ndarray:
    """Convert (T, C) probabilities (or raw logits) safely to log-probabilities."""
    arr = np.asarray(predictions)
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)
    if arr.size == 0:
        return arr
    if _is_prob_matrix(arr):
        clipped = np.clip(arr, 0.0, 1.0)
        out = np.full(clipped.shape, _NEG_INF, dtype=clipped.dtype)
        np.log(clipped, out=out, where=clipped > 0)
        return out
    work = arr.astype(np.float64, copy=False)
    shifted = work - np.max(work, axis=-1, keepdims=True)
    out64 = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return out64.astype(arr.dtype, copy=False)


@dataclass
class PrefixTreeNode:
    children: dict = field(default_factory=dict)
    is_word: bool = False


class PrefixTree:
    def __init__(self, words: List[str]):
        self.root = PrefixTreeNode()
        self._add_words(words)

    def _add_word(self, text: str):
        node = self.root
        for i in range(len(text)):
            c = text[i]  # current char
            if c not in node.children:
                node.children[c] = PrefixTreeNode()
            node = node.children[c]
            is_last = (i + 1 == len(text))
            if is_last:
                node.is_word = True

    def _add_words(self, words: List[str]):
        for w in words:
            self._add_word(w)

    def _get_node(self, text: str):
        "get node representing given text"
        node = self.root
        for c in text:
            if c in node.children:
                node = node.children[c]
            else:
                return None
        return node

    def is_word(self, text: str) -> bool:
        node = self._get_node(text)
        if node:
            return node.is_word
        return False

    def get_next_chars(self, text: str) -> List[str]:
        chars = []
        node = self._get_node(text)
        if node:
            for k in node.children.keys():
                chars.append(k)
        return chars


@dataclass
class Beam:
    text: str
    prob_blank: float
    prod_non_blank: float

    @property
    def prob_total(self) -> float:
        return self.prob_blank + self.prod_non_blank


def _merge_beam(beams: Dict[str, List[float]], prefix: str, log_b: float, log_nb: float) -> None:
    if log_b == _NEG_INF and log_nb == _NEG_INF:
        return
    entry = beams.get(prefix)
    if entry is None:
        beams[prefix] = [log_b, log_nb]
    else:
        entry[0] = _log_add(entry[0], log_b)
        entry[1] = _log_add(entry[1], log_nb)


def ctc_single_word_beam_search(predictions: np.ndarray,
                                chars: List[str],
                                beam_width: int,
                                prefix_tree: Optional[PrefixTree]):
    char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
    res: List[str] = []
    num_timesteps = predictions.shape[0]
    for batch_idx in range(predictions.shape[1]):
        log_probs = _to_log_probs(predictions[:, batch_idx, :])
        prev: Dict[str, List[float]] = {'': [0.0, _NEG_INF]}

        for time_idx in range(num_timesteps):
            curr: Dict[str, List[float]] = {}
            log_p_blank = float(log_probs[time_idx, 0])

            best_beams = sorted(
                prev.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]

            for text, (lp_b, lp_nb) in best_beams:
                lp_total = _log_add(lp_b, lp_nb)

                # Stay on prefix ending with blank.
                new_lp_b = lp_total + log_p_blank

                # Stay on prefix ending with non-blank (repeat last char).
                new_lp_nb = _NEG_INF
                if text != '':
                    last_idx = char_to_idx.get(text[-1])
                    if last_idx is not None:
                        new_lp_nb = lp_nb + float(log_probs[time_idx, last_idx])

                _merge_beam(curr, text, new_lp_b, new_lp_nb)

                # Extend prefix according to language model (or full alphabet if no tree).
                next_chars = prefix_tree.get_next_chars(text) if prefix_tree is not None else chars
                for c in next_chars:
                    label_idx = char_to_idx.get(c)
                    if label_idx is None:
                        continue
                    lp_c = float(log_probs[time_idx, label_idx])
                    if text != '' and text[-1] == c:
                        # Same chars must be separated by a blank.
                        ext_lp_nb = lp_b + lp_c
                    else:
                        ext_lp_nb = lp_total + lp_c
                    _merge_beam(curr, text + c, _NEG_INF, ext_lp_nb)

            prev = curr

        ranked = sorted(
            prev.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )
        if prefix_tree is not None:
            word_beams = [text for text, _ in ranked if text and prefix_tree.is_word(text)]
            if word_beams:
                res.append(word_beams[0])
            else:
                res.append(ctc_best_path(predictions[:, batch_idx:batch_idx + 1, :], chars)[0])
            continue
        non_empty = [text for text, _ in ranked if text]
        if non_empty:
            res.append(non_empty[0])
        else:
            res.append(ctc_best_path(predictions[:, batch_idx:batch_idx + 1, :], chars)[0])

    return res


def ctc_best_path(predictions: np.ndarray, chars: List[str]) -> List[str]:
    # shape of predictions: WxBxC
    res = []
    for b in range(predictions.shape[1]):
        # get char indices along best path
        best_path = np.argmax(predictions[:, b], axis=1)

        # collapse best path (using itertools.groupby), map to chars, join char list to string
        best_path_decoded = [chars[c - 1] for c, _ in groupby(best_path) if c != 0]

        text = ''.join(best_path_decoded)
        res.append(text)

    return res


def ctc_best_path_with_conf(predictions: np.ndarray, chars: List[str]) -> List[Tuple[str, Optional[float]]]:
    """Decode CTC best path together with mean peak probability over emitted character runs."""
    res: List[Tuple[str, Optional[float]]] = []
    for b in range(predictions.shape[1]):
        probs = _to_probs(predictions[:, b, :])
        best_path = np.argmax(probs, axis=1)
        decoded: List[str] = []
        run_confs: List[float] = []
        pos = 0
        for c, group in groupby(best_path):
            length = sum(1 for _ in group)
            if c != 0:
                decoded.append(chars[c - 1])
                run_confs.append(float(np.max(probs[pos:pos + length, c])))
            pos += length
        conf = float(np.mean(run_confs)) if run_confs else None
        res.append((''.join(decoded), conf))
    return res


def _prune_beams(
    prev: Dict[str, List[float]],
    beam_width: int,
    beam_rel_prune: Optional[float],
) -> List[Tuple[float, str, float, float]]:
    """Compute total log-prob per beam once, apply optional relative prune, and keep top-K."""
    scored: List[Tuple[float, str, float, float]] = []
    best_tot = _NEG_INF
    for text, (lp_b, lp_nb) in prev.items():
        if lp_b == _NEG_INF:
            tot = lp_nb
        elif lp_nb == _NEG_INF:
            tot = lp_b
        elif lp_b > lp_nb:
            tot = lp_b + _log1p(_exp(lp_nb - lp_b))
        else:
            tot = lp_nb + _log1p(_exp(lp_b - lp_nb))
        if tot > best_tot:
            best_tot = tot
        scored.append((tot, text, lp_b, lp_nb))
    if beam_rel_prune is not None and best_tot > _NEG_INF:
        cutoff = best_tot - beam_rel_prune
        kept = [item for item in scored if item[0] >= cutoff]
    else:
        kept = scored
    if len(kept) > beam_width:
        return heapq.nlargest(beam_width, kept, key=lambda item: item[0])
    return kept


def _ctc_prefix_beam_search_core(
    predictions: np.ndarray,
    chars: List[str],
    *,
    beam_width: int,
    blank_skip_threshold: float,
    top_k_chars: int,
    char_rel_prune: Optional[float],
    beam_rel_prune: Optional[float],
) -> List[List[Tuple[str, float, float]]]:
    """Shared pruned & blank-run-collapsed CTC prefix beam search returning `(text, raw_lp, norm_lp)`.

    All candidate lists are returned unsorted over the final beam table so callers apply their
    own ranking/writer bonus cleanly.
    """
    arr = np.asarray(predictions)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, B, C) predictions, got shape {arr.shape}")
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)
    num_timesteps, batch_size, num_classes = arr.shape
    eff_beam = max(1, int(beam_width))
    eff_chars = max(1, int(top_k_chars))
    char_to_idx = {c: i + 1 for i, c in enumerate(chars) if i + 1 < num_classes}
    max_char_idx = min(num_classes, len(chars) + 1)
    blank_log_thresh = (
        math.log(max(blank_skip_threshold, 1e-12)) if blank_skip_threshold < 1.0 else 1.0
    )

    out_batches: List[List[Tuple[str, float, float]]] = []
    for batch_idx in range(batch_size):
        if num_timesteps == 0 or max_char_idx <= 1:
            out_batches.append([('', 0.0, 0.0)])
            continue

        log_probs = _to_log_probs(arr[:, batch_idx, :max_char_idx])
        lp_blank_arr = log_probs[:, 0]
        if blank_skip_threshold < 1.0:
            active_indices = np.flatnonzero(lp_blank_arr < blank_log_thresh)
        else:
            active_indices = np.arange(num_timesteps, dtype=np.int64)
        n_act = int(active_indices.shape[0])

        act_lp_list: List[List[float]] = []
        row_chars: List[List[Tuple[str, float]]] = []
        if n_act > 0:
            act_lp = log_probs[active_indices]
            act_nb = act_lp[:, 1:max_char_idx]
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
                n_avail = int(act_nb.shape[1])
                act_nb_list = act_nb.tolist()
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

        prev: Dict[str, List[float]] = {'': [0.0, _NEG_INF]}
        t = 0
        act_pos = 0
        while t < num_timesteps:
            if act_pos < n_act and int(active_indices[act_pos]) == t:
                row = act_lp_list[act_pos]
                top_char_items = row_chars[act_pos]
                log_p_blank = row[0]
                act_pos += 1
                t += 1

                kept = _prune_beams(prev, eff_beam, beam_rel_prune)
                curr: Dict[str, List[float]] = {}
                curr_get = curr.get
                for lp_total, text, lp_b, lp_nb in kept:
                    new_lp_b = lp_total + log_p_blank
                    new_lp_nb = _NEG_INF
                    if text:
                        last_ch = text[-1]
                        last_idx = char_to_idx.get(last_ch)
                        if last_idx is not None and lp_nb > _NEG_INF:
                            rc = row[last_idx]
                            if rc > _NEG_INF:
                                new_lp_nb = lp_nb + rc
                    else:
                        last_ch = None

                    entry = curr_get(text)
                    if entry is None:
                        curr[text] = [new_lp_b, new_lp_nb]
                    else:
                        a = entry[0]
                        if new_lp_b > _NEG_INF:
                            entry[0] = (
                                new_lp_b
                                if a == _NEG_INF
                                else (
                                    a + _log1p(_exp(new_lp_b - a))
                                    if a > new_lp_b
                                    else new_lp_b + _log1p(_exp(a - new_lp_b))
                                )
                            )
                        a = entry[1]
                        if new_lp_nb > _NEG_INF:
                            entry[1] = (
                                new_lp_nb
                                if a == _NEG_INF
                                else (
                                    a + _log1p(_exp(new_lp_nb - a))
                                    if a > new_lp_nb
                                    else new_lp_nb + _log1p(_exp(a - new_lp_nb))
                                )
                            )

                    for c, lp_c in top_char_items:
                        base_lp = lp_b if (last_ch == c) else lp_total
                        if base_lp == _NEG_INF:
                            continue
                        ext_lp_nb = base_lp + lp_c
                        nt = text + c
                        entry = curr_get(nt)
                        if entry is None:
                            curr[nt] = [_NEG_INF, ext_lp_nb]
                        else:
                            a = entry[1]
                            entry[1] = (
                                ext_lp_nb
                                if a == _NEG_INF
                                else (
                                    a + _log1p(_exp(ext_lp_nb - a))
                                    if a > ext_lp_nb
                                    else ext_lp_nb + _log1p(_exp(a - ext_lp_nb))
                                )
                            )
                prev = curr
            else:
                # Collapse the entire contiguous blank-skip run in O(len(prev)) instead of per frame.
                next_t = int(active_indices[act_pos]) if act_pos < n_act else num_timesteps
                sum_blank = float(lp_blank_arr[t:next_t].sum())
                t = next_t
                kept = _prune_beams(prev, eff_beam, beam_rel_prune)
                prev = {text: [tot + sum_blank, _NEG_INF] for tot, text, _b, _nb in kept}

        scored: List[Tuple[str, float, float]] = []
        for text, (lp_b, lp_nb) in prev.items():
            total_lp = _log_add(lp_b, lp_nb)
            if math.isinf(total_lp) and total_lp < 0:
                continue
            norm_lp = total_lp / max(1, len(text))
            scored.append((text, float(total_lp), float(norm_lp)))
        out_batches.append(scored if scored else [('', 0.0, 0.0)])
    return out_batches


def ctc_prefix_beam_search_top_k(
    predictions: np.ndarray,
    chars: List[str],
    beam_width: int = 10,
    *,
    blank_skip_threshold: float = 0.995,
    top_k_chars: int = 10,
    top_k: int = 5,
    writer_lexicon: Optional[Union[set, frozenset]] = None,
    writer_bonus: float = 0.0,
    char_rel_prune: Optional[float] = DEFAULT_CHAR_REL_PRUNE,
    beam_rel_prune: Optional[float] = DEFAULT_BEAM_REL_PRUNE,
) -> List[List[Tuple[str, float]]]:
    """Decode CTC predictions with prefix beam search, returning top-K length-normalized log-probs.

    predictions: shape (T, B, C) containing probabilities or raw logits; index 0 is blank.
    Returns a list of length B, each holding up to ``top_k`` ``(text, length_normalized_log_prob)``
    pairs ranked highest-first. Set ``char_rel_prune=None`` / ``beam_rel_prune=None`` to disable
    relative pruning.
    """
    eff_top_k = max(1, int(top_k))
    raw_batches = _ctc_prefix_beam_search_core(
        predictions,
        chars,
        beam_width=beam_width,
        blank_skip_threshold=blank_skip_threshold,
        top_k_chars=top_k_chars,
        char_rel_prune=char_rel_prune,
        beam_rel_prune=beam_rel_prune,
    )
    wlex = writer_lexicon if (writer_lexicon and writer_bonus > 0.0) else None
    res: List[List[Tuple[str, float]]] = []
    for candidates in raw_batches:
        scored: List[Tuple[str, float]] = []
        for text, _raw_lp, norm_lp in candidates:
            score = norm_lp
            if wlex is not None and text.strip():
                parts = text.split()
                hits = sum(
                    1
                    for tok in parts
                    if (core := tok.strip(".,;:!?\"'()[]{}"))
                    and not any(ch.isdigit() for ch in core)
                    and core.casefold() in wlex
                )
                if hits:
                    score += min(
                        float(writer_bonus) * 2.0,
                        float(writer_bonus) * (hits / max(1, len(parts))),
                    )
            scored.append((text, float(score)))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        res.append(scored[:eff_top_k] if scored else [('', 0.0)])
    return res


def ctc_prefix_beam_search(
    predictions: np.ndarray,
    chars: List[str],
    beam_width: int = 10,
    *,
    blank_skip_threshold: float = 0.995,
    top_k_chars: int = 10,
    return_top_k: int = 1,
    char_rel_prune: Optional[float] = DEFAULT_CHAR_REL_PRUNE,
    beam_rel_prune: Optional[float] = DEFAULT_BEAM_REL_PRUNE,
):
    """CTC prefix beam search.

    When ``return_top_k == 1`` (default), returns ``List[Tuple[str, Optional[float]]]`` with
    length-normalized probability in ``[0, 1]`` (``None`` for empty strings) for backwards
    compatibility with ``ctc_best_path_with_conf``.
    When ``return_top_k > 1``, delegates to ``ctc_prefix_beam_search_top_k`` and returns
    ``List[List[Tuple[str, float]]]`` in log space.
    """
    if return_top_k > 1:
        return ctc_prefix_beam_search_top_k(
            predictions,
            chars,
            beam_width=beam_width,
            blank_skip_threshold=blank_skip_threshold,
            top_k_chars=top_k_chars,
            top_k=return_top_k,
            char_rel_prune=char_rel_prune,
            beam_rel_prune=beam_rel_prune,
        )
    top_lists = ctc_prefix_beam_search_top_k(
        predictions,
        chars,
        beam_width=beam_width,
        blank_skip_threshold=blank_skip_threshold,
        top_k_chars=top_k_chars,
        top_k=1,
        char_rel_prune=char_rel_prune,
        beam_rel_prune=beam_rel_prune,
    )
    out: List[Tuple[str, Optional[float]]] = []
    for candidates in top_lists:
        if not candidates or not candidates[0][0]:
            out.append(('', None))
        else:
            text, norm_lp = candidates[0]
            conf = float(min(1.0, max(0.0, math.exp(norm_lp))))
            out.append((text, conf))
    return out


def ctc_best_path_with_spans(
    predictions: np.ndarray,
    chars: List[str],
) -> List[Tuple[str, Optional[float], List[Tuple[str, float, int, int]]]]:
    """Decode CTC best path together with line confidence and word-level timestep spans.

    Returns a list of ``(full_text, line_mean_conf, word_spans)`` per batch item, where each
    word span is ``(word_text, word_mean_peak_conf, start_t, end_t)`` with exclusive ``end_t``.
    """
    num_batches = int(predictions.shape[1])
    num_classes = int(predictions.shape[2])
    max_char_idx = min(len(chars), num_classes - 1)
    res: List[Tuple[str, Optional[float], List[Tuple[str, float, int, int]]]] = []

    for batch_idx in range(num_batches):
        if predictions.shape[0] == 0 or max_char_idx <= 0:
            res.append(('', None, []))
            continue

        probs = _to_probs(predictions[:, batch_idx, :])
        best_path = np.argmax(probs, axis=1)

        decoded_chars: List[str] = []
        char_confs: List[float] = []
        word_spans: List[Tuple[str, float, int, int]] = []
        cur_chars: List[str] = []
        cur_confs: List[float] = []
        cur_start: Optional[int] = None
        cur_end: int = 0

        pos = 0
        for c, group in groupby(best_path):
            length = sum(1 for _ in group)
            start_t = pos
            end_t = pos + length
            pos = end_t
            if c == 0 or c > max_char_idx:
                continue
            ch = chars[c - 1]
            peak_prob = float(np.max(probs[start_t:end_t, c]))
            decoded_chars.append(ch)
            char_confs.append(peak_prob)
            if ch.isspace():
                if cur_chars and cur_start is not None:
                    word_spans.append((''.join(cur_chars), float(np.mean(cur_confs)), cur_start, cur_end))
                    cur_chars = []
                    cur_confs = []
                    cur_start = None
            else:
                if cur_start is None:
                    cur_start = start_t
                cur_chars.append(ch)
                cur_confs.append(peak_prob)
                cur_end = end_t

        if cur_chars and cur_start is not None:
            word_spans.append((''.join(cur_chars), float(np.mean(cur_confs)), cur_start, cur_end))

        full_text = ''.join(decoded_chars).strip()
        line_conf = float(np.mean(char_confs)) if char_confs else None
        res.append((full_text, line_conf, word_spans))

    return res


def ctc_prefix_beam_search_raw_top_k(
    predictions: np.ndarray,
    chars: List[str],
    beam_width: int = 20,
    *,
    blank_skip_threshold: float = 0.995,
    top_k_chars: int = 10,
    top_k: int = 20,
    char_rel_prune: Optional[float] = DEFAULT_CHAR_REL_PRUNE,
    beam_rel_prune: Optional[float] = DEFAULT_BEAM_REL_PRUNE,
) -> List[List[Tuple[str, float, float]]]:
    """Prefix beam search returning `(text, raw_total_lp, length_norm_lp)` sorted by `raw_total_lp`.

    Near-tie lexicon margin and OOV penalties MUST operate on unnormalized `raw_total_lp`
    (not length-normalized scores) so multi-character substitutions are compared on the true
    sequence log-probability scale. Set ``char_rel_prune=None`` / ``beam_rel_prune=None`` to
    disable relative pruning.
    """
    eff_top_k = max(1, int(top_k))
    raw_batches = _ctc_prefix_beam_search_core(
        predictions,
        chars,
        beam_width=beam_width,
        blank_skip_threshold=blank_skip_threshold,
        top_k_chars=top_k_chars,
        char_rel_prune=char_rel_prune,
        beam_rel_prune=beam_rel_prune,
    )
    res: List[List[Tuple[str, float, float]]] = []
    for scored in raw_batches:
        scored.sort(key=lambda kv: kv[1], reverse=True)
        res.append(scored[:eff_top_k] if scored else [('', 0.0, 0.0)])
    return res


_EDGE_PUNCT = ".,;:!?\"'()[]{}“”‘’"
_SKIP_TOKENS = frozenset("/_@\\<>=$%^&*+#~`")


def _is_lexicon_checkable_word(raw_token: str) -> Optional[str]:
    """Return lowercased word core if token should be OOV-checked, else None (protected)."""
    core = raw_token.strip(_EDGE_PUNCT)
    if len(core) < 2:
        return None
    if any(ch.isdigit() or ch in _SKIP_TOKENS for ch in core):
        return None
    # Skip internal hyphens/periods/apostrophes? Wait: keep simple alpha check and protect
    # ALL-CAPS acronyms (len >= 2) and inner capitals (camelCase / PascalCase like AngularJS).
    if core.isupper():
        return None
    if any(ch.isupper() for ch in core[1:]):
        return None
    if not core.isalpha():
        return None
    return core.casefold()


def rescore_beams_near_tie_lexicon(
    beams_raw: List[Tuple[str, float, float]],
    lexicon: Union[set, frozenset],
    *,
    margin: float = 3.0,
    oov_penalty: float = 5.0,
    session_lexicon: Optional[Union[set, frozenset]] = None,
) -> List[Tuple[str, float, float]]:
    """Re-rank near-tie CTC beams by penalizing unprotected OOV alphabetic words.

    Only beams whose unnormalized `raw_total_lp` is within `margin` nats of `beams_raw[0][1]`
    may replace the acoustic winner. Prevents OOV-evasion mutations (e.g. `Klondykes` ->
    `KIondykes` or `Pahmud` -> `PahmuD`) by treating protected inner-cap/acronym/symbol
    tokens as exempt ONLY when that exact token was already present in the acoustic winner
    (or when it is a clean alpha word matching a known lexicon entry). Preserves each beam's
    original `(raw_lp, norm_lp)` so downstream confidence reflects true acoustic probability.
    """
    if len(beams_raw) <= 1 or not lexicon or oov_penalty <= 0.0:
        return list(beams_raw)
    non_empty = [b for b in beams_raw if b[0].strip()]
    if len(non_empty) <= 1:
        return list(beams_raw)

    base_text = non_empty[0][0]
    base_raw_tokens = {tok.strip(_EDGE_PUNCT) for tok in base_text.split()}
    base_keys = {k for tok in base_text.split() if (k := _is_lexicon_checkable_word(tok)) is not None}
    best_raw = non_empty[0][1]
    sess = session_lexicon or ()
    rescored: List[Tuple[float, float, Tuple[str, float, float]]] = []
    out_of_margin: List[Tuple[str, float, float]] = []

    for idx, item in enumerate(non_empty):
        text, raw_lp, _norm_lp = item
        if idx > 0 and (best_raw - raw_lp) > margin:
            out_of_margin.append(item)
            continue
        oov = 0
        for tok in text.split():
            core = tok.strip(_EDGE_PUNCT)
            if not core:
                continue
            key = _is_lexicon_checkable_word(tok)
            if key is None:
                # Only exempt protected tokens if the acoustic winner itself produced them;
                # otherwise a bogus mutation like `Klondykes` -> `KIondykes` or `tracher` -> `trache-`
                # would evade the OOV penalty and falsely beat the acoustic winner.
                if idx > 0 and core not in base_raw_tokens:
                    stripped = core.rstrip("-").casefold()
                    if not (core.isalpha() and stripped in lexicon):
                        oov += 1
                    elif stripped in base_keys or (len(core) >= 2 and any(c.isupper() for c in core[1:])):
                        oov += 1
                continue
            if key not in lexicon and key not in sess:
                oov += 1
        adj = raw_lp - oov_penalty * oov
        rescored.append((adj, raw_lp, item))

    rescored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in rescored] + out_of_margin
