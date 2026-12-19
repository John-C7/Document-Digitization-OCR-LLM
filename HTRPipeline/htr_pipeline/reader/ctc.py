import math
from dataclasses import dataclass, field
from itertools import groupby
from typing import Dict, List, Optional, Tuple

import numpy as np

_NEG_INF = float("-inf")


def _log_add(a: float, b: float) -> float:
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _to_probs(predictions: np.ndarray) -> np.ndarray:
    """Convert (T, C) probabilities (or raw logits) to probabilities."""
    arr = np.asarray(predictions, dtype=np.float64)
    if arr.size == 0:
        return arr
    row_sums = arr.sum(axis=-1, keepdims=True)
    if np.all(arr >= -1e-6) and np.allclose(row_sums, 1.0, atol=1e-2):
        return np.clip(arr, 0.0, 1.0)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _to_log_probs(predictions: np.ndarray) -> np.ndarray:
    """Convert (T, C) probabilities (or raw logits) safely to log-probabilities."""
    arr = np.asarray(predictions, dtype=np.float64)
    if arr.size == 0:
        return arr
    row_sums = arr.sum(axis=-1, keepdims=True)
    if np.all(arr >= -1e-6) and np.allclose(row_sums, 1.0, atol=1e-2):
        clipped = np.clip(arr, 0.0, 1.0)
        out = np.full_like(clipped, _NEG_INF)
        np.log(clipped, out=out, where=clipped > 0)
        return out
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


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
