"""Build the word 3-gram model for the CRNN beam search (SC-014-08), on a CPU, without KenLM's tools.

    uv --directory backend run python ../models/build_lm.py \
        --text wiki.train.raw books/*.txt \
        --held-out ../eval/data/iam_validation ../eval/data/iam_test \
        --out ../models/lm/words.arpa.gz --prune 1 2

- Text keeps its case. Punctuation is split off the way the decoder splits it (`detok.split_punctuation`).
- Numbers and codes are counted as the classes `<num>` and `<code>`; the decoder does the same.
- Sentences that share 8 words in a row with a held-out transcript (or a whole shorter line of 5+ words)
  are dropped, so the model cannot have read the evaluation text.
- Sentences are pieces of lines here: no start or end symbols are modelled.
- Interpolated modified Kneser-Ney. Pruned n-grams give their probability to the back-off, so every
  context still sums to one.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import unicodedata
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline")]

from docdigitize.detok import detokenize, split_punctuation  # noqa: E402
from htr_pipeline.reader.lm import word_class  # noqa: E402

BITS = 21  # three word ids fit in one int64
MASK = (1 << BITS) - 1
OVERLAP_WORDS = 8
SHORT_LINE_WORDS = 5

_FOLD = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                       "\u2026": "...", "\u00a0": " ", "_": " "})
_SENTENCE_RE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')]))\s+(?=[\"'(]?[A-Z])")
_GUTENBERG_RE = re.compile(r"\*\*\* ?START OF.*?\*\*\*(.*?)(?:\*\*\* ?END OF|\Z)", re.DOTALL)


def sentences(raw: str) -> Iterator[str]:
    """Clean sentences from WikiText (raw or tokenized), a Gutenberg book, or plain text."""
    book = _GUTENBERG_RE.search(raw)
    if book:
        paragraphs: Iterable[str] = re.split(r"\n\s*\n", book.group(1))
    else:
        paragraphs = raw.splitlines()
    for para in paragraphs:
        para = re.sub(r" @([-,.])@ ", r"\1", " ".join(para.split()))
        if not para or re.match(r"= .* =$", para):
            continue
        for sent in _SENTENCE_RE.split(detokenize(para.translate(_FOLD))):
            sent = "".join(c for c in unicodedata.normalize("NFKD", sent) if not unicodedata.combining(c))
            if "<unk>" in sent or any(not " " <= c <= "~" for c in sent) or not any(c.islower() for c in sent):
                continue
            yield sent


def model_words(sentence: str) -> list[str]:
    return [word_class(w) or w for w in split_punctuation(sentence).split()]


def _plain_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", detokenize(text).casefold().replace("'", ""))


class HeldOut:
    """Word sequences of evaluation transcripts."""

    def __init__(self, transcripts: Iterable[str]) -> None:
        self.runs: dict[int, set[tuple[str, ...]]] = {}
        for text in transcripts:
            words = _plain_words(text)
            size = min(OVERLAP_WORDS, len(words))
            if size < SHORT_LINE_WORDS:
                continue
            seqs = self.runs.setdefault(size, set())
            seqs.update(tuple(words[i:i + size]) for i in range(len(words) - size + 1))

    def overlaps(self, sentence: str) -> bool:
        words = _plain_words(sentence)
        return any(tuple(words[i:i + n]) in seqs for n, seqs in self.runs.items() for i in range(len(words) - n + 1))


def _discounts(counts: np.ndarray) -> np.ndarray:
    """D1, D2, D3+ of modified Kneser-Ney, kept below the count they apply to."""
    n1, n2, n3, n4 = (int((counts == k).sum()) for k in (1, 2, 3, 4))
    if not (n1 and n2 and n3 and n4):
        return np.array([0.0, 0.5, 0.75, 0.9])
    y = n1 / (n1 + 2 * n2)
    d = [1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3]
    return np.array([0.0, *(min(max(v, 0.05), k - 0.05) for k, v in enumerate(d, start=1))])


def _level(keys: np.ndarray, counts: np.ndarray, kept: np.ndarray):
    """Discounted probabilities of the kept n-grams, their contexts, and each context's back-off weight."""
    ctx, ctx_of = np.unique(keys >> BITS, return_inverse=True)
    total = np.bincount(ctx_of, weights=counts)
    disc = _discounts(counts)[np.minimum(counts, 3)]
    prob = np.where(kept, (counts - disc) / total[ctx_of], 0.0)
    gamma = 1.0 - np.bincount(ctx_of, weights=prob)
    return prob, ctx, ctx_of, np.maximum(gamma, 1e-12)


def estimate(ids: np.ndarray, n_words: int, prune: tuple[int, int] = (0, 0)):
    """``ids`` is the corpus with 0 for sentence breaks and unknown words, 1..n_words otherwise.

    Returns unigram probabilities ``p1`` (index 0 is <unk>) and, for orders 2 and 3, sorted keys with their
    probabilities, plus the back-off weights of words and of kept word pairs.
    """
    a = np.concatenate(([0], ids.astype(np.int64)))
    pair = (a[:-1] << BITS) | a[1:]
    ok2 = a[1:] > 0
    left2 = np.unique(pair[ok2])                       # distinct (left, w), left may be a break
    ok3 = (a[1:-1] > 0) & (a[2:] > 0)
    tri_all, tri_counts = np.unique(((a[:-2] << (2 * BITS)) | pair[1:])[ok3], return_counts=True)
    del pair

    c1 = np.bincount(left2 & MASK, minlength=n_words + 1)
    d1 = _discounts(c1[1:])[np.minimum(c1, 3)]
    p1 = np.where(c1 > 0, (c1 - d1) / c1.sum(), 0.0)
    p1 += (1.0 - p1.sum()) / (n_words + 1)

    bi, c2 = np.unique(tri_all & ((1 << (2 * BITS)) - 1), return_counts=True)
    has_left = tri_all >> (2 * BITS) > 0
    tri, c3 = tri_all[has_left], tri_counts[has_left]
    keep3 = c3 > prune[1]
    keep2 = c2 > prune[0]
    # a kept triple needs its first pair (to hold the back-off) and its last pair (to back off to)
    keep2[np.searchsorted(bi, np.unique(tri[keep3] >> BITS))] = True
    keep2[np.searchsorted(bi, np.unique(tri[keep3] & ((1 << (2 * BITS)) - 1)))] = True

    prob2, ctx2, of2, gamma2 = _level(bi, c2, keep2)
    p2 = prob2 + gamma2[of2] * p1[bi & MASK]
    bo1 = np.ones(n_words + 1)
    bo1[ctx2] = gamma2
    prob3, ctx3, of3, gamma3 = _level(tri, c3, keep3)
    p3 = prob3 + gamma3[of3] * p2[np.searchsorted(bi, tri & ((1 << (2 * BITS)) - 1))]
    bo2 = np.ones(len(bi))
    has_child = np.zeros(len(ctx3), dtype=bool)
    has_child[of3[keep3]] = True
    bo2[np.searchsorted(bi, ctx3[has_child])] = gamma3[has_child]
    return p1, bo1, (bi[keep2], p2[keep2], bo2[keep2]), (tri[keep3], p3[keep3])


def write_arpa(path: Path, words: list[str], model) -> dict[str, int]:
    """``words[i]`` is the word with id i; ``words[0]`` is <unk>."""
    p1, bo1, (bi, p2, bo2), (tri, p3) = model
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    sizes = {"1": len(words) + 2, "2": len(bi), "3": len(tri)}
    with opener(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write("\\data\\\n" + "".join(f"ngram {n}={k}\n" for n, k in sizes.items()))
        f.write("\n\\1-grams:\n-99\t<s>\n-99\t</s>\n")
        for w, p, b in zip(words, np.log10(p1).tolist(), np.log10(bo1).tolist(), strict=True):
            f.write(f"{p:.5f}\t{w}\t{b:.5f}\n")
        f.write("\n\\2-grams:\n")
        for k, p, b in zip(bi.tolist(), np.log10(p2).tolist(), np.log10(bo2).tolist(), strict=True):
            tail = f"\t{b:.5f}" if b else ""
            f.write(f"{p:.5f}\t{words[k >> BITS]} {words[k & MASK]}{tail}\n")
        f.write("\n\\3-grams:\n")
        for k, p in zip(tri.tolist(), np.log10(p3).tolist(), strict=True):
            f.write(f"{p:.5f}\t{words[k >> 2 * BITS]} {words[(k >> BITS) & MASK]} {words[k & MASK]}\n")
        f.write("\n\\end\\\n")
    return sizes


def encode(sents: Iterable[str], held_out: HeldOut, *, min_count: int, max_words: int) -> tuple[np.ndarray, list[str], dict]:
    vocab: dict[str, int] = {"\n": 0}
    ids = array("i")
    stats = {"sentences": 0, "dropped_overlap": 0}
    for sent in sents:
        if held_out.overlaps(sent):
            stats["dropped_overlap"] += 1
            continue
        ids.extend(vocab.setdefault(w, len(vocab)) for w in model_words(sent))
        ids.append(0)
        stats["sentences"] += 1
        if len(ids) >= max_words:
            break
    arr = np.frombuffer(ids, dtype=np.int32) if len(ids) else np.zeros(0, np.int32)
    counts = np.bincount(arr, minlength=len(vocab))
    counts[0] = 0
    keep = np.flatnonzero(counts >= min_count)
    if len(keep) > MASK - 1:
        raise SystemExit(f"{len(keep):,} words is more than {MASK - 1:,}; raise --min-count")
    remap = np.zeros(len(vocab), dtype=np.int64)
    remap[keep] = np.arange(1, len(keep) + 1)
    names = list(vocab)
    stats |= {"words": int(counts.sum()), "vocabulary": len(keep)}
    return remap[arr], ["<unk>", *(names[i] for i in keep.tolist())], stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--text", nargs="+", type=Path, required=True)
    ap.add_argument("--held-out", nargs="+", type=Path, required=True, help="folders of evaluation transcripts (.txt)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--prune", nargs=2, type=int, default=(1, 2), metavar=("PAIRS", "TRIPLES"),
                    help="drop pairs and triples seen this often or less")
    ap.add_argument("--max-words", type=int, default=60_000_000, help="stop reading here; ~60 bytes of memory per word")
    args = ap.parse_args()

    transcripts = [p for folder in args.held_out for p in sorted(folder.glob("*.txt"))]
    if not transcripts:
        raise SystemExit("--held-out has no transcripts; without them the overlap check would mean nothing")
    held_out = HeldOut(p.read_text(encoding="utf-8") for p in transcripts)
    sents = (s for path in args.text for s in sentences(path.read_text(encoding="utf-8", errors="ignore")))
    ids, words, stats = encode(sents, held_out, min_count=args.min_count, max_words=args.max_words)
    sizes = write_arpa(args.out, words, estimate(ids, len(words) - 1, tuple(args.prune)))
    info = {"sources": [p.name for p in args.text], "held_out_transcripts": len(transcripts), "min_count": args.min_count,
            "prune": list(args.prune), **stats, "ngrams": sizes}
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
