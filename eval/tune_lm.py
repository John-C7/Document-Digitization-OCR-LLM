"""Choose the language-model weights and apply Gate 1 of Spec 014. Never touches a test line.

    uv --directory backend run python ../eval/tune_lm.py --lm ../models/lm/words.arpa.gz --fonts-dir <fonts>

Sweeps alpha and beta on IAM validation half B and the Hard-ASCII validation set, against the plain beam.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline"), str(ROOT / "eval"), str(ROOT / "models")]

import numpy as np  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
from score_reader import CACHE, Reader, load_items  # noqa: E402
from splits import require_tuning_items  # noqa: E402

from docdigitize import metrics  # noqa: E402
from docdigitize.detok import detokenize, split_punctuation  # noqa: E402

MAX_HARD_ASCII_CER_RISE = 0.0005


def edit_counts(refs: list[str], hyps: list[str]) -> np.ndarray:
    """Per line, in joined punctuation: character edits, characters, word edits, words."""
    rows = []
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = metrics.canonical(detokenize(ref)), metrics.canonical(detokenize(hyp))
        rows.append((Levenshtein.distance(r, h), len(r), Levenshtein.distance(r.split(), h.split()), len(r.split())))
    return np.array(rows, dtype=float).reshape(-1, 4)


def rates(counts: np.ndarray) -> tuple[float, float]:
    c = counts.sum(axis=0)
    return c[0] / c[1], c[2] / c[3]


def change_interval(base: np.ndarray, new: np.ndarray, *, rounds: int = 10_000, seed: int = 14, column: int = 2) -> tuple[float, float]:
    """95% interval of the pooled WER change (CER with ``column=0``), resampling lines in pairs."""
    pick = np.random.default_rng(seed).multinomial(len(base), np.full(len(base), 1 / len(base)), size=rounds)
    change = (pick @ (new[:, column] - base[:, column])) / (pick @ base[:, column + 1])
    low, high = np.quantile(change, (0.025, 0.975))
    return float(low), float(high)


def gate(iam_base: np.ndarray, iam_new: np.ndarray, hard_base: np.ndarray, hard_new: np.ndarray) -> dict:
    (cer0, wer0), (cer1, wer1) = rates(iam_base), rates(iam_new)
    hard0, hard1 = rates(hard_base)[0], rates(hard_new)[0]
    low, high = change_interval(iam_base, iam_new)
    return {
        "iam_val_b": {"cer": [cer0, cer1], "wer": [wer0, wer1], "wer_change_95": [low, high]},
        "hard_ascii_val": {"cer": [hard0, hard1]},
        "passed": bool(high < 0 and cer1 <= cer0 and hard1 - hard0 <= MAX_HARD_ASCII_CER_RISE),
    }


_job: dict = {}


def _start(lm_path: str, chars: list[str], outputs: dict) -> None:
    from htr_pipeline.reader.lm import ArpaModel

    _job.update(lm=ArpaModel(lm_path), chars=chars, outputs=outputs)


def _decode(setting: tuple[str, float, float]) -> list[str]:
    from htr_pipeline.reader.lm import ctc_lm_beam_search

    name, alpha, beta = setting
    return [ctc_lm_beam_search(p, _job["chars"], _job["lm"], alpha=alpha, beta=beta, top_k=1,
                               split_words=lambda w: split_punctuation(w).split())[0][0].text.strip()
            for p in _job["outputs"][name]]


def main() -> int:
    from htr_pipeline.reader.ctc import ctc_prefix_beam_search

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--fonts-dir", type=Path, required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.35, 0.5, 0.7])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--workers", type=int, default=3, help="each worker holds its own copy of the model")
    args = ap.parse_args()

    reader = Reader(args.model_dir)
    refs, outputs, base = {}, {}, {}
    for name in ("iam_val_b", "hard_ascii_val"):
        items = load_items(name, args.fonts_dir)
        require_tuning_items(items)
        refs[name] = [it["raw"] for it in items]
        outputs[name] = list(reader.probs(items))
        base[name] = edit_counts(refs[name], [ctc_prefix_beam_search(p, reader.chars)[0][0] for p in outputs[name]])

    grid = [(a, b) for a in args.alphas for b in args.betas]
    jobs = [(name, a, b) for a, b in grid for name in outputs]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(str(args.lm), reader.chars, outputs)) as pool:
        texts = dict(zip(jobs, pool.map(_decode, jobs), strict=True))
    print(f"{len(jobs)} runs in {time.perf_counter() - t0:.0f} s", file=sys.stderr)

    results = []
    for a, b in grid:
        new = {name: edit_counts(refs[name], texts[name, a, b]) for name in outputs}
        results.append({"alpha": a, "beta": b,
                        **gate(base["iam_val_b"], new["iam_val_b"], base["hard_ascii_val"], new["hard_ascii_val"])})
    results.sort(key=lambda r: (not r["passed"], r["iam_val_b"]["wer"][1]))
    best = results[0]
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"lm-sweep-{reader.sha[:8]}.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(best, indent=1))
    print("Gate 1 passed." if best["passed"] else "Gate 1 failed: keep the language model off.")
    print(f"all settings: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
