"""Score one line reader (reader.onnx + reader.json) by itself, in both text views (SC-014-04).

    uv --directory backend run python ../eval/score_reader.py --set iam_test
    uv --directory backend run python ../eval/score_reader.py --set hard_ascii --fonts-dir <fonts>

Two views, never mixed in one comparison:
- spaced: IAM's own text ("affairs . The"), the view v3's published numbers use;
- joined: punctuation as written on the page ("affairs. The"), the view users see.

Predictions go to eval/cache/reader/ (gitignored) so another view can be scored without inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline"), str(ROOT / "eval"), str(ROOT / "models")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from splits import (  # noqa: E402
    HARD_ASCII_TEST_SEED,
    HARD_ASCII_VALIDATION_SEED,
    TEST_ROWS,
    load_validation_split,
    subset_rows,
)

from docdigitize import metrics  # noqa: E402
from docdigitize.detok import detokenize, split_punctuation  # noqa: E402

DATA = ROOT / "eval" / "data"
CACHE = ROOT / "eval" / "cache" / "reader"
SETS = ("iam_test", "iam_subset", "iam_val_a", "iam_val_b", "hard_ascii", "hard_ascii_val")


def text_views(ref_raw: str, hyp: str, *, hyp_spaced: bool) -> dict[str, tuple[str, str]]:
    """(reference, hypothesis) pairs per view. ``ref_raw`` is the transcription as distributed; a reader
    that already writes spaced punctuation is scored on exactly what it wrote."""
    return {
        "spaced": (ref_raw, hyp if hyp_spaced else split_punctuation(hyp)),
        "joined": (detokenize(ref_raw), detokenize(hyp)),
    }


def score_views(refs: list[str], hyps: list[str], *, hyp_spaced: bool) -> dict[str, dict]:
    views = [text_views(r, h, hyp_spaced=hyp_spaced) for r, h in zip(refs, hyps, strict=True)]
    return {name: metrics.pooled([v[name] for v in views]) for name in ("spaced", "joined")}


def load_items(name: str, fonts_dir: Path | None = None) -> list[dict]:
    """Items as {"id", "split", "raw", "image"}; an IAM image is a path, a generated one an array."""
    if name.startswith("hard_ascii"):
        from htr_datasets import generate_hard_ascii_benchmark

        if fonts_dir is None or not any(fonts_dir.glob("*.[to]tf")):
            raise SystemExit("hard_ascii sets need --fonts-dir with the handwriting fonts of the training notebook")
        seed = HARD_ASCII_VALIDATION_SEED if name == "hard_ascii_val" else HARD_ASCII_TEST_SEED
        return [{"id": r["id"], "split": name, "raw": r["text"], "image": r["image"]}
                for r in generate_hard_ascii_benchmark(n=200, seed=seed, fonts_dir=fonts_dir)]
    if name == "iam_subset":
        folder, prefix, rows = DATA / "iam_lines", "iam_test", subset_rows()
    elif name == "iam_test":
        folder, prefix, rows = DATA / "iam_test", "iam_test", list(range(TEST_ROWS))
    else:
        folder, prefix, rows = DATA / "iam_validation", "iam_validation", load_validation_split()[name[-1]]
    missing = [i for i in rows if not (folder / f"{prefix}_{i:04d}.raw.txt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(rows)} lines of {name} are not in {folder}; see eval/fetch_iam_lines.py")
    return [{"id": f"{prefix}_{i:04d}", "split": name, "image": folder / f"{prefix}_{i:04d}.jpg",
             "raw": (folder / f"{prefix}_{i:04d}.raw.txt").read_text(encoding="utf-8").strip()} for i in rows]


class Reader:
    def __init__(self, folder: Path, *, precision: str | None = None) -> None:
        import onnxruntime as ort

        from htr_pipeline.reader import _resolve_reader_precision, _safe_int8_name

        meta_path = folder / "reader.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        resolved_precision = _resolve_reader_precision(precision)
        int8_name = _safe_int8_name(self.meta) if resolved_precision in ("auto", "int8") else None
        if int8_name is not None and (folder / int8_name).is_file():
            self.path = folder / int8_name
        else:
            self.path = folder / "reader.onnx"
        self.chars = self.meta["chars"]
        self.height = int(self.meta.get("input_height") or 48)
        major = int(str(self.meta.get("version") or "0").split(".")[0])
        self.spaced = bool(self.meta.get("spaced_punctuation", self.meta.get("granularity") == "line" and major < 4))
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])

    def probs(self, items: list[dict]) -> Iterator[np.ndarray]:
        """CTC output [T, 1, classes] per item."""
        from htr_pipeline.reader import run_model, transform

        for it in items:
            img = it["image"] if isinstance(it["image"], np.ndarray) else cv2.imread(str(it["image"]), cv2.IMREAD_GRAYSCALE)
            x = transform(img, target_height=self.height)[None, None].astype(np.float32)
            yield run_model(self.session, x)


def main() -> int:
    from htr_pipeline.reader.ctc import ctc_best_path, ctc_prefix_beam_search

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--fonts-dir", type=Path)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--precision", choices=("auto", "int8", "fp32"), default=None)
    args = ap.parse_args()

    reader = Reader(args.model_dir, precision=args.precision)
    items = load_items(args.set, args.fonts_dir)
    greedy, beam = [], []
    t0 = time.perf_counter()
    for k, probs in enumerate(reader.probs(items), start=1):
        greedy.append(ctc_best_path(probs, reader.chars)[0].strip())
        beam.append(ctc_prefix_beam_search(probs, reader.chars, beam_width=args.beam)[0][0].strip())
        if k % 100 == 0:
            print(f"\r{k}/{len(items)}", end="", file=sys.stderr)
    refs = [it["raw"] for it in items]
    report = {
        "set": args.set, "lines": len(items), "model_file": reader.path.name,
        "model_sha256": reader.sha, "beam_width": args.beam,
        "ms_per_line": round((time.perf_counter() - t0) * 1000 / max(1, len(items)), 1),
        "greedy": score_views(refs, greedy, hyp_spaced=reader.spaced),
        "beam": score_views(refs, beam, hyp_spaced=reader.spaced),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{reader.sha[:8]}-{args.set}.json"
    out.write_text(json.dumps({**report, "predictions": [
        {"id": it["id"], "ref": it["raw"], "greedy": g, "beam": b} for it, g, b in zip(items, greedy, beam)
    ]}, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(f"predictions: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
