"""Freeze a set of real handwritten lines before anything is tuned on it (spec 024).

    uv --directory backend run python ../eval/freeze_real_set.py --source <folder> --name real_notes_val --train <images>

Give absolute paths: a relative one is resolved under backend/. Inside the repository only eval/data/ is allowed.

<folder> holds the images and lines.jsonl: one {"id", "image", "text", "writer", "page"} per line. The manifest
(IDs, hashes, writers, pages, counts; no text) goes to eval/data/real/, which is gitignored. Never commit real
pages or their manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "eval")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
from splits import REAL_SETS  # noqa: E402

from docdigitize import metrics  # noqa: E402

MINIMUM = {"real_notes_val": 300, "personal_test": 100}
NEAR_DISTANCE = 0.30  # chosen on rendered lines; not checked on photographed handwriting
NEAR_PREFIX = "near:"
HASH_FORMS = re.compile(r"[0-9a-f]{64}|near:[0-9a-f]{288}")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if image is None:
        raise ValueError(f"cannot read the image {path.name}")
    return image


def exact_hash(image: np.ndarray) -> str:
    """The digest the trainer uses for image records (htr_datasets), so bundle hashes can be compared."""
    arr = np.ascontiguousarray(image)
    return hashlib.sha256(f"{arr.shape}|{arr.dtype}".encode("ascii") + arr.tobytes()).hexdigest()


def near_hash(image: np.ndarray) -> str | None:
    """Where the strokes are, after cropping to the ink and stretching the contrast; None for a blank image."""
    low, high = np.percentile(image, (1, 99))
    if high - low < 32:
        return None
    flat = np.clip((image.astype(np.float32) - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    _, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rows, cols = np.flatnonzero((ink > 0).sum(axis=1) >= 2), np.flatnonzero((ink > 0).sum(axis=0) >= 2)
    if not rows.size or not cols.size:
        return None
    crop = flat[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    crop = cv2.GaussianBlur(crop, (0, 0), max(0.3, crop.shape[0] * 0.03))
    step = np.diff(cv2.resize(crop, (49, 12), interpolation=cv2.INTER_AREA).astype(np.int16), axis=1)
    return NEAR_PREFIX + np.packbits(np.concatenate([step > 12, step < -12])).tobytes().hex()


def image_hashes(image: np.ndarray) -> set[str]:
    """Both hashes of one training image, as ``freeze`` takes them in ``train_hashes``."""
    near = near_hash(image)
    return {exact_hash(image)} | ({near} if near else set())


def _near_bits(hashes) -> list[int]:
    return [int(h[len(NEAR_PREFIX):], 16) for h in hashes if h.startswith(NEAR_PREFIX)]


def _is_near(bits: int, others: list[int]) -> bool:
    return any((bits ^ o).bit_count() <= NEAR_DISTANCE * (bits | o).bit_count() for o in others)


def read_source(source: Path) -> list[dict]:
    """The lines of a source folder, each with its pixels and hashes. Labels are kept exactly as stored."""
    root = Path(source).resolve()
    listing = root / "lines.jsonl"
    if not listing.is_file():
        raise ValueError(f"{root.name}: no lines.jsonl")
    lines: list[dict] = []
    seen: set[str] = set()
    for number, raw in enumerate(listing.read_text(encoding="utf-8").split("\n"), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError(f"lines.jsonl line {number}: not an object")
        for key, types in (("id", (str, int)), ("image", (str,)), ("text", (str,)), ("writer", (str, int)),
                           ("page", (str, int))):
            value = row.get(key)
            if not isinstance(value, types) or isinstance(value, bool) or not str(value).strip():
                raise ValueError(f"lines.jsonl line {number}: {key} is missing, empty or not a "
                                 f"{' or '.join(t.__name__ for t in types)}")
        line_id = str(row["id"])
        if line_id in seen:
            raise ValueError(f"{line_id}: repeated id")
        seen.add(line_id)
        path = (root / str(row["image"])).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"{line_id}: image is missing or outside the source folder")
        image = read_image(path)
        near = near_hash(image)
        if near is None:
            raise ValueError(f"{line_id}: blank image")
        text = row["text"]
        lines.append({"id": line_id, "image": row["image"], "writer": str(row["writer"]).strip(),
                      "page": str(row["page"]).strip(), "sha256": exact_hash(image), "near": near,
                      "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text": text})
    return lines


def _other_sets(out: Path, name: str) -> list[dict]:
    return [json.loads((out / f"{other}.json").read_text(encoding="utf-8"))
            for other in REAL_SETS if other != name and (out / f"{other}.json").is_file()]


def _check_hashes(hashes, where: str) -> None:
    bad = [h for h in hashes if not isinstance(h, str) or not HASH_FORMS.fullmatch(h)]
    if bad:
        raise ValueError(f"{where}: not a hash: {str(bad[0])[:40]!r} (want 64 hex characters, or near: and 288)")


def _require_outside_repository(path: Path, what: str) -> None:
    full, root = Path(path).resolve(), ROOT.resolve()
    if full.is_relative_to(root) and not full.is_relative_to(root / "eval" / "data"):
        raise ValueError(f"{what} {full} is inside the repository; real pages may only be under eval/data/")


def counts_of(lines: list[dict]) -> dict:
    return {"lines": len(lines), "writers": len({x["writer"] for x in lines}),
            "pages": len({(x["writer"], x["page"]) for x in lines})}


def freeze(source: Path, out: Path, name: str, train_hashes: set[str], minimum: int, *,
           allow_no_near: bool = False) -> dict:
    """Write ``out/<name>.json`` and return it. Nothing is written if any check fails."""
    if name not in REAL_SETS:
        raise ValueError(f"name must be one of {', '.join(REAL_SETS)}, not {name!r}")
    _check_hashes(train_hashes, "train_hashes")
    checked = {"exact": sum(not h.startswith(NEAR_PREFIX) for h in train_hashes),
               "near": sum(h.startswith(NEAR_PREFIX) for h in train_hashes)}
    if not checked["near"] and not allow_no_near:
        raise ValueError("no near hashes of training images, so re-saved copies would pass; "
                         "give them, or allow this explicitly (--allow-no-near)")
    _require_outside_repository(source, "the source folder")
    _require_outside_repository(out, "the output folder")
    out = Path(out)
    target = out / f"{name}.json"
    if target.exists():
        raise ValueError(f"{name} is already frozen in {out}; a frozen set is not overwritten")
    lines = read_source(source)
    if len(lines) < minimum:
        raise ValueError(f"{name} needs at least {minimum} lines, found {len(lines)}")

    others = [line for manifest in _other_sets(out, name) for line in manifest["lines"]]
    other_pages = {(x["writer"], x["page"]) for x in others}
    other_exact = {x["sha256"] for x in others}
    other_near = _near_bits(x["near"] for x in others)
    train_near = _near_bits(train_hashes)
    exact_seen: set[str] = set()
    for line in lines:
        bits = _near_bits([line["near"]])[0]
        if line["sha256"] in exact_seen:
            raise ValueError(f"{line['id']}: the same image is listed twice")
        exact_seen.add(line["sha256"])
        if line["sha256"] in train_hashes or line["file_sha256"] in train_hashes or _is_near(bits, train_near):
            raise ValueError(f"{line['id']}: the image is the same as or near a training image")
        if (line["writer"], line["page"]) in other_pages:
            raise ValueError(f"{line['id']}: its page is already in the other set")
        if line["sha256"] in other_exact or _is_near(bits, other_near):
            raise ValueError(f"{line['id']}: the same or a near image is already in the other set")

    non_ascii = []
    for line in lines:
        odd = sorted({f"U+{ord(c):04X}" for c in line["text"] if not " " <= c <= "~"})
        if odd:
            non_ascii.append({"id": line["id"], "codepoints": odd})
    manifest = {
        "name": name, "version": 1, "near_distance": NEAR_DISTANCE, "minimum": minimum,
        "train_hashes_checked": checked,
        "counts": counts_of(lines),
        "non_ascii": non_ascii,
        "lines": [{k: v for k, v in line.items() if k not in ("text", "file_sha256")} for line in lines],
    }
    out.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def cer_interval(items: list[dict], hyps: list[str], *, samples: int = 2000, seed: int = 0) -> dict:
    """Pooled CER with a 95% bootstrap interval over writers, or over pages when there is one writer."""
    writers = {it["writer"] for it in items}
    by = "writer" if len(writers) > 1 else "page"
    groups: dict[object, list[int]] = {}
    for item, hyp in zip(items, hyps, strict=True):
        ref, out = metrics.canonical(item["raw"]), metrics.canonical(hyp)
        total = groups.setdefault(item["writer"] if by == "writer" else (item["writer"], item["page"]), [0, 0])
        total[0] += Levenshtein.distance(ref, out)
        total[1] += len(ref)
    counts = np.array(list(groups.values()), dtype=np.float64)
    if not groups:
        return {"cer": None, "low": None, "high": None, "by": by, "groups": 0, "writers": 0}
    cer = counts[:, 0].sum() / max(1.0, counts[:, 1].sum())
    low = high = None
    if len(counts) > 1:
        picks = np.random.default_rng(seed).integers(0, len(counts), (samples, len(counts)))
        totals = counts[picks].sum(axis=1)
        low, high = (round(float(v), 4) for v in np.percentile(totals[:, 0] / np.maximum(1.0, totals[:, 1]), (2.5, 97.5)))
    return {"cer": round(float(cer), 4), "low": low, "high": high, "by": by, "groups": len(counts),
            "writers": len(writers)}


def _training_hashes(folders: list[Path], files: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for file in files:
        listed = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(listed, list) or not listed:
            raise ValueError(f"{file.name}: want a non-empty JSON list of hashes")
        _check_hashes(listed, file.name)
        hashes |= set(listed)
    for folder in folders:
        images = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]
        if not images:
            raise ValueError(f"{folder}: no images")
        for path in images:
            hashes |= image_hashes(read_image(path)) | {hashlib.sha256(path.read_bytes()).hexdigest()}
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--name", choices=REAL_SETS, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "data" / "real")
    ap.add_argument("--train", type=Path, action="append", default=[], help="folder of training images")
    ap.add_argument("--train-hashes", type=Path, action="append", default=[], help="JSON list of training hashes")
    ap.add_argument("--no-training-data", action="store_true", help="freeze without a training-leakage check")
    ap.add_argument("--allow-no-near", action="store_true", help="accept exact hashes only (re-saved copies pass)")
    ap.add_argument("--minimum", type=int)
    args = ap.parse_args()
    if not (args.train or args.train_hashes or args.no_training_data):
        ap.error("give --train or --train-hashes, or say --no-training-data")
    try:
        manifest = freeze(args.source, args.out, args.name, _training_hashes(args.train, args.train_hashes),
                          MINIMUM[args.name] if args.minimum is None else args.minimum,
                          allow_no_near=args.allow_no_near or args.no_training_data)
    except ValueError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in manifest.items() if k != "lines"}, indent=1))
    print(f"manifest sha256: {hashlib.sha256((args.out / f'{args.name}.json').read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
