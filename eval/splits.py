"""Which IAM rows may be used for what (SC-014-04). Row numbers only: IAM text and images are never committed.

    IAM validation A (488 rows)  checkpoint choice and temperature
    IAM validation B (488 rows)  language-model weights, ROVER weights, cascade, coherence
    IAM test                     scoring only; ``require_tuning_items`` refuses it

Sets of real notes, frozen by eval/freeze_real_set.py (spec 024):

    real_notes_val               settings may be chosen on it
    personal_test                scoring only

    uv --directory backend run python ../eval/splits.py     # rewrite eval/iam_validation_split.json
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path

VALIDATION_ROWS = 976
TEST_ROWS = 2915
SUBSET_ROWS = 100
SEED = 14
BLOCK = 8
SPLIT_FILE = Path(__file__).resolve().parent / "iam_validation_split.json"
HARD_ASCII_TEST_SEED = 12345
HARD_ASCII_VALIDATION_SEED = 987_654
TUNING_SPLITS = frozenset({"iam_val_b", "hard_ascii_val", "real_notes_val"})
REAL_SETS = ("real_notes_val", "personal_test")


class TestDataInTuning(ValueError):
    """Raised when rows that are not marked for tuning reach code that chooses settings."""

    __test__ = False  # not a pytest class


def make_validation_split() -> dict[str, list[int]]:
    """Two halves made of whole blocks of consecutive rows: neighbouring rows are often one writer's,
    and the mirror carries no writer IDs, so blocks keep most writers on one side."""
    blocks = [list(range(i, i + BLOCK)) for i in range(0, VALIDATION_ROWS, BLOCK)]
    random.Random(SEED).shuffle(blocks)
    half = len(blocks) // 2
    return {"a": sorted(r for b in blocks[:half] for r in b), "b": sorted(r for b in blocks[half:] for r in b)}


def load_validation_split() -> dict[str, list[int]]:
    data = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    return {"a": data["a"], "b": data["b"]}


def subset_rows(n: int = SUBSET_ROWS) -> list[int]:
    """The test rows ``make iam`` fetches: every k-th one."""
    stride = max(1, TEST_ROWS // n)
    return [i * stride for i in range(n)]


def final_test_rows() -> list[int]:
    """The test rows nobody has looked at while developing: all of them minus the 100-line subset."""
    seen = set(subset_rows())
    return [i for i in range(TEST_ROWS) if i not in seen]


def require_tuning_items(items: Iterable[dict]) -> None:
    """Refuse items that are not from a tuning split. An item without a split counts as test data."""
    bad = sorted({str(it.get("split")) for it in items if it.get("split") not in TUNING_SPLITS})
    if bad:
        raise TestDataInTuning(
            f"settings may only be chosen on {sorted(TUNING_SPLITS)}, got items from {bad}; "
            "fetch validation lines with `make iam-val`"
        )


def load_real_set(out: Path, name: str, source: Path) -> list[dict]:
    """Items of a frozen set of real notes; refused if anything differs from its manifest (SC-024-02)."""
    from freeze_real_set import counts_of, read_source  # needs OpenCV, which the IAM splits do not

    data = (Path(out) / f"{name}.json").read_bytes()
    manifest = json.loads(data.decode("utf-8"))
    if manifest.get("counts") != counts_of(manifest["lines"]):
        raise ValueError(f"{name}: the manifest's counts do not match its lines")
    lines = read_source(source)
    keys = ("id", "writer", "page", "sha256", "text_sha256")
    if manifest.get("name") != name or [[x[k] for k in keys] for x in manifest["lines"]] != [[x[k] for k in keys] for x in lines]:
        raise ValueError(f"{name}: the source folder changed since the set was frozen")
    root = Path(source).resolve()
    print(f"{name} manifest sha256: {hashlib.sha256(data).hexdigest()}", file=sys.stderr)
    return [{"id": x["id"], "split": name, "raw": x["text"], "image": root / x["image"],
             "writer": x["writer"], "page": x["page"]} for x in lines]


if __name__ == "__main__":
    parts = make_validation_split()
    SPLIT_FILE.write_text(
        json.dumps({"dataset": "Teklia/IAM-line", "split": "validation", "seed": SEED, "block": BLOCK, **parts}) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {SPLIT_FILE} (A={len(parts['a'])}, B={len(parts['b'])})")
