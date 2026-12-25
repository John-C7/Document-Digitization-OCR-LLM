"""Which IAM rows may be used for what (SC-014-04). Row numbers only: IAM text and images are never committed.

    IAM validation A (488 rows)  checkpoint choice and temperature
    IAM validation B (488 rows)  language-model weights, ROVER weights, cascade, coherence
    IAM test                     scoring only; ``require_tuning_items`` refuses it

    uv --directory backend run python ../eval/splits.py     # rewrite eval/iam_validation_split.json
"""
from __future__ import annotations

import json
import random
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
TUNING_SPLITS = frozenset({"iam_val_b", "hard_ascii_val"})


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


if __name__ == "__main__":
    parts = make_validation_split()
    SPLIT_FILE.write_text(
        json.dumps({"dataset": "Teklia/IAM-line", "split": "validation", "seed": SEED, "block": BLOCK, **parts}) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {SPLIT_FILE} (A={len(parts['a'])}, B={len(parts['b'])})")
