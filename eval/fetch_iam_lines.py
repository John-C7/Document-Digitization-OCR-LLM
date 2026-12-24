"""Download IAM lines for evaluation.

The IAM Handwriting Database is free for non-commercial research. Its terms forbid redistribution, so
this script fetches lines at evaluation time into eval/data/ (gitignored) and nothing from it is ever
committed. Source: the Teklia/IAM-line mirror on Hugging Face (validation 976 lines, test 2,915).

    uv --directory backend run python ../eval/fetch_iam_lines.py --n 100              # test subset
    uv --directory backend run python ../eval/fetch_iam_lines.py --split validation   # all 976, for tuning
    uv --directory backend run python ../eval/fetch_iam_lines.py --split test         # all 2,915

The subset is every k-th line of the test split (k = 2915 // n), so the same --n always gives the
same lines and results stay comparable between runs and machines. Each line is saved three times:
`.jpg`, `.txt` (joined punctuation) and `.raw.txt` (IAM's own spaced text).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

try:  # use the OS trust store (corporate proxies, uv-managed Pythons without system certs)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "eval")]

from splits import TEST_ROWS, VALIDATION_ROWS, subset_rows  # noqa: E402

from docdigitize.detok import detokenize  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"
DATASET = "Teklia/IAM-line"
DATA = ROOT / "eval" / "data"
OUT = DATA / "iam_lines"
ROWS = {"validation": VALIDATION_ROWS, "test": TEST_ROWS}
PAGE = 100  # the most rows one API call returns


def _get(url: str) -> bytes:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:  # 429: the datasets server rate-limits; wait and retry
            if attempt == 5 or e.code not in (429, 500, 502, 503):
                raise
            time.sleep(int(e.headers.get("Retry-After") or 5 * 2 ** attempt))
        except urllib.error.URLError:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _rows(split: str, offset: int, length: int) -> list[dict]:
    q = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": split,
                                "offset": offset, "length": length})
    return [r["row"] for r in json.loads(_get(f"{API}?{q}"))["rows"]]


def _save(folder: Path, name: str, row: dict) -> None:
    (folder / f"{name}.jpg").write_bytes(_get(row["image"]["src"]))
    (folder / f"{name}.raw.txt").write_text(row["text"].strip() + "\n", encoding="utf-8")
    (folder / f"{name}.txt").write_text(detokenize(row["text"]) + "\n", encoding="utf-8")


def _missing(folder: Path, name: str) -> bool:
    return not all((folder / f"{name}{ext}").exists() for ext in (".jpg", ".txt", ".raw.txt"))


def fetch_subset(n: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    offsets = subset_rows(n)
    for i, offset in enumerate(offsets):
        name = f"iam_test_{offset:04d}"
        if _missing(OUT, name):
            _save(OUT, name, _rows("test", offset, 1)[0])
            time.sleep(0.5)
            print(f"\r{i + 1}/{n}", end="", file=sys.stderr)
    lines = [{"id": f"iam_test_{o:04d}", "offset": o} for o in offsets]
    (OUT / "manifest.json").write_text(json.dumps({"dataset": DATASET, "split": "test", "stride": offsets[-1] // max(1, n - 1),
                                                   "lines": lines}, indent=1), encoding="utf-8")
    print(f"\nwrote {n} lines to {OUT}", file=sys.stderr)
    return 0


def fetch_split(split: str) -> int:
    """Every row of a split. Already saved rows are skipped, so an interrupted run continues."""
    folder = DATA / f"iam_{split}"
    folder.mkdir(parents=True, exist_ok=True)
    total = ROWS[split]
    names = [f"iam_{split}_{i:04d}" for i in range(total)]
    for start in range(0, total, PAGE):
        todo = [i for i in range(start, min(total, start + PAGE)) if _missing(folder, names[i])]
        if not todo:
            continue
        rows = _rows(split, start, min(PAGE, total - start))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(_save, repeat(folder), [names[i] for i in todo], [rows[i - start] for i in todo]))
        print(f"\r{min(total, start + PAGE)}/{total}", end="", file=sys.stderr)
    print(f"\nwrote {total} lines to {folder}", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="size of the test subset (default 100)")
    ap.add_argument("--split", choices=sorted(ROWS), help="fetch a whole split instead of the subset")
    args = ap.parse_args()
    return fetch_split(args.split) if args.split else fetch_subset(args.n)


if __name__ == "__main__":
    raise SystemExit(main())
