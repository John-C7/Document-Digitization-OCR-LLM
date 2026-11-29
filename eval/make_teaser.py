"""Write client/src/data/teaser.json: a real run of the single-line sample for Figure 1 on the
project page (and its image into client/public/teaser/). Run after changing the pipeline."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline")]

import cv2  # noqa: E402

from docdigitize import runs  # noqa: E402
from docdigitize.pipeline import RunOptions, run_page  # noqa: E402

SAMPLE = "sample_2_line"


def main() -> int:
    img = ROOT / "data" / f"{SAMPLE}.png"
    t = time.perf_counter()
    page = run_page(0, cv2.imread(str(img)), RunOptions())
    run = runs.build("teaser", "Single cursive line", "sample", SAMPLE, RunOptions(), [page],
                     time.perf_counter() - t, (ROOT / "eval" / "ground_truth" / f"{SAMPLE}.txt").read_text())
    public = ROOT / "client" / "public" / "teaser"
    public.mkdir(parents=True, exist_ok=True)
    shutil.copy(img, public / f"{SAMPLE}.png")
    for p in run["pages"]:
        p["images"] = {k: f"/teaser/{SAMPLE}.png" for k in p["images"]}
    out = ROOT / "client" / "src" / "data" / "teaser.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=1, ensure_ascii=False))
    print(f"wrote {out.relative_to(ROOT)}: {run['text']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
