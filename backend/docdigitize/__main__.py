"""Command line: digitize images or PDFs without the web studio.

    uv run python -m docdigitize page.jpg [more.pdf ...] [--format txt|md|json|alto|page] [--out DIR]
                                 [--engines paddle,crnn,tesseract] [--correct constrained|free]

Writes one file per input next to it (or into --out) and prints the consensus text.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from . import export, runs
from .config import DEFAULT_WEIGHTS, settings
from .correct import CorrectionRequest, correct
from .imaging import decode
from .pipeline import RunOptions, run_page


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="docdigitize", description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--format", choices=["txt", "md", "json", "alto", "page"], default="txt")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--engines", default=",".join(DEFAULT_WEIGHTS))
    ap.add_argument("--correct", choices=["constrained", "free"], help="also run LLM correction")
    ap.add_argument("--preset", default="standard")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    opts = RunOptions(engines=[e.strip() for e in args.engines.split(",") if e.strip()])
    for path in args.inputs:
        t = time.perf_counter()
        pages_bgr = decode(path.read_bytes(), path.name, max_pages=settings.max_pdf_pages, max_side=settings.max_side_px)
        pages = [run_page(i, img, opts) for i, img in enumerate(pages_bgr)]
        run = runs.build(runs.new_id(), path.name, "upload", None, opts, pages, time.perf_counter() - t, None)
        if args.correct:
            from .api import _lines_of
            res = {str(p["index"]): correct(_lines_of(p), CorrectionRequest(mode=args.correct, preset=args.preset))["lines"]
                   for p in run["pages"]}
            run["correction"] = {"mode": args.correct, "provider": settings.llm_provider, "model": None,
                                 "pages": res, "changed_words": 0}
        out_dir = args.out or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.format == "page":
            body, _, filename = export.to_page(run, path.stem)
            target = out_dir / (filename if filename.endswith(".zip") else f"{path.stem}.page.xml")
            target.write_bytes(body)
        else:
            render = {"txt": export.to_text, "md": export.to_markdown, "json": export.to_json, "alto": export.to_alto}[args.format]
            target = out_dir / f"{path.stem}.{'xml' if args.format == 'alto' else args.format}"
            target.write_text(render(run), encoding="utf-8")
        print(f"# {path.name} -> {target} ({run['summary']['lines']} lines, mean confidence "
              f"{run['summary']['mean_conf'] * 100:.0f}%, {run['summary']['seconds']} s)", file=sys.stderr)
        print(export.to_text(run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
