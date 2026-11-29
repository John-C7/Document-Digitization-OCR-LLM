"""Reproducible evaluation: every number on the project page and in the README comes from here.

    uv run --project backend python eval/run_eval.py            # bundled samples + IAM subset if fetched
    uv run --project backend python eval/run_eval.py --fresh    # re-run OCR instead of using the cache

What it does
1. Runs the pipeline once per item with every engine and caches each line's hypotheses
   (eval/cache/, gitignored). Scoring then needs no OCR, so weight searches take seconds.
2. Scores every engine alone, ROVER with the default weights, ROVER without each engine
   (ablation), and ROVER with weights searched on a dev half of IAM and scored on the other half.
3. Checks whether ROVER's word confidence means something: accuracy per confidence bin, the
   expected calibration error, and how many of the real errors the "flagged" words catch.
4. Optionally (--llm) runs constrained and free LLM correction and scores both.

Writes eval/RESULTS.md, eval/results.json and client/src/data/results.json (the project page).
Corpus rates are pooled (total edits / total reference length).
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline")]

import cv2  # noqa: E402

from docdigitize import __version__, engines, metrics, rover  # noqa: E402
from docdigitize.config import DEFAULT_WEIGHTS, settings  # noqa: E402
from docdigitize.imaging import PreprocessOptions  # noqa: E402
from docdigitize.model import Hypothesis, Token  # noqa: E402
from docdigitize.pipeline import RunOptions, lexicon, run_page  # noqa: E402

EVAL = ROOT / "eval"
CACHE = EVAL / "cache"
ENGINES = ["paddle", "crnn", "tesseract", "easyocr"]
LABELS = {"paddle": "PP-OCRv6 (medium)", "crnn": "Custom CRNN-CTC", "tesseract": "Tesseract 5", "easyocr": "EasyOCR"}


def git_commit() -> str | None:
    """Short hash of HEAD, with "+dirty" when the tree has uncommitted changes."""
    import subprocess
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def datasets() -> dict[str, list[dict]]:
    out = {"samples": [{"id": p.stem, "image": ROOT / "data" / f"{p.stem}.png", "gt": p.read_text().strip()}
                       for p in sorted((EVAL / "ground_truth").glob("*.txt"))]}
    iam = EVAL / "data" / "iam_lines"
    if (iam / "manifest.json").exists():
        ids = [x["id"] for x in json.loads((iam / "manifest.json").read_text())["lines"]]
        out["iam"] = [{"id": i, "image": iam / f"{i}.jpg", "gt": (iam / f"{i}.txt").read_text().strip()}
                      for i in ids if (iam / f"{i}.jpg").exists()]
    return out


def ocr(dataset: str, item: dict, fresh: bool, tag: str = "", popts: PreprocessOptions | None = None) -> dict:
    path = CACHE / dataset / f"{item['id']}{tag}.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    opts = RunOptions(engines=list(ENGINES), weights={e: 1.0 for e in ENGINES},
                      preprocess=popts or PreprocessOptions())
    t = time.perf_counter()
    page = run_page(0, cv2.imread(str(item["image"])), opts)
    data = {"id": item["id"], "seconds": round(time.perf_counter() - t, 2), "timings_ms": page.timings_ms,
            "lines": [{e: {"text": h.text, "conf": h.conf, "tokens": [[tk.text, tk.conf] for tk in h.tokens]}
                       for e, h in line.hypotheses.items()} for line in page.lines]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def hyps_of(line: dict) -> dict[str, Hypothesis]:
    return {e: Hypothesis(e, h["text"], h["conf"], [Token(t, c) for t, c in h["tokens"]]) for e, h in line.items()}


CASE_AWARE = {"paddle": True, "crnn": False, "tesseract": True, "easyocr": True}


def system_text(cached: dict, system: str, weights: dict | None = None,
                bonus: float = rover.LEXICON_BONUS) -> tuple[str, list]:
    """Text of one system on one item, plus ROVER words (for calibration)."""
    lines, words_all = [], []
    for line in cached["lines"]:
        if system in ENGINES:
            lines.append(line.get(system, {}).get("text", ""))
            continue
        hs = hyps_of(line)
        words = rover.vote(hs, weights, CASE_AWARE, lexicon(), bonus)
        rover.sentence_case_fix(words, CASE_AWARE)
        lines.append(" ".join(w.text for w in words))
        words_all += words
    return "\n".join(x for x in lines if x), words_all


def score_system(items: list[dict], cache: dict, system: str, weights: dict | None = None,
                 bonus: float = rover.LEXICON_BONUS) -> dict:
    pairs = [(it["gt"], system_text(cache[it["id"]], system, weights, bonus)[0]) for it in items]
    return metrics.pooled(pairs)


def calibration(items: list[dict], cache: dict, weights: dict) -> dict:
    """Is a 0.8-confidence word right about 80% of the time? Words are matched to the reference
    by a word-level alignment of the normalised texts."""
    from rapidfuzz.distance import Levenshtein

    bins = [[0, 0] for _ in range(10)]
    flagged_wrong = flagged = unflagged_wrong = unflagged = 0
    for it in items:
        _, words = system_text(cache[it["id"]], "rover", weights)
        hyp = [metrics.normalized(w.text) for w in words]
        ref = metrics.normalized(it["gt"]).split()
        keep = [i for i, h in enumerate(hyp) if h]
        hyp_k = [hyp[i] for i in keep]
        correct = [False] * len(hyp_k)
        for op in Levenshtein.opcodes(ref, hyp_k):
            if op.tag == "equal":
                for j in range(op.dest_start, op.dest_end):
                    correct[j] = True
        for idx, ok in zip(keep, correct):
            w = words[idx]
            b = min(9, int(w.conf * 10))
            bins[b][0] += ok
            bins[b][1] += 1
            if w.flagged:
                flagged += 1
                flagged_wrong += not ok
            else:
                unflagged += 1
                unflagged_wrong += not ok
    n = sum(b[1] for b in bins)
    ece = sum(abs(b[0] / b[1] - (i + 0.5) / 10) * b[1] for i, b in enumerate(bins) if b[1]) / max(1, n)
    wrong = flagged_wrong + unflagged_wrong
    return {"words": n, "ece": round(ece, 3),
            "bins": [{"lo": i / 10, "hi": (i + 1) / 10, "n": b[1], "accuracy": round(b[0] / b[1], 3) if b[1] else None}
                     for i, b in enumerate(bins)],
            "flagged": flagged, "flagged_error_rate": round(flagged_wrong / flagged, 3) if flagged else None,
            "unflagged_error_rate": round(unflagged_wrong / unflagged, 3) if unflagged else None,
            "errors_caught_by_flags": round(flagged_wrong / wrong, 3) if wrong else None}


def search_weights(items: list[dict], cache: dict) -> tuple[dict, float]:
    """Grid search on the dev half over engine weights and the lexicon bonus. PP-OCRv6 is fixed at
    1.0 (only ratios matter). Ties go to the first found, i.e. the smaller weights and bonus."""
    grid = [0.0, 0.3, 0.5, 0.7, 0.9]
    best, best_w = None, None
    for c, t, e, b in itertools.product(grid, grid, [0.0, 0.3], [1.0, 1.25, 1.5, 2.0]):
        w = {"paddle": 1.0, "crnn": c, "tesseract": t, "easyocr": e}
        m = score_system(items, cache, "rover", w, b)
        k = (m["cer"], m["wer"])
        if best is None or k < best:
            best, best_w = k, (w, b)
    return best_w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="ignore the OCR cache")
    ap.add_argument("--llm", action="store_true", help="also evaluate LLM correction (needs a key or local model)")
    ap.add_argument("--no-preprocess-ablation", action="store_true")
    args = ap.parse_args()

    sets = datasets()
    results: dict = {"version": __version__, "generated": time.strftime("%Y-%m-%d"), "machine":
                     f"{platform.machine()} {platform.system()}, CPU only", "commit": git_commit(),
                     "command": "make eval", "datasets": {}}
    for e in ENGINES:
        eng = engines.get(e)
        if eng:
            eng.ensure_loaded()
    results["engines"] = [engines.get(e).status() for e in ENGINES if engines.get(e)]

    for name, items in sets.items():
        print(f"[{name}] OCR on {len(items)} items", file=sys.stderr)
        cache = {it["id"]: ocr(name, it, args.fresh) for it in items}
        systems = {e: score_system(items, cache, e) for e in ENGINES}
        systems["rover"] = score_system(items, cache, "rover", DEFAULT_WEIGHTS)
        systems["rover_equal"] = score_system(items, cache, "rover", {e: 1.0 for e in ENGINES})
        systems["rover_no_lexicon"] = score_system(items, cache, "rover", DEFAULT_WEIGHTS, 1.0)
        ablation = {f"without_{e}": score_system(items, cache, "rover", {**DEFAULT_WEIGHTS, e: 0.0}) for e in ENGINES}
        secs = [c["seconds"] for c in cache.values()]
        entry = {"items": len(items), "systems": systems, "ablation": ablation,
                 "calibration": calibration(items, cache, DEFAULT_WEIGHTS),
                 "seconds_per_item": round(sum(secs) / len(secs), 2)}
        if name == "iam" and len(items) >= 20:
            half = len(items) // 2
            dev, test = items[:half], items[half:]
            w, b = search_weights(dev, cache)
            entry["weight_search"] = {"dev_items": len(dev), "test_items": len(test), "weights": w, "lexicon_bonus": b,
                                      "test_tuned": score_system(test, cache, "rover", w, b),
                                      "test_default": score_system(test, cache, "rover", DEFAULT_WEIGHTS),
                                      "test_paddle": score_system(test, cache, "paddle")}
        if not args.no_preprocess_ablation:
            raw = PreprocessOptions(deskew=False, normalize_illumination=False, binarization="otsu")
            rc = {it["id"]: ocr(name, it, args.fresh, tag=".raw", popts=raw) for it in items}
            entry["preprocess_off"] = {e: score_system(items, rc, e) for e in ENGINES}
            entry["preprocess_off"]["rover"] = score_system(items, rc, "rover", DEFAULT_WEIGHTS)
        if args.llm:
            entry["llm"] = llm_eval(items, cache)
        results["datasets"][name] = entry

    (EVAL / "results.json").write_text(json.dumps(results, indent=1))
    site = ROOT / "client" / "src" / "data"
    site.mkdir(parents=True, exist_ok=True)
    (site / "results.json").write_text(json.dumps(results, indent=1))
    (EVAL / "RESULTS.md").write_text(render(results))
    print(render(results))
    return 0


def llm_eval(items: list[dict], cache: dict) -> dict:
    from docdigitize.correct import CorrectionRequest, correct
    from docdigitize.model import ConsensusLine

    out = {}
    for mode in ("constrained", "free"):
        pairs, failures = [], 0
        for it in items:
            c = cache[it["id"]]
            lines = []
            for i, line in enumerate(c["lines"]):
                words = rover.vote(hyps_of(line), DEFAULT_WEIGHTS, CASE_AWARE, lexicon())
                lines.append(ConsensusLine(i, (0, 0, 0, 0), [], {}, words, " ".join(w.text for w in words), 0))
            try:
                res = correct(lines, CorrectionRequest(mode=mode))
                pairs.append((it["gt"], "\n".join(res["lines"])))
            except Exception as ex:  # count and continue: one refusal shouldn't sink the run
                failures += 1
                print(f"  llm {mode} failed on {it['id']}: {ex}", file=sys.stderr)
                pairs.append((it["gt"], "\n".join(cl.text for cl in lines)))
        out[mode] = metrics.pooled(pairs) | {"failures": failures,
                                             "model": settings.gemini_model if settings.llm_provider == "gemini" else settings.openai_model}
    return out


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}"


def render(r: dict) -> str:
    out = [f"# Evaluation results (v{r['version']}, {r['generated']})", "",
           f"Generated by `make eval` (commit {r.get('commit') or 'unknown'}) on {r['machine']}. CER/WER in %, pooled over the set; "
           "*norm* = case-folded, punctuation removed. Lower is better.", ""]
    for name, d in r["datasets"].items():
        title = {"samples": "Bundled samples (3 pages, data/)", "iam": f"IAM test lines (subset of {d['items']})"}[name]
        out += [f"## {title}", "", "| System | CER | WER | CER norm | WER norm |", "|---|---:|---:|---:|---:|"]
        rows = [(LABELS[e], d["systems"][e]) for e in ENGINES] + [
            ("ROVER, equal weights", d["systems"]["rover_equal"]), ("ROVER, no lexicon bonus", d["systems"]["rover_no_lexicon"]),
            ("**ROVER (default)**", d["systems"]["rover"])]
        for label, m in rows:
            out.append(f"| {label} | {pct(m['cer'])} | {pct(m['wer'])} | {pct(m['cer_norm'])} | {pct(m['wer_norm'])} |")
        out += ["", "Ablation (ROVER without one engine):", "", "| Without | CER | CER norm |", "|---|---:|---:|"]
        for e in ENGINES:
            m = d["ablation"][f"without_{e}"]
            out.append(f"| {LABELS[e]} | {pct(m['cer'])} | {pct(m['cer_norm'])} |")
        if "preprocess_off" in d:
            out += ["", "Preprocessing off (no deskew, no illumination normalisation, Otsu):", "",
                    "| System | CER with | CER without |", "|---|---:|---:|"]
            for e in ENGINES + ["rover"]:
                out.append(f"| {LABELS.get(e, 'ROVER')} | {pct(d['systems'][e]['cer'])} | {pct(d['preprocess_off'][e]['cer'])} |")
        c = d["calibration"]
        out += ["", f"Confidence: ECE {c['ece']:.3f} over {c['words']} words. Flagged words (conf < {rover.FLAG_BELOW}) "
                f"are wrong {pct(c['flagged_error_rate'])}% of the time vs {pct(c['unflagged_error_rate'])}% for unflagged, "
                f"and contain {pct(c['errors_caught_by_flags'])}% of all word errors.", ""]
        if "weight_search" in d:
            ws = d["weight_search"]
            out += [f"Weights searched on {ws['dev_items']} dev lines, scored on {ws['test_items']} held-out lines: "
                    f"`{ws['weights']}`, lexicon bonus {ws['lexicon_bonus']} → CER {pct(ws['test_tuned']['cer'])} (default weights {pct(ws['test_default']['cer'])}, "
                    f"PP-OCRv6 alone {pct(ws['test_paddle']['cer'])}).", ""]
        if "llm" in d:
            out += ["LLM correction:", "", "| Mode | CER | WER | failures |", "|---|---:|---:|---:|"]
            for mode, m in d["llm"].items():
                out.append(f"| {mode} ({m['model']}) | {pct(m['cer'])} | {pct(m['wer'])} | {m['failures']} |")
            out.append("")
        out.append(f"Average time per item: {d['seconds_per_item']} s.")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
