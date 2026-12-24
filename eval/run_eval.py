"""Reproducible evaluation: every number on the project page and in the README comes from here.

    uv run --project backend python eval/run_eval.py            # bundled samples + IAM subset if fetched
    uv run --project backend python eval/run_eval.py --fresh    # re-run OCR instead of using the cache

What it does
1. Runs the pipeline once per item with every engine and caches each line's hypotheses
   (eval/cache/, gitignored). Scoring then needs no OCR, so weight searches take seconds.
2. Scores every engine alone, ROVER with the default weights, ROVER without each engine
   (ablation), and, if IAM validation lines were fetched (`make iam-val`), ROVER with weights
   searched on validation half B. Test lines never choose a setting (SC-014-04).
3. Checks whether ROVER's word confidence means something: accuracy per confidence bin, the
   expected calibration error, and how many of the real errors the "flagged" words catch.
4. Optionally (--llm) runs constrained and free LLM correction and scores both.

Writes eval/RESULTS.md, eval/results.json and client/src/data/results.json (the project page).
Corpus rates are pooled (total edits / total reference length).
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline"), str(ROOT / "eval")]

import cv2  # noqa: E402
from splits import load_validation_split, require_tuning_items  # noqa: E402

from docdigitize import __version__, engines, metrics, rover  # noqa: E402
from docdigitize.config import DEFAULT_WEIGHTS, resolve_default_weights, settings  # noqa: E402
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
    out = {"samples": [{"id": p.stem, "image": ROOT / "data" / f"{p.stem}.png", "gt": p.read_text(encoding="utf-8").strip(),
                        "split": "samples"}
                       for p in sorted((EVAL / "ground_truth").glob("*.txt"))]}
    iam = EVAL / "data" / "iam_lines"
    if (iam / "manifest.json").exists():
        ids = [x["id"] for x in json.loads((iam / "manifest.json").read_text(encoding="utf-8"))["lines"]]
        out["iam"] = [{"id": i, "image": iam / f"{i}.jpg", "gt": (iam / f"{i}.txt").read_text(encoding="utf-8").strip(),
                       "split": "iam_test"}
                      for i in ids if (iam / f"{i}.jpg").exists()]
    return out


def tuning_items() -> list[dict]:
    """IAM validation half B: the only lines settings may be chosen on. Empty if not fetched."""
    folder = EVAL / "data" / "iam_validation"
    names = [f"iam_validation_{i:04d}" for i in load_validation_split()["b"]]
    if not all((folder / f"{n}.jpg").exists() and (folder / f"{n}.txt").exists() for n in names):
        return []
    return [{"id": n, "image": folder / f"{n}.jpg", "gt": (folder / f"{n}.txt").read_text(encoding="utf-8").strip(),
             "split": "iam_val_b"} for n in names]


def ocr(dataset: str, item: dict, fresh: bool, tag: str = "", popts: PreprocessOptions | None = None) -> dict:
    path = CACHE / dataset / f"{item['id']}{tag}.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text(encoding="utf-8"))
    opts = RunOptions(engines=list(ENGINES), weights={e: 1.0 for e in ENGINES},
                      preprocess=popts or PreprocessOptions(), profile=True)
    t = time.perf_counter()
    page = run_page(0, cv2.imread(str(item["image"])), opts)
    data = {"id": item["id"], "seconds": round(time.perf_counter() - t, 2), "timings_ms": page.timings_ms,
            "applied_stages": list(page.applied_stages),
            "quality": dataclasses.asdict(page.quality) if page.quality is not None else None,
            "profile": page.profile,
            "lines": [{
                e: {
                    "text": h.text,
                    "conf": h.conf,
                    "tokens": [[tk.text, tk.conf] for tk in h.tokens],
                    "alternatives": [[at, float(ascore)] for at, ascore in h.alternatives],
                    "beam_margin": h.beam_margin,
                    "beam_margin_scale": h.beam_margin_scale,
                }
                for e, h in line.hypotheses.items()
            } for line in page.lines]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def hyps_of(line: dict) -> dict[str, Hypothesis]:
    out: dict[str, Hypothesis] = {}
    for e, h in line.items():
        alts = [(str(a[0]), float(a[1])) for a in (h.get("alternatives") or [])]
        raw_margin = h.get("beam_margin")
        margin = float(raw_margin) if raw_margin is not None else None
        raw_scale = h.get("beam_margin_scale")
        scale = str(raw_scale) if raw_scale is not None else None
        out[e] = Hypothesis(
            e,
            h["text"],
            h["conf"],
            [Token(t, c) for t, c in h["tokens"]],
            alternatives=alts,
            beam_margin=margin,
            beam_margin_scale=scale,
        )
    return out


def case_aware_map() -> dict[str, bool]:
    crnn = engines.get("crnn")
    return {
        "paddle": True,
        "crnn": bool(getattr(crnn, "case_aware", False)),
        "tesseract": True,
        "easyocr": True,
    }


CASE_AWARE = {"paddle": True, "crnn": False, "tesseract": True, "easyocr": True}


def adaptive_weights_for(cached: dict, base_weights: dict) -> dict:
    q = cached.get("quality")
    return rover.adaptive_weights(base_weights, SimpleNamespace(**q) if isinstance(q, dict) else q)


def system_text(cached: dict, system: str, weights: dict | None = None,
                bonus: float = rover.LEXICON_BONUS) -> tuple[str, list]:
    """Text of one system on one item, plus ROVER words (for calibration)."""
    lines, words_all = [], []
    eff_weights = adaptive_weights_for(cached, weights or DEFAULT_WEIGHTS) if system == "rover_adaptive" else weights
    for line in cached["lines"]:
        if system in ENGINES:
            lines.append(line.get(system, {}).get("text", ""))
            continue
        hs = hyps_of(line)
        ca = case_aware_map()
        words = rover.vote(hs, eff_weights, ca, lexicon(), bonus)
        rover.sentence_case_fix(words, ca)
        lines.append(" ".join(w.text for w in words))
        words_all += words
    return "\n".join(x for x in lines if x), words_all


def summarize_profile(cache: dict) -> dict:
    stage_vals: dict[str, list[float]] = {}
    wall_totals: list[float] = []
    summed_totals: list[float] = []
    peaks: list[float] = []
    for c in cache.values():
        t_ms = c.get("timings_ms") or {}
        if t_ms:
            for k, v in t_ms.items():
                stage_vals.setdefault(k, []).append(float(v))
            summed_totals.append(sum(float(v) for v in t_ms.values()))
        secs = c.get("seconds")
        if secs is not None:
            wall_totals.append(float(secs) * 1000.0)
        prof = c.get("profile") or {}
        pm = prof.get("peak_mem_kb")
        if pm is not None:
            peaks.append(float(pm))

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        return round(_quantile(s, 0.95), 2) if s else 0.0

    stage_mean_ms = {k: round(statistics.fmean(v), 2) for k, v in sorted(stage_vals.items())}
    totals = wall_totals if wall_totals else summed_totals
    return {
        "total_ms": {
            "mean": round(statistics.fmean(totals), 2) if totals else None,
            "median": round(statistics.median(totals), 2) if totals else None,
            "p95": _p95(totals) if totals else None,
            "basis": "wall_clock" if wall_totals else "summed_stages",
        },
        "summed_stage_ms": {
            "mean": round(statistics.fmean(summed_totals), 2) if summed_totals else None,
        },
        "stage_mean_ms": stage_mean_ms,
        "peak_mem_kb": {
            "mean": round(statistics.fmean(peaks), 2) if peaks else None,
            "max": round(max(peaks), 2) if peaks else None,
            "note": "StageProfiler/tracemalloc Python heap peak (excludes native C++/ONNX/Paddle allocations)",
        },
    }


def check_llm_status() -> dict:
    import urllib.error
    import urllib.request

    ollama_ok = False
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as resp:
            ollama_ok = resp.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        ollama_ok = False
    gemini_set = bool(settings.gemini_api_key)
    openai_set = bool(settings.openai_api_key)
    configured = gemini_set or openai_set or ollama_ok
    return {
        "configured": configured,
        "provider": settings.llm_provider,
        "ollama_reachable": ollama_ok,
        "gemini_api_key_set": gemini_set,
        "openai_api_key_set": openai_set,
        "status": "available" if configured else "not_configured",
    }


def score_system(items: list[dict], cache: dict, system: str, weights: dict | None = None,
                 bonus: float = rover.LEXICON_BONUS) -> dict:
    pairs = [(it["gt"], system_text(cache[it["id"]], system, weights, bonus)[0]) for it in items]
    return metrics.pooled(pairs)


def calibration(items: list[dict], cache: dict, weights: dict) -> dict:
    """Is a 0.8-confidence word right about 80% of the time? Words are matched to the reference
    by a word-level alignment of the normalised texts. ECE uses each bin's actual mean confidence;
    deletion errors are tracked and included in the total error denominator for flag recall."""
    from rapidfuzz.distance import Levenshtein

    # [correct_count, total_count, confidence_sum]
    bins = [[0, 0, 0.0] for _ in range(10)]
    flagged_wrong = flagged = unflagged_wrong = unflagged = deletions = 0
    brier_sum = 0.0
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
            elif op.tag == "delete":
                deletions += op.src_end - op.src_start
        for idx, ok in zip(keep, correct):
            w = words[idx]
            conf = max(0.0, min(1.0, float(w.conf)))
            b = min(9, int(conf * 10))
            bins[b][0] += int(ok)
            bins[b][1] += 1
            bins[b][2] += conf
            brier_sum += (conf - (1.0 if ok else 0.0)) ** 2
            if w.flagged:
                flagged += 1
                flagged_wrong += not ok
            else:
                unflagged += 1
                unflagged_wrong += not ok
    n = sum(b[1] for b in bins)
    ece = sum(abs(b[0] / b[1] - b[2] / b[1]) * b[1] for b in bins if b[1]) / max(1, n)
    brier = brier_sum / max(1, n)
    wrong = flagged_wrong + unflagged_wrong + deletions
    return {"words": n, "deletions": deletions, "errors": wrong, "ece": round(ece, 3), "brier": round(brier, 4),
            "bins": [{"lo": i / 10, "hi": (i + 1) / 10, "n": b[1],
                      "accuracy": round(b[0] / b[1], 3) if b[1] else None,
                      "mean_conf": round(b[2] / b[1], 3) if b[1] else None}
                     for i, b in enumerate(bins)],
            "flagged": flagged, "flagged_error_rate": round(flagged_wrong / flagged, 3) if flagged else None,
            "unflagged_error_rate": round(unflagged_wrong / unflagged, 3) if unflagged else None,
            "errors_caught_by_flags": round(flagged_wrong / wrong, 3) if wrong else None}


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def paired_bootstrap_ci(
    baseline_pairs: list[tuple[str, str]],
    candidate_pairs: list[tuple[str, str]],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Deterministic paired bootstrap CIs for pooled error-rate deltas (candidate - baseline).

    Negative deltas mean the candidate has a lower (better) error rate than the baseline.
    """
    from rapidfuzz.distance import Levenshtein

    if len(baseline_pairs) != len(candidate_pairs):
        raise ValueError("baseline_pairs and candidate_pairs must have the same length")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")

    n = len(baseline_pairs)
    keys = ("cer", "wer", "cer_norm", "wer_norm")
    if n == 0:
        empty = {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "baseline": 0.0, "candidate": 0.0}
        return {"n_items": 0, "n_resamples": n_resamples, "seed": seed, "alpha": alpha,
                **{k: dict(empty) for k in keys}}

    base_errs: dict[str, list[int]] = {k: [] for k in keys}
    cand_errs: dict[str, list[int]] = {k: [] for k in keys}
    lengths: dict[str, list[int]] = {k: [] for k in keys}

    for (ref_b, hyp_b), (ref_c, hyp_c) in zip(baseline_pairs, candidate_pairs):
        r, hb, hc = metrics.canonical(ref_b), metrics.canonical(hyp_b), metrics.canonical(hyp_c)
        if metrics.canonical(ref_c) != r:
            raise ValueError("paired bootstrap references must match at every index")
        rn, hbn, hcn = metrics.normalized(ref_b), metrics.normalized(hyp_b), metrics.normalized(hyp_c)
        for k, a, b, c in (
            ("cer", r, hb, hc),
            ("wer", r.split(), hb.split(), hc.split()),
            ("cer_norm", rn, hbn, hcn),
            ("wer_norm", rn.split(), hbn.split(), hcn.split()),
        ):
            lengths[k].append(len(a))
            base_errs[k].append(Levenshtein.distance(a, b))
            cand_errs[k].append(Levenshtein.distance(a, c))

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        for k in keys:
            tot_len = sum(lengths[k][i] for i in idxs)
            if tot_len:
                eb = sum(base_errs[k][i] for i in idxs)
                ec = sum(cand_errs[k][i] for i in idxs)
                samples[k].append((ec - eb) / tot_len)
            else:
                samples[k].append(0.0)

    out: dict = {"n_items": n, "n_resamples": n_resamples, "seed": seed, "alpha": alpha}
    for k in keys:
        tot_len = sum(lengths[k])
        base_rate = sum(base_errs[k]) / tot_len if tot_len else 0.0
        cand_rate = sum(cand_errs[k]) / tot_len if tot_len else 0.0
        s = sorted(samples[k])
        out[k] = {
            "delta": round(cand_rate - base_rate, 4),
            "ci_low": round(_quantile(s, alpha / 2), 4),
            "ci_high": round(_quantile(s, 1.0 - alpha / 2), 4),
            "baseline": round(base_rate, 4),
            "candidate": round(cand_rate, 4),
        }
    return out


def search_weights(items: list[dict], cache: dict) -> tuple[dict, float]:
    """Grid search on validation lines over engine weights and the lexicon bonus. PP-OCRv6 is fixed at
    1.0 (only ratios matter). Ties go to the first found, i.e. the smaller weights and bonus."""
    require_tuning_items(items)
    crnn_grid = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0]
    tess_grid = [0.0, 0.3, 0.5, 0.7, 0.9]
    best, best_w = None, None
    for c, t, e, b in itertools.product(crnn_grid, tess_grid, [0.0, 0.3], [1.0, 1.25, 1.5, 2.0]):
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
    ap.add_argument("--coherence", action="store_true", help="also evaluate local coherence rescoring on cached lines")
    ap.add_argument("--coherence-backend", choices=["ngram", "mlm_onnx"], default="ngram",
                    help="coherence rescorer backend (default: ngram)")
    ap.add_argument("--no-preprocess-ablation", action="store_true")
    args = ap.parse_args()

    sets = datasets()
    results: dict = {"version": __version__, "generated": time.strftime("%Y-%m-%d"), "machine":
                     f"{platform.machine()} {platform.system()}, CPU only", "commit": git_commit(), "opencv": cv2.__version__,
                     "command": "make eval", "llm_status": check_llm_status(), "datasets": {}}
    for e in ENGINES:
        eng = engines.get(e)
        if eng:
            eng.ensure_loaded()
    results["engines"] = [engines.get(e).status() for e in ENGINES if engines.get(e)]

    eff_default = resolve_default_weights(engines.get("crnn"))
    tuned: tuple[dict, float, int] | None = None
    dev = tuning_items() if "iam" in sets else []
    if dev:
        print(f"[iam validation B] OCR on {len(dev)} items", file=sys.stderr)
        tuned = (*search_weights(dev, {it["id"]: ocr("iam_val", it, args.fresh) for it in dev}), len(dev))
    elif "iam" in sets:
        print("weight search skipped: no IAM validation lines (make iam-val)", file=sys.stderr)
    for name, items in sets.items():
        print(f"[{name}] OCR on {len(items)} items", file=sys.stderr)
        cache = {it["id"]: ocr(name, it, args.fresh) for it in items}
        systems = {e: score_system(items, cache, e) for e in ENGINES}
        systems["rover"] = score_system(items, cache, "rover", eff_default)
        systems["rover_adaptive"] = score_system(items, cache, "rover_adaptive", eff_default)
        systems["rover_equal"] = score_system(items, cache, "rover", {e: 1.0 for e in ENGINES})
        systems["rover_no_lexicon"] = score_system(items, cache, "rover", eff_default, 1.0)
        ablation = {f"without_{e}": score_system(items, cache, "rover", {**eff_default, e: 0.0}) for e in ENGINES}
        secs = [c["seconds"] for c in cache.values()]
        adaptive_changed = sum(1 for c in cache.values() if adaptive_weights_for(c, eff_default) != eff_default)
        base_pairs = [(it["gt"], system_text(cache[it["id"]], "paddle")[0]) for it in items]
        cand_pairs = [(it["gt"], system_text(cache[it["id"]], "rover", eff_default)[0]) for it in items]
        adap_pairs = [(it["gt"], system_text(cache[it["id"]], "rover_adaptive", eff_default)[0]) for it in items]
        entry = {"items": len(items), "systems": systems, "ablation": ablation,
                 "calibration": calibration(items, cache, eff_default),
                 "adaptive_rover_items_adjusted": adaptive_changed,
                 "profiling": summarize_profile(cache),
                 "bootstrap": {"rover_vs_paddle": paired_bootstrap_ci(base_pairs, cand_pairs),
                               "rover_adaptive_vs_rover": paired_bootstrap_ci(cand_pairs, adap_pairs)},
                 "seconds_per_item": round(sum(secs) / len(secs), 2)}
        if name == "iam" and tuned is not None:
            test = items
            w, b, dev_items = tuned
            ws_default_pairs = [(it["gt"], system_text(cache[it["id"]], "rover", eff_default)[0]) for it in test]
            ws_tuned_pairs = [(it["gt"], system_text(cache[it["id"]], "rover", w, b)[0]) for it in test]
            entry["weight_search"] = {"dev_items": dev_items, "test_items": len(test), "weights": w, "lexicon_bonus": b,
                                      "test_tuned": score_system(test, cache, "rover", w, b),
                                      "test_default": score_system(test, cache, "rover", eff_default),
                                      "test_adaptive": score_system(test, cache, "rover_adaptive", eff_default),
                                      "test_paddle": score_system(test, cache, "paddle"),
                                      "bootstrap_tuned_vs_default": paired_bootstrap_ci(ws_default_pairs, ws_tuned_pairs)}
        if not args.no_preprocess_ablation:
            raw = PreprocessOptions(deskew=False, normalize_illumination=False, binarization="otsu",
                                    adaptive=False, clahe=False, denoise=False, perspective_correct=False)
            rc = {it["id"]: ocr(name, it, args.fresh, tag=".raw", popts=raw) for it in items}
            entry["preprocess_off"] = {e: score_system(items, rc, e) for e in ENGINES}
            entry["preprocess_off"]["rover"] = score_system(items, rc, "rover", eff_default)
            entry["preprocess_off"]["rover_adaptive"] = score_system(items, rc, "rover_adaptive", eff_default)
        if args.coherence:
            entry["coherence"] = coherence_eval(items, cache, eff_default, backend=args.coherence_backend)
        if args.llm:
            entry["llm"] = llm_eval(items, cache)
        results["datasets"][name] = entry

    (EVAL / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    site = ROOT / "client" / "src" / "data"
    site.mkdir(parents=True, exist_ok=True)
    (site / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (EVAL / "RESULTS.md").write_text(render(results), encoding="utf-8")
    print(render(results))
    return 0


def coherence_eval(items: list[dict], cache: dict, weights: dict, *, backend: str = "ngram") -> dict:
    from docdigitize import coherence
    from docdigitize.model import ConsensusLine

    base_pairs: list[tuple[str, str]] = []
    cand_pairs: list[tuple[str, str]] = []
    totals = {
        "total_edits": 0,
        "numeric_total": 0,
        "numeric_edited": 0,
        "proper_noun_total": 0,
        "proper_noun_edited": 0,
        "helpful_edits": 0,
        "clean_word_overcorrections": 0,
    }
    saw_ref_comparison = False
    lex = lexicon()
    for it in items:
        c = cache[it["id"]]
        lines: list[ConsensusLine] = []
        ca = case_aware_map()
        for i, line in enumerate(c["lines"]):
            hs = hyps_of(line)
            words = rover.vote(hs, weights, ca, lex)
            rover.sentence_case_fix(words, ca)
            conf = sum(w.conf for w in words) / len(words) if words else 0.0
            lines.append(ConsensusLine(i, (0, 0, 0, 0), [], hs, words, " ".join(w.text for w in words), conf))
        rescored, edits = coherence.rescore_lines(lines, backend=backend, lexicon=lex)
        base_pairs.append((it["gt"], "\n".join(cl.text for cl in lines if cl.text)))
        cand_pairs.append((it["gt"], "\n".join(cl.text for cl in rescored if cl.text)))
        ref_lines = it["gt"].splitlines() if len(lines) > 1 else [it["gt"]]
        item_stats = coherence.evaluate_preservation_stats(
            edits, orig_lines=lines, ref_lines=ref_lines
        )
        for key in ("total_edits", "numeric_total", "numeric_edited", "proper_noun_total", "proper_noun_edited"):
            totals[key] += item_stats[key]
        if item_stats["helpful_edits"] is not None and item_stats["clean_word_overcorrections"] is not None:
            saw_ref_comparison = True
            totals["helpful_edits"] += item_stats["helpful_edits"]
            totals["clean_word_overcorrections"] += item_stats["clean_word_overcorrections"]
    preservation = {
        "total_edits": totals["total_edits"],
        "numeric_total": totals["numeric_total"],
        "numeric_edited": totals["numeric_edited"],
        "numeric_preserved_rate": (
            round(1.0 - totals["numeric_edited"] / totals["numeric_total"], 4)
            if totals["numeric_total"]
            else None
        ),
        "proper_noun_total": totals["proper_noun_total"],
        "proper_noun_edited": totals["proper_noun_edited"],
        "proper_noun_preserved_rate": (
            round(1.0 - totals["proper_noun_edited"] / totals["proper_noun_total"], 4)
            if totals["proper_noun_total"]
            else None
        ),
        "helpful_edits": totals["helpful_edits"] if saw_ref_comparison else None,
        "clean_word_overcorrections": totals["clean_word_overcorrections"] if saw_ref_comparison else None,
    }
    return {
        "backend": backend,
        "metrics": metrics.pooled(cand_pairs),
        "bootstrap_vs_rover": paired_bootstrap_ci(base_pairs, cand_pairs),
        "preservation": preservation,
    }


def llm_eval(items: list[dict], cache: dict) -> dict:
    from docdigitize.correct import CorrectionRequest, correct
    from docdigitize.model import ConsensusLine

    crnn_eng = engines.get("crnn")
    eff_w = (
        resolve_default_weights(crnn_eng)
        if crnn_eng is not None
        and bool(getattr(crnn_eng, "case_aware", False))
        and getattr(crnn_eng, "granularity", "word") == "line"
        else DEFAULT_WEIGHTS
    )
    out = {}
    for mode in ("constrained", "free"):
        pairs, failures = [], 0
        for it in items:
            c = cache[it["id"]]
            lines = []
            for i, line in enumerate(c["lines"]):
                hs = hyps_of(line)
                ca = case_aware_map()
                words = rover.vote(hs, eff_w, ca, lexicon())
                rover.sentence_case_fix(words, ca)
                lines.append(ConsensusLine(i, (0, 0, 0, 0), [], hs, words, " ".join(w.text for w in words), 0))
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
        if "rover_adaptive" in d["systems"]:
            rows.append(("ROVER (adaptive weights)", d["systems"]["rover_adaptive"]))
        for label, m in rows:
            out.append(f"| {label} | {pct(m['cer'])} | {pct(m['wer'])} | {pct(m['cer_norm'])} | {pct(m['wer_norm'])} |")
        out += ["", "Ablation (ROVER without one engine):", "", "| Without | CER | CER norm |", "|---|---:|---:|"]
        for e in ENGINES:
            m = d["ablation"][f"without_{e}"]
            out.append(f"| {LABELS[e]} | {pct(m['cer'])} | {pct(m['cer_norm'])} |")
        if "preprocess_off" in d:
            out += ["", "Preprocessing off (no deskew, no illumination normalisation, no CLAHE, no adaptive denoise, Otsu):", "",
                    "| System | CER with | CER without |", "|---|---:|---:|"]
            for e in ENGINES + ["rover", "rover_adaptive"]:
                if e in d["preprocess_off"]:
                    lbl = LABELS.get(e, {"rover": "ROVER (default)", "rover_adaptive": "ROVER (adaptive weights)"}.get(e, e))
                    out.append(f"| {lbl} | {pct(d['systems'][e]['cer'])} | {pct(d['preprocess_off'][e]['cer'])} |")
        c = d["calibration"]
        brier_part = f", Brier {c['brier']:.3f}" if "brier" in c else ""
        del_part = f" (incl. {c['deletions']} deletions)" if c.get("deletions") else ""
        out += ["", f"Confidence: ECE {c['ece']:.3f}{brier_part} over {c['words']} words. Flagged words (conf < {rover.FLAG_BELOW}) "
                f"are wrong {pct(c['flagged_error_rate'])}% of the time vs {pct(c['unflagged_error_rate'])}% for unflagged, "
                f"and contain {pct(c['errors_caught_by_flags'])}% of all word errors{del_part}.", ""]
        if "bootstrap" in d:
            out += ["Paired bootstrap deltas (candidate − baseline, 95% CI, pp):", ""]
            for label, b in d["bootstrap"].items():
                ci_cer, ci_wer = b["cer"], b["wer"]
                out.append(
                    f"- `{label}` ({b['n_resamples']} resamples, seed {b['seed']}): "
                    f"CER {ci_cer['delta'] * 100:+.2f} pp [{ci_cer['ci_low'] * 100:+.2f}, {ci_cer['ci_high'] * 100:+.2f}], "
                    f"WER {ci_wer['delta'] * 100:+.2f} pp [{ci_wer['ci_low'] * 100:+.2f}, {ci_wer['ci_high'] * 100:+.2f}]."
                )
            out.append("")
        if "weight_search" in d:
            ws = d["weight_search"]
            ci_note = ""
            if "bootstrap_tuned_vs_default" in ws:
                ci = ws["bootstrap_tuned_vs_default"]["cer"]
                ci_note = f"; tuned−default CER {ci['delta'] * 100:+.2f} pp [{ci['ci_low'] * 100:+.2f}, {ci['ci_high'] * 100:+.2f}]"
            out += [f"Weights searched on {ws['dev_items']} IAM validation lines, scored on {ws['test_items']} test lines: "
                    f"`{ws['weights']}`, lexicon bonus {ws['lexicon_bonus']} → CER {pct(ws['test_tuned']['cer'])} (default weights {pct(ws['test_default']['cer'])}, "
                    f"PP-OCRv6 alone {pct(ws['test_paddle']['cer'])}{ci_note}).", ""]
        if "profiling" in d:
            pr = d["profiling"]
            tm = pr.get("total_ms") or {}
            pk = pr.get("peak_mem_kb") or {}
            if tm.get("mean") is not None:
                basis = "wall-clock" if tm.get("basis") == "wall_clock" else "summed stages"
                out += [f"Latency ({basis}): mean {tm['mean']:.1f} ms, median {tm['median']:.1f} ms, p95 {tm['p95']:.1f} ms."]
            if pk.get("max") is not None:
                out += [f"Peak Python heap (`tracemalloc`): mean {pk['mean']:.1f} KB, max {pk['max']:.1f} KB (excludes native allocations)."]
            if pr.get("stage_mean_ms"):
                stage_str = ", ".join(f"{k}={v:.1f}ms" for k, v in pr["stage_mean_ms"].items())
                out += [f"Mean stage latency (note: `read:*` stages run concurrently; `read:paddle` retrieves text already recognized during `detect`): {stage_str}.", ""]
        if "coherence" in d:
            coh = d["coherence"]
            cm = coh["metrics"]
            cp = coh["preservation"]
            cb = coh["bootstrap_vs_rover"]["cer"]
            pn_rate = pct(cp["proper_noun_preserved_rate"])
            num_rate = pct(cp["numeric_preserved_rate"])
            out += [
                (
                    f"Coherence rescoring (`{coh['backend']}`): CER {pct(cm['cer'])}%, WER {pct(cm['wer'])}% "
                    f"(CER delta vs ROVER {cb['delta'] * 100:+.2f} pp [{cb['ci_low'] * 100:+.2f}, {cb['ci_high'] * 100:+.2f}]); "
                    f"{cp['total_edits']} edits, proper-noun preservation {pn_rate}%, numeric preservation {num_rate}%, "
                    f"clean-word overcorrections {cp['clean_word_overcorrections']}."
                ),
                "",
            ]
        if "llm" in d:
            out += ["LLM correction:", "", "| Mode | CER | WER | failures |", "|---|---:|---:|---:|"]
            for mode, m in d["llm"].items():
                out.append(f"| {mode} ({m['model']}) | {pct(m['cer'])} | {pct(m['wer'])} | {m['failures']} |")
            out.append("")
        elif r.get("llm_status") and not r["llm_status"].get("configured"):
            out += ["LLM correction / selective VLM: **unmeasured** (no Ollama server at `localhost:11434`, `GEMINI_API_KEY` and `OPENAI_API_KEY` unset).", ""]
        out.append(f"Average time per item: {d['seconds_per_item']} s.")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
