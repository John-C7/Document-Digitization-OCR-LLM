"""Runs on disk: <RUNS_DIR>/<id>/run.json and the stage images. A run is the unit the studio shows,
re-corrects, scores and exports. Nothing here leaves the machine."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from . import __version__, engines, find, metrics, review, search_index
from .config import effective_weights, settings
from .engines import statuses as engine_statuses
from .errors import InputError, NotFound
from .imaging import encode
from .pipeline import PageResult, RunOptions

log = logging.getLogger("docdigitize.runs")

_ID = re.compile(r"\A[0-9a-f]{12}\Z")
STAGES = ("original", "deskewed", "normalized", "enhanced", "binary")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def run_dir(run_id: str) -> Path:
    if not _ID.match(run_id):
        raise NotFound("No such run.")
    return settings.runs_dir / run_id


def save_pages(run_id: str, pages: list[PageResult]) -> None:
    d = run_dir(run_id) / "pages"
    d.mkdir(parents=True, exist_ok=True)
    for p in pages:
        for stage in STAGES:
            img = p.prepared.stages.get(stage)
            if img is not None:
                (d / f"{p.index}_{stage}.jpg").write_bytes(encode(img, ".jpg"))


def page_image(run_id: str, index: int, stage: str) -> Path:
    if stage not in STAGES:
        raise NotFound("No such stage.")
    p = run_dir(run_id) / "pages" / f"{index}_{stage}.jpg"
    if not p.exists():
        raise NotFound("No such page image.")
    return p


def build(run_id: str, name: str, kind: str, sample_id: str | None, opts: RunOptions,
          pages: list[PageResult], seconds: float, ground_truth: str | None) -> dict:
    page_dicts = []
    for p in pages:
        lines = []
        for line in p.lines:
            hyp_dict = {}
            for e, h in line.hypotheses.items():
                hd = {"text": h.text, "conf": None if h.conf is None else round(h.conf, 3)}
                if h.alternatives:
                    hd["alternatives"] = [[t, round(float(s), 4)] for t, s in h.alternatives]
                hyp_dict[e] = hd
            line_dict = {"id": line.id, "box": list(line.box), "quad": line.quad, "text": line.text,
                         "conf": line.conf,
                         "hypotheses": hyp_dict,
                         "words": [asdict(w) | {"box": list(w.box) if w.box else None} for w in line.words]}
            if line.region_id is not None:
                line_dict["region_id"] = line.region_id
            if line.reading_order is not None:
                line_dict["reading_order"] = line.reading_order
            lines.append(line_dict)
        page_dict = {"index": p.index, "width": p.width, "height": p.height, "skew_deg": p.skew_deg,
                     "detector": p.detector, "timings_ms": p.timings_ms,
                     "images": {s: f"/api/runs/{run_id}/pages/{p.index}/{s}.jpg" for s in STAGES},
                     "lines": lines,
                     "coherence_edits": list(p.coherence_edits)}
        if p.structure is not None:
            page_dict["structure"] = p.structure
        if p.tables:
            page_dict["tables"] = p.tables
        if p.profile is not None:
            page_dict["profile"] = p.profile
        if p.cache_stats is not None:
            page_dict["cache_stats"] = p.cache_stats
        page_dicts.append(page_dict)
    eff_weights = effective_weights(opts.weights, engines.get("crnn") if opts.crnn_votes else None)
    words = [w for p in page_dicts for line in p["lines"] for w in line["words"]]
    used = sorted({e for p in pages for line in p.lines for e in line.hypotheses},
                  key=lambda e: -eff_weights.get(e, 1.0))
    run = {"id": run_id, "version": __version__, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "source": {"name": name, "kind": kind, "sample_id": sample_id, "pages": len(pages)},
           "options": {"preprocess": asdict(opts.preprocess), "engines": opts.engines, "weights": eff_weights,
                       "run_zero_weight": opts.run_zero_weight,
                       "detector": opts.detector,
                       "routing_mode": opts.routing_mode,
                       "crop_pad": opts.crop_pad,
                       "analyze_structure": opts.analyze_structure,
                       "detect_tables": opts.detect_tables,
                       "max_workers": opts.max_workers,
                       "profile": opts.profile,
                       "coherence_rescore": opts.coherence_rescore,
                       "coherence_backend": opts.coherence_backend,
                       "coherence_lambda": opts.coherence_lambda,
                       "coherence_lock_threshold": opts.coherence_lock_threshold,
                       "coherence_min_delta": opts.coherence_min_delta,
                       "dictionary_postprocess": opts.dictionary_postprocess,
                       "dictionary_scope": opts.dictionary_scope,
                       "multiview_retry_below": opts.multiview_retry_below,
                       "bypass_cache": opts.bypass_cache,
                       "writer_id": opts.writer_id},
           "engines_used": used,
           "engines": [{k: s[k] for k in ("name", "label", "version", "model", "case_aware")}
                       for s in engine_statuses() if s["name"] in used],
           "pages": page_dicts,
           "summary": {"lines": sum(len(p["lines"]) for p in page_dicts), "words": len(words),
                       "flagged": sum(w["flagged"] for w in words),
                       "mean_conf": round(sum(w["conf"] for w in words) / len(words), 3) if words else 0.0,
                       "seconds": round(seconds, 2)},
           "text": "\n\n".join("\n".join(line["text"] for line in p["lines"] if line["text"]) for p in page_dicts),
           "correction": None, "review": None, "ground_truth": ground_truth, "metrics": None}
    review.refresh(run)
    if ground_truth:
        rescore(run)
    return run


def rescore(run: dict) -> None:
    gt = run.get("ground_truth")
    if not gt:
        run["metrics"] = None
        return
    per_engine = {}
    for e in run["engines_used"]:
        text = "\n".join(line["hypotheses"].get(e, {}).get("text", "") for p in run["pages"] for line in p["lines"])
        per_engine[e] = metrics.score(gt, text)
    m = {"consensus": metrics.score(gt, run["text"]), "engines": per_engine, "corrected": None, "reviewed": None}
    if run.get("correction"):
        corrected = "\n\n".join("\n".join(run["correction"]["pages"].get(str(p["index"]), [])) for p in run["pages"])
        m["corrected"] = metrics.score(gt, corrected)
    if run.get("review"):
        m["reviewed"] = metrics.score(gt, review.final_text(run))
    run["metrics"] = m


def save(run: dict) -> None:
    review.refresh(run)
    d = run_dir(run["id"])
    d.mkdir(parents=True, exist_ok=True)
    data = json.dumps(run, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=d, prefix=".run-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        tmp.replace(d / "run.json")  # atomic: a reader never sees half a file
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:
        search_index.index_run(settings.runs_dir, run)
    except Exception:
        log.exception("search index update failed for run %s", run["id"])


def load(run_id: str) -> dict:
    p = run_dir(run_id) / "run.json"
    if not p.exists():
        raise NotFound("No such run.")
    return review.refresh(json.loads(p.read_text(encoding="utf-8")))  # older runs gain `final` and `review`


def recent(limit: int = 30, q: str = "") -> list[dict]:
    """Newest first. With `q`, only runs whose final text contains it, each with a snippet (010)."""
    if not settings.runs_dir.exists():
        return []
    out = []
    entries: list[tuple[float, Path]] = []
    for d in settings.runs_dir.iterdir():
        try:
            entries.append((d.stat().st_mtime, d))
        except OSError:
            continue
    for _, d in sorted(entries, key=lambda item: item[0], reverse=True):
        p = d / "run.json"
        if not p.exists():
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        hit = None
        if q:
            hit = find.search(review.final_text(r), q)
            if hit is None:
                continue
        rs = review.summary(r) if r.get("review") else None
        out.append({"id": r["id"], "name": r["source"]["name"], "created_at": r["created_at"],
                    "pages": r["source"]["pages"], "lines": r["summary"]["lines"],
                    "mean_conf": r["summary"]["mean_conf"], "corrected": bool(r.get("correction")),
                    "reviewed": [rs["flagged_decided"], rs["flagged"]] if rs else None,
                    "thumb": r["pages"][0]["images"]["original"] if r["pages"] else None} | (hit or {}))
        if len(out) >= limit:
            break
    return out


def cleanup_partial(run_id: str) -> None:
    """Remove an incomplete run directory (e.g. after cancel/error post save_pages)."""
    if not _ID.match(run_id):
        return
    d = settings.runs_dir / run_id
    if d.exists() and not (d / "run.json").exists():
        shutil.rmtree(d, ignore_errors=True)


def delete(run_id: str) -> None:
    d = run_dir(run_id)
    if not d.exists():
        raise NotFound("No such run.")
    shutil.rmtree(d)
    try:
        search_index.remove_run(settings.runs_dir, run_id)
    except Exception:
        log.exception("search index removal failed for run %s", run_id)


def check_ground_truth(text: str) -> str:
    text = (text or "").strip()
    if len(text) > 200_000:
        raise InputError("Ground truth is too long (over 200,000 characters).")
    return text
