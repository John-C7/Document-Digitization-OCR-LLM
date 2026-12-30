"""HTTP API (FastAPI). Interactive docs at /docs while the server runs.

    POST /api/runs?stream=1      digitize an upload or a bundled sample; streams progress as NDJSON
    GET  /api/runs?q=…           recent runs, or those whose text contains q (with a snippet)
    GET  /api/runs/active        runs in progress or waiting; POST /api/runs/{id}/cancel stops one
    GET  /api/runs/{id}          a finished run
    POST /api/runs/{id}/correct  LLM correction (constrained or free) of a finished run
    POST /api/runs/{id}/review   a proofreader's word decisions (accept, edit, clear)
    POST /api/runs/{id}/score    CER/WER against a ground-truth transcript
    GET  /api/runs/{id}/export/{txt|md|json|alto|page|pdf}

The built studio (client/dist) is served at / when present, so `make serve` is one process.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import queue
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from . import (
    __version__,
    batch,
    engines,
    export,
    extract,
    find,
    jobs,
    multilingual,
    parallel_pages,
    review,
    runs,
    search_index,
    security,
    vlm,
)
from .cache import SessionLexiconCollector, WriterProfile, classical_word_descriptor, get_cache, validate_writer_id
from .config import DEFAULT_WEIGHTS, resolve_default_weights, settings
from .correct import PRESETS, CorrectionRequest, correct
from .errors import InputError, NotFound
from .imaging import PreprocessOptions, decode
from .model import ConsensusLine, Hypothesis, Word
from .pipeline import RunOptions, run_page

_DEFAULT_CORRECT = correct

log = logging.getLogger("docdigitize.api")


_batch_stores: dict[str, batch.BatchStore] = {}
_batch_stores_lock = threading.Lock()


def _batch_store() -> batch.BatchStore:
    root = (settings.runs_dir / "batches").resolve()
    key = str(root)
    with _batch_stores_lock:
        store = _batch_stores.get(key)
        if store is None:
            store = batch.BatchStore(root)
            _batch_stores[key] = store
        return store


def _warm_up_engines() -> None:
    for name, eng in engines.REGISTRY.items():
        if DEFAULT_WEIGHTS.get(name, 1.0) <= 0.0:
            continue
        try:
            eng.ensure_loaded()
        except Exception:  # never stop warming remaining engines
            log.exception("warm-up failed for engine %s", name)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    if settings.run_retention_days > 0:
        try:
            security.purge_expired_runs(settings.runs_dir, settings.run_retention_days)
        except Exception:
            log.exception("expired-run retention purge failed")
    if settings.warm_up:  # load models in the background so the first run doesn't wait 30 s
        threading.Thread(target=_warm_up_engines, daemon=True).start()
    yield


app = FastAPI(title="docdigitize", version=__version__, lifespan=lifespan,
              description="Handwritten document digitization: PP-OCRv6 + CRNN + Tesseract + EasyOCR, ROVER, LLM correction")

SAMPLES = {
    "sample_2_line": ("Single cursive line", "One line of joined-up handwriting. The quickest way to compare the engines."),
    "sample_1": ("Short note, five lines", "Pencil on white paper, mixed print and cursive, with a list at the end."),
    "sample_2": ("Full page of cursive", "Eleven lines of prose with punctuation, quotes and contractions (2116 × 2016 px)."),
}


@app.exception_handler(InputError)
async def _input_error(_: Request, ex: InputError):
    return JSONResponse({"error": str(ex)}, status_code=ex.status)


@app.exception_handler(NotFound)
async def _not_found(_: Request, ex: NotFound):
    return JSONResponse({"error": str(ex)}, status_code=404)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "engines": engines.statuses(),
            "default_weights": resolve_default_weights(engines.get("crnn")), "presets": list(PRESETS),
            "llm": {"provider": settings.llm_provider, "gemini_key_configured": bool(settings.gemini_api_key),
                    "gemini_model": settings.gemini_model, "openai_base_url": settings.openai_base_url,
                    "openai_model": settings.openai_model or None},
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_pdf_pages": settings.max_pdf_pages,
                       "max_batch_files": settings.max_batch_files,
                       "max_batch_mb": settings.max_batch_mb,
                       "max_image_pixels": settings.max_image_pixels,
                       "max_image_dimension": settings.max_image_dimension,
                       "require_cloud_consent": settings.require_cloud_consent,
                       "max_ocr_workers": settings.max_ocr_workers}}


@app.get("/api/samples")
def samples() -> list[dict]:
    out = []
    for sid, (title, desc) in SAMPLES.items():
        if (settings.samples_dir / f"{sid}.png").exists():
            gt = settings.ground_truth_dir / f"{sid}.txt"
            out.append({"id": sid, "title": title, "description": desc, "image_url": f"/api/samples/{sid}/image",
                        "ground_truth": gt.read_text(encoding="utf-8").strip() if gt.exists() else None})
    return out


@app.get("/api/samples/{sid}/image")
def sample_image(sid: str):
    if sid not in SAMPLES:
        raise NotFound("No such sample.")
    return FileResponse(settings.samples_dir / f"{sid}.png", media_type="image/png",
                        headers={"Cache-Control": "max-age=86400"})


def _options(raw: str | None) -> RunOptions:
    try:
        o = json.loads(raw) if raw else {}
    except json.JSONDecodeError as ex:
        raise InputError("options must be JSON") from ex
    if not isinstance(o, dict):
        raise InputError("options must be a JSON object")
    pre = o.get("preprocess")
    if pre is None:
        pre = {}
    elif not isinstance(pre, dict):
        raise InputError("preprocess must be a JSON object")
    if pre.get("binarization", "sauvola") not in ("sauvola", "otsu"):
        raise InputError("binarization must be sauvola or otsu")
    raw_weights = o.get("weights")
    if raw_weights is None:
        weights: dict[str, float] | None = None
    elif not isinstance(raw_weights, dict):
        raise InputError("weights must be a JSON object")
    else:
        # Only what the caller sent: the rest is filled in once the CRNN has loaded (SC-011-03).
        weights = {}
        for k, v in raw_weights.items():
            if k in DEFAULT_WEIGHTS:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 5:
                    raise InputError(f"weight for {k} must be a number from 0 to 5")
                weights[k] = float(v)
    raw_engines = o.get("engines")
    if raw_engines is None:
        engine_list = list(DEFAULT_WEIGHTS)
    elif isinstance(raw_engines, list) and all(isinstance(x, str) for x in raw_engines):
        engine_list = list(dict.fromkeys(raw_engines))
    else:
        raise InputError("engines must be a list of engine names")
    chosen = [e for e in engine_list if e in engines.REGISTRY]
    if not chosen:
        raise InputError("Pick at least one engine.")
    detector = o.get("detector", "auto")
    if detector not in ("auto", "paddle", "htr", "projection", "onnx_db", "htr_det"):
        raise InputError("detector must be auto, paddle, htr, htr_det, onnx_db, or projection")
    routing_mode = o.get("routing_mode", "all")
    if routing_mode not in ("all", "cascade"):
        raise InputError("routing_mode must be all or cascade")
    crop_pad = o.get("crop_pad", 4)
    if isinstance(crop_pad, bool) or not isinstance(crop_pad, int) or not 0 <= crop_pad <= 64:
        raise InputError("crop_pad must be an integer from 0 to 64")
    max_workers = o.get("max_workers")
    if max_workers is not None and (isinstance(max_workers, bool) or not isinstance(max_workers, int) or not 1 <= max_workers <= 8):
        raise InputError("max_workers must be an integer from 1 to 8")
    page_workers = o.get("page_workers")
    if page_workers is not None and (isinstance(page_workers, bool) or not isinstance(page_workers, int) or not 1 <= page_workers <= 4):
        raise InputError("page_workers must be an integer from 1 to 4")
    coherence_backend = o.get("coherence_backend", "ngram")
    if coherence_backend not in ("ngram", "mlm_onnx"):
        raise InputError("coherence_backend must be ngram or mlm_onnx")
    coherence_lambda = o.get("coherence_lambda", 0.35)
    if isinstance(coherence_lambda, bool) or not isinstance(coherence_lambda, (int, float)) or not 0 <= coherence_lambda <= 5:
        raise InputError("coherence_lambda must be a number from 0 to 5")
    coherence_lock_threshold = o.get("coherence_lock_threshold", 0.85)
    if isinstance(coherence_lock_threshold, bool) or not isinstance(coherence_lock_threshold, (int, float)) or not 0 <= coherence_lock_threshold <= 1:
        raise InputError("coherence_lock_threshold must be a number from 0 to 1")
    coherence_min_delta = o.get("coherence_min_delta", 0.15)
    if isinstance(coherence_min_delta, bool) or not isinstance(coherence_min_delta, (int, float)) or not 0 <= coherence_min_delta <= 5:
        raise InputError("coherence_min_delta must be a number from 0 to 5")
    dictionary_scope = o.get("dictionary_scope", "uncertain")
    if dictionary_scope not in ("uncertain", "all"):
        raise InputError("dictionary_scope must be uncertain or all")
    multiview_retry_below = o.get("multiview_retry_below")
    if multiview_retry_below is not None and (
        isinstance(multiview_retry_below, bool)
        or not isinstance(multiview_retry_below, (int, float))
        or not 0 <= multiview_retry_below <= 1
    ):
        raise InputError("multiview_retry_below must be a number from 0 to 1")
    bypass_cache = bool(o.get("bypass_cache", False))
    raw_writer_id = o.get("writer_id")
    writer_id: str | None = None
    if raw_writer_id is not None and str(raw_writer_id).strip() != "":
        writer_id = validate_writer_id(str(raw_writer_id))
        if writer_id is None:
            raise InputError("writer_id must be 1-64 chars of letters, digits, '_' or '-'")
    return RunOptions(preprocess=PreprocessOptions(deskew=bool(pre.get("deskew", True)),
                                                   normalize_illumination=bool(pre.get("normalize_illumination", True)),
                                                   binarization=pre.get("binarization", "sauvola")),
                      engines=chosen, weights=weights,
                      run_zero_weight=bool(o.get("run_zero_weight", False)),
                      detector=detector,
                      routing_mode=routing_mode,
                      crop_pad=crop_pad,
                      analyze_structure=bool(o.get("analyze_structure", True)),
                      detect_tables=bool(o.get("detect_tables", False)),
                      max_workers=max_workers,
                      page_workers=page_workers,
                      profile=bool(o.get("profile", False)),
                      coherence_rescore=bool(o.get("coherence_rescore", False)),
                      coherence_backend=coherence_backend,
                      coherence_lambda=float(coherence_lambda),
                      coherence_lock_threshold=float(coherence_lock_threshold),
                      coherence_min_delta=float(coherence_min_delta),
                      dictionary_postprocess=bool(o.get("dictionary_postprocess", False)),
                      dictionary_scope=dictionary_scope,
                      multiview_retry_below=float(multiview_retry_below) if multiview_retry_below is not None else None,
                      bypass_cache=bypass_cache,
                      writer_id=writer_id)


@app.post("/api/runs")
async def create_run(request: Request, stream: bool = False, file: UploadFile | None = File(None),
                     sample_id: str | None = Form(None), options: str | None = Form(None),
                     ground_truth: str | None = Form(None)):
    opts = _options(options)
    if file is not None and file.filename:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise InputError(f"The file is over {settings.max_upload_mb} MB.")
        limits = security.UploadLimits(
            max_upload_bytes=max_bytes,
            max_pdf_pages=settings.max_pdf_pages,
            max_image_pixels=settings.max_image_pixels,
            max_image_dimension=settings.max_image_dimension,
        )
        name, _ = security.validate_upload(data, file.filename, limits=limits)
        kind, sid = "upload", None
    elif sample_id:
        if sample_id not in SAMPLES:
            raise NotFound("No such sample.")
        data = (settings.samples_dir / f"{sample_id}.png").read_bytes()
        name, kind, sid = SAMPLES[sample_id][0], "sample", sample_id
        gt_file = settings.ground_truth_dir / f"{sample_id}.txt"
        if not ground_truth and gt_file.exists():
            ground_truth = gt_file.read_text(encoding="utf-8")
    else:
        raise InputError("Upload an image or PDF, or choose a sample.")
    pages_bgr = await run_in_threadpool(
        decode,
        data,
        name,
        max_pages=settings.max_pdf_pages,
        max_side=settings.max_side_px,
        max_pixels=settings.max_image_pixels,
        max_dimension=settings.max_image_dimension,
    )
    gt = runs.check_ground_truth(ground_truth or "") or None
    run_id = runs.new_id()
    events: queue.Queue = queue.Queue()
    job = jobs.register(run_id, name, len(pages_bgr))
    events.put({"type": "accepted", "run_id": run_id})

    def emit(stage: str, status: str, details: dict) -> None:
        job.progress(stage, status, details)          # raises jobs.Cancelled at the next boundary
        events.put({"type": "progress", "stage": stage, "status": status, **details})

    def work() -> None:
        acquired = False
        try:
            job.acquire()                              # one run on the CPU at a time; the rest wait
            acquired = True
            t = time.perf_counter()
            emit("queued", "done", {"pages": len(pages_bgr)})
            sess_lex = SessionLexiconCollector()
            wp = (
                WriterProfile.load(opts.writer_id, get_cache())
                if opts.writer_id and not opts.bypass_cache
                else WriterProfile()
            )
            pages = parallel_pages.run_pages(
                pages_bgr,
                opts,
                progress=emit,
                cancel_check=job.check,
                session_lexicon=sess_lex,
                writer_profile=wp,
            )
            job.check()
            runs.save_pages(run_id, pages)
            job.check()
            run = runs.build(run_id, name, kind, sid, opts, pages, time.perf_counter() - t, gt)
            job.check()
            runs.save(run)
            events.put({"type": "result", "run": run})
        except jobs.Cancelled:
            runs.cleanup_partial(run_id)
            events.put({"type": "cancelled", "run_id": run_id})
        except InputError as ex:
            runs.cleanup_partial(run_id)
            events.put({"type": "error", "status": 422, "error": security.redact_secrets(str(ex))})
        except Exception as ex:  # report, don't hang the stream
            runs.cleanup_partial(run_id)
            log.exception("run %s failed", run_id)
            msg = security.redact_secrets(f"The pipeline failed: {type(ex).__name__}: {ex}")
            events.put({"type": "error", "status": 500, "error": msg})
        finally:
            if acquired:
                jobs.slot.release()
            jobs.finish(run_id)
            events.put(None)

    threading.Thread(target=work, daemon=True).start()
    if stream:
        def gen():
            while (ev := events.get()) is not None:
                yield json.dumps(ev) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    last = None
    done = False
    try:
        while not done:
            while True:
                try:
                    ev = events.get_nowait()
                except queue.Empty:
                    break
                if ev is None:
                    done = True
                    break
                last = ev
            if done:
                break
            if await request.is_disconnected():
                job.cancel.set()
                return JSONResponse({"error": "The run was cancelled.", "run_id": run_id}, status_code=409)
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        job.cancel.set()
        raise
    if last and last["type"] == "result":
        return last["run"]
    if last and last["type"] == "cancelled":
        return JSONResponse({"error": "The run was cancelled.", "run_id": run_id}, status_code=409)
    return JSONResponse({"error": (last or {}).get("error", "failed")}, status_code=(last or {}).get("status", 500))


@app.get("/api/runs")
def list_runs(q: str | None = None) -> list[dict]:
    return runs.recent(q=find.check_query(q))


@app.get("/api/search")
def search_runs(
    q: str = "",
    mode: str = "hybrid",
    doc_id: str | None = None,
    name: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    corrected: bool | None = None,
    reviewed: bool | None = None,
    engine: str | None = None,
    min_conf: float | None = None,
    limit: int = 30,
) -> dict:
    return search_index.search_collection(
        settings.runs_dir,
        q,
        mode=mode,
        doc_id=doc_id,
        name_filter=name,
        date_from=date_from,
        date_to=date_to,
        corrected=corrected,
        reviewed=reviewed,
        engine=engine,
        min_conf=min_conf,
        limit=limit,
    )


@app.post("/api/search/reindex")
def reindex_search() -> dict:
    return {"indexed": search_index.rebuild_index(settings.runs_dir)}


@app.get("/api/runs/active")
def active_runs() -> list[dict]:
    return jobs.active()


@app.post("/api/runs/{run_id}/cancel", status_code=202)
def cancel_run(run_id: str) -> dict:
    if not jobs.cancel(run_id):
        raise NotFound("No run in progress with that id.")
    return {"run_id": run_id, "cancelling": True}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    return runs.load(run_id)


@app.delete("/api/runs/{run_id}", status_code=204)
def delete_run(run_id: str) -> Response:
    runs.delete(run_id)
    return Response(status_code=204)


@app.get("/api/runs/{run_id}/pages/{index}/{stage}.jpg")
def page_image(run_id: str, index: int, stage: str):
    return FileResponse(runs.page_image(run_id, index, stage), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=31536000, immutable"})


def _validate_api_model(v: str, provider: str) -> str:
    if ".." in v or v.startswith("/") or "\\" in v:
        raise ValueError("model must not contain path traversal sequences")
    effective = (provider or settings.llm_provider).strip().lower()
    if effective == "gemini" and v:
        cleaned = v.removeprefix("models/")
        if "/" in cleaned:
            raise ValueError("Gemini model name must not contain '/'")
    return v


class CorrectBody(BaseModel):
    mode: str = Field("constrained", pattern="^(constrained|free|disabled)$")
    preset: str = "standard"
    provider: str = Field("", pattern="^(|gemini|openai)$")
    model: str = Field("", max_length=100, pattern=r"^[A-Za-z0-9_.:/\-]*$")
    vision: bool = False
    strategy: str = Field("default", pattern="^(default|votes_only)$")
    local_only: bool = False
    cloud_consent: bool | None = None
    max_retries: int | None = Field(None, ge=0, le=5)
    timeout_s: float | None = Field(None, gt=0, le=300)
    bypass_cache: bool = False

    @field_validator("model")
    @classmethod
    def _reject_traversal(cls, v: str) -> str:
        if ".." in v or v.startswith("/") or "\\" in v:
            raise ValueError("model must not contain path traversal sequences")
        return v

    def model_post_init(self, __context) -> None:
        _validate_api_model(self.model, self.provider)


def _lines_of(page: dict) -> list[ConsensusLine]:
    return [
        ConsensusLine(
            id=line["id"],
            box=tuple(line["box"]),
            quad=line["quad"],
            hypotheses={
                eng: Hypothesis(
                    engine=eng,
                    text=h["text"],
                    conf=h.get("conf"),
                    alternatives=[
                        (str(item[0]), float(item[1]))
                        for item in (h.get("alternatives") or [])
                        if isinstance(item, (list, tuple)) and len(item) == 2
                    ],
                )
                for eng, h in (line.get("hypotheses") or {}).items()
            },
            words=[
                Word(
                    text=w["text"],
                    conf=w["conf"],
                    votes=w["votes"],
                    support=w["support"],
                    box=tuple(w["box"]) if w.get("box") is not None else None,
                    flagged=w.get("flagged", False),
                    raw_confs=w.get("raw_confs") or {},
                    agreement=w.get("agreement"),
                    calibrated_conf=w.get("calibrated_conf"),
                    flag_reasons=list(w.get("flag_reasons") or []),
                    risk_score=float(w.get("risk_score", 0.0)),
                )
                for w in line["words"]
            ],
            text=line["text"],
            conf=line["conf"],
            region_id=line.get("region_id"),
            reading_order=line.get("reading_order"),
        )
        for line in page["lines"]
    ]


def _locked_words_by_page(run: dict) -> dict[int, set[tuple[int, int]]]:
    decisions = (run.get("review") or {}).get("decisions") or {}
    locked: dict[int, set[tuple[int, int]]] = {}
    for key in decisions:
        parts = key.split(":")
        if len(parts) != 3:
            continue
        try:
            p_idx, l_id, w_idx = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        locked.setdefault(p_idx, set()).add((l_id, w_idx))
    return locked


@app.post("/api/runs/{run_id}/correct")
def correct_run(run_id: str, body: CorrectBody, x_gemini_key: str | None = Header(None)) -> dict:
    run = runs.load(run_id)
    locked_by_page = _locked_words_by_page(run)
    t = time.perf_counter()
    pages, diffs, audits, rejected_reasons = {}, {}, {}, {}
    total = {"changed_words": 0, "flagged_words": 0, "reverted": 0}
    notes, provider, model = [], None, None
    api_key = (x_gemini_key or "").strip()
    for p in run["pages"]:
        req = CorrectionRequest(
            mode=body.mode,
            preset=body.preset,
            provider=body.provider,
            model=body.model,
            vision=body.vision,
            api_key=api_key,
            max_retries=body.max_retries,
            timeout_s=body.timeout_s,
            local_only=body.local_only,
            cloud_consent=body.cloud_consent,
            strategy=body.strategy,
            locked_words=locked_by_page.get(p["index"]) or None,
        )
        image = runs.page_image(run_id, p["index"], "deskewed").read_bytes() if body.vision else None
        if correct is _DEFAULT_CORRECT:
            res = correct(_lines_of(p), req, image, cache=get_cache(), bypass_cache=body.bypass_cache)
        else:
            res = correct(_lines_of(p), req, image)
        pages[str(p["index"])] = res["lines"]
        diffs[str(p["index"])] = res["diff"]
        audits[str(p["index"])] = res.get("audit", [])
        for reason, count in (res.get("rejected_reasons") or {}).items():
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + count
        for k in total:
            total[k] += res[k]
        provider, model = res["provider"] or provider, res["model"] or model
        if res["note"]:
            notes.append(res["note"])
    run["correction"] = {"mode": body.mode, "preset": body.preset, "provider": provider, "model": model,
                         "vision": body.vision, "strategy": body.strategy, "pages": pages, "diffs": diffs,
                         "audit": audits, "rejected_reasons": rejected_reasons, **total,
                         "notes": notes, "seconds": round(time.perf_counter() - t, 2),
                         "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    runs.rescore(run)
    runs.save(run)
    return run


class VLMFallbackBody(BaseModel):
    provider: str = Field("", pattern="^(|gemini|openai)$")
    model: str = Field("", max_length=100, pattern=r"^[A-Za-z0-9_.:/\-]*$")
    local_only: bool = False
    cloud_consent: bool = False
    tier_normal_min_conf: float = Field(0.75, ge=0.0, le=1.0)
    tier_vlm_below_conf: float = Field(0.50, ge=0.0, le=1.0)
    min_risk_score: float = Field(0.55, ge=0.0, le=1.0)
    max_crops_per_page: int = Field(10, ge=0, le=50)
    crop_pad: int = Field(8, ge=0, le=64)
    timeout_s: float = Field(30.0, gt=0, le=300)
    max_retries: int = Field(2, ge=0, le=5)

    @field_validator("model")
    @classmethod
    def _reject_traversal(cls, v: str) -> str:
        if ".." in v or v.startswith("/") or "\\" in v:
            raise ValueError("model must not contain path traversal sequences")
        return v

    def model_post_init(self, __context) -> None:
        _validate_api_model(self.model, self.provider)


@app.post("/api/runs/{run_id}/vlm-fallback")
def vlm_fallback_run(run_id: str, body: VLMFallbackBody, x_gemini_key: str | None = Header(None)) -> dict:
    import cv2
    import numpy as np

    run = runs.load(run_id)
    policy = vlm.FallbackPolicy(
        tier_normal_min_conf=body.tier_normal_min_conf,
        tier_vlm_below_conf=body.tier_vlm_below_conf,
        min_risk_score=body.min_risk_score,
        max_crops_per_page=body.max_crops_per_page,
        crop_pad=body.crop_pad,
        provider=body.provider,
        model=body.model,
        local_only=body.local_only,
        cloud_consent=body.cloud_consent,
        timeout_s=body.timeout_s,
        max_retries=body.max_retries,
    )
    effective_provider = (policy.provider or settings.llm_provider).strip().lower()
    api_key = (x_gemini_key or "").strip() if effective_provider == "gemini" else ""
    page_results: dict[str, dict] = {}
    for p in run["pages"]:
        try:
            img_path = runs.page_image(run_id, p["index"], "deskewed")
        except NotFound:
            img_path = runs.page_image(run_id, p["index"], "original")
        buf = np.frombuffer(img_path.read_bytes(), dtype=np.uint8)
        page_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if page_bgr is None:
            raise InputError(f"Couldn't decode saved image for page {p['index']}.")
        res = vlm.run_selective_vlm(_lines_of(p), page_bgr, policy, api_key=api_key)
        page_results[str(p["index"])] = vlm.vlm_result_to_dict(res)
    return {"run_id": run_id, "pages": page_results}


@app.delete("/api/runs/{run_id}/correct")
def clear_correction(run_id: str) -> dict:
    run = runs.load(run_id)
    run["correction"] = None
    runs.rescore(run)
    runs.save(run)
    return run


class ReviewOp(BaseModel):
    page: int
    line: int
    word: int
    action: str
    text: str | None = None


class ReviewBody(BaseModel):
    ops: list[ReviewOp] = Field(..., min_length=1, max_length=5000)


def _learn_from_review(run_id: str, run: dict, ops: list[ReviewOp]) -> None:
    """SC-013-02: update the named persistent WriterProfile from human-verified edits."""
    options = run.get("options") or {}
    wid = validate_writer_id(options.get("writer_id"))
    edits = [op for op in ops if op.action == "edit" and op.text]
    if not wid or options.get("bypass_cache") or not edits:
        return
    cache_obj = get_cache()
    if not cache_obj.enabled:
        return
    wp = WriterProfile.load(wid, cache_obj)
    words = {
        (int(p["index"]), int(ln["id"]), wi): w
        for p in run.get("pages") or []
        for ln in p.get("lines") or []
        for wi, w in enumerate(ln.get("words") or [])
    }
    for op in edits:
        word = words.get((op.page, op.line, op.word))
        if word is None:
            continue
        wp.record_human_edit(str(word.get("text") or ""), op.text)
        box = word.get("box")
        if not box or len(box) != 4:
            continue
        # Visual prototype update only when saved page image and clean word box exist.
        try:
            import cv2

            img_path = runs.page_image(run_id, op.page, "enhanced")
            page_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if page_img is None:
                continue
            x0, y0, x1, y1 = (int(v) for v in box)
            crop = page_img[max(0, y0):min(page_img.shape[0], y1), max(0, x0):min(page_img.shape[1], x1)]
            if crop.size > 0 and crop.shape[1] >= 20 and crop.shape[0] >= 8:
                wp.add_prototype(
                    op.text,
                    classical_word_descriptor(crop),
                    aspect_ratio=crop.shape[1] / max(1.0, float(crop.shape[0])),
                    conf=1.0,
                    human_verified=True,
                )
        except Exception as ex:
            log.warning("run %s: no word prototype from page %d line %d word %d: %s",
                        run_id, op.page, op.line, op.word, ex)
    wp.save()


@app.post("/api/runs/{run_id}/review")
def review_run(run_id: str, body: ReviewBody) -> dict:
    run = runs.load(run_id)
    review.apply(run, [op.model_dump() for op in body.ops])   # checks every op before changing anything
    runs.rescore(run)
    runs.save(run)
    # Learning from the edit is optional: the review is already saved, so a failure here is only logged.
    try:
        _learn_from_review(run_id, run, body.ops)
    except Exception:
        log.exception("run %s: the writer profile was not updated from the review", run_id)
    return run


@app.delete("/api/runs/{run_id}/review")
def clear_review(run_id: str) -> dict:
    run = runs.load(run_id)
    run["review"] = None
    runs.rescore(run)
    runs.save(run)
    return run


class ScoreBody(BaseModel):
    ground_truth: str = Field(..., max_length=200_000)


@app.post("/api/runs/{run_id}/score")
def score_run(run_id: str, body: ScoreBody) -> dict:
    run = runs.load(run_id)
    run["ground_truth"] = runs.check_ground_truth(body.ground_truth) or None
    runs.rescore(run)
    runs.save(run)
    return run


class CustomFieldBody(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    pattern: str = Field(..., min_length=1, max_length=200)
    field_type: str = "custom"


class ExtractBody(BaseModel):
    custom_fields: list[CustomFieldBody] = Field(default_factory=list, max_length=20)
    include_tables: bool = True


@app.post("/api/runs/{run_id}/extract")
def extract_run_fields(run_id: str, body: ExtractBody | None = None) -> dict:
    run = runs.load(run_id)
    req = body or ExtractBody()
    run["extraction"] = extract.extract_run(
        run,
        custom_fields=[cf.model_dump() for cf in req.custom_fields] if req.custom_fields else None,
        include_tables=req.include_tables,
    )
    runs.save(run)
    return run


class VerifyFieldBody(BaseModel):
    field_id: str = Field(..., min_length=1, max_length=64)
    status: str = Field(..., pattern="^(unverified|verified|rejected|edited)$")
    value: str | None = Field(None, max_length=500)


@app.post("/api/runs/{run_id}/extract/verify")
def verify_extracted_field(run_id: str, body: VerifyFieldBody) -> dict:
    run = runs.load(run_id)
    run["extraction"] = extract.verify_field(run, body.field_id, body.status, body.value)
    runs.save(run)
    return run


@app.get("/api/runs/{run_id}/scripts")
def run_scripts(run_id: str) -> dict:
    run = runs.load(run_id)
    lines: list[str] = []
    for p in run.get("pages") or []:
        for txt in review.final_lines(run, p):
            if isinstance(txt, str) and txt.strip():
                lines.append(txt)
    return multilingual.evaluate_multilingual_readiness(
        run["pages"],
        list(engines.REGISTRY),
        final_text="\n".join(lines),
    )


_BATCH_WRITER_PROFILE: contextvars.ContextVar[WriterProfile | None] = contextvars.ContextVar(
    "_BATCH_WRITER_PROFILE", default=None
)


def _process_batch_file(filename: str, data: bytes, raw_opts: dict, cancel_check) -> str:
    opts = _options(json.dumps(raw_opts) if raw_opts else None)
    pages_bgr = decode(
        data,
        filename,
        max_pages=settings.max_pdf_pages,
        max_side=settings.max_side_px,
        max_pixels=settings.max_image_pixels,
        max_dimension=settings.max_image_dimension,
    )
    run_id = runs.new_id()
    job = jobs.register(run_id, filename, len(pages_bgr))
    acquired = False
    try:
        while not jobs.slot.acquire(timeout=0.1):
            cancel_check()
            job.check()
        acquired = True
        cancel_check()
        job.check()
        with jobs._lock:
            job.state = "running"
        t = time.perf_counter()
        sess_lex = SessionLexiconCollector()
        wp = _BATCH_WRITER_PROFILE.get()
        if wp is None:
            wp = (
                WriterProfile.load(opts.writer_id, get_cache())
                if opts.writer_id and not opts.bypass_cache
                else WriterProfile()
            )
        pages = [
            run_page(
                i,
                img,
                opts,
                job.progress,
                cancel_check=lambda: (cancel_check(), job.check()),
                session_lexicon=sess_lex,
                writer_profile=wp,
            )
            for i, img in enumerate(pages_bgr)
        ]
        cancel_check()
        job.check()
        runs.save_pages(run_id, pages)
        run = runs.build(run_id, filename, "upload", None, opts, pages, time.perf_counter() - t, None)
        cancel_check()
        job.check()
        runs.save(run)
        return run_id
    except Exception:
        runs.cleanup_partial(run_id)
        raise
    finally:
        if acquired:
            jobs.slot.release()
        jobs.finish(run_id)


@app.post("/api/batches", status_code=202)
async def create_batch(
    files: list[UploadFile] = File(...),
    options: str | None = Form(None),
    dedupe: bool = Form(True),
) -> dict:
    if not files:
        raise InputError("Upload at least one file for batch processing.")
    if len(files) > settings.max_batch_files:
        raise InputError(f"Batch exceeds maximum of {settings.max_batch_files} files.")
    try:
        opts_dict = json.loads(options) if options else {}
    except json.JSONDecodeError as ex:
        raise InputError("options must be JSON") from ex
    if not isinstance(opts_dict, dict):
        raise InputError("options must be a JSON object")
    _options(json.dumps(opts_dict) if opts_dict else None)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    max_batch_bytes = settings.max_batch_mb * 1024 * 1024
    limits = security.UploadLimits(
        max_upload_bytes=max_bytes,
        max_pdf_pages=settings.max_pdf_pages,
        max_image_pixels=settings.max_image_pixels,
        max_image_dimension=settings.max_image_dimension,
    )
    payloads: list[tuple[str, bytes]] = []
    total_bytes = 0
    for f in files:
        data = await f.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise InputError(f"A file exceeds the {settings.max_upload_mb} MB upload limit.")
        total_bytes += len(data)
        if total_bytes > max_batch_bytes:
            raise InputError(f"Batch exceeds the {settings.max_batch_mb} MB total size limit.")
        safe_name, _ = security.validate_upload(data, f.filename, limits=limits)
        payloads.append((safe_name, data))
    store = _batch_store()
    bjob = store.create_batch(payloads, options=opts_dict, dedupe=dedupe)
    parsed_opts = _options(json.dumps(opts_dict) if opts_dict else None)
    shared_wp = (
        WriterProfile.load(parsed_opts.writer_id, get_cache())
        if parsed_opts.writer_id and not parsed_opts.bypass_cache
        else WriterProfile()
    )

    def _batch_processor(fn: str, dt: bytes, ro: dict, cc) -> str:
        tok = _BATCH_WRITER_PROFILE.set(shared_wp)
        try:
            return _process_batch_file(fn, dt, ro, cc)
        finally:
            _BATCH_WRITER_PROFILE.reset(tok)

    cancel_ev = store.reserve_run(bjob.batch_id)
    try:
        threading.Thread(
            target=store.run_batch,
            args=(bjob.batch_id, _batch_processor),
            kwargs={"reserved_event": cancel_ev},
            daemon=True,
        ).start()
    except BaseException:
        store.release_run(bjob.batch_id, cancel_ev)
        raise
    return bjob.to_dict()


@app.get("/api/batches")
def list_batches() -> list[dict]:
    return _batch_store().list_batches()


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: str) -> dict:
    return _batch_store().get_batch(batch_id).to_dict()


@app.post("/api/batches/{batch_id}/cancel", status_code=202)
def cancel_batch(batch_id: str) -> dict:
    return _batch_store().cancel_batch(batch_id).to_dict()


@app.post("/api/batches/{batch_id}/retry", status_code=202)
def retry_batch(batch_id: str):
    store = _batch_store()
    bjob = store.get_batch(batch_id)
    if store.is_running(batch_id):
        return JSONResponse({"error": "Batch is already running."}, status_code=409)
    if not store.has_eligible_items(batch_id, retry_failed_only=True):
        return bjob.to_dict()
    try:
        cancel_ev = store.reserve_run(bjob.batch_id, retry_failed_only=True)
    except InputError as ex:
        return JSONResponse({"error": str(ex)}, status_code=409)
    try:
        threading.Thread(
            target=store.retry_failed,
            args=(bjob.batch_id, _process_batch_file),
            kwargs={"reserved_event": cancel_ev},
            daemon=True,
        ).start()
    except BaseException:
        store.release_run(bjob.batch_id, cancel_ev)
        raise
    return bjob.to_dict()


@app.get("/api/batches/{batch_id}/export/{fmt}")
def export_batch(batch_id: str, fmt: str):
    body, media, filename = _batch_store().export_batch(batch_id, fmt=fmt, run_loader=runs.load)
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


EXPORTS = {"txt": "text/plain; charset=utf-8", "md": "text/markdown; charset=utf-8",
           "json": "application/json", "alto": "application/xml", "page": "application/xml",
           "pdf": "application/pdf", "csv": "text/csv; charset=utf-8"}


@app.get("/api/runs/{run_id}/export/{fmt}")
def export_run(run_id: str, fmt: str, mode: str = "digitized"):
    if fmt not in EXPORTS:
        raise NotFound("Export formats: txt, md, json, alto, page, pdf, csv.")
    run = runs.load(run_id)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in run["source"]["name"].rsplit(".", 1)[0])[:60] or "document"
    if fmt == "page":
        data, media, filename = export.to_page(run, stem)
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
    if fmt == "pdf":
        if mode == "digitized":
            body: bytes | str = export.to_digitized_pdf(run)
            dl_name = f"{stem}.pdf"
        elif mode == "searchable":
            images = []
            for p in run["pages"]:
                try:
                    img_path = runs.page_image(run_id, p["index"], "deskewed")
                except NotFound:
                    img_path = runs.page_image(run_id, p["index"], "original")
                images.append(img_path.read_bytes())
            body = export.to_pdf(run, images)
            dl_name = f"{stem}_searchable.pdf"
        else:
            raise InputError("pdf mode must be 'digitized' or 'searchable'.")
        return Response(body, media_type=EXPORTS["pdf"],
                        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'})
    else:
        body = {"txt": export.to_text, "md": export.to_markdown, "json": export.to_json,
                "alto": export.to_alto, "csv": export.to_tables_csv}[fmt](run)
        if fmt == "csv" and not body:
            raise NotFound("No tables were detected in this run.")
    ext = "xml" if fmt == "alto" else fmt
    return Response(body, media_type=EXPORTS[fmt],
                    headers={"Content-Disposition": f'attachment; filename="{stem}.{ext}"'})


@app.get("/api/cache/stats")
def cache_stats() -> dict:
    return get_cache().stats()


@app.get("/api/cache/writers")
def list_cache_writers() -> list[dict]:
    return get_cache().list_writers()


@app.delete("/api/cache/writers/{writer_id}")
def delete_cache_writer(writer_id: str) -> dict:
    wid = validate_writer_id(writer_id)
    if wid is None:
        raise InputError("Invalid writer_id.")
    removed = get_cache().delete_writer(wid)
    return {"deleted": removed, "writer_id": wid}


@app.delete("/api/cache")
def clear_cache() -> dict:
    return get_cache().clear()


@app.get("/api/eval")
def eval_results():
    p = settings.ground_truth_dir.parent / "results.json"
    if not p.exists():
        raise NotFound("No evaluation yet. Run `make eval`.")
    return json.loads(p.read_text(encoding="utf-8"))


if settings.client_dist.exists():
    if (settings.client_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=settings.client_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path == "api" or path.startswith("api/") or not (settings.client_dist / "index.html").exists():
            raise NotFound("Not found.")  # unknown API paths stay JSON 404s, never the HTML app
        dist_root = settings.client_dist.resolve()
        try:
            f = (dist_root / path).resolve()
        except (OSError, ValueError):
            raise NotFound("Not found.") from None
        if path and f.is_file() and dist_root in f.parents:
            return FileResponse(f)
        return FileResponse(dist_root / "index.html")
