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

from . import __version__, engines, export, find, jobs, review, runs
from .config import DEFAULT_WEIGHTS, settings
from .correct import PRESETS, CorrectionRequest, correct
from .errors import InputError, NotFound
from .imaging import PreprocessOptions, decode
from .model import ConsensusLine, Hypothesis, Word
from .pipeline import RunOptions, run_page

log = logging.getLogger("docdigitize.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    if settings.warm_up:  # load models in the background so the first run doesn't wait 30 s
        threading.Thread(
            target=lambda: [
                e.ensure_loaded()
                for name, e in engines.REGISTRY.items()
                if DEFAULT_WEIGHTS.get(name, 1.0) > 0.0
            ],
            daemon=True,
        ).start()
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
            "default_weights": DEFAULT_WEIGHTS, "presets": list(PRESETS),
            "llm": {"provider": settings.llm_provider, "gemini_key_configured": bool(settings.gemini_api_key),
                    "gemini_model": settings.gemini_model, "openai_base_url": settings.openai_base_url,
                    "openai_model": settings.openai_model or None},
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_pdf_pages": settings.max_pdf_pages}}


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
    pre = o.get("preprocess") or {}
    if pre.get("binarization", "sauvola") not in ("sauvola", "otsu"):
        raise InputError("binarization must be sauvola or otsu")
    weights = dict(DEFAULT_WEIGHTS)
    for k, v in (o.get("weights") or {}).items():
        if k in weights:
            if not isinstance(v, (int, float)) or not 0 <= v <= 5:
                raise InputError(f"weight for {k} must be a number from 0 to 5")
            weights[k] = float(v)
    chosen = [e for e in (o.get("engines") or list(DEFAULT_WEIGHTS)) if e in engines.REGISTRY]
    if not chosen:
        raise InputError("Pick at least one engine.")
    return RunOptions(preprocess=PreprocessOptions(deskew=bool(pre.get("deskew", True)),
                                                   normalize_illumination=bool(pre.get("normalize_illumination", True)),
                                                   binarization=pre.get("binarization", "sauvola")),
                      engines=chosen, weights=weights,
                      run_zero_weight=bool(o.get("run_zero_weight", False)))


@app.post("/api/runs")
async def create_run(stream: bool = False, file: UploadFile | None = File(None), sample_id: str | None = Form(None),
                     options: str | None = Form(None), ground_truth: str | None = Form(None)):
    opts = _options(options)
    if file is not None and file.filename:
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise InputError(f"The file is over {settings.max_upload_mb} MB.")
        name, kind, sid = file.filename, "upload", None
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
    pages_bgr = await run_in_threadpool(decode, data, name, max_pages=settings.max_pdf_pages,
                                        max_side=settings.max_side_px)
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
            pages = [run_page(i, img, opts, emit, cancel_check=job.check) for i, img in enumerate(pages_bgr)]
            job.check()
            runs.save_pages(run_id, pages)
            run = runs.build(run_id, name, kind, sid, opts, pages, time.perf_counter() - t, gt)
            runs.save(run)
            events.put({"type": "result", "run": run})
        except jobs.Cancelled:
            events.put({"type": "cancelled", "run_id": run_id})
        except InputError as ex:
            events.put({"type": "error", "status": 422, "error": str(ex)})
        except Exception as ex:  # report, don't hang the stream
            log.exception("run %s failed", run_id)
            events.put({"type": "error", "status": 500, "error": f"The pipeline failed: {type(ex).__name__}: {ex}"})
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

    def drain() -> dict | None:
        last = None
        while (ev := events.get()) is not None:
            last = ev
        return last

    last = await run_in_threadpool(drain)
    if last and last["type"] == "result":
        return last["run"]
    if last and last["type"] == "cancelled":
        return JSONResponse({"error": "The run was cancelled.", "run_id": run_id}, status_code=409)
    return JSONResponse({"error": (last or {}).get("error", "failed")}, status_code=(last or {}).get("status", 500))


@app.get("/api/runs")
def list_runs(q: str | None = None) -> list[dict]:
    return runs.recent(q=find.check_query(q))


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


class CorrectBody(BaseModel):
    mode: str = Field("constrained", pattern="^(constrained|free)$")
    preset: str = "standard"
    provider: str = Field("", pattern="^(|gemini|openai)$")
    model: str = Field("", max_length=100, pattern=r"^[A-Za-z0-9_.:/\-]*$")
    vision: bool = False

    @field_validator("model")
    @classmethod
    def _reject_traversal(cls, v: str) -> str:
        if ".." in v or v.startswith("/") or "\\" in v:
            raise ValueError("model must not contain path traversal sequences")
        return v

    def model_post_init(self, __context) -> None:
        effective = self.provider or settings.llm_provider
        if effective == "gemini" and self.model:
            cleaned = self.model.removeprefix("models/")
            if "/" in cleaned:
                raise ValueError("Gemini model name must not contain '/'")


def _lines_of(page: dict) -> list[ConsensusLine]:
    return [
        ConsensusLine(
            id=line["id"],
            box=tuple(line["box"]),
            quad=line["quad"],
            hypotheses={
                eng: Hypothesis(engine=eng, text=h["text"], conf=h.get("conf"))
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
                )
                for w in line["words"]
            ],
            text=line["text"],
            conf=line["conf"],
        )
        for line in page["lines"]
    ]


@app.post("/api/runs/{run_id}/correct")
def correct_run(run_id: str, body: CorrectBody, x_gemini_key: str | None = Header(None)) -> dict:
    run = runs.load(run_id)
    req = CorrectionRequest(mode=body.mode, preset=body.preset, provider=body.provider, model=body.model,
                            vision=body.vision, api_key=(x_gemini_key or "").strip())
    t = time.perf_counter()
    pages, diffs, total = {}, {}, {"changed_words": 0, "flagged_words": 0, "reverted": 0}
    notes, provider, model = [], None, None
    for p in run["pages"]:
        image = runs.page_image(run_id, p["index"], "deskewed").read_bytes() if body.vision else None
        res = correct(_lines_of(p), req, image)
        pages[str(p["index"])] = res["lines"]
        diffs[str(p["index"])] = res["diff"]
        for k in total:
            total[k] += res[k]
        provider, model = res["provider"] or provider, res["model"] or model
        if res["note"]:
            notes.append(res["note"])
    run["correction"] = {"mode": body.mode, "preset": body.preset, "provider": provider, "model": model,
                         "vision": body.vision, "pages": pages, "diffs": diffs, **total,
                         "notes": notes, "seconds": round(time.perf_counter() - t, 2),
                         "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    runs.rescore(run)
    runs.save(run)
    return run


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


@app.post("/api/runs/{run_id}/review")
def review_run(run_id: str, body: ReviewBody) -> dict:
    run = runs.load(run_id)
    review.apply(run, [op.model_dump() for op in body.ops])   # checks every op before changing anything
    runs.rescore(run)
    runs.save(run)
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


EXPORTS = {"txt": "text/plain; charset=utf-8", "md": "text/markdown; charset=utf-8",
           "json": "application/json", "alto": "application/xml", "page": "application/xml",
           "pdf": "application/pdf"}


@app.get("/api/runs/{run_id}/export/{fmt}")
def export_run(run_id: str, fmt: str):
    if fmt not in EXPORTS:
        raise NotFound("Export formats: txt, md, json, alto, page, pdf.")
    run = runs.load(run_id)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in run["source"]["name"].rsplit(".", 1)[0])[:60] or "document"
    if fmt == "page":
        data, media, filename = export.to_page(run, stem)
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
    if fmt == "pdf":
        images = []
        for p in run["pages"]:
            try:
                img_path = runs.page_image(run_id, p["index"], "deskewed")
            except NotFound:
                img_path = runs.page_image(run_id, p["index"], "original")
            images.append(img_path.read_bytes())
        body: bytes | str = export.to_pdf(run, images)
    else:
        body = {"txt": export.to_text, "md": export.to_markdown, "json": export.to_json, "alto": export.to_alto}[fmt](run)
    ext = "xml" if fmt == "alto" else fmt
    return Response(body, media_type=EXPORTS[fmt],
                    headers={"Content-Disposition": f'attachment; filename="{stem}.{ext}"'})


@app.get("/api/eval")
def eval_results():
    p = settings.ground_truth_dir.parent / "results.json"
    if not p.exists():
        raise NotFound("No evaluation yet. Run `make eval`.")
    return json.loads(p.read_text(encoding="utf-8"))


if settings.client_dist.exists():
    app.mount("/assets", StaticFiles(directory=settings.client_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/") or not (settings.client_dist / "index.html").exists():
            raise NotFound("Not found.")  # unknown API paths stay JSON 404s, never the HTML app
        f = settings.client_dist / path
        if path and f.is_file() and settings.client_dist in f.resolve().parents:
            return FileResponse(f)
        return FileResponse(settings.client_dist / "index.html")
