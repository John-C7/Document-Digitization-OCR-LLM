# docdigitize: notes for coding agents

Final-year research project: handwritten document digitization with an ensemble of OCR engines,
ROVER voting and constrained LLM correction. Accuracy claims must be reproducible.

## Stack
- Backend: Python 3.12, uv (`backend/pyproject.toml`, `backend/uv.lock`), FastAPI, OpenCV, PaddleOCR 3.7
  (PP-OCRv6), Tesseract 5, EasyOCR, the vendored `HTRPipeline/` CRNN (ONNX). Package: `backend/docdigitize/`.
- Frontend: React 19 + TypeScript + Vite 7 in `client/`, plain CSS with tokens (no Tailwind). The project
  page is `/` and the studio is `/studio`.
- Ports: API :8000 (`make api`), Vite :5173 (`make web`, proxies `/api`).

## Commands
`make install` · `make models` · `make api` · `make web` · `make test` (pytest with fake engines, then vitest) ·
`make test-models` (real engines, ~1 min) · `make lint` · `make eval` · `make check` · `scripts/check-scenarios.sh`

## Layout
- `backend/docdigitize/`:
  - `pipeline.py` (preprocess → detect → read → vote), `imaging.py`, `layout.py`
  - `engines/{paddle,crnn,tesseract,easyocr_engine}.py`, `rover.py`, `correct.py`
  - `runs.py`, `export.py`, `api.py`, `__main__.py` (CLI)
  - `review.py` (proofreading: decisions and the final text), `jobs.py` (runs in progress, cancel), `find.py` (search)
- `eval/`: `fetch_iam_lines.py`, `run_eval.py`, `make_teaser.py`, `ground_truth/`, `RESULTS.md`, `results.json`
- `specs/NNN-*/spec.md`: scenarios `### SC-NNN-NN`. Tests are named `test_SC_NNN_NN_*`.
- `client/src/api/types.ts`: the HTTP contract. Change it together with `api.py`/`runs.py`.
- `client/src/lib/*.ts`: pure functions with vitest tests (`*.test.ts`, `const SCENARIO = 'SC-…'`); the studio is in
  `client/src/studio/`.

## Rules
1. **Spec first.** A behaviour change starts as a scenario in `specs/`, then a failing test that names it,
   then the code. `scripts/check-scenarios.sh` must stay green.
2. **Numbers come from `make eval`.** Never type an accuracy figure into the README or the project page.
   The page reads `client/src/data/results.json`. Keep "reported in the papers" separate from "reproduced".
3. **No tuning on test data.** Weights and `LEXICON_BONUS` are searched on the dev half of the IAM subset
   only. If you change `DEFAULT_WEIGHTS`, rerun `make eval` and update `docs/findings.md`.
4. **Never commit:** `eval/data/` (IAM: redistribution is forbidden), `eval/cache/`, `models/*.onnx`,
   `backend/.env`, `backend/.runs/`, real people's documents.
5. **Keys:** server-side only, sent in headers, never in URLs, logs, run JSON or the browser bundle.
6. **Model names live in config** (`config.py` / `.env`), never in code paths.
7. Engines must fail independently. One missing engine must not break a run (`engines/base.py`).
8. Keep negative results. If an idea doesn't help, write it into `docs/findings.md` with the number.
9. **One final text.** Anything that reads "the text of a run" (an export, a score, search, the studio's Final view)
   goes through `review.final_lines` / `review.final_text` / `run["final"]`: decision > correction > consensus
   (ADR-0005). Never read `correction.pages` directly for output.
10. Long work reports progress through the pipeline's callback; `jobs.Job.progress` turns a cancel into
    `jobs.Cancelled` at the next stage, engine or page. Don't add blocking waits that ignore it.

## Owner-only [HAND] decisions (don't decide these for the owner)
- The LICENSE (co-author agreement) and the HTRPipeline licence question (`specs/007`).
- The affiliation shown on the project page (`client/src/site.ts`).
- Which Gemini model to default to, and the LLM evaluation run with their key (`specs/003`).
- Any wording of the papers' claims.
