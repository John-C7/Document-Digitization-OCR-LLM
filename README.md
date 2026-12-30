# Digitizing Handwritten Documents with Ensemble OCR and LLM Post-Correction

Final-year research project for handwritten document digitization. An adaptive preprocessing pipeline
prepares each page, PP-OCRv6 detects lines once, four OCR engines read the shared line crops, and a
ROVER vote combines their hypotheses with calibrated confidence, disagreement, and risk scores. An
optional constrained LLM corrector (or selective VLM fallback) can adjust only flagged words with a
full audit trail, and a human reviewer can proofread and edit words directly in the web studio. Results
export to **TXT**, **Markdown**, **JSON**, **CSV** (detected tables), **ALTO XML**, **PAGE XML**, and
**searchable PDF**.

**Papers**
1. P. Nandihal, J. C. JT, A. Albuquerque, A. Pendyala, C. BR. *Comprehensive Study on Digitization of
   Handwritten Documents using OCR and LLM.* Journal of Information Technology and Sciences (JOITS)
   11(1), 17–23, 2025. [Article](https://matjournals.net/engineering/index.php/JOITS/article/view/1367) ·
   [PDF](https://matjournals.net/engineering/index.php/JOITS/article/download/1367/2082)
2. *Implementation of a Handwritten Document Digitization System Using Ensemble OCR and LLM Enhancement.*
   DigitalXplore Proceedings. [Proceedings](https://digitalxplore.org/proceeding.php?pid=3076) ·
   [Abstract](https://digitalxplore.org/abstract.php?pdf_id=11461)

![The studio in dark mode: confidence-tinted words, compact toolbar, and all 8 tabs visible at 1440px](docs/screenshots/studio-1440-dark-polished.png)

## Architecture

Detailed Mermaid diagrams for the full application flow, 4-tier SQLite cache, CPU thread partitioning, and layer-by-layer neural network architectures live in [docs/architecture.md](docs/architecture.md) and [docs/models.md](docs/models.md).

```mermaid
flowchart LR
    In["Image / PDF\n(200 DPI)"] --> Pre["Preprocessing\n(±28° deskew,\nillumination, Sauvola)"]
    Pre --> Det["ONNX PP-OCRv6_small_det\n(edge filter + Sobel rescue)"]
    Det --> Struct["Layout & Tables\n(multi-col + row-voting)"]
    Struct --> Route["Visual Line Router\n(5 features, 3-way)"]
    Route --> Read["Shared-Crop Readers\n(HTR v4.1 INT8 LPT,\nPP-OCRv6, Tess, EasyOCR)"]
    Read --> Rover["ROVER Consensus\n(calibrated conf + risk)"]
    Rover --> Post["Post-Processing\n(Dict / Coherence /\nConstrained LLM / VLM)"]
    Post --> Review["Studio Review\n(review.final_lines)"]
    Review --> Out["Exports\n(TXT, MD, JSON, CSV,\nALTO, PAGE, PDF)"]
    Read <--> Cache["4-Tier WAL Cache\n(exact, template, writer)"]
    Post <--> Cache
```

## Key capabilities (Phases 1–4 + Wave 2 Polish)

- **Fast ONNX line detection & adaptive preprocessing (`onnx_det.py`, `imaging.py`, `layout.py`).** Quality diagnostics, perspective warp, wide-angle 3-stage `±28°` projection deskew, illumination norm, conservative denoise, CLAHE, and Sauvola/Otsu views. Line detection runs via a cached native ONNX Runtime `PP-OCRv6_small_det` session (long side ≤ 2048 px) with 3-condition `reject_edge_marks()` and `<30%` coverage-gated Sobel rescue.
- **HTR v4.1 Masked Conformer-CTC & visual routing (`models/htr_v4.py`, `router.py`, `parallel_pages.py`).** Padding-invariant 95-symbol mixed-case line reader (`MaskedGroupNorm2d` + 6× RoPE Conformer + self-conditioned CTC, hybrid dynamic INT8 `15.9 MB` ONNX) paired with a fast pruned beam-20 near-tie lexicon decoder (`ctc.py`), a 5-feature OpenCV/NumPy printed-vs-handwritten line router (3-way cascade), post-detection concurrent LPT line reading (`SC-018-07`), and optional RAM-guarded multi-process page execution (`PAGE_WORKERS`).
- **4-tier local SQLite WAL cache (`cache.py`).** Exact SHA-256 detection/hypothesis caching (Tier 1), verified static-boilerplate region reuse (Tier 2), secret-guarded decision caching (Tier 3), and per-writer lexicon/bigram/prototype adaptation (Tier 4).
- **Structure, reading order & tables (`structure.py`, `tables.py`).** Gutter-based multi-column reading order (`top headings → left-to-right columns → footnotes → marginals`), paragraph/region hierarchy, and opt-in bordered/borderless table recognition with row-voting column gutters and merged-cell spans (`col_span > 1`).
- **ROVER ensemble & uncertainty (`rover.py`, `metrics.py`).** Shared line crops prevent cross-engine
  line misalignment. Null votes suppress single-engine insertions, case-insensitive matching lets the
  uppercase IAM CRNN vote, and a lexicon bonus resolves spelling disagreements. Every word carries
  `raw_confs`, `agreement`, `calibrated_conf`, `flag_reasons`, and `risk_score`. Default production
  weights are `paddle: 1.0, crnn: 0.59, tesseract: 0.0, easyocr: 0.0` (`LEXICON_BONUS = 2.0`).
- **Constrained LLM correction & selective VLM fallback (`correct.py`, `vlm.py`).** Supports Gemini
  (header-only API key) or any OpenAI-compatible local server (e.g. Ollama). `enforce_with_audit()` logs
  provenance and rejection reasons (`human_reviewed`, `unflagged_word`, `unauthorized_insertion`,
  `not_in_ocr_votes`, `number_or_date_protected`, `proper_noun_protected`, `grammar_rewrite_rejected`).
  Optional tiered VLM fallback enforces `local_only` and explicit `cloud_consent` policies.
- **Human-in-the-loop Studio (`client/src/studio/`).**
  - **Viewer:** fit-to-width (`W`), master overlay toggle, confidence/risk heatmap overlay,
    original-vs-processed split-slider comparison, and fullscreen (`F`).
  - **Word Inspector & inline editing:** sticky desktop inspector showing the word crop, per-engine
    votes, raw/calibrated confidences, risk score, flag reasons, LLM audit entry, and inline edit form
    backed by an immutable **Undo/Redo** stack (`Ctrl/⌘ Z`, `Ctrl/⌘ Shift Z`) and persistent per-word drafts.
  - **Proofreading Review tab:** keyboard-first stepping through flagged words (`Enter` confirm, number
    pick, `E` edit, `Backspace` delete, `J`/`K` move). Decisions override OCR/LLM in the single final text.
  - **Analytics Dashboard:** active-run CER/WER (when ground truth exists), 10-bin confidence histogram,
    pairwise engine disagreement heatmap, stage latencies & peak memory, correction/review workload,
    reliability diagram, and live `/api/eval` benchmark comparison.
  - **Structured extraction (`ExtractTab`):** built-in extractors (`title`, `date`, `reference_number`,
    `address`, `name`, `key_value`, `table`) and ReDoS-guarded custom regex templates reading the final
    reviewed text, with verification persistence and click-to-jump source boxes.
  - **Batch runs & cooperative cancellation (`batch.py`, `jobs.py`).** Persistent atomic `BatchStore`
    with SHA-256 deduplication, per-file failure isolation, cooperative mid-batch **Stop** (including
    client-disconnect cancellation on non-streaming `POST /api/runs`), **Retry**, and **Resume**.
  - **Collection search (`search_index.py`).** Persistent `.search_index.json` supporting `lexical`,
    offline TF-IDF/trigram `semantic`, and `hybrid` modes with metadata/date filters and click-to-jump
    match locations.
  - **Experimental multilingual scaffolding (`multilingual.py`).** Unicode script detection (`Latin`,
    `Kannada`, `Devanagari`, `Arabic`, `Cyrillic`, `Greek`, `Han`, `Hiragana`, `Katakana`, `Hangul`,
    `Other`), NFC normalization, script-aware engine routing (2% non-Latin noise threshold to avoid false
    exclusions from stray characters), and `GET /api/runs/{id}/scripts`.
- **Exports (`export.py`).** Plain text (`TXT`), Markdown (`MD`, with Markdown tables when detected),
  structured `JSON`, table `CSV` (returns `404` JSON when no tables are detected), `ALTO XML`,
  `PAGE XML` (2019 schema, multi-region reading order), and searchable `PDF`.
- **Upload security (`security.py`).** Magic-byte type detection, filename sanitization, header-only
  decompression-bomb checks, PDF dimension limits, secret redaction, and retention cleanup.

| Original vs. enhanced split comparison | Analytics dashboard & calibration |
|---|---|
| ![Original vs Enhanced split comparison](docs/screenshots/studio-1440-light-compare.png) | ![Analytics dashboard](docs/screenshots/studio-1440-light-analytics.png) |
| **Proofreading a flagged word** | **Batch queue with Stop & Resume** |
| ![Review tab](docs/screenshots/studio-1440-light-review.png) | ![Batch queue](docs/screenshots/studio-1440-light-batch.png) |

## Benchmark results

Reproduced by `eval/run_eval.py --fresh` on **2026-12-23** (commit `6e06369+dirty`, AMD64 Windows, CPU
only). Full tables, ablations, bootstrap CIs, and latencies are in [eval/RESULTS.md](eval/RESULTS.md)
(machine-readable: [eval/results.json](eval/results.json)); detailed analysis is in
[docs/findings.md](docs/findings.md). CER/WER are in **%**, pooled; lower is better. *norm* =
case-folded, punctuation removed.

| System | Bundled samples (3 pages): CER | WER | IAM test subset (100 lines): CER | WER |
|---|---:|---:|---:|---:|
| PP-OCRv6 (medium) | 4.6 | 24.0 | 9.0 | 34.4 |
| Custom CRNN-CTC | 81.2 | 99.0 | 83.7 | 101.8 |
| Tesseract 5 | 37.3 | 80.8 | 40.7 | 81.7 |
| EasyOCR | 42.9 | 97.1 | 44.4 | 97.1 |
| ROVER, equal weights | 6.3 | 27.9 | 11.1 | 35.4 |
| ROVER, no lexicon bonus | 4.6 | 24.0 | 9.0 | 34.4 |
| **ROVER (default)** | **3.2** | **19.2** | **8.0** | **30.6** |
| ROVER (adaptive weights) | 3.2 | 19.2 | 8.2 | 31.2 |

- **Paired bootstrap (default ROVER − PP-OCRv6, 1000 resamples, 95% CI):**
  - Samples: CER **-1.36 pp** `[-2.94, -0.72]`, WER **-4.81 pp** `[-12.90, -2.56]`.
  - IAM: CER **-0.97 pp** `[-1.47, -0.51]`, WER **-3.77 pp** `[-5.11, -2.47]`.
- **Held-out 50-line IAM split** (weights searched on the 50 dev lines): `{'paddle': 1.0, 'crnn': 0.5, 'tesseract': 0.0, 'easyocr': 0.0}`, lexicon bonus `2.0` → CER **9.6%** (default weights **9.2%**, PP-OCRv6 alone **10.8%**; tuned − default `+0.38 pp [-0.10, +0.90]`).
- **Calibration:** Samples ECE `0.140` / Brier `0.123`; IAM ECE `0.077` / Brier `0.142`.
- **LLM correction / selective VLM:** **unmeasured** in this run (no Ollama server at `localhost:11434`, `GEMINI_API_KEY` and `OPENAI_API_KEY` unset).
- **Mean wall-clock latency (CPU):** Samples `31.7 s/page` (`detect` 29.1 s; summed stage times 33.5 s due to concurrent `read:*`); IAM `5.5 s/line` (`detect` 4.8 s; summed stage times 5.9 s). Note: `read:paddle` (0.1–0.7 ms) only retrieves text already recognized during `detect`.

**Reported in the papers** (v1 system and test set, not reproduced here): the ensemble lowers CER from
15% (individual OCR) to 7%, and LLM enhancement lowers it to 5%; WER falls from 25% to 8%.

## Quick start

Requirements: Python 3.12 via [uv](https://docs.astral.sh/uv/), Node 20.19+ (22 LTS recommended), and
Tesseract 5 (`brew install tesseract`, `apt install tesseract-ocr`, or the Windows UB-Mannheim
installer).

### Linux / macOS (`make`)

```bash
make install     # Python env (uv) + client dependencies
make models      # Download/verify CRNN weights (PP-OCRv6 & EasyOCR download on first run)
make api         # FastAPI backend on :8000 (API docs at /docs)
make web         # Studio dev server on :5173 (proxies /api to :8000)
# or, as a single process:  make serve  → http://localhost:8000
```

### Windows (PowerShell)

```powershell
uv --directory backend sync --extra dev --python 3.12
npm --prefix client install
uv --directory backend run python ../scripts/download_models.py

# Terminal 1 — backend on :8000
backend\.venv\Scripts\uvicorn.exe docdigitize.api:app --app-dir backend --port 8000

# Terminal 2 — studio on :5173
npm --prefix client run dev
```

### Optional environment variables (`backend/.env`)

Copy `backend/.env.example` to `backend/.env` to configure optional features:

- `GEMINI_API_KEY` / `GEMINI_MODEL` — server-side Gemini key (sent in `x-goog-api-key` header only).
- `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_MODEL` — local Ollama / vLLM / LM Studio endpoint.
- `REQUIRE_CLOUD_CONSENT=true` — enforce explicit consent before cloud LLM/VLM calls.
- `DOCDIGITIZE_USE_GPU=true` — enable optional GPU ONNX Runtime provider for CRNN with CPU fallback.
- **Opt-in PaddleOCR CPU speed/recall knobs** (defaults unchanged to protect dense historical handwriting recall):
  - `PADDLE_DET_LIMIT_SIDE_LEN` (e.g., `1280` or `960`)
  - `PADDLE_DET_LIMIT_TYPE` (`max` or `min`)
  - `PADDLE_CPU_THREADS` (integer thread count)

### CLI, tests & evaluation

```bash
# CLI (formats: txt, md, json, alto, page)
uv --directory backend run python -m docdigitize page.jpg --format md

# Tests & checks
make test          # pytest (372 passed, 4 deselected with fake engines) + vitest (36 passed)
make test-models   # real OCR engines on bundled samples (~1 min)
make lint          # ruff + eslint + tsc
make check         # lint + test + build

# Reproducible evaluation (IAM test data is never committed)
make iam           # fetch 100-line IAM test subset
make eval          # cached run → eval/RESULTS.md + eval/results.json
make eval-fresh    # fresh OCR run on every item
```

## Repository

| Path | Purpose |
|---|---|
| `backend/docdigitize/` | FastAPI app (`api.py`), pipeline, adaptive imaging, layout/structure/tables, OCR engines, ROVER, LLM correction, selective VLM, batch store, search index, extraction, security, exports |
| `HTRPipeline/` | Vendored word detector + CRNN-CTC reader (adapted from `githubharald/HTRPipeline`) |
| `models/` | CRNN weights (`make models`), `reader.json` (42-symbol vocabulary), `rcnn_train.py` |
| `client/` | Academic project page (`/`) and Studio (`/studio`): React 19 + TypeScript + Vite 7 |
| `eval/` | Sample ground truth, IAM fetcher, evaluation runner, `RESULTS.md`, `results.json` |
| `specs/` | Behavioural specifications and scenario IDs (`SC-NNN-NN`) verified by tests |
| `docs/` | `architecture.md`, `models.md`, `findings.md`, ADRs, and Studio screenshots |

## Limitations

- **English-focused.** Default production models and evaluation sets target English handwriting.
  Multilingual language packs (`kn`, `en+kn`, `hi`, `fr`, `de`, `es`, `ru`, `ar`) are **experimental
  scaffolding** only and have not been benchmarked on held-out non-Latin datasets.
- **PDF invisible text layer.** Searchable PDF export currently uses WinAnsi Helvetica, so non-Latin
  scripts cannot render inside the invisible PDF text layer without bundled Unicode fonts (plain text,
  Markdown, JSON, ALTO XML, and PAGE XML support UTF-8 non-Latin round-trips).
- **CPU detection latency (legacy Paddle path vs ONNX).** The default PaddlePaddle `PP-OCRv6_medium_det` CPU path (`limit_type=min, limit_side_len=64`) dominates page latency (`26.6–134.7 s`, `detect` `19.8–112.1 s`). Enabling the cached native ONNX Runtime `PP-OCRv6_small_det` detector (`ONNX_DET_MODEL_PATH`, `FAST_DETECTOR=onnx_db`) cuts median detection latency to **`908.2 ms/page`** (`9.5×` faster, p95 `1,473.8 ms`; see [docs/models.md](docs/models.md)).
- **2-engine flag recall.** With only `paddle` and `crnn` receiving non-zero weights, `FLAG_BELOW=0.6` yields low error recall on single-engine disagreements that score `0.62–0.73` confidence. `flag_reasons` and `risk_score` surface those disagreements; see [docs/findings.md](docs/findings.md).
- **Layout edge cases.** Strongly curved open-book photos (beyond planar perspective/deskew), narrow-spine 2-page ledger spreads, and non-Latin manuscripts with marginalia can still collapse into merged lines or a single region.
- **CRNN / HTR vocabulary.** The legacy bundled v1 CRNN (`models/reader.json`) knows capitals, digits, `ÄÖÜ`, `'`, `-`, and `’` only (42 symbols). Installing HTR v4.1 (`MaskedConformerHTR`, 95 printable ASCII symbols, mixed-case, line-level) removes this limitation; see [docs/models.md](docs/models.md).
- **LLM/VLM evaluation.** Constrained LLM correction and selective VLM fallback are implemented with
  audit trails and policy guards, but accuracy deltas remain unmeasured without an API key or local
  Ollama server.

## Authors

Priya Nandihal · John Charles J T · Alan Albuquerque · Akhil Pendyala · Chathur BR

The word detector and CRNN reader build on [HTRPipeline](https://github.com/githubharald/HTRPipeline) by
Harald Scheidl. PP-OCRv6 is from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0).
