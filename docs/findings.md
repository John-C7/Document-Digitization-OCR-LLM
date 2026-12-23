# Findings: v2 (PR #1) → v3

All numbers were measured on 2026-10-02 on an Apple M4 Pro, CPU only, with the same data, metric code and
pooling (`backend/docdigitize/metrics.py`):
- **v2** is the `improvements` branch (commit 42f2172) run as shipped (`eval/v2_baseline.json`);
- **v3** is this branch (`eval/RESULTS.md`).

CER/WER are in %; lower is better.

## Headline

| | Samples (3 pages) CER / WER | IAM subset (100 lines) CER / WER |
|---|---|---|
| v2 ensemble, as shipped | 157.5 / 225.0 | 144.1 / 208.2 |
| v2 best single engine (Tesseract) | 43.2 / 95.2 | 53.6 / 95.4 |
| v3 PP-OCRv6 alone | 4.6 / 24.0 | 9.0 / 34.2 |
| **v3 ROVER (default)** | **4.2 / 20.2** | **8.3 / 29.6** |

A CER over 100% means the output had more errors than the reference had characters: v2's
ensemble added words. The papers report 7% for the ensemble and 5% with the LLM. Those may hold
for the setup in the papers, but the v2 code with today's dependencies does not reproduce them.

## What was wrong in v2, and the fix

| # | Problem | Evidence | Fix (spec) |
|---|---|---|---|
| 1 | PaddleOCR never ran: `paddleocr>=2.7` installs 3.x, which rejects `show_log`; the error was caught and logged as a "notice" | v2 PaddleOCR CER 100% (empty output) | PaddleOCR 3.7 `.predict()` API, PP-OCRv6, pinned (001-01) |
| 2 | Engines were aligned by line *index*; EasyOCR returns words, not lines | v2 ensemble CER worse than every engine | detect lines once and read the same crops with every engine (001-02) |
| 3 | ROVER ignored "no word here" votes, so every insertion survived | "haul wert hen tuk" in v2 output | null votes (002-02) |
| 4 | Words compared by character *sets* (Jaccard): "on" matched "no" | — | normalised Levenshtein similarity (002-01) |
| 5 | Confidence clamped to 68–99%, and a flat 86% for a single engine | 83–95% shown with CER over 100% | vote share, unclamped; calibration measured (002-04) |
| 6 | Tesseract fed whole pages or 130 px lines, so it read nothing on most lines | sample_2 CER 0.70 → 0.34 after scaling | 40 px line crops (001-07) |
| 7 | The CRNN only knows capitals, so CER looked like 84% | normalised CER 13% | case-insensitive voting, case taken from aware engines (002-03) |
| 8 | `pkg_resources` removed from setuptools; `pip install -e HTRPipeline/` had no packaging | ImportError | `importlib`/`pathlib` paths and a `pyproject.toml` (001-09) |
| 9 | The Gemini key went in the URL query string; browser pages shipped a `VITE_` key | — | header-only, server-side, never stored (003-04) |
| 10 | The LLM rewrites freely | — | constrained mode: only flagged words may change (003) |
| 11 | Retired model names hard-coded (Gemini 1.5) | — | all model names in config |
| 12 | `/poly`, `/mapping` and `/test` called LAN IPs (192.168.x.x) | — | removed (006-06) |
| 13 | Landing page: pricing tiers, invented testimonials, ".AI" branding | — | academic project page (006) |
| 14 | Wrong journal name in the README ("Journal of Open Source Software and Technology") | the journal's own metadata | "Journal of Information Technology and Sciences" (007-03) |

## New failure modes found in PP-OCRv6, and the fixes

- **Collapsed lines.** On 11 of 100 IAM lines, PP-OCRv6_medium_rec returned "[" or "T" for a
  clearly written line; the same line cut in two reads fine. A width-based check plus a chunked
  re-read took PP-OCRv6's IAM CER from **20.3% to 9.0%** (001-03).
- **"can' t".** It puts a space after an apostrophe. Joining contractions took samples WER from
  **34.6% to 24.0%** (001-05).
- **One missed line.** It detected nothing on one tightly cropped IAM line, so a whole-strip
  fallback was added (001-04).

## What ROVER adds on top of PP-OCRv6, measured honestly

- On the 50 held-out IAM lines (weights tuned on the other 50), CER is **11.0 → 10.3**.
  WER falls more, **37.0 → 31.9**, because the CRNN's dictionary spellings fix whole words.
- On the full 100 lines CER is 9.0 → 8.3 and WER 34.2 → 29.6; on the samples CER is 4.6 → 4.2 and
  WER 24.0 → 20.2.
- Without the lexicon bonus, ROVER is no better than PP-OCRv6 alone (IAM 9.3 vs 9.0). The gain
  comes from the CRNN and Tesseract agreeing on *real words* where PP-OCRv6 misspells.
- **The confidence is informative.** On IAM, words under 0.6 confidence are wrong 45% of the time
  and words above it 5%, and the flagged words contain 85% of all word errors. The flags are broad,
  though: 39% of words are flagged (298 of 762). A reviewer, or the LLM in constrained mode, can
  skip the other 61% and miss only 15% of the errors. Raising precision means fewer flagged words
  (a lower threshold, or a calibrated per-engine confidence); that's worth trying.
- **The weakest engine adds nothing.** Removing EasyOCR changes nothing; its searched weight is 0.
  It stays in the studio as a reader for comparison.

## Negative results (kept on purpose)

- **Equal weights** are worse than PP-OCRv6 alone on CER (IAM 11.6 vs 9.0).
- **Gating** ("the strongest engine keeps its word unless two others agree") didn't help at
  any weight setting.
- **Dictionary re-spacing** ("legof" → "leg of") made WER *worse* (35.7 → 37.8), because
  misspelled words split into dictionary fragments ("attentian" → "attent ian"). Not used.
- **Preprocessing** doesn't help PP-OCRv6 on clean scans (9.0 vs 8.9) and slightly hurts ROVER
  (8.3 vs 7.7 on IAM). It helps Tesseract (47.3 → 36.1 on the samples). The bundled sets are flat,
  unshadowed scans, so the stages' value on phone photos is **untested**. That needs a photo
  set (spec 005 [HAND]).
- **Detector input size** (limit side 64 → 4000) made no difference to the collapsed lines; the
  recogniser was the cause.

## Not tried yet (roadmap)

- **PaddleOCR-VL-1.6** (0.9B document VLM) as a fifth reader or as the corrector: likely the
  biggest single gain on hard handwriting.
- **The CRNN with the HTR word detector instead of PP-OCRv6's word regions.** v2's CRNN had a
  lower normalised CER on the samples (10.1 vs 13.4), but a higher one on IAM (15.0 vs 12.9).
- **LLM correction measured on the eval sets** (`run_eval.py --llm`); this needs a key.
- **Character-level ROVER** inside disagreeing word slots, and a bootstrap confidence interval
  for small differences.

## Phase 1 audit & ablations (2026-12-21)

- **CI fix:** Fixed `ruff` I001 import sorting error in `backend/tests/test_imaging.py`.
- **Detection & segmentation (`layout.py`):** Hardened `group_lines()` with baseline-center, height-ratio, and inner-50% core-overlap guards; fixed float truncation in `quad_box()`; added `LineDetector` Protocol, `ProjectionFallbackDetector`, `validate_lines()` / `DetectionReport` (merged, missing, boundary-touch, rotated, extreme-height flags), `safe_crop_box()`, and `apply_manual_line_overrides()`. Wired into `pipeline.py` (`detector`, `crop_pad`, `Line.crop_box`, `Line.flags`, `PageResult.detection_report`).
- **Adaptive preprocessing (`imaging.py`):** Added `ImageQualityReport` / `analyze_image_quality()` (Immerkaer+MAD noise, Laplacian blur, exposure, illumination, skew, perspective heuristic), `denoise_conservative()`, `detect_page_quad()` / `correct_perspective()`, `generate_views()`, and `Prepared.applied_stages` / `quality` / `views`. Preserved clean-scan fast paths.
- **ROVER & calibration (`rover.py`, `metrics.py`):** Stripped dirty token leading/trailing whitespace in `build_network()`. Added `word_agreement()`, `flag_word_reasons()` (6 reason codes), `word_risk_score()`, `calibrate_confidence()`, `fit_temperature()`, `annotate_word()`, `reliability_diagram()`, `expected_calibration_error()`, `brier_score()`, and `review_metrics()`. Populated new optional fields on `Word`.
- **Cached ROVER ablation (read-only on `eval/cache/`, 2-engine Paddle+CRNN cache — distinct from the older v3.1.0 `eval/RESULTS.md` baseline run):**
  - Baseline `rover.vote()` (`DEFAULT_WEIGHTS`): `samples` (n=3) **3.22% CER / 19.23% WER** (ECE 0.119, Brier 0.1217); `iam` (n=100) **8.19% CER / 30.78% WER** (ECE 0.083, Brier 0.1472).
  - `correlate_discount()`: neutral on the current 2-engine Paddle+CRNN cache (3.22% / 8.19% CER).
  - **Negative result — `vote_char_consensus()`:** Worse than word-level ROVER (`samples` **4.58% CER / 24.04% WER**; `iam` **9.00% CER / 34.17% WER**). Kept opt-in for experiments only; default stays word-level ROVER.
- **CRNN vocabulary audit (`models/reader.json`, SHA-256 of `reader.onnx`: `01ba81a5...`):**
  - Exact size: **42 symbols** (`0`–`9`: 10, ASCII `A`–`Z`: 26, `ÄÖÜ`: 3, punctuation `'`, `-`, `’`: 3; **0 lowercase**, **0 whitespace**). Training metadata: `cer = 0.0422`, `fake_rnn = false`.
  - Both `models/reader.json` and `HTRPipeline/htr_pipeline/models/reader.json` are byte-for-byte identical.
  - Added Unicode NFC normalization, extreme/1px crop guards (`_MAX_TRANSFORM_WIDTH = 2048`), UTF-8 safe `reader.json` loading, optional GPU ONNX Runtime provider selection (`DOCDIGITIZE_USE_GPU` with CPU fallback), `model_sha256` provenance, `vocab_summary()`, and `compare_decoders()`.
  - Research note: keep CRNN-CTC as the fast offline CPU second-opinion engine; TrOCR / Transformer-CTC are deferred as optional GPU-only experiments due to size/CPU latency.

## Phase 2: structure, tables & evaluation rigor (2026-12-22)

- **Multi-column reading order & hierarchy (`structure.py`, Section 6 — CONFIRMED LIMITATION → IMPLEMENTED AND TESTED):**
  - Added `Paragraph`, `Region`, `ReadingOrderEntry`, and `PageStructure` with stable IDs (`p{idx}_r{i}`, `p{idx}_r{i}_p{j}`), parent refs, reading order, confidence/source metadata, and correction history.
  - Added gutter-based `detect_columns()`, `analyze_page_structure()`, `order_lines()`, non-mutating `apply_reading_order_override()`, and `structure_to_dict()` / `structure_from_dict()`.
  - Single-column pages preserve exact top-to-bottom order; multi-column pages emit top headings -> left-to-right columns -> footnotes -> marginals.
  - Wired into `pipeline.py` (`RunOptions.analyze_structure = True`), `runs.py`, `export.py` (PAGE XML `<ReadingOrder>` + per-region `<TextRegion>` and ALTO XML per-region `<TextBlock>` when multi-region, preserving single-region fallback).
- **Table recognition (`tables.py`, Section 7 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added `TableCell`, `Table`, `detect_bordered_tables()` (OpenCV morphological grid + missing-divider union-find merged-cell detection; irregular non-rectangular merges flagged `supported=False` with warnings), `detect_borderless_tables()`, `detect_tables()`, non-mutating `associate_lines_to_tables()` and `apply_cell_override()`, plus `table_to_csv()`, `table_to_markdown()`, and `table_to_dict()`.
  - Wired opt-in into `pipeline.py` (`RunOptions.detect_tables = False`), `runs.py`, and `export.py` (`to_markdown()` appends Markdown tables; `to_tables_csv()`).
- **Trustworthy evaluation (`evaluation.py`, Section 18 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added `DatasetSample`, `DatasetManifest`, `sha256_file()`, `validate_dataset_splits()` (duplicate IDs, hashes, normalized texts, cross-split leaks), `box_iou()` / `detection_metrics()` (precision/recall/F1/missed/merged/split), `reading_order_accuracy()` (exact match, pairwise, Kendall's tau), `bootstrap_ci()` (seeded local RNG + `math.isfinite()` guard), `config_hash()`, `hardware_snapshot()`, and `run_controlled_ablation()` (enforces no test-set tuning unless `allow_test_tuning=True`, records latency and `tracemalloc` peak memory).

## Phase 3: AI safety, performance, batch reliability & security (2026-12-22)

Section 21 classifications for audited items:

- **Selective VLM fallback (`vlm.py`, Section 8 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added configurable tiered decision policy (`ensemble` -> `contextual` -> `vlm_fallback` -> `vlm_accepted` / `human_review`), `FallbackPolicy`, `select_difficult_regions()`, `crop_region_jpeg()`, `validate_vlm_response()`, `run_selective_vlm()`, and `vlm_result_to_dict()`.
  - Enforces `local_only` and explicit `cloud_consent` for cloud providers (Gemini & non-loopback OpenAI-compatible endpoints); keeps API keys in `x-goog-api-key` header only; isolates per-region failures; tracks token/cost/latency summaries without mutating original OCR readings.
  - Wired via `POST /api/runs/{run_id}/vlm-fallback`.
- **Safer LLM correction & audit trail (`correct.py`, Section 9 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Preserved existing constrained-edit baseline while adding `mode="disabled"`, `strategy="votes_only"`, configurable `max_retries`/`timeout_s`, `local_only`/`cloud_consent` enforcement, `locked_words` protection for human-reviewed text (in both `constrained` and `free` modes), truncation detection (`MAX_TOKENS`, `length`, incomplete JSON), and secret redaction in error messages.
  - Added `enforce_with_audit()` recording provenance, separate `correction_conf` vs `ocr_conf`, status, and explicit rejection reasons (`human_reviewed`, `unflagged_word`, `unauthorized_insertion`, `not_in_ocr_votes`, `number_or_date_protected`, `proper_noun_protected`, `grammar_rewrite_rejected`).
- **Performance profiling & bounded caching (`profiling.py`, `pipeline.py`, `imaging.py`, Section 12 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added `StageProfiler` (wall/CPU ms + conditional `tracemalloc` peak KB preserving external tracers), `BoundedResultCache` (thread-safe LRU with entry + byte caps), `make_cache_key()`, and `benchmark_cold_vs_warm()`.
  - Wired configurable `max_ocr_workers` (avoiding CPU oversubscription and skipping thread-pool overhead when `effective_workers <= 1`), optional `RunOptions.profile`, and reused `gray0` in `preprocess()` when no deskew/perspective warp occurred.
- **Reliable batch processing (`batch.py`, `jobs.py`, `api.py`, Section 13 — CONFIRMED LIMITATION → IMPLEMENTED AND TESTED):**
  - Hardened `jobs.py` state/stage/page access under `_lock` and added `Job.is_cancelled()`.
  - Added `BatchStore` with atomic `batch.json` persistence, SHA-256 duplicate skipping, per-document failure isolation, cooperative mid-batch cancellation preserving completed items, `retry_failed()`, `resume_batch()` (recovering crashed `running` items without duplicating completed work), accurate progress reporting, input cleanup, and `json`/`csv` (RFC-4180 + formula neutralization)/`txt` exports.
  - Wired `POST/GET /api/batches`, `/cancel`, `/retry`, and `/export/{fmt}`.
- **File-upload security hardening (`security.py`, `imaging.py`, `api.py`, Section 14 — CONFIRMED DEFECT → IMPLEMENTED AND TESTED):**
  - Added magic-byte `detect_file_type()`, `sanitize_filename()`, header-only PIL decompression-bomb check in `validate_upload()`, `validate_pdf_dimensions()` before PDF rendering, `safe_temp_dir()`, `redact_secrets()`, and `purge_expired_runs()` (symlink-safe, 12-hex ID scoped).
  - Hardened `_decode_pdf()` with `try/finally` resource closing (`pdf`/`page`/`bitmap`) and per-page error handling; added `strict_page_limit=False` opt-in; resolved `client_dist` before traversal check in `spa()`.
- **Section 20-Backend audit fixes:**
  - `CONFIRMED DEFECT` fixed: padded short engine hypothesis lists in `pipeline.py` (prevents `IndexError`).
  - `CONFIRMED DEFECT` fixed: added `runs.cleanup_partial()` and `job.check()` between `save_pages()` and `save()` in `api.py` to prevent orphaned partial run dirs on cancel/failure.
  - `CONFIRMED DEFECT` fixed: redacted raw exception messages returned to clients (`api.py`).
  - `CONFIRMED DEFECT` fixed: clamped ALTO XML `<TextLine>`/`<String>` boxes to page bounds and suppressed empty `<TextBlock>` (`export.py`).
  - `CONFIRMED DEFECT` fixed: guarded warm-up thread per-engine (`api.py`).
  - `IMPROVEMENT OPPORTUNITY` applied: NFC Unicode normalization for engine hypotheses/tokens in `pipeline.py`; preserved `region_id`/`reading_order` and Word diagnostic fields in `api._lines_of()`; exposed `analyze_structure`/`detect_tables` options and `GET /api/runs/{id}/export/csv` (PR #5 follow-ups).
  - `CONFIRMED LIMITATION` (documented, not silently masked): cooperative cancellation cannot interrupt an active engine call mid-inference; client disconnect does not abort background NDJSON worker; PDF invisible text layer still uses WinAnsi Helvetica; single-engine `read()` exception still aborts the page.

## Phase 4: Studio workspace redesign, analytics dashboard & P2 capabilities (2026-12-22)

Section 21 classifications for audited items:

- **Studio workspace redesign (`Viewer.tsx`, `PageOverlay.tsx`, `WordCrop.tsx`, `WordInspector.tsx`, `TranscriptTab.tsx`, `ReviewTab.tsx`, `CorrectionTab.tsx`, `history.ts`, Section 10 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added fit-to-width (`W`), master overlay toggle, continuous confidence/risk heatmap overlay mode, interactive original-vs-processed split-slider comparison (same aligned canvas coordinate frame), and fullscreen viewing (`F` with CSS fallback + `Escape` exit).
  - Added `WordInspector` comparing original/stage word crop, every engine vote + raw confidence, ROVER consensus/agreement/calibrated confidence/risk score/flag reasons, LLM suggestion + Phase 3 audit entry (including rejection reason), human review decision, and inline edit form.
  - Added bounded immutable Undo/Redo stack (`client/src/lib/history.ts`), persistent per-word draft map preserving unsaved edits across word/page switches with unsaved-draft indicators, Undo/Redo toolbar buttons & `Ctrl/⌘ Z` / `Ctrl/⌘ Shift Z` shortcuts, conditional `Tables CSV` export link, and Phase 3 correction audit table in `CorrectionTab`.
- **Advanced OCR analytics dashboard (`analytics.ts`, `AnalyticsTab.tsx`, Section 11 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added Analytics tab displaying real run metrics (CER via `CerBars` + WER bars when ground truth exists; explicit notice when missing), 10-bin confidence histogram shading `< 0.6`, pairwise engine disagreement heatmap, stage latency breakdown & peak memory usage (explicitly marked unavailable when not profiled), correction/review workload & rejection-reason statistics, and per-page breakdown.
  - Added benchmark comparison section fetching live `/api/eval` (falling back to bundled `eval/results.json` with explicit provenance badge), reliability diagram (`ReliabilityChart`), and named experiment comparison table distinguishing measured entries from explicitly unmeasured research configurations (`Adaptive ROVER`, `Adaptive ROVER + preprocessing`, `Adaptive ROVER + LLM`, `Adaptive ROVER + selective VLM`). **Zero metrics are fabricated.**
- **Searchable document collections (`search_index.py`, `api.py`, `runs.py`, `HistoryDrawer.tsx`, Section 15 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Replaced full-directory scan search with persistent atomic `.search_index.json` synchronized automatically on `runs.save()` / `runs.delete()` (with lazy reconciliation and `POST /api/search/reindex`).
  - Added `GET /api/search` supporting `lexical`, `semantic` (offline TF-IDF cosine + char 3-gram Dice overlap for OCR typo tolerance), and `hybrid` modes, metadata filters (`doc_id`, `name`, `date_from`/`date_to`, `corrected`, `reviewed`, `engine`, `min_conf`), exact `(page, line_id, word_index, box)` jump locations, and HistoryDrawer filter/jump controls.
  - Preserved `GET /api/runs?q=` unchanged for backwards compatibility.
- **Structured information extraction (`extract.py`, `api.py`, `ExtractTab.tsx`, Section 16 — IMPROVEMENT OPPORTUNITY → IMPLEMENTED AND TESTED):**
  - Added built-in extractors (`title`, `date`, `reference_number`, `address`, `name`, `key_value`, `table`) and validated `custom` regex templates (ReDoS-guarded, capped count/length) operating strictly on `review.final_words` / `review.final_lines` with exact `source_location`, `confidence`, `uncertainty`, and deterministic `field_id`.
  - Added `POST /api/runs/{id}/extract` and `POST /api/runs/{id}/extract/verify` preserving human verification decisions across re-extraction, plus `ExtractTab` UI with jump-to-page integration.
- **Multilingual OCR readiness & experiment scaffolding (`multilingual.py`, `api.py`, Section 17 — CONFIRMED LIMITATION → EXPERIMENTAL SCAFFOLDING IMPLEMENTED):**
  - Implemented Unicode script detection (`Latin`, `Kannada`, `Devanagari`, `Arabic`, `Cyrillic`, `Greek`, `Han`, `Hiragana`, `Katakana`, `Hangul`, `Other` + mixed-script detection), NFC normalization preserving Indic matras/viramas/ZWJ/ZWNJ, `LANGUAGE_PACKS` registry (`en` evaluated; `kn`, `en+kn`, `hi`, `fr`, `de`, `es`, `ru`, `ar` marked `experimental=True, evaluated=False`), script-aware engine routing (excluding 42-symbol uppercase IAM CRNN on non-Latin scripts), and `GET /api/runs/{id}/scripts`.
  - Added parametrized non-Latin export round-trip tests (`txt`, `md`, `json`, `alto`, `page` XML) for Kannada, Devanagari, accented Latin, and Cyrillic.
  - **Important limitation:** Multilingual recognition (including Kannada + English) is strictly experimental research scaffolding and is **not** complete until backed by suitable multilingual datasets, model weights, and benchmark evaluations.
- **Section 20-Frontend audit fixes:**
  - `CONFIRMED DEFECT` fixed: serialized `ReviewTab` save requests via promise queue and guarded `ReviewTab`, `CorrectionTab`, `MetricsTab`, `WordInspector`, `ExtractTab`, and `HistoryDrawer` against stale async responses across run switches (`runIdRef` / monotonic request counters).
  - `CONFIRMED DEFECT` fixed: guarded `Viewer` pinch-zoom against zero distance, ignored modifier-key combos in `Viewer.onKey`, and guarded global `/` and `?` shortcuts when dialogs are open.
  - `CONFIRMED DEFECT` fixed: guarded `WordCrop` and `PageOverlay` against non-finite/degenerate boxes and zero page dimensions.
  - `CONFIRMED DEFECT` fixed: prevented lost edits on word/page switches via persistent per-word draft map with unsaved-draft indicators and run-switch confirmation when drafts are dirty.
  - `CONFIRMED LIMITATION` (documented): client-side PDF text layer still relies on backend WinAnsi Helvetica (cannot render non-Latin scripts in invisible PDF layer without bundled Unicode fonts); multilingual packs are not yet evaluated on held-out non-Latin benchmarks.

## Real-world QA, benchmarks & Wave 2 fixes (2026-12-23)

### Real-world sample QA (7 open-license images + synthesized 3-page PDF, outside repo)

Live E2E testing ran against 7 Wikimedia Commons handwritten images (kept outside the git repository)
and a synthesized 3-page PDF (`combined_multipage_handwritten_3p.pdf`).

- **Verified ground-truth sample (`01_historical_letter_1746.jpg`, 1010×1507, 2,104 chars / 399 words, 18th-c. cursive):**
  - `paddle`: CER **22.81%**, WER **49.12%** (norm 22.42% / 46.60%)
  - `crnn`: CER 84.41%, WER 98.75% (norm 40.95% / 77.83%)
  - `easyocr`: CER 59.65%, WER 98.75% (norm 57.28% / 96.98%)
  - `tesseract`: CER 86.03%, WER 99.25% (norm 84.81% / 98.99%)
  - `rover` (default): CER **23.00%**, WER **48.37%** (norm 22.62% / 45.84%; ECE **0.091**, Brier **0.2034**, flagged error rate 80.0% vs 32.1%, flag recall **11.0%**, 62 deletions)
  - `rover_adaptive` (`crnn→0.63`): CER **23.34%**, WER **49.87%** (norm 22.91% / 47.61%; flag recall 21.7%)
- **Table recognition (`03_ledger_table_1860.jpg`, 1794×2204):** Detected 1 table (**6×3**) with valid `547 B` CSV export. PaddleOCR hallucinated 3 stray `Han` characters (`0.92%` ratio), previously triggering experimental multilingual exclusion of `crnn` (fixed in Wave 2).
- **Downstream extraction (`05_inn_receipt_cursive.jpg`, 1153×750):** OCR garbled currency/amount tokens (`£ 880` → `£ 88o`, `100 Pounds` → `Ioe Pound5n. o. o`), causing regex `POST /api/runs/{id}/extract` to miss amount and date (returned `Title` only).
- **3-page PDF (`combined_multipage_handwritten_3p.pdf`):** Completed in **309.89 s** wall time (`decode: 560.5 ms`; p0: 25 lines / 59.2 s, p1: 3 lines / 136.9 s, p2: 7 lines / 113.1 s).
- **Working E2E flows verified live:** stage images (`original`, `deskewed`, `binary`, `enhanced`), `422` policy/config guards for unconfigured LLM/VLM, human review propagation across `txt`/`md`/`json`/`page`/`alto`/`pdf` and `lexical`/`semantic`/`hybrid` search, `extract`/`verify` with `source_location`, batch upload dedupe/cancel, and strict error codes (`404`/`422`).

### Fresh standard benchmarks (`eval/run_eval.py --fresh`, 2026-12-23, AMD64 Windows, CPU)

Commit `6e06369+dirty`, `DEFAULT_WEIGHTS = {paddle: 1.0, crnn: 0.59, tesseract: 0.0, easyocr: 0.0}`,
`LEXICON_BONUS = 2.0`. LLM correction / selective VLM: **unmeasured** (no Ollama at `localhost:11434`,
`GEMINI_API_KEY` and `OPENAI_API_KEY` unset). Full tables in `eval/RESULTS.md`.

| System | Samples (3 pages) CER / WER | IAM (100 lines) CER / WER |
|---|---:|---:|
| PP-OCRv6 (medium) | 4.6 / 24.0 | 9.0 / 34.4 |
| Custom CRNN-CTC | 81.2 / 99.0 | 83.7 / 101.8 |
| Tesseract 5 | 37.3 / 80.8 | 40.7 / 81.7 |
| EasyOCR | 42.9 / 97.1 | 44.4 / 97.1 |
| ROVER, equal weights | 6.3 / 27.9 | 11.1 / 35.4 |
| ROVER, no lexicon bonus | 4.6 / 24.0 | 9.0 / 34.4 |
| **ROVER (default)** | **3.2 / 19.2** | **8.0 / 30.6** |
| ROVER (adaptive weights) | 3.2 / 19.2 | 8.2 / 31.2 |

- **Paired bootstrap (`rover_vs_paddle`, 1000 resamples, seed 0, 95% CI):**
  - Samples: CER **-1.36 pp** `[-2.94, -0.72]`, WER **-4.81 pp** `[-12.90, -2.56]`.
  - IAM: CER **-0.97 pp** `[-1.47, -0.51]`, WER **-3.77 pp** `[-5.11, -2.47]`.
- **Held-out 50-line IAM split:** dev-searched `{'paddle': 1.0, 'crnn': 0.5, 'tesseract': 0.0, 'easyocr': 0.0}`, lexicon bonus `2.0` → CER **9.6%** (default **9.2%**, PP-OCRv6 alone **10.8%**; tuned − default `+0.38 pp [-0.10, +0.90]`).
- **Preprocessing off ablation:** ROVER CER slightly worse without preprocessing on samples (**3.4%** vs **3.2%**) and IAM (**8.1%** vs **8.0%**); Tesseract degraded on samples (**42.9%** vs **37.3%**).
- **Calibration:** Samples ECE **0.140** / Brier **0.123** (103 words); IAM ECE **0.077** / Brier **0.142** (754 words).
- **Stage latencies (mean):** Samples wall-clock `31.67 s/page` (summed stage times `33,463.8 ms` due to concurrent `read:*`: `detect=29,112.8 ms`, `preprocess=220.5`, `read:crnn=427.2`, `read:easyocr=1,785.6`, `read:tesseract=1,838.5`, `read:paddle=0.7`, `rover=78.4`); IAM wall-clock `5.49 s/line` (summed stage times `5,877.1 ms`: `detect=4,779.0 ms`, `preprocess=34.3`, `read:crnn=134.8`, `read:easyocr=531.1`, `read:tesseract=394.7`, `read:paddle=0.1`, `rover=3.1`). Note: `read:paddle` only retrieves text already recognized during `detect`.

### Negative results & root causes (kept on purpose)

1. **`rover.adaptive_weights` slightly hurt accuracy.** Boosting `crnn` on degraded flags worsened IAM by **+0.21 pp CER** `[+0.00, +0.50]` / **+0.50 pp WER** `[+0.00, +1.21]` (27/100 adjusted) and `01_historical_letter_1746.jpg` by **+0.34 pp CER** / **+1.50 pp WER** (`23.00% → 23.34%` CER, `48.37% → 49.87%` WER). Kept opt-in.
2. **`PP-OCRv6_medium_det` CPU detection latency.** Accounts for **71%–95%** of real-world page time (total `26.6–134.7 s/page`, `detect` `19.8–112.1 s`). Root cause: PaddleOCR 3.7 defaults to `limit_type=min, limit_side_len=64, max_side_limit=4000` (full-resolution CPU inference). Live 8-core comparison (`sample_2` / `01_historical_letter_1746` / `02_modern_notebook_notes`):
   - Default (`min`, 64): `63.02s` (405 ch) / `52.23s` (1565 ch) / `114.22s` (67 segs, 1131 ch)
   - `max`, 1280: `30.84s` (404 ch, **2.04×**) / `44.25s` (1439 ch, **-8.1%**) / `43.28s` (56 segs, 930 ch, **-17.8%**)
   - `max`, 960: `24.03s` (405 ch, **2.62×**) / `39.09s` (846 ch, **-45.9%**) / `28.82s` (39 segs, 656 ch, **-42.0%**)
   - Defaults left unchanged to protect historical handwriting recall; exposed as opt-in env vars.
3. **2-engine `DEFAULT_WEIGHTS` flag-recall collapse under `FLAG_BELOW=0.6`.** Flag recall fell to **0.0%** (`samples`, 0/7 flagged wrong vs 11.5% unflagged, 2 deletions), **7.0%** (`iam`, 27.1% flagged wrong vs 21.1% unflagged, 25 deletions), and **11.0%** (`01_historical_letter_1746.jpg`, 80.0% flagged wrong vs 32.1% unflagged, 62 deletions). With `paddle=1.0, crnn=0.59`, single-engine disagreements often score `0.62–0.73` confidence. **Contract lock:** `specs/002-rover-voting/spec.md` (`SC-002-04`) and `test_punctuation_preservation_and_splits_merges` lock `conf=0.693 → flagged=False`, so `rover.py` was left unchanged; `flag_reasons` and `risk_score` already capture those disagreements.
4. **Layout & structure edge cases on non-flat/non-Latin spreads.**
   - `02_modern_notebook_notes.jpg`: ~25° tilted handheld open 2-page notebook photo (`use_doc_unwarping=False`); `group_lines` collapsed 67 detected segments into **3 rotated/merged lines**.
   - `06_account_book_ledger_met.jpg`: 2-page ledger spread with narrow spine gap (< 4 line heights); `group_lines` merged rows across the spine → `region_count=1`.
   - `07_two_column_armenian_ms.jpg`: Armenian manuscript outside PP-OCRv6 Latin vocab with narrow gutter + inline marginalia defeating `_x_clusters` → `region_count=1`.

### Wave 2 backend & frontend fixes applied

- **Non-streaming `POST /api/runs` disconnect cancellation (`backend/docdigitize/api.py`).** Replaced blocking `run_in_threadpool(drain)` with a non-blocking poll checking `request.is_disconnected()` / `asyncio.CancelledError`, setting `job.cancel.set()` and returning `409` JSON so orphaned threads stop holding `jobs.slot`.
- **`StageProfiler` `peak_mem_kb` populated (`backend/docdigitize/pipeline.py`).** Wrapped `preprocess`, `detect`, `rover`, `tables` (and sequential `read:*`) with `profiler.stage(...)` so `tracemalloc` records real `peak_mem_kb` while keeping parallel `read:*` thread-safe.
- **Empty CSV export (`backend/docdigitize/api.py`).** `GET /api/runs/{id}/export/csv` now returns HTTP `404` JSON (`"No tables were detected in this run."`) instead of a silent 0-byte `200 OK`.
- **2% non-Latin noise threshold (`backend/docdigitize/multilingual.py`).** Added `MIN_NON_LATIN_RATIO = 0.02` so sub-2% spurious characters (e.g., 3 stray `Han` chars at `0.92%` on `03_ledger_table_1860.jpg`) no longer set `experimental=True` or exclude `crnn`; `detect_scripts()` continues reporting every detected script honestly.
- **Opt-in PaddleOCR CPU knobs (`backend/docdigitize/config.py`, `engines/paddle.py`).** Exposed `PADDLE_DET_LIMIT_SIDE_LEN`, `PADDLE_DET_LIMIT_TYPE`, and `PADDLE_CPU_THREADS` (forwarded only when set).
- **Studio WCAG AA contrast & UI/UX polish (`client/src/`).** Fixed all `< 4.5:1` contrast failures with dedicated `--conf-*-ink` / `--human-ink` tokens and deepened light `--muted` to `#596170` (`5.20:1–11.21:1` across both themes); fit all 8 tabs on a single row at 1440px; added sticky `WordInspector` and `.panel-right-head`; added dot-grid viewer backdrop and Compare corner pills; fixed `ExtractTab` jump highlight, `Heatmap` `aria-pressed`, `HistoryDrawer` jump-pill layout & date filter labels, and added pure `stageName()` helper + unit tests. Verified live with zero console/page/network errors.
