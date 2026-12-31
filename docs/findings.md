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

## Modern HTR v2 Architecture & Optional TrOCR Engine (2026-12-23)

- **Legacy limitation:** The original `models/rcnn_train.py` (fixed 64x512 resize, VGG + BiLSTM, random line-level split that can leak writers across train/val) did not match `HTRPipeline`'s 48px aspect-preserving ONNX contract, and the shipped `models/reader.onnx` only supports 42 uppercase/digit/`'`/`-` symbols.
- **Upgraded architecture (`models/train_htr.py`):** Replaced with a Hybrid Residual-CNN + Squeeze-and-Excitation + Pre-Norm Transformer-CTC model (`d_model=256`, `nhead=8`, 4 layers, `dim_feedforward=1024`, height `48 -> 1`, width stride `4x`), full 95-char printable ASCII vocabulary, writer-disjoint splits, handwriting-safe augmentations, `AdamW`/`OneCycleLR`/AMP/EMA/early-stopping, opset-17 ONNX export with softmax wrapper matching `HTRPipeline` CTC decoders, optional INT8 dynamic quantization, and versioned `reader.json` metadata.
- **Backwards-compatible engine upgrades:** `HTRPipeline` exposes `_load_model_meta()` and `CRNNEngine` sets instance `self.case_aware` dynamically when a mixed-case `reader.json` is loaded (legacy 42-symbol models remain `case_aware=False`; class attribute `CRNNEngine.case_aware` stays `False`). An optional lazy-loaded `TrOCREngine` (`microsoft/trocr-base-handwritten`) is registered in `engines._ALL` without changing default `ENGINES` or `DEFAULT_WEIGHTS`.
- **Evaluation results (T4 Colab benchmark, 2026-12-23):** Measured directly from `/content/drive/MyDrive/OCR-LLM-Models/htr_v2/benchmark_report.json` on 250 held-out `Teklia/IAM-line` test lines (`htr_v2_bundle.zip`, 22.99 MB), plus full-split `--export-only` verification (`cer=0.0815`, `wer=0.2990`, `onnx_max_abs_diff=1.49e-06` across dynamic widths 256/512/384):
  - `legacy_htr_crnn_fp32` (v1, 42 uppercase symbols): 26.02 MB | 106.76 ms/line CPU | CER **46.62%** | WER **99.84%** | case-folded CER **46.62%**
  - `hybrid_cnn_transformer_fp32` (v2 T4, 95 ASCII): 19.54 MB | 68.91 ms/line CPU | CER **10.53%** | WER **36.12%** | case-folded CER **10.20%** (4.4× lower CER and 1.55× faster CPU than legacy v1)
  - `hybrid_cnn_transformer_int8` (v2 T4 dynamic INT8): 5.82 MB | 364.05 ms/line CPU | CER **10.55%** | WER **35.83%** | case-folded CER **10.21%** (**finding:** dynamic INT8 is 3.3× smaller on disk but 5.3× slower on generic CPU; FP32 `reader.onnx` is recommended for CPU deployment) (Corrected on 2026-12-26: that export also converted the convolutions; see "INT8 without convolutions" below.)
  - `trocr_base_handwritten` (zero-shot pretrained, CUDA): 226.29 ms/line | CER **4.94%** | WER **12.72%** | case-folded CER **4.68%**
  - Local `make eval` integration numbers remain pending until after the A100 v3 run completes.

## HTR v3 Conformer-CTC Architecture, Anti-Overfitting Design & A100 Benchmark Plan (2026-12-23)

HTR v3 upgrades the model, data pipeline, decoding, and A100 training workflow in parallel with the live v2 T4 run (`notebooks/train_modern_htr_colab.ipynb` and `OCR-LLM-Models/htr_v2` remain untouched). All v3 training and benchmarking run in the isolated `OCR-LLM-Models/htr_v3` workspace via `notebooks/train_htr_v3_a100_colab.ipynb`.

### Architectural upgrades (`models/train_htr.py`, `--arch conformer_ctc`, `version: "3.0"`)
- **Higher vertical resolution (`H=64`):** `V3_TARGET_HEIGHT = 64` preserves finer ascender, descender, and punctuation strokes (`64 -> 32 -> 16 -> 8 -> 4` height, `4x` width stride, `128 * 4 -> d_model` linear projection with `LayerNorm`).
- **`GroupNorm` residual CNN stem (`ConformerResBlock`):** Replaces `BatchNorm2d` with `GroupNorm` + SE + `Dropout2d` to stabilize variable-width bucketed batches and mixed-precision training.
- **RoPE Conformer encoder (`ConformerBlock`):** Macaron-style `FFN/2 + RoPEMultiheadSelfAttention + ConformerConvModule + FFN/2 + LayerNorm` (`d_model=320`, `nhead=8`, `num_layers=6`, `dim_feedforward=1280`, `conv_kernel_size=15` in the A100 recipe). Uses `F.scaled_dot_product_attention` with `key_padding_mask` during training/eval and switches to explicit `MatMul + Softmax` with precomputed RoPE `cos_cached`/`sin_cached` slices in ONNX export mode (`opset_version=17`, dynamic batch & width).
- **Regularization & training stability:** Train-only `SpecAugment1D` (time and feature masking), linear-schedule `DropPath` (`0.15`), midpoint InterCTC auxiliary loss (`interctc_weight=0.3`), `BucketBatchSampler` (width-bucketed batches with per-epoch jitter), linear-warmup cosine LR with cooldown, warmup-scaled `_EMA` decay (`min(decay, (1 + step) / (10 + step))`), and CTC feasibility filtering (`min_ctc_steps` / `is_ctc_feasible`).
- **Confidence calibration (`calibrate_temperature()`):** Optimizes scalar softmax temperature `T` in `[0.5, 3.0]` on validation CTC NLL (coarse grid + golden-section search) and bakes it into `ConformerHTRForONNX` and `reader.json`.

### Multi-dataset & anti-overfitting design (`models/htr_datasets.py`, `models/train_trocr.py`)
- **Dataset adapters & balancing:** Normalized loaders for `Teklia/IAM-line` (`load_iam_hf`), `HuggingFaceM4/FineVision` config `"bentham"` (`load_bentham_hf`, 10,843 real English line images — replacing `staghado/Bentham` after probing showed it only hosted raw `.tbz` archives with no `image` feature), `Teklia/RIMES-2011-line` (`load_rimes_hf`, French lines with NFKD Latin-accent folding for ASCII CTC compatibility), and `bhavya777/GNHK-dataset` (`load_gnhk_hf`, guarded by single-line hygiene filtering because the repo contains full-page `4000×3000` multi-line phone photos with `\n` and `%math%` tags that must not be squashed into `H=64` single-line training). Paired with $\sqrt{N}$ power-balanced sampling weights (`compute_dataset_sampling_weights(counts, alpha=0.5)`).
- **Synthetic & stress-test coverage:** `SyntheticHandwritingDataset` renders diverse OFL handwriting fonts onto textured/ruled/shaded paper at `H=64`; `generate_hard_ascii_benchmark(n=200, seed=12345, target_height=64)` creates a deterministic held-out stress set covering dates, currency, percentages, emails, reference codes, punctuation, arithmetic, alphanumeric codes, and printable symbols.
- **Realistic paper/camera augmentations (`augment_handwriting_v3`):** Adds optional faint ruled/grid paper, horizontal stretch, rotation/shear, smooth elastic/grid distortion, perspective jitter, margin jitter, linear/radial illumination shadows, contrast/brightness/gamma jitter, morphological ink thickness jitter, blur/noise, and JPEG compression — all geometric warps use `cv2.BORDER_REPLICATE` to avoid artificial white-border cues.
- **Data hygiene & zero leakage:** `audit_typography()` reports vocabulary coverage, OOV characters, and spaced-punctuation artifacts read-only; `verify_zero_leakage()` asserts zero writer-ID and zero image SHA-256 overlap across train/val/test splits before training begins.
- **Two-stage curriculum & Track B:**
  - *Ablation (`v3-iam-only`):* `conformer_ctc` trained on IAM only (40 epochs) to isolate architecture gains from extra data.
  - *Stage 1 (`v3-multi-stage1`):* Multi-dataset pretraining (IAM + FineVision Bentham + RIMES + 60k synthetic, 25 epochs, `lr=1e-3`).
  - *Stage 2 (`v3-multi-stage2`):* Real English fine-tuning initialized via `--init-weights` from Stage 1 (IAM + FineVision Bentham + 5k synthetic, `--word-crop-prob 0.15`, 40 epochs, `lr=1.5e-4`, 5-epoch cooldown).
  - *Track B (`models/train_trocr.py`, enabled by default via `RUN_TROCR_FINETUNE = True`):* Fine-tuning of `microsoft/trocr-base-handwritten` on `iam,bentham` with `--bf16`, label smoothing (`0.1`), and `--augment-v3`.

### Runtime integration (Phase 2)
- **`HTRPipeline`:** Forwards model `input_height` from `reader.json` (`48` for legacy/v2, `64` for v3) into image preprocessing.
- **CTC decoding (`htr_pipeline.reader.ctc`):** Adds `ctc_prefix_beam_search` and `ctc_best_path_with_spans` alongside greedy `ctc_best_path`.
- **`CRNNEngine`:** Supports `granularity="line"` mode for full-line v3 Conformer-CTC inference while preserving legacy word-level mode and keeping the class attribute `CRNNEngine.case_aware = False`.

### GPU benchmarks (v2 T4 & v3 L4 measured from `benchmark_report_v3.json`)

Exact measured values populated directly from `benchmark_report_v3.json` (Colab NVIDIA L4 run completed 2026-12-24 09:31 IST; `iam_test_full`: 2,915 lines, `bentham_test_disjoint`: 1,084 lines, `hard_ascii_200`: 200 synthetic hard-ASCII lines).

| Model / Variant | Input H | Decoder | IAM Test (2,915) CER / WER | Bentham Test (1,084) CER / WER | Hard-ASCII (200) CER / WER | Size (MB) / ms/line |
|---|---|---|---|---|---|---|
| v2 T4 `hybrid_cnn_transformer_ctc` (FP32) | 48 | greedy | 11.61% / 37.77% (case-folded 11.34%) | 32.96% / 72.17% | 57.31% / 132.96% | 19.54 MB / 20.24 ms CPU |
| v2 T4 `hybrid_cnn_transformer_ctc` (FP32) | 48 | beam10 | 11.40% / 37.22% (case-folded 11.13%) | 32.39% / 71.58% | 56.88% / 131.64% | 19.54 MB / 36.53 ms CPU |
| v3 L4 `v3-iam-only` (`conformer_ctc`, FP32) | 64 | greedy | 12.90% / 37.86% (case-folded 12.61%) | 32.74% / 69.45% | 70.41% / 126.11% | 60.43 MB / 66.18 ms CPU |
| v3 L4 `v3-iam-only` (`conformer_ctc`, FP32) | 64 | beam10 | 12.62% / 37.16% (case-folded 12.32%) | 32.24% / 68.67% | 70.16% / 127.43% | 60.43 MB / 86.30 ms CPU |
| **v3 L4 `v3-multi-stage2` (`conformer_ctc`, FP32)** | **64** | **greedy** | **4.88% / 16.54% (case-folded 4.61%)** | **2.96% / 10.68%** | **0.18% / 1.33%** | **60.43 MB / 61.48 ms CPU** |
| **v3 L4 `v3-multi-stage2` (`conformer_ctc`, FP32)** | **64** | **beam10** | **4.84% / 16.37% (case-folded 4.57%)** | **2.95% / 10.64%** | **0.18% / 1.33%** | **60.43 MB / 78.14 ms CPU** |
| v3 L4 `v3-multi-stage2` (`conformer_ctc`, INT8) | 64 | greedy | 4.88% / 16.53% (case-folded 4.60%) | 2.97% / 10.71% | 0.18% / 1.33% | 16.10 MB / 120.76 ms CPU |
| v3 L4 `v3-multi-stage2` (`conformer_ctc`, INT8) | 64 | beam10 | 4.84% / 16.34% (case-folded 4.57%) | 2.94% / 10.57% | 0.18% / 1.33% | 16.10 MB / 133.04 ms CPU |
| Track B `trocr_v3` (fine-tuned 334M) | ViT | beam/greedy | 5.24% / 13.00% (case-folded 5.05%) | 3.88% / 11.32% | 28.27% / 150.66% | CUDA L4 47.19 ms/line |

Key takeaways:
- **Multi-dataset curriculum (`v3-multi-stage1` → `v3-multi-stage2`) drove almost the entire gain:** IAM-only `conformer_ctc` (12.90% IAM CER) showed slight overfitting/scale hunger compared to v2 T4, whereas Stage 1 multi-dataset pretraining (85,345 lines: IAM + Bentham + RIMES + 60k synthetic) followed by Stage 2 real English fine-tuning (`v3-multi-stage2`) cut IAM CER **2.4×** (11.61% → **4.88%**), Bentham CER **11.1×** (32.96% → **2.96%**), and Hard-ASCII CER **318×** (57.31% → **0.18%**).
- **60 MB CPU Conformer-CTC beat 334M GPU TrOCR on CER across all three suites** (IAM 4.84% vs 5.24%, Bentham 2.95% vs 3.88%, Hard-ASCII 0.18% vs 28.27%) and beat TrOCR on Bentham WER (10.64% vs 11.32%).
- **FP32 beats INT8 on CPU latency** (corrected on 2026-12-26: only because the convolutions were converted too, see "INT8 without convolutions" below)**:** `v3-stage2-int8` matches FP32 accuracy (`16.10 MB`, 3.75× smaller) but is **~2× slower on CPU** (120.76 ms vs 61.48 ms greedy on IAM). FP32 `reader.onnx` is recommended for local CPU deployment.
- **Stage 1 & Stage 2 checkpoints verified:** `stage1_pretrain/best_htr_v3.pt` (228.1 MB, all 25/25 epochs, `val_cer=0.0325`, held-out 4,777-line test `CER=0.0416`, `WER=0.1481`, `T=1.3101`) initialized Stage 2 (`v3-multi-stage2`, all 40/40 epochs, `val_cer=0.0287`, `val_wer=0.1104`, `T=1.2111`, held-out 3,999-line test `CER=0.0405`, `WER=0.1411`).
- **v2 T4 reference (250-line IAM subset from `htr_v2/benchmark_report.json`):** legacy v1 CRNN 46.62% / 99.84% (106.76 ms CPU), v2 T4 FP32 10.53% / 36.12% (68.91 ms CPU), zero-shot `trocr_base_handwritten` 4.94% / 12.72% (226.29 ms CUDA).

### Local full-pipeline benchmark with HTR v3 (`eval/run_eval.py --fresh`, 2026-12-24, AMD64 Windows CPU)

Installed FP32 `v3-multi-stage2` (`conformer_ctc` v3.0, `input_height=64`, `granularity=line`, `case_aware=True`, `temperature=1.2111`, `model_hash: 1cdc7229...`) locally and ran the full 4-engine pipeline end-to-end (`eval/RESULTS.md`, `eval/results.json`, `client/src/data/results.json`). `DEFAULT_WEIGHTS` was kept at `{'paddle': 1.0, 'crnn': 0.59, 'tesseract': 0.0, 'easyocr': 0.0}` (`LEXICON_BONUS = 2.0`) for compatibility with fresh clones that download v1 weights; `eval/run_eval.py` now reads `crnn`'s `case_aware` flag dynamically and searches `crnn` up to `2.0` on the dev split.

| System | Samples (3 pages) Raw CER / WER | Samples Norm CER / WER | IAM (100 lines) Raw CER / WER | IAM Norm CER / WER |
|---|---:|---:|---:|---:|
| PP-OCRv6 (medium) | 4.6 / 24.0 | 3.8 / 17.1 | 9.0 / 34.4 | 7.8 / 28.4 |
| Custom CRNN-CTC **v1** (baseline from 2026-12-23) | 81.2 / 99.0 | — | 83.7 / 101.8 | — |
| **Custom CRNN-CTC v3 (`conformer_ctc`, raw)** | **3.9 / 37.5** | **0.5 / 4.8** | **7.4 / 41.7** | **4.6 / 19.2** |
| Tesseract 5 | 37.3 / 80.8 | 35.9 / 77.1 | 40.7 / 81.7 | 38.3 / 74.0 |
| EasyOCR | 42.9 / 97.1 | 41.0 / 94.3 | 44.4 / 97.1 | 42.2 / 88.5 |
| ROVER, equal weights | 6.1 / 23.1 | 2.6 / 8.6 | 9.5 / 32.3 | 6.2 / 18.6 |
| ROVER (default, v1 baseline) | 3.2 / 19.2 | — | 8.0 / 30.6 | — |
| **ROVER (default, with HTR v3)** | **2.5 / 15.4** | **1.4 / 6.7** | **8.3 / 30.3** | **6.7 / 22.7** |
| ROVER (adaptive weights) | 2.5 / 15.4 | 1.4 / 6.7 | 9.0 / 32.4 | 6.5 / 22.1 |
| **ROVER (50-line dev-tuned on 50 held-out IAM lines)** | — | — | **8.7% CER** (vs 9.2% default, 10.8% Paddle) | — |

Key end-to-end findings:
- **Normalized accuracy breakthrough:** HTR v3 alone reached **0.5% norm CER / 4.8% norm WER** on bundled samples (vs PP-OCRv6 3.8% / 17.1%) and **4.6% norm CER / 19.2% norm WER** on IAM (vs PP-OCRv6 7.8% / 28.4%). On bundled samples, ROVER (default) improved from **3.2% / 19.2%** → **2.5% / 15.4%** raw (**1.4% / 6.7%** norm; paired bootstrap vs Paddle: **-2.03 pp CER** `[-4.29, -1.20]`, **-8.65 pp WER** `[-19.35, -5.13]`).
- **IAM space-before-punctuation insight (follow-up opportunity, not shipped in this PR):** Raw `crnn` v3 emits IAM-tokenized spaces before punctuation (e.g., `"operations ."`, `"dark ;"`, `"station ,"`), inflating raw WER from ~15% to 37.5% on samples and ~21% to 41.7% on IAM. A read-only diagnostic regex (`re.sub(r"\s+([.,;:!?])", r"\1", text)`) on cached CRNN v3 outputs dropped:
  - Samples: `3.90% CER / 37.50% WER` → **`1.69% CER / 15.38% WER`** (`0.52% / 4.76%` norm).
  - IAM: `7.36% CER / 41.71% WER` → **`5.15% CER / 21.36% WER`** (`4.64% / 19.25%` norm).
  Because HTR v3 was trained on IAM-style tokenized transcripts, adding an opt-in or model-metadata-gated punctuation despacer in a follow-up PR is the single highest-leverage post-processing improvement remaining.
- **Dev-split symmetric weight search:** With `crnn` searched up to `2.0` strictly on the 50-line IAM dev half, the best weights were `{'paddle': 1.0, 'crnn': 1.0, 'tesseract': 0.9, 'easyocr': 0.0}`, `lexicon_bonus=2.0`, scoring **8.7% CER** on the 50 held-out lines vs **9.2%** default (**-0.48 pp** `[-2.19, +1.07]`) and **10.8%** PP-OCRv6 alone.
- **Coherence rescorer ablation (read-only on cached HTR v3 outputs, default lexical fallback):**
  - Samples (`n=3`): `0` edits (`2.54% CER / 15.38% WER` unchanged).
  - IAM (`n=100`): `2` edits (`8.26% → 8.49% CER`, `30.28% WER` unchanged; +0.23 pp CER). Remains opt-in.
- **Calibration & negative results:**
  - Samples: ECE **0.106**, Brier **0.077** (103 words, 0.0% flag recall under `FLAG_BELOW=0.6`, 2 deletions).
  - IAM: ECE **0.155**, Brier **0.139** (754 words, 5.0% flag recall under `FLAG_BELOW=0.6`, 25 deletions; `rover_adaptive` worsened IAM by **+0.78 pp CER** `[+0.22, +1.35]` / **+2.14 pp WER** `[+0.85, +3.68]`).
- **Stage latency (Windows CPU):** Samples mean **41.52 s/page** (`detect=37,197.5 ms`, `read:crnn=990.3 ms`, `read:easyocr=2,669.1 ms`, `read:tesseract=2,453.8 ms`, `rover=319.0 ms`; peak Python heap `216.6 MB`). IAM mean **5.20 s/line** (`detect=4,487.2 ms`, `read:crnn=203.8 ms`, `read:easyocr=423.9 ms`, `read:tesseract=438.4 ms`, `rover=13.2 ms`; peak Python heap `24.0 MB`).
- **LLM correction / selective VLM:** **unmeasured** (no Ollama at `localhost:11434`, `GEMINI_API_KEY` and `OPENAI_API_KEY` unset).
- **Note on `models/reader.json`:** Git retains v1's 42-symbol `models/reader.json` so fresh clones that fetch v1 `reader.onnx` via `scripts/download_models.py` continue working; HTR v3 `reader.onnx` + `reader.json` are deployed locally from `htr_v3_bundle.zip`.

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

## Phase 1 Upgrade (0 CU) — ROVER v3 Alignment, Fast Detection/Cascade & Tier-4 Writer Cache

Specs `011`, `012`, and `013` implemented on `feat/phase1-rover-speed-tier4` (base `origin/main` `1afd1ac`), evaluated locally on Windows AMD64 CPU with installed HTR v3 FP32 (`conformer_ctc`, `sha256:1cdc7229`, `H=64`, `granularity=line`, `case_aware=True`). All weights/thresholds tuned **exclusively** on IAM dev-50 (`iam[:50]`); held-out IAM-50 (`iam[50:]`) never tuned on. Tracked `models/reader.json` stays v1 uppercase for fresh clones.

### 1. Accuracy Before vs After (`origin/main` baseline → Phase 1)

**Bundled samples (3 pages, CPU, `V3_DEFAULT_WEIGHTS = {"paddle": 0.5, "crnn": 0.9, "tesseract": 0.0, "easyocr": 0.0}`):**

| System | Raw CER / WER (`origin/main`) | Raw CER / WER (Phase 1) | Norm CER / WER (`origin/main`) | Norm CER / WER (Phase 1) |
|---|---:|---:|---:|---:|
| PP-OCRv6 (`medium`) | 4.6% / 24.0% | 4.92% / 23.08% | 3.8% / 17.1% | 4.19% / 17.14% |
| Custom CRNN-CTC v3 | 3.9% / 37.5% | **1.36% / 6.73%** | 0.5% / 4.8% | **0.52% / 1.90%** |
| **ROVER (default)** | 2.5% / 15.4% | **1.19% / 6.73%** | 1.4% / 6.7% | **0.17% / 0.95%** |

**IAM test subset (n=100; weights searched on dev-50, scored once on held-out-50):**

| Split | PP-OCRv6 CER / WER (norm) | CRNN v3 CER / WER (norm) | ROVER tuned CER / WER (norm) | ROVER + beam corrob |
|---|---:|---:|---:|---:|
| IAM dev-50 (tuning) | 10.39% / 32.67% (9.37% / 28.21%) | 4.39% / 21.20% (3.65% / 16.62%) | **3.85% / 18.95% (3.09% / 14.11%)** | 3.81% / 18.45% (3.05% / 13.60%) |
| IAM held-out-50 | 11.62% / 40.76% (10.09% / 32.63%) | 7.24% / 29.11% (5.57% / 19.63%) | **6.91% / 28.35% (5.17% / 18.04%)** | **6.77% / 27.59% (5.02% / 17.24%)** |
| **IAM ALL-100** | 10.99% / 36.68% (9.72% / 30.36%) | 5.77% / 25.13% (4.57% / 18.09%) | **5.33% / 23.62% (4.09% / 16.02%)** | **5.24% / 22.99% (3.99% / 15.37%)** |

Paired bootstrap 95% CIs (1,000 resamples, seed 0) for tuned ROVER (`crnn=0.9, paddle=0.5, bonus=2.0`):
- **IAM ALL-100 `ROVER − CRNN`:** CER **`−0.44 pp [−0.68, −0.21]`**, WER **`−1.51 pp [−2.45, −0.51]`** (statistically significant).
- **IAM ALL-100 `ROVER − PP-OCRv6`:** CER **`−5.66 pp [−8.36, −3.28]`**.
- **IAM held-out-50 `ROVER − CRNN`:** CER `−0.33 pp [−0.70, +0.00]`, WER `−0.76 pp [−2.08, +0.51]`; **`ROVER − PP-OCRv6`:** CER **`−4.72 pp [−6.71, −2.97]`**.

Note: On IAM dev-50, PP-OCRv6 raw `rec_score` averaged **0.9338** (min 0.638, median 0.961) despite 32.67% WER; CRNN v3 length-normalized `exp(norm_lp)` averaged **0.9537** (min 0.563, median 0.973), with mean acoustic `beam_margin` **0.0302** (median 0.015).

### 2. Detection & End-to-End Latency (`origin/main` → Phase 1)

| Benchmark | `origin/main` Total / Detect | Phase 1 Total / Detect | Speedup (Total / Detect) |
|---|---:|---:|---:|
| Bundled samples (3 pages mean) | 41,520.0 ms / 37,197.5 ms | **6,917.9 ms / 358.6 ms** | **6.0× / 103.7×** |
| IAM single lines (100 mean) | 5,204.5 ms / 4,487.2 ms | **1,171.3 ms / 142.0 ms** | **4.4× / 31.6×** |

Per-sample detector selection (`FAST_DETECTOR=auto`, quality-gated chain `single_line_fastpath → optional onnx_db → projection → htr_det → paddle_det fallback`):
- `sample_1` (1040×483, 5 GT lines): `projection` rejected (`merged_line:1`, CRNN 45.0% CER) → **`HTR word detector`** (`669.5 ms`, **5/5 lines** after `group_lines` post-merge pass fix).
- `sample_2` (2116×2016, 11 GT lines): **`Projection fastpath`** (`396.1 ms`, **11/11 lines** after thin-sliver re-merge fix & ignoring false bimodal warning on short ~0.96× median-height line `"you see?"`).
- `sample_2_line` (2116×198, 1 GT line): **`single_line_fastpath`** (`10.3 ms`, **1/1 line**, **599.8 ms total**).
- `rapidocr-onnxruntime` is not installed locally (skipped gracefully); Paddle `detect_only` alone measured `18,684.2 ms` on `sample_1` and `>109 s` on `sample_2` on Windows CPU (`enable_mkldnn=False`).

### 3. Cascade Pareto Curve & Tier-4 Multi-Page Benchmark

| `(conf, word_conf, margin)` | IAM dev-50 skip / CER / WER | IAM held-out-50 skip / CER / WER |
|---|---:|---:|
| `(0.98, 0.95, 0.25)` | 2.0% / 3.85% / 18.95% | 0.0% / 6.91% / 28.35% |
| `(0.95, 0.90, 0.15)` | 2.0% / 3.85% / 18.95% | 2.0% / 6.91% / 28.35% |
| `(0.92, 0.85, 0.10)` | 4.0% / 3.85% / 18.95% | 4.0% / 6.91% / 28.35% |
| **`(0.88, 0.80, 0.05)`** | **12.0% / 3.85% / 18.95%** | **12.0% / 6.91% / 28.35%** |
| `(0.80, 0.70, 0.00)` | 32.0% / 3.85% / 18.95% | 44.0% / 6.96% / 28.10% |

**6-page same-writer Tier-4 ephemeral benchmark** (4× `sample_2` + 2× `sample_2_line`, simulated 1 human edit):
- Cold (`routing_mode="all"`): **49.84 s** | CER `0.69%`, WER `3.73%` (norm `0.00% / 0.00%`).
- Tier-4 ephemeral cascade: **21.02 s** (**2.37× faster**, **28/46 = 60.9% lines skipped Paddle**) | exact same CER `0.69%`, WER `3.73%`, norm `0.00% / 0.00%`.
- `WriterProfile` accumulated **43 verified words, 45 bigrams, 1 human-verified confusion pair**; hysteresis kept `tightened=False` because line-level raw agreement against typo-heavy Paddle stayed `< 95%` (anti-poisoning working as designed).

### 4. Bugs Caught & Negative / Neutral Results (Kept Honestly)
- **Self-deadlock bug fixed (`engines/base.py`):** `Engine._lock` changed from `threading.Lock` → `threading.RLock` after `PaddleEngine._read()` → `read_lines()` deadlocked on the same thread.
- **Crop-margin left-border leak fixed (`engines/crnn.py`):** Initial `pad_x = max(8, 0.15 * line_h)` (~25 px) picked up left page margin ink on `sample_2` (`"Iabsolutely"`, `"Ito"`, `"Idark"`). Tightened to `min(10, max(6, int(0.08 * line_h)))`.
- **Negative — Coherence `reasons_or_risk` local n-gram proxy (without KenLM):** Regressed dev-50 (`3.85% → 4.84%`), held-out-50 (`6.91% → 7.53%`), and samples (`7.12% → 8.31%`). Kept `coherence_rescore=False` default until Phase 2 trains the real 4-gram KenLM binary.
- **Neutral — Power-scaling confidence calibrator (`paddle^p, crnn^q`):** Dev-50 best (`p=1.0, q=0.5`) gave `3.85% / 18.95%` (identical to uncalibrated). Kept disabled by default.
- **Mixed — Beam-corroborated voting (`bonus=1.8, delta=0.15`):** Improved IAM dev-50 (`3.85%/18.95% → 3.81%/18.45%`) and held-out-50 (`6.91%/28.35% → 6.77%/27.59%`), slightly hurt 3-page samples (`7.12% → 7.29%` on earlier run; `1.53% → 1.69%` on fixed-box run). Kept opt-in default `beam_corrob_bonus=1.0` for Opus review in Gate #1.
- **Note on `routing_mode`:** Kept `"all"` default pending Opus Gate #1 review of the cascade Pareto trade-off.

## Phase 2, part 1: foundations (Spec 014, 2026-12-25)

- **Earlier weight searches used test lines.** "IAM dev-50" above is the first half of the 100-line IAM *test* subset. The other half was held out, so the held-out scores stand, but those settings should be confirmed on validation half B.
- **Leakage claims were too strong.** The Hugging Face mirrors carry no writer IDs, so the check compared made-up ones. Image overlap was really checked; writer overlap was not. The Bentham split is best described as a random line split.
- **Neutral: reading CRNN lines at the same time.** 40 IAM lines, v3 FP32, 8-core Windows laptop, two rounds: one at a time 97 ms per line; two lines with 2 threads each 87-92 ms; two lines with 4 threads or three with 2 threads 80-82 ms. A gain of up to about 17% on a machine doing nothing else does not justify more concurrency while other engines run. No change made.
- **Not done yet:** v3's published 4.84% / 16.37% has not been reproduced with `eval/score_reader.py`, because the full IAM test split has not been downloaded here.

## Phase 2, part 2: language model (Spec 014, 2026-12-26)

- **No accuracy result yet.** The code is tested on small made-up models only. Gate 1 needs IAM validation, a text corpus and the handwriting fonts, none of which are downloaded here. The model stays off.
- **Speed (40 IAM lines, v3 output, made-up model with 390,000 n-grams):** plain beam 10 takes 13 ms per line, plain beam 25 33 ms, fused beam 25 67 ms, on top of about 75-100 ms for the network. Loading that model took 0.8 s.

## Phase 2, parts 3 and 4: v4 code and ablations (Spec 014, 2026-12-26)

- **Negative result: v4 did not learn.** One seed (42), 8 epochs of 1,029 steps on an L4, 8.67 compute units. IAM validation half B, greedy decoding, joined punctuation:

| Run | CER | WER | Hard-ASCII validation CER | CPU ms per line |
|---|---:|---:|---:|---:|
| A: v3 architecture on v4's data | 11.82% | 41.56% | 9.39% | 79.1 |
| B: A + padding-safe layers | 82.72% | 100.62% | 97.54% | 90.9 |
| C: B + self-conditioning | 73.45% | 101.27% | 84.34% | 82.6 |
| D: C + ConvNeXt stem | 86.48% | 100.73% | 100.00% | 76.3 |

- **Main cause: a per-pixel LayerNorm in the ResNet stem.** Small models on the CPU (400 steps on rendered words, validation loss after them; lower is better) learn as slowly as run B with it and as fast as v3 with a GroupNorm over valid pixels. The full collapse at real size was not reproduced, so only a new GPU run can confirm the fix.

| Small model | Loss, seed 1 | Loss, seed 2 |
|---|---:|---:|
| v3 | 2.29 | 2.50 |
| v4 as in run B | 2.85 | 2.77 |
| v4 with GroupNorm in the stem | 2.07 | 2.31 |
| v4 with GroupNorm in the Conformer convolution only | 2.79 | - |
| ConvNeXt stem | 2.82 | - |
| ConvNeXt stem, GroupNorm in stem and convolution | 2.83 | - |

- **The learning gate passes with the fix.** `eval/learning_gate.py`, 400 steps, validation loss (CER) after them. Its lines differ from the table above, so compare within one table only. It shows how fast small models learn, not how well they read handwriting.

| Small model | Seed 1 | Seed 2 |
|---|---:|---:|
| v3 | 2.61 (83.4%) | 2.52 (82.1%) |
| v4 with the fix | 1.65 (49.3%) | 2.00 (62.7%) |
| Control: 4.0's stem normalisation | 2.88 (84.3%) | 2.88 (83.8%) |

- **The GPU repeat confirms the fix.** Run B with the GroupNorm, same seed, steps and scoring as above, A's reader timed again beside it. CER change against A: -6.79 points [-7.28, -6.31]. Gate 3 keeps B.

| Run | CER | WER | Hard-ASCII validation CER | CPU ms per line |
|---|---:|---:|---:|---:|
| A: v3 architecture on v4's data | 11.82% | 41.56% | 9.39% | 75.0 |
| B with the fix | 5.03% | 21.75% | 0.66% | 66.1 |

- **B is not better than the shipped v3** (3.34% on the same lines), which trained for much longer. B is one seed, and takes twice as long per training step as A (0.55 s against 0.28 s).
- **Self-conditioning does not help (run C), so the main run trains B.** Same seed, steps and scoring as B; all three readers were timed again together. CER change against B: +1.55 points [+1.24, +1.85], and 22% more CPU time. C was behind B after every epoch. One seed and 8 epochs: this does not show what self-conditioning does in a longer run.

| Run | CER | WER | Hard-ASCII validation CER | CPU ms per line |
|---|---:|---:|---:|---:|
| B with the fix | 5.03% | 21.75% | 0.66% | 69.4 |
| C: B + self-conditioning | 6.58% | 26.86% | 1.68% | 85.0 |

- **The ConvNeXt stem has a second fault, not found yet.** It is left out of the repeat.
- **100 steps are too few to see the problem:** the broken model and v3 were then nearly level (3.37 against 3.30). `eval/learning_gate.py` therefore trains for 400 steps and must catch the old normalisation, or its result does not count.
- **Gate 3 had a hole.** It kept C at 73% CER because it compared C with the collapsed B. C and D now go if B goes.
- **v3's training runs cannot be repeated exactly.** `augment_handwriting_v3` drew from an unseeded generator, so `--seed` did not fix the images. Differences between v3's earlier runs include that noise.

## INT8 without convolutions, and CPU threads (Spec 014, 2026-12-26)

v3 (`sha256:1cdc7229`), greedy decoding, joined punctuation, all 976 IAM validation lines (halves A and B). Windows laptop CPU, 8 logical cores.

| Model | CER, half A | CER, half B | Size |
|---|---:|---:|---:|
| FP32 | 2.67% | 3.34% | 60.4 MB |
| INT8, matrix products only | 2.71% | 3.37% | 23.2 MB |

- **The accuracy cost is small and may be zero.** 95% interval of the CER change: -0.01 to +0.08 pp (A), -0.01 to +0.07 pp (B). 94% to 95% of the lines read exactly the same.
- **It is faster, unlike the old INT8 export.** The three models in turn on 24 lines, median per line, with other programs running: FP32 157 ms, INT8 106 ms, the old export with integer convolutions 667 ms. In an earlier, calmer run on the same lines FP32 took 79 ms and INT8 64 ms.
- **Negative result: limiting ONNX Runtime's threads is not worth a setting.** With two FP32 readers at once, 2 threads each took 143 ms per line (143 to 168) and the default 159 ms (148 to 161). Alone, 2 threads were slower (105 against 79 ms). Not tested next to the other OCR engines.
- **Not changed:** the app's default reader. The test set was not used here.

## ROVER on 488 validation lines (2026-12-26)

Half B of IAM validation, read by all four engines with the v3 reader. Changes are in percentage points with 95%
bootstrap intervals over blocks of 8 neighbouring rows. The IAM test set was not used.

| All 488 lines | CER | WER |
|---|---:|---:|
| CRNN v3 alone | 3.52% | 14.75% |
| PP-OCRv6 alone | 7.56% | 27.89% |
| Tesseract alone | 34.72% | 75.80% |
| EasyOCR alone | 40.11% | 97.23% |
| **ROVER, defaults** | **3.34%** | **13.89%** |

- **ROVER beats v3 alone, by a little:** CER -0.18 [-0.29, -0.07], WER -0.86 [-1.33, -0.39].
- **The default weights stay.** 192 combinations of engine weights and dictionary bonus, each with and without beam
  corroboration, were compared on 240 of the lines. The current weights and dictionary bonus were the best, with corroboration on.
- **Negative: beam corroboration (`bonus=1.8, delta=0.15`) was not confirmed.** It gained 0.13 on the 240 lines used to
  choose, but only 0.03 [-0.12, +0.07] on the other 248 (13 lines better, 11 worse). It stays off.
- **Negative: mixing characters inside a word** when neither CRNN nor PP-OCRv6 has a dictionary word changed at most 9 of
  1,865 words on the 240 lines (CER -0.05 [-0.10, 0.00]). Not built, and not tried on the other 248.

- **"CRNN v3 alone" means v3 inside the app.** Given the whole line image instead, the same model scores 3.35% (3.34% greedy), about as
  good as ROVER. The difference is line detection: on 13 of the 488 images it found a second line, often a mark at the edge, and
  those 13 account for all of the extra errors. These are pictures of single lines, so it says little about whole pages.

What is left to gain from voting is small; a better line reader matters more.

## HTR v4.1 (`masked_conformer_ctc`) main run and local CPU benchmark (2026-12-27)

- **Ablation Gate 3 (`iam_val_b`, greedy, joined punctuation):** Model B (`5.031%` CER / `21.750%` WER / `69.4 ms/line`, Hard-ASCII val `0.655%`) beat Model A (`11.822%` / `41.561%` / `78.8 ms/line`, Hard-ASCII val `9.389%`) by `−6.791 pp` CER (`95% CI: [−7.275, −6.313]`) and beat Model C (`6.578%` / `26.864%` / `85.0 ms/line`, Hard-ASCII val `1.684%`). Selected Model B.
- **Main training run (`v4-main-B-stage2`, Colab L4, `31.17 CU` used, `budget.json: "all cells finished"`):**
  - Stage 1 (25/25 epochs): best `val_cer` **`2.684%`** (epoch 23), best `val_wer` **`12.005%`** (epoch 25).
  - Stage 2 (20/20 epochs, `iam_validation_a`, greedy): best `val_cer` **`2.659%`** (epochs 14 & 17), best `val_wer` **`11.740%`** (epoch 14).
  - Exported artifacts: `reader.onnx` (`57.76 MiB`), `reader_int8.onnx` (`17.11 MiB`, `3.4×` smaller), `reader.json` (`spaced_punctuation: false`, `temperature: 1.3866`).

### Local CPU benchmark (Windows AMD64, `onnxruntime 1.20.0`, IAM held-out subset `n = 100`, `4,332` chars / `796` words)

| Model | Size | Decoder | CER | WER | CER norm | WER norm | CPU fwd / total (mean) |
|---|---:|---|---:|---:|---:|---:|---:|
| HTR v3 FP32 (`conformer_ctc`) | 57.63 MB | greedy | 7.36% | 41.21% | 4.55% | 18.22% | 84.11 / 85.57 ms |
| **HTR v4.1 FP32 (`masked_conformer_ctc`)** | 57.76 MB | greedy | **4.25%** | **18.97%** | **3.22%** | **12.27%** | 110.86 / 112.20 ms |
| **HTR v4.1 INT8 (`masked_conformer_ctc`)** | **17.11 MB** | greedy | **4.25%** | **18.97%** | **3.22%** | **12.27%** | **85.01 / 86.18 ms** |
| HTR v3 FP32 | 57.63 MB | beam10 | 7.36% | 41.21% | 4.52% | 18.35% | 96.62 ms total |
| HTR v4.1 FP32 | 57.76 MB | beam10 | 4.27% | **18.97%** | 3.20% | 12.27% | 123.59 ms total |
| **HTR v4.1 INT8** | **17.11 MB** | beam10 | **4.25%** | 19.10% | **3.15%** | **12.14%** | **97.04 ms total** |

Paired bootstrap deltas (1,000 resamples, seed 0, negative = better):
- `v4 FP32 − v3 FP32` (greedy): CER **`−3.14 pp [−3.83, −2.48]`**, WER **`−22.32 pp [−26.67, −17.87]`**, CER norm **`−1.34 pp [−1.82, −0.87]`**, WER norm **`−5.99 pp [−8.13, −3.89]`**.
- `v4 INT8 − v4 FP32` (greedy): CER `−0.001 pp [−0.114, +0.097]`, WER **`0.00 pp [0.00, 0.00]`** (virtually lossless quantization at `3.4×` smaller size and `~26 ms/line` faster than FP32).

### Phase 1 ROVER (`V3_DEFAULT_WEIGHTS = {"paddle": 0.5, "crnn": 0.9}`) with HTR v4.1 INT8 (IAM `n = 100`)

Measured against cached `eval/cache/iam` engine hypotheses (`paddle` alone `8.98%` CER / `34.42%` WER). `V3_DEFAULT_WEIGHTS` was already optimal on dev-50 and was **not** re-tuned on held-out data.

| Split | HTR v4.1 INT8 alone CER / WER (norm) | ROVER (`0.5 / 0.9`) CER / WER (norm) |
|---|---:|---:|
| IAM dev-50 | 2.82% / 14.21% (2.26% / 10.08%) | **2.78% / 14.46% (2.12% / 9.82%)** |
| IAM held-out-50 | 5.76% / 23.80% (4.27% / 14.59%) | **5.62% / 22.78% (4.07% / 13.26%)** |
| **IAM ALL-100** | 4.25% / 18.97% (3.22% / 12.27%) | **4.16% / 18.59% (3.05% / 11.50%)** |

*(Legacy `DEFAULT_WEIGHTS = {"paddle": 1.0, "crnn": 0.59}` regressed to `7.06%` CER / `25.75%` WER because Paddle outweighed v4; Phase 1's `V3_DEFAULT_WEIGHTS` fixes that for line-level models.)*

- **Caveats / not run locally:** Bentham test (`1,084` lines) requires Hugging Face `datasets` (not installed in `backend/.venv`), and KenLM Gate 1 corpus tuning (`eval/tune_lm.py`) remains separate/deferred. Tracked `models/reader.json` stays v1 uppercase for fresh clones (`scripts/download_models.py`).

### Formal `SC-014-23` replacement decision (`eval/main_v4.py compare`, 18 real OFL fonts)

Greedy decoding, joined punctuation, interleaved line-by-line timing on Windows AMD64 CPU (`onnxruntime 1.30.0`), 95% block-bootstrap CI over blocks of 8 rows. Fonts downloaded from the exact 18 OFL/Apache URLs in `notebooks/train_htr_v4_main_l4_colab.ipynb` (each verified in Pillow).

| Comparison | `iam_val_b` (488) old → new CER / WER | `iam_val_b` CER Δ 95% CI | `iam_val_b` median ms/line | `hard_ascii_val` (200) old → new CER / WER | `hard_ascii_val` median ms/line | `replace_v3` |
|---|---:|---:|---:|---:|---:|---|
| **v4.1 INT8 (`auto`, default) vs v3 FP32** | `3.341% / 14.320%` → **`3.035% / 13.351%`** | **`[−0.546, −0.070] pp`** | `120.0` → **`109.1`** (`−9.1%`) | `0.218% / 1.552%` → **`0.218% / 1.552%`** | `40.3` → **`35.2`** | **`true`** |
| v4.1 FP32 (`fp32`) vs v3 FP32 | `3.341% / 14.320%` → `3.030% / 13.297%` | `[−0.542, −0.084] pp` | `116.7` → `134.4` (`+15.2%`) | `0.218% / 1.552%` → `0.218% / 1.552%` | `39.4` → `44.8` | **`true`** |

All three `SC-014-23` checks passed for both artifacts (`cer_clearly_lower: true`, `fast_enough: true`, `hard_ascii_kept: true`).

### Full held-out test benchmarks (`eval/score_reader.py`, run once after `SC-014-23` passed)

Full `Teklia/IAM-line` test (`2,915` lines; `121,923` joined chars / `22,239` joined words; `125,615` spaced chars / `25,931` spaced words) and `hard_ascii` (`200` lines, 18 real OFL fonts, `3,260` joined chars / `451` words). Note: `eval/score_reader.py` reports combined greedy + beam10 inference time per line.

| Suite / View / Decoder | v3 FP32 (`1cdc7229`) CER / WER (norm) | v4.1 INT8 (`29f8e474`) CER / WER (norm) | Paired Δ CER (95% CI, pp) | Paired Δ WER (95% CI, pp) |
|---|---:|---:|---:|---:|
| **`iam_test` (2,915), joined, greedy** | `4.82% / 17.89%` (`4.26% / 15.51%`) | **`4.24% / 15.98%` (`3.59% / 13.14%`)** | **`−0.584 [−0.755, −0.425]`** | **`−1.907 [−2.422, −1.378]`** |
| `iam_test` (2,915), spaced, greedy | `4.90% / 16.60%` (`4.30% / 15.81%`) | **`4.30% / 14.94%` (`3.67% / 13.92%`)** | `−0.591 [−0.762, −0.430]` | `−1.662 [−2.169, −1.143]` |
| `iam_test` (2,915), joined, beam10 | `4.78% / 17.77%` (`4.22% / 15.36%`) | **`4.26% / 16.03%` (`3.60% / 13.14%`)** | `−0.522 [−0.682, −0.371]` | `−1.736 [−2.238, −1.222]` |
| `iam_test` (2,915), spaced, beam10 | `4.83% / 16.35%` (`4.24% / 15.61%`) | **`4.32% / 14.95%` (`3.67% / 13.90%`)** | `−0.517 [−0.677, −0.366]` | `−1.404 [−1.897, −0.900]` |
| `iam_test` excl. subset (2,815), joined, greedy | `4.812% / 17.796%` | **`4.251% / 15.997%`** | `−0.560 [−0.734, −0.401]` | `−1.798 [−2.326, −1.259]` |
| `iam_test` excl. subset (2,815), spaced, beam10 | `4.825% / 16.278%` | **`4.329% / 14.979%`** | `−0.495 [−0.655, −0.343]` | `−1.299 [−1.801, −0.793]` |
| **`hard_ascii` (200), joined, greedy / beam10** | **`0.21% / 1.55%`** (`0.21% / 0.83%`) | `0.34% / 2.22%` (`0.28% / 1.11%`) | — | — |

Throughput (`eval/score_reader.py` greedy + beam10): `iam_test` **`101.9 ms/line`** (v4.1 INT8) vs `102.6 ms/line` (v3 FP32); `hard_ascii` **`28.1 ms/line`** vs `37.4 ms/line`. v3 FP32 beam10 spaced reproduces the published baseline (`4.83% / 16.35%` vs `4.84% / 16.37%`).

### Negative result: tight width-bucketed masked batching on CPU INT8

Tested right-padded masked batching (`key_padding_mask`, fill `0.5`, `max_pad_ratio ∈ {1.10, 1.20, 1.35}`, `max_batch ∈ {2, 4, 8}`) on `reader_int8.onnx` (`onnxruntime 1.30.0`, CPU) using `iam_val_b` (5×10 lines, 4 interleaved rounds) and `data/sample_2.png` (11-line page, 6 interleaved rounds) — never `iam_test`:

- **`iam_val_b` (5×10 lines):** baseline `batch_size=1` **`79.33 ms/line`**; **all 9 bucketed configs were slower**, ranging from `85.64 ms/line` (`−7.94%`, `r1.10_b2`) to `109.05 ms/line` (`−37.45%`, `r1.35_b8`).
- **`sample_2` (11 lines):** baseline `batch_size=1` **`82.53 ms/line`**; **all 9 bucketed configs were slower**, ranging from `87.56 ms/line` (`−6.10%`, `r1.35_b2`) to `101.99 ms/line` (`−23.57%`, `r1.20_b8`).
- **Dynamic-INT8 batch drift:** Unlike FP32 (`max_abs_diff < 1e-4`), dynamic INT8 quantization computes activation scale/zero-point across the whole batch tensor, yielding `max_abs_diff` **`0.302–0.999`** (and `1` greedy text change on 5 of the 9 configs on `iam_val_b`).
- **Decision:** Kept `CRNNEngine._read_lines_batched` unchanged (exact-shape batching only). Do not enable masked width-bucketed batching for CPU dynamic INT8.

## Spec 019 — Fast Pruned CTC Beam Search, Wide-Angle Deskew & Diagrams (2026-12-30, 0 CU)

- **`SC-019-01` Fast pruned & blank-run-collapsed CTC prefix beam search (`HTRPipeline/htr_pipeline/reader/ctc.py`):**
  - Tuned `(char_rel_prune, beam_rel_prune)` strictly on **all 488 `iam_val_a` lines** against `b0fa079` (`20.690 ms` median / `21.913 ms` mean, `res_cer=2.2624%`, `res_wer=9.7211%`):
    - `(None, None)` blank-run collapse only: `16.773 ms` (`1.23×`), `488/488` exact.
    - `(7.0, 7.0)`: `3.564 ms` (`5.81×`), `488/488` exact.
    - `(6.0, 6.0)`: `2.162 ms` (`9.57×`), `+0.0098 pp` CER, `486/488` exact.
    - **`(6.0, 7.0)` (locked):** **`2.082 ms` median / `2.155 ms` mean (`9.94×` vs `b0fa079`), `d_cer=+0.0000 pp`, `d_wer=+0.0000 pp`, `488/488` exact.**
  - Validated **once** on `iam_val_b` (488 lines, **reused split disclosed**) and `hard_ascii_val` (200 lines):
    - `iam_val_b`: `12.763 ms` (collapsed unpruned) → **`2.234 ms` median** (`5.71×` vs collapsed unpruned), **`488/488` exact top-1 & rescored**, `d_res_cer=0.0000 pp [0.0, 0.0]`, `d_res_wer=0.0000 pp`.
    - `hard_ascii_val`: `4.701 ms` (collapsed unpruned) → **`0.595 ms` median** (`7.90×` vs collapsed unpruned), **`200/200` exact top-1 & rescored**, `d_res_cer=0.0000 pp [0.0, 0.0]`, `d_res_wer=0.0000 pp`.
  - End-to-end `CRNNEngine.read()` (`reader_int8.onnx` + beam-20 near-tie lexicon, 3 interleaved rounds, `all_exact_parity: true`):
    - `sample_1` (5 lines): `seq 327.1 ms (65.4 ms/l)`, `par 275.1 ms (55.0 ms/l)`, `1.189×` (`1.64×` faster than Wave A `par 451.3 ms`, `2.36×` faster than Wave A `seq 647.9 ms`).
    - `sample_2` (11 lines): `seq 932.0 ms (84.7 ms/l)`, `par 888.5 ms (80.8 ms/l)`, `1.049×` (`1.62×` faster than Wave A `par 1,439.3 ms`, `2.28×` faster than Wave A `seq 2,021.6 ms`).
    - `python_notes` (26 lines): `seq 2,903.2 ms (111.7 ms/l)`, `par 2,129.9 ms (81.9 ms/l)`, `1.363×` (`1.71×` faster than Wave A `par 3,645.5 ms`, `2.50×` faster than Wave A `seq 5,317.0 ms`).
  - 6-page throughput (`PAGE_WORKERS=1`, 84 lines): **`18.484 s` (`19.48 ppm`, `2,033.8 MB` RSS)** vs Wave A `19.559 s` (`18.41 ppm`, `2,025.1 MB` RSS) and pre-`SC-018-07` `28.054 s` (`12.83 ppm`).
- **`SC-019-02` Wide-angle 3-stage projection deskew (`backend/docdigitize/imaging.py`):**
  - `estimate_skew(..., max_deg=28.0)` recovered `[-24.0, -16.0, -6.0, 0.0, +7.5, +15.0, +23.0]` degrees with **`0.0°` error** (101.8–151.3 ms/page) and kept `0.0°` on clean upright `sample_1.png` (74.0 ms) and `sample_2.png` (133.6 ms).
- **`SC-019-03` Architecture & model diagrams:** Added `docs/architecture.md` (4 Mermaid diagrams) and `docs/models.md` (3 Mermaid diagrams + verified benchmarks), modernized `README.md` with a Mermaid overview, and updated the Project Page (`Method.tsx`, `ProjectPage.tsx`, `page.css`) with updated Figure 2 and new Figure 3 core model schematic.

## Spec 020 — Fast Preprocessing, Detector Tuning, Detok ReDoS Fix & Pruned 3-gram + Char 5-gram LM (2026-12-31, 0 CU)

### Track 2 — Lossless CPU speedups (`imaging.py`, `onnx_det.py`, `config.py`, `layout.py`)

Benchmarked across 7 local pages (`sample_1`, `sample_2`, and 5 local unseen handwritten pages; `177` lines total) using HTR v4.1 INT8 (`reader_int8.onnx`, `sha256:29f8e474`) + `PP-OCRv6_small_det.onnx` (`ONNX_DET_MAX_SIDE_LEN=2048`, `allow_spinning=0`).

| Stage (sum across 7 pages) | Baseline (ms) | Spec 020 (ms) | Speedup |
|---|---:|---:|---:|
| `estimate_skew` (alias-free 3-stage `warpAffine` + `cv2.reduce`) | 591.5 | **208.8** | **2.83×** |
| `sauvola` (`float32` box filters) | 660.4 | **252.4** | **2.62×** |
| `normalize_illumination` (500 px full-page closing) | 710.9 | **188.4** | **3.77×** |
| **`preprocess_total`** | 2,646.8 | **1,094.4** | **2.42×** |
| `db_preprocess` (single-pass per-channel NCHW norm) | 455.2 | **102.9** | **4.42×** |
| `db_sess_run` (`allow_spinning=0`) | 3,764.6 | **3,262.6** | **1.15×** |
| `db_postprocess` (`cv2.minMaxLoc` + `.view(np.uint8)`) | 141.3 | **87.4** | **1.62×** |
| **`db_total`** | 4,361.0 | **3,453.0** | **1.26×** |
| **`rescue_missing_lines`** (zone-sliced + blank-zone skip) | 443.1 | **143.0** | **3.10×** |
| `crnn_read` (same `reader_int8.onnx` beam-20) | 15,942.1 | **12,393.7** | **1.29×** |
| **Total 7-page pipeline (`page_total_est`)** | **23.74 s (17.69 ppm)** | **17.33 s (24.24 ppm)** | **1.37×** |

- **Parity & quality checks:** `177 / 177` exact line counts, exact skew angles on all 7 pages (`[0.0, 0.0, 0.0, 0.0, 0.8, -1.1, 0.0]`), `100.0000%` Sauvola pixel parity, and exact ground-truth parity on `sample_1` (`1.43% CER / 9.52% WER`, norm `0.72% / 4.76%`) and `sample_2` (`0.48% CER / 2.56% WER`, norm `0.00% / 0.00%`).
- **`estimate_skew` Moiré negative finding (fixed):** An earlier forward-splat / stride-sampling prototype hit rational-slope lattice Moiré at `±26.6°` on dark-bordered photos; replaced with alias-free backward-mapped `cv2.warpAffine` + `cv2.reduce` across `360 → 700 → 1000 px`, covered by an explicit dark-border regression test in `test_SC_020_01`.
- **`ONNX_DET_MAX_SIDE_LEN` sweep (negative finding for lowering default):** `iam_val_a` false multi-lines stayed **`1 / 488`** (`0` empty) across `2048 / 1792 / 1600`, and `allow_spinning=0` beat `allow_spinning=1` (`2,924.3 ms` vs `3,743.4 ms` across 3 large pages). However, `1792` shifted `sample_2` crops by 1–2 px and moved `sample_2` CER from `0.48% → 1.20%`, so the default remains **`2048`** with `ONNX_DET_MAX_SIDE_LEN` exposed as an opt-in env clamped to `[1600, 2048]`.

### `detok.split_punctuation()` ReDoS fix (`backend/docdigitize/detok.py`)

- The previous regex `_SPLIT_RE` combined `\.{2,}` and `.` (inside `_CLOSERS`) in the same `(...)*` group, causing exponential backtracking on dotted leaders (e.g. `Boards..........................` in books or scanned forms). Replaced with an exact-equivalent linear two-pointer scan; corpus encoding immediately jumped to **105k–128k tok/s** (full 24.8M-word LM built in **256.9 s**).

### Track 3 — Open-licence 3-gram + char 5-gram LM, decoder speedup & Gate 1 (`NO-GO` for default-on)

- **Corpus (gitignored, 25,113,552 raw words; open licences only):** WikiText-103 (`15.0M`, CC BY-SA 3.0), 56 Project Gutenberg books (`6.0M`, Public Domain), Python 3.12 `Doc` + Node.js v22 `doc` (`2.17M`, PSF / MIT), Databricks Dolly-15k (`1.94M`, CC BY-SA 3.0). Filtered against `2,055` held-out transcripts (`dropped_overlap = 2`).
- **Built model (gitignored `models/lm/`):** `24,807,954` encoded words (`1,192,051` sentences), `min_count=5`, `prune=[1, 2]`, **`vocab = 86,698`** (`86,701` unigrams, `1,163,498` bigrams, `1,046,314` trigrams; **`19.89 MB`** `.arpa.gz`), plus char 5-gram sidecar (`86,567` word types, `111,612` n-grams; **`0.73 MB`** `.char5.json.gz`). Load time: **`4.41 s`**.
- **Fast pruned `ctc_lm_beam_search` speedup (`SC-020-04`, 50 `iam_val_a` lines):**
  - `beam_width=10`: `12.15 → 2.63 ms` median (**`4.62×`**, `46/50` exact, CER `3.34% → 3.39%`).
  - `beam_width=25`: `25.64 → 3.39 ms` median (**`7.56×`**, `47/50` exact, CER `3.44% → 3.39%`).
- **Gate 1 evaluation (tuned strictly on `iam_val_a`; validated once against Spec 017/019 beam-20 near-tie lexicon):**
  - Selected `iam_val_a` winner: **N-best LM rescoring + char 5-gram** (`alpha=0.5, beta=1.0, margin=4.0`), lowering `iam_val_a` from `2.2232% / 9.4024%` → **`2.0910% / 8.9243%`** (`−0.1322 pp CER, −0.4781 pp WER`, **`+0.25 ms/line`** median).
  - Ablation on `iam_val_a` shallow fusion (`alpha=0.35, beta=2.0, bw=25`): with char 5-gram `2.1106% / 9.2696%` vs without char 5-gram `2.1497% / 9.4555%`.

| Validation Split | Base Lex CER / WER | + LM Winner CER / WER | ΔCER (95% CI) | ΔWER (95% CI) | Better / Worse | Gate |
|---|---:|---:|---:|---:|---:|---|
| `iam_val_b` (488, **reused val**) | 2.610% / 10.848% | **2.456% / 10.363%** | **−0.153 pp [−0.283, −0.029]** | −0.485 pp [−1.086, +0.109] | 73 / 50 | CER pass / WER CI **fail** |
| `hard_ascii_val` (200) | **0.218% / 1.552%** | 0.717% / 7.539% | +0.499 pp | +5.987 pp | — | **fail** (`> +0.05 pp`) |
| `stress_200` (names/units/IDs) | **3.634% / 19.776%** | 3.809% / 20.522% | +0.174 pp | +0.746 pp | 32 / 46 | **fail** (net loss) |
| Latency overhead (`iam_val_b`) | 2.06 ms median | **+0.27 ms median** | — | — | — | **pass** (`≤ 15 ms`) |

*(Diagnostic shallow-fusion runner-up on `iam_val_b`, `alpha=0.35, beta=2.0, bw=25`: `2.437% / 10.363%`, `−0.173 pp CER`, `−0.485 pp WER`, WER CI `[−1.221, +0.320]`, `+1.48 ms` median.)*

- **Root cause & honest Gate 1 verdict (`NO-GO`):** While the LM significantly improves English handwriting CER (`−0.153 pp` on `iam_val_b` at `+0.27 ms/line`), `word_class()` maps merged/corrupted tokens such as `Detechwords`, `HiTom`, `0nthe`, and `ReaD` to `<code>`/`<num>`. Under `alpha=0.5, beta=1.0`, collapsing two tokens into one `<code>` token pays a single OOV/class penalty instead of two, hurting `hard_ascii_val`, `stress_200`, and `sample_1` (`2.86% / 14.29% → 4.29% / 23.81%`). **Kept LM off by default** (`CRNN_KENLM_PATH` unset); all tested Spec 020 LM upgrades (`word_class`, pruned beam search, `rescore_beams_with_lm`, `CharNgramModel`) remain available as opt-in code.

### Anonymized local unseen handwritten notes summary (5 pages, strictly local, never committed)

- Aggregate across 5 real-world phone photos (`161` detected lines, `11` rescued via Sobel): mean confidence `0.9419` (highlighted plain-paper notes), `0.9225` (ruled multi-color tech notes), `0.8391` (cursive clipboard notes), `0.6981` (spiral notebook with bleed-through & wavy underlines), `0.6787` (card on dark table beside tilted envelope).
- Opt-in N-best LM changed **`81 / 161`** lines across the 5 pages — fixing clear English errors (`who o → who do`, `givey → give`, `w ant → want`, one `Node-js → Node.js`) while confirming the `<code>`-collapse failure mode above (e.g. dropping spaces around punctuation/short words).
- **Top non-LM error modes observed:** false rescued lines on non-text borders/metal clips/dark desk edges, and multi-object overlap when a secondary tilted envelope sat beside the target note.
