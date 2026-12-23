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
  - `hybrid_cnn_transformer_int8` (v2 T4 dynamic INT8): 5.82 MB | 364.05 ms/line CPU | CER **10.55%** | WER **35.83%** | case-folded CER **10.21%** (**finding:** dynamic INT8 is 3.3× smaller on disk but 5.3× slower on generic CPU; FP32 `reader.onnx` is recommended for CPU deployment)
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

### GPU benchmarks (v2 T4 measured; v3 A100 pending)

All v3 A100 entries below are **Pending GPU run completion**. Exact measured values will be populated directly from `benchmark_report_v3.json` (v3 A100) and local `make eval`.

| Model / Variant | Input H | Decoder | IAM Test CER / WER | Bentham / GNHK Test (writer-disjoint) CER / WER | Hard-ASCII (200) CER / WER | Size (MB) / CPU ms/line |
|---|---|---|---|---|---|---|
| v2 T4 `hybrid_cnn_transformer_ctc` (FP32) | 48 | greedy | 10.53% / 36.12% (250-line IAM test); checkpoint full-split 8.15% / 29.90% | N/A | N/A | 19.54 MB / 68.91 ms/line CPU |
| v2 T4 `hybrid_cnn_transformer_ctc` (INT8) | 48 | greedy | 10.55% / 35.83% (250-line IAM test) | N/A | N/A | 5.82 MB / 364.05 ms/line CPU |
| Zero-shot `trocr_base_handwritten` (baseline) | ViT | beam/greedy | 4.94% / 12.72% (250-line IAM test) | N/A | N/A | CUDA 226.29 ms/line |
| v3 A100 `v3-iam-only` (`conformer_ctc`, FP32) | 64 | greedy / prefix beam | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion |
| v3 A100 `v3-multi-stage2` (`conformer_ctc`, FP32) | 64 | greedy / prefix beam | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion |
| v3 A100 `v3-multi-stage2` (`conformer_ctc`, INT8) | 64 | greedy / prefix beam | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion |
| Track B `trocr_v3` (fine-tuned) | ViT | beam/greedy | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion | Pending GPU run completion |
