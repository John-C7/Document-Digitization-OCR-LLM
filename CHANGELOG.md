# Changelog

All notable changes to the **Document Digitization OCR-LLM** system are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased] - Post-training in the trainer, sampling weights and pseudo-labels (Specs 026, 029) - 2027-01-02

### Added
- `train_htr.py --post-train mwer|scst` fine-tunes the `--init-weights` model towards the error rate, prints the share of lines whose readings differ in risk, and can stop when it is low.
- `train_htr.py --hard-weight` draws a bundle's hard examples more often inside their dataset; `--pseudo-labels` adds text pseudo-labels to the training split only and refuses lines of the frozen real sets.
- Both are off by default. None of this has been trained on real data: no accuracy effect has been measured.

## [Unreleased] - Fast encoder variants and distillation (Specs 025, 028) - 2027-01-02

### Added
- v4 options that are cheaper to run: `--stem slim` (ReLU and a mask-aware batch norm, folded into the convolutions at export), `--stem-channels`, and `--mid-stride 2` (middle blocks at half rate). A non-default variant is recorded in the checkpoint and `reader.json`. The default model is unchanged.
- `train_htr.py --teacher-checkpoint` distils a v4 teacher into a v4 student frame by frame (`models/distill_ctc.py`).
- The learning gate also trains each variant.
- None of this has been trained on real data: no accuracy effect has been measured.

## [Unreleased] - Line-mode export (Spec 022) - 2027-01-02

### Added
- `train_htr.py --export-line-mode` exports a v4 reader that takes one line at a time, with native GroupNorm and no attention padding mask. The weights are the same; no retraining. The default export is unchanged: the text of real lines has not been compared yet, because that needs a trained checkpoint.
- v4 exports record `input_mode` (`single_line` or `masked_batch`). The reader refuses batches and padding for a single-line model, and the app reads such a model one line at a time.

## [Unreleased] - Synthetic bundles and a training dry run (Spec 021) - 2027-01-02

### Added
- `models/htr_datasets.load_synth_bundle()` reads bundles written by HTR-Data-Pipeline and refuses ones that do not match their manifest.
- `train_htr.py --synth-bundle DIR` adds bundle lines to the training split (share name `bundle`).
- `train_htr.py --dry-run` checks the data path with one forward and backward pass; it trains and writes nothing. No accuracy effect has been measured.

## [Unreleased] - v4 main run and ROVER check (Spec 014) - 2026-12-26

### Added
- **Main v4 training run** (`notebooks/train_htr_v4_main_l4_colab.ipynb`, `eval/main_v4.py`): two stages, capped at 35 compute units, and a fixed rule for whether v4 may replace v3. Not run yet.
- ROVER measured on 488 validation lines (`docs/findings.md`): 0.18 points less CER than v3 alone. The defaults stay; two ideas for better voting did not hold up.

### Changed
- The ablation notebook's cap is 11 units instead of 6, so that run C fits.

## [Unreleased] - Faster INT8 export (Spec 014) - 2026-12-26

### Fixed
- **`--quantize` exports an INT8 reader that is faster than FP32 on a CPU, not slower.** Convolutions stay in floating point. Validation CER rises by 0.03 to 0.04 points and the file is larger than before (v3: 23 MB instead of 16); see `docs/findings.md`. The default reader is unchanged.

## [Unreleased] - v4 learns again (Spec 014) - 2026-12-26

The first GPU runs of v4 failed (73% to 86% CER against 11.8% for v3's architecture); see `docs/findings.md`. The app still uses v3.

### Fixed
- **v4's ResNet stem uses GroupNorm over valid pixels** instead of a per-pixel LayerNorm. Lines still read the same alone and in a batch. v4 checkpoints from before (4.0) no longer load.
- Gate 3 no longer keeps a variant for being better than a collapsed one.

### Added
- **Learning gate** (`eval/learning_gate.py`): v4 must learn as fast as v3 on the CPU before a GPU is used.
- The ablation notebook repeats runs B and C only, reuses run A, stops a run that is not learning, and is capped at 6 compute units.

## [Unreleased] - Phase 2, parts 3 and 4: v4 model code and ablation runs (Spec 014) - 2026-12-26

Not trained yet. The app still uses v3.

### Added
- **v4 line model** (`models/htr_v4.py`, `--arch masked_conformer_ctc`): a line reads the same alone and in a padded batch, and intermediate predictions are fed back into the encoder. Exported models have a second input, `key_padding_mask`; the app reads both kinds.
- **Fixed dataset shares and steps per epoch** (`--dataset-shares`, `--steps-per-epoch`), and synthetic lines with dates, prices and codes.
- **Four ablation runs** (`eval/ablate_v4.py`, `notebooks/ablate_htr_v4_l4_colab.ipynb`): same lines and steps, a plan that must fit 12 compute units, one count of units that releases the GPU at the cap, after a failure or when idle, and Gate 3 decided by code.
- CI installs `onnx` for the tests, so the export tests run there.

### Changed
- **Image augmentation follows `--seed`.** `--augment-v3` used an unseeded generator, so no two runs saw the same images.
- v4 runs never read IAM test lines; their metadata scores are from validation half A.
- Gate 3 is decided on validation half B, because half A already chose the checkpoints.
- A resumed v4 run ends with the same weights as an uninterrupted one. Synthetic lines are rendered once per machine (`--synthetic-cache`).
- Language model: no word bonus for punctuation marks; `don't` and `don ' t` are scored the same.

## [Unreleased] - Phase 2, part 2: language model for the line reader (Spec 014) - 2026-12-26

### Added
- **CTC beam search with a word 3-gram model in plain Python** (`htr_pipeline/reader/lm.py`), off unless `CRNN_KENLM_PATH` or `kenlm_path` in `reader.json` names an ARPA file. Beams keep their own acoustic scores, so the cascade margin check also runs with a model, and a line the model changed goes to the full ensemble.
- **`models/build_lm.py`** builds the model with numpy and drops training sentences that overlap evaluation transcripts. **`eval/tune_lm.py`** chooses the weights on validation data and applies Gate 1.

### Changed
- Word confidences of a line the model changed are computed for the chosen text. Before, they were empty.
- A configured model that cannot be loaded is reported, and its readings are cached as made without one.

### Removed
- `ctc_kenlm_beam_search`, the untested path through `pyctcdecode`, which nothing installed.

## [Unreleased] - Phase 2, part 1: foundations (Spec 014) - 2026-12-25

### Fixed
- **Resuming training could overwrite the best checkpoint.** `last_*.pt` was saved before its best score was updated. The best score, patience and fitted temperature are now saved, and `--export-only` uses the temperature.
- **The leakage check no longer passes data it cannot check.** Records without a real writer ID give `writer_check: "unverifiable"` and `ok: None`.
- **Settings are no longer tuned on IAM test lines.** The ROVER weight search uses IAM validation half B (`make iam-val`) and refuses test rows. The committed `eval/RESULTS.md` predates this.

### Changed
- **One detokenizer** (`backend/docdigitize/detok.py`) replaces the two separate implementations in the engines and the evaluation. It is also available for training labels (`htr_datasets.join_label`).

### Added
- `eval/splits.py`, `eval/score_reader.py`: fixed validation halves, and reader scores in IAM's spaced text and in joined punctuation.

## [Unreleased] - Phase 1 review fixes - 2026-12-24

### Fixed
- **Review edits with a `writer_id` no longer return HTTP 500**, and the writer profile now learns from them.
- **One OpenCV build:** `backend/pyproject.toml` drops the extra OpenCV wheels that easyocr and htr-pipeline pull in. In an existing environment run `uv sync --extra dev --reinstall-package opencv-contrib-python` once, because removing the old wheel deletes shared `cv2` files.
- **Writer words no longer switch off the dictionary bonus** in ROVER; they get the same bonus.
- **CRNN batches hold only lines of equal input shape**, so batching no longer changes a reading.
- **Cascade mode:** votes with the writer's words, survives a Paddle failure and no longer shares cached detections with `all` mode.
- **Cold start:** the CRNN loads before weights and detector are chosen. The studio sends weights only when they were changed; weights stored by older versions are dropped.
- **Writer profiles:** concurrent saves merge, deleted profiles stay deleted, and expiry counts from the last use.
- **Single-line shortcut** applies only to `detector="auto"` with a line-mode CRNN.
- **Detokenizer** keeps `&`, `+`, `=`, `/` and similar symbols as separate words.

## [Unreleased] - HTR v3 (Conformer-CTC, Multi-Dataset Anti-Overfitting Pipeline, Prefix Beam Search & A100 Colab) - 2026-12-23

### Added
- **Conformer-CTC v3 architecture & training upgrades (`models/train_htr.py`):** Added `--arch conformer_ctc` (`V3_TARGET_HEIGHT = 64`, `V3_MODEL_VERSION = "3.0"`) with a `GroupNorm` + SE + `Dropout2d` residual Conv2d stem (`64 -> 4` height, `4x` width stride), linear vertical-preserving projection (`128 * 4 -> d_model`), train-only `SpecAugment1D`, Macaron `ConformerBlock` layers with `DropPath`, `RotaryPositionalEmbedding` / `RoPEMultiheadSelfAttention` (SDPA in PyTorch, explicit `MatMul+Softmax` + cached RoPE slicing in ONNX export mode for opset-17 dynamic width), `ConformerConvModule` (`GroupNorm`, GLU, depthwise `Conv1d`), midpoint InterCTC auxiliary loss (`--interctc-weight`), `_EMA` warmup-scaled decay, `BucketBatchSampler` (`--bucket-batching`), linear-warmup cosine scheduler with cooldown (`--scheduler cosine`, `--warmup-ratio`, `--cooldown-epochs`), `--init-weights` stage transfer, CTC feasibility filtering, and validation NLL `calibrate_temperature()` (`--calibrate-temp`, clamped to `[0.5, 3.0]`) baked into `ConformerHTRForONNX` and `reader.json`.
- **Multi-dataset adapters, v3 augmentations & anti-leakage hygiene (`models/htr_datasets.py`):** Pure-Python/NumPy-importable module (lazy-importing `datasets`/`cv2`/`PIL`) providing normalized adapters for `Teklia/IAM-line` (`load_iam_hf`), `bhavya777/GNHK-dataset` (`load_gnhk_hf`), `HuggingFaceM4/FineVision` config `"bentham"` (`load_bentham_hf`), and optional `Teklia/RIMES-2011-line` (`load_rimes_hf`) with graceful fallback and writer-disjoint splitting, $\sqrt{N}$ `compute_dataset_sampling_weights()`, `make_subline_word_crop()`, `augment_handwriting_v3()` (ruled/grid paper, stretch, rotation/shear, elastic distortion, perspective, margin jitter, illumination gradient, contrast/gamma, morph ink jitter, blur/noise, JPEG compression — all geometric warps using `cv2.BORDER_REPLICATE`), `SyntheticHandwritingDataset`, deterministic `generate_hard_ascii_benchmark()`, `audit_typography()`, `min_ctc_steps()` / `is_ctc_feasible()`, and `verify_zero_leakage()` (writer-ID + image SHA-256).
- **Optional Track B TrOCR fine-tuning script (`models/train_trocr.py`):** Standalone CLI fine-tuning `microsoft/trocr-base-handwritten` on multi-dataset line records with optional `--bf16`, label-smoothed cross-entropy, cosine warmup, gradient accumulation, `--augment-v3`, CER/WER evaluation, `save_pretrained()` export, and `trocr_metrics.json`.
- **A100 Google Colab notebook (`notebooks/train_htr_v3_a100_colab.ipynb`):** Isolated `OCR-LLM-Models/htr_v3` workflow (`gpuType: "A100"`) with OFL handwriting font downloads, hygiene/leakage verification & preview, `v3-iam-only` ablation, two-stage pretraining (`v3-multi-stage1` with 60k synthetic lines) → real English fine-tuning (`v3-multi-stage2` with `--word-crop-prob 0.15`), optional Track B `train_trocr.py`, full reproducible benchmarking (IAM 2,915-line test, writer-disjoint GNHK test, 200-sample `generate_hard_ascii_benchmark`, greedy vs `ctc_prefix_beam_search`, optional `trocr_v3` & v2 T4 `reader.onnx` at `H=48`), `benchmark_report_v3.json`, and `htr_v3_bundle.zip`.

### Changed
- **Runtime CTC & line-granularity integration (Phase 2):** Targets `HTRPipeline` `input_height` forwarding, `ctc_prefix_beam_search` and `ctc_best_path_with_spans` decoding in `htr_pipeline.reader.ctc`, and `CRNNEngine` `granularity="line"` mode while preserving legacy word-level behavior and keeping class attribute `CRNNEngine.case_aware = False`.
- **Preserved v2 assets:** `notebooks/train_modern_htr_colab.ipynb` and the `OCR-LLM-Models/htr_v2` Drive workspace remain untouched.
- **Completed GPU & local full-pipeline benchmarks (2026-12-24):** All HTR v3 L4 runs finished (`v3-multi-stage2` FP32: **4.84% CER / 16.37% WER** beam10 on full 2,915-line IAM test, **2.95% / 10.64%** on 1,084-line Bentham test, **0.18% / 1.33%** on Hard-ASCII 200 — beating fine-tuned 334M TrOCR on CER across all 3 suites). End-to-end `eval/run_eval.py --fresh` on Windows CPU dropped bundled samples ROVER from **3.2% / 19.2%** → **2.5% / 15.4%** (`1.4% / 6.7%` norm) and IAM CRNN-CTC from **83.7% / 101.8%** → **7.4% / 41.7%** raw (**4.6% / 19.2%** norm; see `docs/findings.md` for the IAM space-before-punctuation diagnostic).
- **Eval harness & lint fixes:** `eval/run_eval.py` now reads `crnn`'s `case_aware` flag dynamically and searches `crnn` weights up to `2.0` on the dev split; fixed a pre-existing `react-hooks/set-state-in-effect` eslint error in `client/src/studio/SettingsPanel.tsx`.
- **Merged `origin/main` (PR #8, Spec 1 coherence rescorer, Spec 2 SQLite WAL scan cache):** Cleanly merged with HTR v3 in `ctc.py`, `reader/__init__.py`, and `engines/crnn.py`. `models/reader.json` stays at v1 in git so `scripts/download_models.py` stays consistent for fresh clones.

## [Unreleased] - Modern HTR v2 Model, Optional TrOCR Engine & Colab GPU Pipeline - 2026-12-23

### Added
- **Modern Hybrid CNN + Transformer-CTC trainer (`models/train_htr.py`):** Replaces the legacy fixed-width VGG+BiLSTM script with a Residual Conv2d + Squeeze-and-Excitation backbone (`48 -> 1` height, `4x` width stride matching `HTRPipeline`), 1D sinusoidal positional encoding, Pre-Norm `TransformerEncoder`, 95-char printable ASCII vocabulary (lowercase, uppercase, digits, punctuation), writer-disjoint splitting, handwriting-safe augmentations, `AdamW` + `OneCycleLR` + CUDA AMP + EMA + early stopping + checkpoint resume, opset-17 ONNX export (dynamic batch/width), optional INT8 dynamic quantization (`reader_int8.onnx`), and versioned `reader.json` metadata.
- **Optional pretrained `TrOCREngine` (`backend/docdigitize/engines/trocr.py`, `config.py`, `engines/__init__.py`):** Lazy-loaded HuggingFace `microsoft/trocr-base-handwritten` engine with `TROCR_MODEL` / `TROCR_MAX_NEW_TOKENS` config, CUDA/MPS/CPU device selection, NFC normalization, and token probability confidence. Registered in `_ALL` without changing default `ENGINES` or `DEFAULT_WEIGHTS`.
- **Google Colab GPU notebook (`notebooks/train_modern_htr_colab.ipynb`):** Turnkey notebook for training `ModernHTRModel` on `Teklia/IAM-line` with Google Drive checkpointing, FP32/INT8 ONNX export parity checks, side-by-side held-out benchmarking (legacy CRNN vs. Hybrid CNN-Transformer-CTC vs. TrOCR), optional TrOCR fine-tuning, and drop-in bundling for local `models/`.
- **Tests (`backend/tests/test_modern_htr.py`):** Covers ASCII vocab/codec, CER/WER, writer-disjoint splitting, `aspect_preserving_resize` parity, optional PyTorch forward/ONNX wrapper checks, `CRNNEngine` dynamic `case_aware` behavior, mocked `TrOCREngine` inference/unavailable fallback, and Colab notebook JSON validation.

### Changed
- **`HTRPipeline/htr_pipeline/reader/__init__.py`:** Reads and caches full `reader.json` metadata via `_load_model_meta()` while keeping `_load_model()` returning `(ort_session, chars)` and `transform(img, target_height=48)` backwards compatible.
- **`backend/docdigitize/engines/crnn.py`:** Dynamically derives instance `self.case_aware` from loaded vocabulary (keeping class attribute `CRNNEngine.case_aware = False` unchanged for legacy models), adds mixed-case lexicon variants to `PrefixTree` when case-aware, and reports `architecture`, `version`, and `case_aware` in `vocab_summary()`.
- **`models/rcnn_train.py`:** Converted to a deprecation wrapper delegating `main()` to `models/train_htr.py`.

## [Unreleased] - Real-World QA, Fresh Benchmarks & Wave 2 Polish - 2026-12-23

### Added
- **Opt-in PaddleOCR CPU tuning (`config.py`, `engines/paddle.py`):** Added env-backed `PADDLE_DET_LIMIT_SIDE_LEN`, `PADDLE_DET_LIMIT_TYPE` (`min`/`max`), and `PADDLE_CPU_THREADS` forwarded only when set (defaults unchanged to preserve recall on dense historical handwriting).
- **Studio polish & WCAG AA contrast (`client/src/`):** Added dedicated high-contrast text tokens (`--conf-low-ink`, `--conf-mid-ink`, `--conf-high-ink`, `--human-ink`), deepened light `--muted` (`#596170`), sticky desktop `WordInspector` and `.panel-right-head`, viewer dot-grid backdrop and Compare corner pills, chart axis baselines, and pure `stageName()` helper with `format.test.ts` (4 tests).
- **Regression tests:** Added tests for disconnect cancellation (`test_api.py`), 404 CSV on zero tables and `peak_mem_kb` profiling (`test_backend_audit.py`), 2% non-Latin noise threshold (`test_multilingual.py`), PaddleOCR optional CPU knobs (`test_paddle_helpers.py`), and fixed `Page` stub fields (`test_eval.py`).
- **Fresh benchmarks & documentation (`eval/RESULTS.md`, `eval/results.json`, `docs/findings.md`, `README.md`):** Re-ran `eval/run_eval.py --fresh` on Windows CPU (`samples` ROVER 3.2% CER / 19.2% WER; `iam` 8.0% CER / 30.6% WER), documented real-world 7-image QA findings and negative results (`rover.adaptive_weights`, CPU detection latency, 2-engine flag-recall collapse under `FLAG_BELOW=0.6`, layout edge cases), and added fresh Studio screenshots in `docs/screenshots/`.

### Fixed
- **Non-streaming `POST /api/runs` disconnect cancellation (`api.py`):** Polls `request.is_disconnected()` / `asyncio.CancelledError`, triggers `job.cancel.set()`, and returns `409` JSON so orphaned runs release `jobs.slot` and clean up partial files.
- **`StageProfiler` `peak_mem_kb` (`pipeline.py`):** Wrapped `preprocess`, `detect`, `rover`, `tables`, and sequential `read:*` in `profiler.stage(...)` so `tracemalloc` records peak memory cleanly without racing across worker threads.
- **Empty CSV export (`api.py`):** `GET /api/runs/{run_id}/export/csv` now returns HTTP `404` JSON instead of a silent 0-byte `200 OK` when no tables are detected.
- **Spurious non-Latin script exclusion (`multilingual.py`):** Added `MIN_NON_LATIN_RATIO = 0.02` so tiny stray noise (e.g., 0.92% `Han` on `03_ledger_table_1860.jpg`) does not trigger experimental routing or exclude `crnn`.
- **Studio UI bugs (`Studio.tsx`, `Viewer.tsx`, `HistoryDrawer.tsx`):** Fixed `ExtractTab` Jump highlight in Viewer, `Heatmap` `aria-pressed` mismatch when overlays are off, `HistoryDrawer` match-jump pill flex layout and date filter labels, and single-row 8-tab layout at 1440px.

## [Unreleased] - Phase 4 (Studio Redesign, Analytics Dashboard & P2 Capabilities) - 2026-12-22

### Added
- **Studio workspace redesign (`Viewer.tsx`, `PageOverlay.tsx`, `WordInspector.tsx`, `TranscriptTab.tsx`, `ReviewTab.tsx`, `history.ts`, `workspace.css`):** Fit-to-width (`W`), master overlay toggle, confidence/risk heatmap overlay, original-vs-processed split-slider comparison, fullscreen viewing (`F`), OCR comparison panel (`WordInspector`) with per-engine votes/raw confidences/ROVER uncertainty/LLM audit & rejection reasons, inline word editing, bounded Undo/Redo stack (`Ctrl/⌘ Z` / `Ctrl/⌘ Shift Z`), persistent per-word drafts with unsaved-draft badges, and `Tables CSV` export link.
- **Advanced OCR analytics dashboard (`analytics.ts`, `AnalyticsTab.tsx`, `analytics.css`):** Active-run CER/WER charts (strictly from real ground truth, explicit notice when absent), 10-bin confidence histogram, engine disagreement heatmap, stage latency & peak memory breakdown (explicitly marked unavailable when unprofiled), correction/review workload stats, per-page breakdown, live `/api/eval` comparison with bundled snapshot fallback, reliability diagram, and named experiment comparison clearly marking unbenchmarked configs as `Not measured`.
- **Searchable document collections (`search_index.py`, `api.py`, `runs.py`, `HistoryDrawer.tsx`):** Persistent atomic `.search_index.json` synchronized on `runs.save()`/`runs.delete()`, `GET /api/search` (`lexical`, offline TF-IDF/trigram `semantic`, `hybrid` modes + metadata/date filters + exact jump locations), `POST /api/search/reindex`, and HistoryDrawer filters + click-to-jump locations.
- **Structured information extraction (`extract.py`, `api.py`, `ExtractTab.tsx`):** Built-in extractors (`title`, `date`, `reference_number`, `address`, `name`, `key_value`, `table`) and ReDoS-guarded custom regex templates reading `review.final_words`/`final_lines`, `POST /api/runs/{id}/extract`, `POST /api/runs/{id}/extract/verify`, human verification preservation across re-extraction, and `ExtractTab` UI.
- **Multilingual OCR readiness & scaffolding (`multilingual.py`, `api.py`):** Unicode script detection (`Latin`, `Kannada`, `Devanagari`, `Arabic`, `Cyrillic`, `Greek`, `Han`, `Hiragana`, `Katakana`, `Hangul`, `Other`), NFC normalization preserving Indic marks, experimental `LANGUAGE_PACKS` registry, script-aware engine routing, `GET /api/runs/{id}/scripts`, and non-Latin export round-trip tests (`txt`, `md`, `json`, `alto`, `page` XML). Marked explicitly as experimental research scaffolding.
- **Correction audit UI (`CorrectionTab.tsx`):** Rejection-reason summary chips and collapsible per-page audit trail table.

### Fixed
- Serialized `ReviewTab` saves and added stale-run-switch guards across `ReviewTab`, `CorrectionTab`, `MetricsTab`, `WordInspector`, `ExtractTab`, `HistoryDrawer`, and `Studio`.
- Fixed `Viewer` pinch-zoom zero-distance guard, modifier-key shortcut passthrough, dialog shortcut conflicts (`/` and `?`), and degenerate box guards in `WordCrop` and `PageOverlay`.

## [Unreleased] - Phase 3 (AI Safety, Performance, Batch Reliability & Security) - 2026-12-22

### Added
- **Selective VLM fallback (`vlm.py`, `api.py`):** Tiered decision policy (`ensemble` → `contextual` → `vlm_fallback` → `vlm_accepted`/`human_review`), `FallbackPolicy`, `select_difficult_regions()`, `crop_region_jpeg()`, `validate_vlm_response()`, `run_selective_vlm()`, cost/token tracking, `local_only`/`cloud_consent` guards, and `POST /api/runs/{run_id}/vlm-fallback`.
- **Safer LLM correction & audit trail (`correct.py`, `api.py`):** `mode="disabled"`, `strategy="votes_only"`, `locked_words` protection for human-reviewed words (constrained & free modes), `enforce_with_audit()` with structured provenance and rejection reasons (`human_reviewed`, `unflagged_word`, `unauthorized_insertion`, `not_in_ocr_votes`, `number_or_date_protected`, `proper_noun_protected`, `grammar_rewrite_rejected`), truncation detection (`MAX_TOKENS`, `length`, incomplete JSON), configurable `max_retries`/`timeout_s`, and secret redaction.
- **Performance profiling & caching (`profiling.py`, `pipeline.py`, `config.py`):** `StageProfiler`, `BoundedResultCache`, `make_cache_key()`, `benchmark_cold_vs_warm()`, `max_ocr_workers` concurrency cap, and optional `RunOptions.profile`.
- **Reliable batch processing (`batch.py`, `jobs.py`, `api.py`):** Persistent atomic `BatchStore` with SHA-256 deduplication, per-file failure isolation, cooperative cancellation, `retry_failed()`, `resume_batch()`, `json`/`csv`/`txt` export, and `/api/batches*` endpoints; synchronized `Job` state/stage/page access and `Job.is_cancelled()`.
- **Upload security hardening (`security.py`, `imaging.py`, `api.py`, `config.py`):** Magic-byte `detect_file_type()`, `sanitize_filename()`, decompression-bomb-safe header-only `validate_upload()`, `validate_pdf_dimensions()`, `safe_temp_dir()`, `redact_secrets()`, `purge_expired_runs()`, and PDF resource cleanup.
- **API & export completions:** Exposed `detector`, `crop_pad`, `analyze_structure`, `detect_tables`, `max_workers`, and `profile` options; added `GET /api/runs/{run_id}/export/csv`.
- **TypeScript contract (`client/src/api/types.ts`):** Added optional types for `CorrectionAuditEntry`, `BatchJob`, `VLMFallbackResult`, and new `Health.limits` / `RunOptions` fields.

### Fixed
- Padded short engine hypothesis lists in `pipeline.py` to prevent `IndexError`; added NFC Unicode normalization on hypotheses/tokens.
- Added `runs.cleanup_partial()` and cancellation checks between `save_pages()` and `save()` to avoid orphaned partial run directories.
- Clamped ALTO XML `<TextLine>`/`<String>` boxes to page bounds and suppressed empty `<TextBlock>` elements in `export.py`.
- Redacted raw pipeline error messages, guarded warm-up thread per engine, and resolved `client_dist` before SPA path containment checks.
- Reused `gray0` in `imaging.preprocess()` when no geometric warp was applied.

## [Unreleased] - Phase 2 (Structure, Tables & Evaluation Rigor) - 2026-12-22

### Added
- **Multi-column reading order & document hierarchy (`structure.py`, `model.py`, `pipeline.py`, `runs.py`, `export.py`):** `Paragraph`, `Region`, `ReadingOrderEntry`, `PageStructure`, gutter-based `detect_columns()`, `analyze_page_structure()`, `order_lines()`, non-mutating `apply_reading_order_override()`, JSON round-trip helpers, and multi-region PAGE XML `<ReadingOrder>` / ALTO XML `<TextBlock>` export (with full single-region backwards compatibility).
- **Table recognition (`tables.py`, `pipeline.py`, `runs.py`, `export.py`):** `TableCell`, `Table`, `detect_bordered_tables()` (with merged-cell detection and `supported=False` flagging for irregular merges), `detect_borderless_tables()`, `detect_tables()`, non-mutating `associate_lines_to_tables()` and `apply_cell_override()`, CSV/Markdown/JSON exporters, opt-in `RunOptions.detect_tables`, Markdown table appending, and `export.to_tables_csv()`.
- **Trustworthy evaluation (`evaluation.py`):** `DatasetSample`, `DatasetManifest`, `sha256_file()`, `validate_dataset_splits()`, `box_iou()`, `detection_metrics()`, `reading_order_accuracy()`, `bootstrap_ci()`, `config_hash()`, `hardware_snapshot()`, and `run_controlled_ablation()`.
- **TypeScript contract (`client/src/api/types.ts`):** Added optional `region_id`/`reading_order` on `Line` and `structure`/`tables` on `Page`.

## [Unreleased] - Phase 1 (Core OCR) - 2026-12-21

### Fixed
- Fixed failing backend CI `ruff check` (`I001` import sorting in `backend/tests/test_imaging.py`).
- Guarded `layout.group_lines()` against merging closely spaced lines with overlapping ascenders/descenders and switched `quad_box()` to `floor`/`ceil`.
- Stripped dirty token leading/trailing whitespace in `rover.build_network()` without mutating caller tokens.
- Guarded `htr_pipeline.reader.transform()` against empty/1px `cv2.resize` crashes and ultra-wide crops (`_MAX_TRANSFORM_WIDTH = 2048`); opened `reader.json` with explicit `encoding="utf-8"`.

### Added
- **Detection & validation (`layout.py`, `pipeline.py`):** `LineDetector` Protocol, `ProjectionFallbackDetector`, `DetectionIssue`/`DetectionReport`/`validate_lines()`, `quad_angle_deg()`, `safe_crop_box()`, `apply_manual_line_overrides()`, and optional `RunOptions.detector` / `crop_pad` + `Line.crop_box` / `flags`.
- **Adaptive preprocessing (`imaging.py`):** `ImageQualityReport` / `analyze_image_quality()`, `denoise_conservative()`, `detect_page_quad()` / `correct_perspective()`, `generate_views()`, and `Prepared.applied_stages` / `quality` / `views`.
- **ROVER & calibration (`rover.py`, `metrics.py`, `model.py`):** `word_agreement()`, `flag_word_reasons()`, `word_risk_score()`, `calibrate_confidence()`, `fit_temperature()`, `annotate_word()`, opt-in `adaptive_weights()` / `correlate_discount()` / `vote_char_consensus()`, plus `reliability_diagram()`, `expected_calibration_error()`, `brier_score()`, and `review_metrics()`. New optional metadata fields on `Word` populated by `rover.vote()`.
- **CRNN audit & decoding (`engines/crnn.py`, `htr_pipeline/reader/__init__.py`):** Unicode NFC normalization, optional GPU ONNX provider selection (`DOCDIGITIZE_USE_GPU`), `model_sha256` provenance, `vocab_summary()`, custom `lexicon_path`, and `compare_decoders()`.

## [3.1.0] - 2026-10-03

The studio becomes a working tool: check the words the vote was unsure about, read many pages at once and
find things in them. Accuracy numbers are unchanged; nothing in the pipeline or ROVER changed.

### Added
- **Proofreading** (`specs/008`, ADR-0005). The Review tab steps through the flagged words with the word's crop,
  its line, and every engine's (and the LLM's) reading. Keyboard-first. Decisions are stored per word
  (`POST/DELETE /api/runs/{id}/review`), and the final text (decision > correction > consensus) is what every
  export, `metrics.reviewed` and history search use. The transcript has a "Final" view.
- **Batch runs** (`specs/009`). Several files go into a queue and are read one after another. Stop now cancels the run on
  the server (`POST /api/runs/{id}/cancel`, the `accepted` and `cancelled` stream events), and Resume continues.
  `GET /api/runs/active` lists runs in progress, which History shows.
- **Find** (`specs/010`). `/` opens a find bar: matches are highlighted on the page and in the transcript, and Enter steps
  through them. `GET /api/runs?q=` searches the final text of every run and returns a snippet.
- **PAGE XML export** (2019 schema; a zip for multi-page runs), in the studio and the CLI (`--format page`).
- A keyboard shortcuts dialog (`?`). vitest for the studio's pure functions. `make test` and CI run it, and
  `scripts/check-scenarios.sh` now covers specs 008–010 and the vitest scenarios.

### Fixed
- `htr_pipeline` loaded both ONNX models when the package was imported. A checkout without `make models`
  (CI, for example) failed SC-001-09, and every import took about 7 s. The models now load on first use, and the CRNN
  engine loads them in `_load`, so missing weights still switch only that engine off.

### Changed
- The results column widens on large screens, so six tabs fit. The Copy button and the exports follow the
  Final view.
- The test fixtures (fake engines, the `client` fixture) moved to `backend/tests/conftest.py`.

## [3.0.0] - 2026-10-02

Measured before/after: `docs/findings.md`. Numbers: `eval/RESULTS.md` (reproduce with `make eval`).

### Fixed
- PaddleOCR never ran in 2.0.0: `paddleocr>=2.7` installs 3.x, which rejects `show_log`. Moved to the PaddleOCR 3.7
  `.predict()` API with **PP-OCRv6** (`PP-OCRv6_medium_det` / `_rec`), pinned.
- The ensemble aligned engines by line *index* and ignored "no word" votes, so it scored worse than any single engine
  (samples CER 157%). Lines are now detected once and every engine reads the same crops, and ROVER counts null
  votes (samples CER 4.2%, IAM subset 8.3%).
- Confidence was clamped to 68–99%. It is now the measured vote share, and its calibration is reported.
- Tesseract read nothing on most handwritten lines (crops are now scaled to 40 px). The CRNN's capitals no longer
  count as errors in the vote.
- `htr_pipeline` imported `pkg_resources` (removed in setuptools 81) and couldn't be installed.
- The Gemini key was sent in the URL query string, and two browser pages shipped a `VITE_` key. Keys now stay
  server-side, travel in a header and are never stored.

### Added
- PP-OCRv6 collapsed-line recovery (IAM CER 20.3% → 9.0%) and contraction joining (samples WER 34.6% → 24.0%).
- Lexicon-assisted ROVER, with weights tuned on a dev split and scored on held-out lines.
- **Constrained LLM correction**: only low-confidence words may change. Gemini, or any OpenAI-compatible
  local server such as Ollama.
- FastAPI backend with streamed progress, run history, scoring against ground truth, and exports to
  TXT/MD/JSON/**ALTO XML**/**searchable PDF**, plus a CLI (`python -m docdigitize`).
- Reproducible evaluation (`eval/`): a fixed IAM test subset, raw and normalised CER/WER, ablations, a
  weight search and calibration.
- New project page (academic) and studio: per-engine readings, the ROVER lattice, confidence overlays and the
  correction diff.
- 59 backend tests (plus 4 that need the models), `make` targets and CI.

### Removed
- The Flask app and its modules, the tkinter CLI scripts, the duplicate `HTRPipeline/data`, pricing,
  testimonials, profile pictures, and the Poly/Mapping/Live OCR pages that called LAN addresses.

## [2.0.0] - 2026-09-30

### 🚀 Major Enhancements & Upgraded Algorithms

#### 1. Advanced Computer Vision Preprocessing (`backend/preprocessor.py`)
- **Automated Document Deskewing**:
  - Implemented contour minimum area bounding rectangle and morphological text orientation detection to automatically correct document skew (±45° range).
- **Background Illumination Normalization & Shadow Removal**:
  - Added background illumination approximation using morphological dilation and adaptive difference normalization to eliminate harsh shadows from camera captures and degraded yellowed papers.
- **Edge-Preserving Bilateral Smoothing**:
  - Upgraded smoothing filter from naive Gaussian blur to bilateral filtering (`d=7`, `sigmaColor=50`, `sigmaSpace=50`), maintaining razor-sharp handwriting stroke edges while eliminating paper grain.
- **Multi-Method Binarization**:
  - Added support for both Otsu's global clustering threshold and Gaussian Adaptive thresholding (Sauvola-style) for uneven ink density.
- **Multi-Stage Visual Previews**:
  - Pipeline now returns base64 previews of all transformation stages: Original, Deskewed, Shadow-Removed, and Binarized.

#### 2. ROVER Dynamic Sequence Alignment Consensus (`backend/ensemble_engine.py`)
- **Needleman-Wunsch Global Word Sequence Alignment**:
  - Replaced naive string padding (`.ljust()`) with dynamic programming sequence alignment across all model hypotheses with insertion/deletion gap tracking (`<null>` / `ε`).
- **Word Transition Network (WTN) Voting**:
  - Built slot-level voting with model-specific confidence weighting (`Custom CRNN-CTC: 1.25`, `PaddleOCR: 1.15`, `EasyOCR: 1.0`, `Tesseract: 0.85`).
- **Lexicon-Assisted Consensus**:
  - Integrated 370k-word English dictionary lookup bonus for candidate resolution.
- **Character Confusion Resolution**:
  - Added character-level discrepancy voting within aligned word slots for subtle OCR typos.
- **Per-Line & Per-Word Confidence Scoring**:
  - Returns detailed alignment metadata, consensus ratio, and high-confidence ratios.

#### 3. State-of-the-Art Gemini Multimodal LLM Enhancement (`backend/llm_enhancer.py`)
- **Latest Model Support**:
  - Added full support for **Gemini 2.5 Flash** (default), **Gemini 2.0 Flash**, **Gemini 1.5 Flash**, and **Gemini 1.5 Pro** with automated fallbacks.
- **Multimodal Visual Grounding**:
  - When enabled, passes the document image alongside the OCR ensemble hypotheses so Gemini can visually inspect degraded strokes for ambiguous words.
- **Domain-Tailored Restoration Presets**:
  - Added 4 specialized domain prompts:
    1. *Standard Document*: General handwriting & grammatical recovery.
    2. *Historical Manuscript*: Paleographic restoration preserving archaic terminology.
    3. *Completed Form*: Administrative records aligning labels with handwritten entries.
    4. *Tabular Ledger*: Structured table and columnar data formatting.
- **Interactive Word Diff Engine**:
  - Implemented `difflib` sequence matching returning structured word insertions, deletions, and corrections between raw OCR consensus and LLM-enhanced text.

#### 4. Frontend & User Interface Revamp (`client/`)
- **Quick Test Sample Document Selector**:
  - One-click load for bundled test manuscripts (`sample_1.png`, `sample_2.png`, `sample_2_line.png`).
- **Side-by-Side Split View**:
  - Added toggleable split screen comparing original document scan directly against restored text.
- **Interactive Word Diff Viewer**:
  - Visual badges highlighting words restored/corrected by the LLM vs raw OCR errors.
- **Multi-Stage Image Inspector**:
  - Interactive tabs switching between Original, Deskewed, Shadow-Removed, Binarized, and Bounding Box Word Detections.
- **Multi-Format Export**:
  - Instant export to PDF, Markdown (`.md`), JSON, and Plain Text (`.txt`).
- **Modernized Responsive Design**:
  - High-tech dark mode palette, smooth Tailwind transitions, and updated typography.

#### 5. Security & Secret Remediation
- **Complete Secret Elimination**:
  - Fully removed all hardcoded API keys from frontend and backend components.
  - Standardized on `GEMINI_API_KEY` (backend environment) and `VITE_GEMINI_API_KEY` (frontend environment / runtime UI entry).

---

## [1.0.0] - 2025-03-01

### Initial Release
- **Ensemble Architecture**:
  - Custom CRNN-CTC model trained on the IAM Handwriting Database.
  - Multi-OCR runner integrating EasyOCR, PaddleOCR, and Tesseract.
- **Baseline ROVER Voting**:
  - Character-level majority voting across models.
- **Gemini LLM Integration**:
  - Contextual post-processing with Google Gemini Pro.
- **Evaluation & Benchmarking**:
  - Levenshtein-based Word Error Rate (WER) and Character Error Rate (CER) calculation.
- **PDF Generation**:
  - Multi-page report generation using ReportLab.
- **Web Interface**:
  - Initial React + Vite client with webcam capture, form assistant (Poly), and landing page.
