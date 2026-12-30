# 018 — Visual Line Router, Word-Level ROVER Refit, Parallel Pages, ORT Tuning & Wave B Data Prep

Status: complete (0 CU, PR open) · Tests: `backend/tests/test_spec_018_wave_a_m2.py`, `client/src/studio/settings.test.ts`

## What

### SC-018-01 Visual printed-vs-handwritten line router and 3-way cascade routing
- Add `backend/docdigitize/router.py` (pure OpenCV + NumPy, zero sklearn at runtime) extracting 5 fast visual features (`stroke_width_cv`, `component_height_cv`, `baseline_wobble`, `spacing_regularity`, `slant_spread`, plus `n_components`).
- Fit scaler + logistic regression strictly on `iam_val_a` (488 real handwritten lines) plus synthetic printed lines from training fonts; freeze constants in `router.py` and validate once on `iam_val_b` (488 lines), held-out printed fonts, `hard_ascii_val`, and bundled pages.
- Apply page-neighborhood smoothing (`0.70 / 0.15 / 0.15`, edge `0.80 / 0.20`) only when `0.04 < raw_p_printed < 0.99` (strong-line override). Abstain (`raw_p_printed = 0.5`, `"htr_first"`) when `n_components < 4`.
- Wire 3-way routing (`printed_only` -> PP-OCRv6 only, `htr_first` -> HTR-only if `_cascade_accept` passes else ensemble, `ensemble` -> both + ROVER) into `pipeline.py` `can_cascade`, emitting `router_ms`, `routed_printed_only`, `routed_htr_only`, `routed_ensemble`, and `cascade_skip_ratio`, and never caching partial CRNN hypotheses under the full-page Tier-1 key.
- Gates: `>= 30%` second reads skipped, CER `<= +0.03 pp`, `< 0.5%` handwriting misrouted to `printed_only`, `< 5 ms/line` router latency (`~2–3 ms/line` measured at `_NORM_H = 48`).

### SC-018-02 Word-level ROVER trust refit on HTR v4.1
- Collect and cache per-line hypotheses from HTR v4.1 INT8 (beam20 + near-tie lexicon) and PP-OCRv6 rec on `iam_val_a`, `iam_val_b`, and `hard_ascii_val`.
- Fit per-engine word-level temperature calibration (`rover.fit_temperature`) and grid-search `(w_crnn, w_paddle, lexicon_bonus, beam_corrob_bonus, beam_corrob_delta)` strictly on `iam_val_a`; validate once on `iam_val_b` and `hard_ascii_val` with paired bootstrap 95% CIs.
- Update default ROVER weights/calibration only if `iam_val_b` beats current default ROVER with paired 95% CI `< 0` and `hard_ascii_val` regresses `<= +0.05 pp`; otherwise preserve current defaults and record exact paired CIs.

### SC-018-03 Page-level multi-process parallelism
- Add `backend/docdigitize/parallel_pages.py` with `available_ram_mb()`, `choose_page_workers()` (RAM guard + cap at 2), picklable worker initializer/runner partitioning ORT/Paddle/OMP threads (`2 workers x 2 threads` on 4-core/8-thread CPUs), cooperative cancellation, and deterministic `SessionLexiconCollector` / `WriterProfile` post-pass replay in page order.
- Add `PAGE_WORKERS` (`config.py`), `RunOptions.page_workers` (`pipeline.py`), API validation (`1..4` in `api.py`), and mirror in `client/src/api/types.ts`. Wire `run_pages()` into `api.py:create_run()`.
- Benchmark 6-page throughput (cold-spawn & warm-pool pages/min, speedup ratio, peak RSS MB) vs sequential `1 x 4`. Gate: `>= 1.4x` pages/min with zero swapping.

### SC-018-04 ORT CPU session thread and execution tuning
- Add `_resolve_ort_threads()` reading `DOCDIGITIZE_ORT_THREADS` in both `HTRPipeline/htr_pipeline/reader/__init__.py` and `backend/docdigitize/onnx_det.py`, configuring `ort.SessionOptions()` (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `intra_op_num_threads`).
- Benchmark `reader_int8.onnx` on 100 real `iam_val_a` lines across `intra_op_num_threads` in `[1, 2, 3, 4, 6, 8]` and `allow_spinning` in `["0", "1"]`, verifying batch-1 vs batch-8 numerical parity (`max_abs_diff < 1e-5`, identical text).
- **OpenVINO CPU trial (isolated scratch venv, dropped):** Tested `openvino 2026.5.1` (`INFERENCE_NUM_THREADS=4`, `PERFORMANCE_HINT="LATENCY"`) on the same 100 `iam_val_a` lines back-to-back against ORT INT8 (`t=4, allow_spinning=1`: `160.23 ms` median under host load; `82.87 ms` uncontended). FP32 `reader.onnx` measured `229.14 ms` median (`-43.01%` slower, `compile=3.97s`, `98/100` exact text match, `b1_vs_b8_text_match=true`) and INT8 `reader_int8.onnx` measured `382.75 ms` median (`-138.88%` slower, `compile=5.17s`, `99/100` match, `b1_vs_b8_text_match=false`, `b1_vs_b8_max_diff=0.1592`). Dropped OpenVINO — did not meet `>= 20%` speedup gate and INT8 failed batch-1 vs batch-8 parity. No `openvino` dependency added.

### SC-018-05 Verified SHA-256 detector download automation
- Extend `scripts/download_models.py` with `DET_MODELS["small"]` (`PP-OCRv6_small_det_onnx/inference.onnx` -> `models/pp_ocrv6_small_det.onnx`, verified SHA-256) and CLI flags `--crnn` (default), `--det`, and `--all`, deleting any file whose checksum mismatches and keeping zero-arg invocation backward compatible.

### SC-018-06 Wave B zero-GPU data-loader fix, GNHK line-crop builder & synthetic upgrade
- Pre-resize tall images (`h > 1.25 * target_height`) via `cv2.INTER_AREA` inside `augment_handwriting_v3(..., target_height=...)` and pass `target_height=target_height` from `HTRLineDataset.__getitem__` in `models/train_htr.py`.
- Add `build_gnhk_line_crops()` in `models/htr_datasets.py` grouping word polygons by `line_index`, sorting by min-x, dropping `%math%`, `%SC%`, `%NA%`, newlines, and printed-only lines, baseline-rotating (clamped `±25°`), and cropping with 12% height padding.
- Add `_add_paper_lines_v2()` (35% ruled, 15% grid, 50% plain, skew/breaks/descender crossings) and `SyntheticHandwritingDataset(..., v42_mix=True, sentences=...)` enforcing `HOLDOUT_TECH_TOKENS = frozenset({"AngularJS", "m/s"})` and CTC-safe short-cell width padding (`>= 4 * (2 * len + 1)` px).

### SC-018-07 Single-page post-detection concurrent line reading
- **Why image-space quadrant splitting was rejected:** Measured on `PP-OCRv6_small_det` (`2016×1408` synthetic input, zero overlap ideal bound), splitting a page into 2 halves (`2w × 2t`) achieved only `1.09×` (`2,243.4 ms` -> `2,061.5 ms`) and 4 quadrants (`4w × 1t`) achieved only `1.14×` (`2,243.4 ms` -> `1,973.1 ms`). With realistic border overlap needed to avoid slicing words, descenders, and tables across seams, quadrant splitting drops below `1.0×` while harming accuracy.
- **What we run instead:** Post-detection concurrent line execution inside `CRNNEngine._read_lines_batched()` using a single shared `intra_op=1, allow_spinning=0` CPU `onnxruntime.InferenceSession` (`_load_parallel_cpu_session`) and a `ThreadPoolExecutor` with widest-first (LPT) chunk scheduling.
- **Thread-budget coordination:** Single-page runs coordinate with `htr_pipeline.reader._resolve_ort_threads()` (`DOCDIGITIZE_ORT_THREADS` or physical cores capped at 4, up to `4` workers × `1` intra-op thread). Multi-page worker processes (`parallel_pages._init_page_worker()`) explicitly set `CRNN_LINE_WORKERS=1` so 2-process runs avoid nested thread pools and duplicate ORT session RAM.
- **Controls & safety:** Activates only when `len(chunks) >= 3`, provider is `CPUExecutionProvider`, no KenLM model is attached, and a real `ort.InferenceSession` (or explicit `_parallel_session` in tests) is available. Controlled via `CRNN_LINE_WORKERS` (`0` = auto, `1` = sequential opt-out, `2..4` = explicit cap). Preserves exact output order, cooperative `Cancelled` propagation, and bit-for-bit parity (`max_abs_diff = 0.0`).
- **Measured results:**
  - Single-page `CRNNEngine.read()` (`reader_int8.onnx`, beam-20 near-tie lexicon, 3 interleaved rounds, `all_exact_parity: true`):
    - `sample_1` (5 lines): `647.9 ms` (`129.6 ms/line`) → `451.3 ms` (`90.3 ms/line`), **`1.44×`** (`1.436×`)
    - `sample_2` (11 lines): `2,021.6 ms` (`183.8 ms/line`) → `1,439.3 ms` (`130.8 ms/line`), **`1.40×`** (`1.405×`)
    - `python_notes` (26 lines): `5,317.0 ms` (`204.5 ms/line`) → `3,645.5 ms` (`140.2 ms/line`), **`1.46×`** (`1.459×`)
  - 6-page throughput (`bench_parallel_pages.py`, `exact_text_parity: true`, `available_ram_mb_start=3741.4`):
    - Default single-process (`PAGE_WORKERS=1` + `SC-018-07`): improved from `28.054 s` (`12.83 ppm`, `1.94 GB` RSS) to **`17.813–19.559 s` (`18.41–20.21 ppm`, `~2.02 GB` RSS, `1.43–1.57×` faster end-to-end)** — now faster than cold-spawn `2×2` at less than half the RAM.
    - `parallel_cold_2x2`: `23.011 s` (`15.64 ppm`, `4.94 GB` RSS; recovered from `27.238 s` before `CRNN_LINE_WORKERS=1` worker isolation).
    - `parallel_warm_2x2`: `15.743 s` (`22.87 ppm`, `1.242×` over new seq, `5.04 GB` RSS under `3.74 GB` free host RAM).
