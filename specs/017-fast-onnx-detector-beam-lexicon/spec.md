# 017 — Fast ONNX DBNet Detector, Beam-Constrained Near-Tie Lexicon, Borderless Table Voting & CPU Profiling

Status: in progress · Tests: `backend/tests/test_spec_017_wave_a.py`

## What

### SC-017-01 Native ONNX Runtime DBNet detector and edge-mark rejection
- Add `backend/docdigitize/onnx_det.py` implementing a cached singleton `onnxruntime.InferenceSession` DBNet detector targeting `PP-OCRv6_small_det` (primary) and `PP-OCRv6_medium_det` (optional/fallback), configured via `ONNX_DET_MODEL_PATH` / `settings.onnx_det_model_path` (no model weights committed to git).
- Resize images with long side in `[1600, 2048]` rounded to multiples of 32 (never downscaling to 960/1280), normalize matching `inference.yml`, and run DBPostProcess with `thresh=0.2`, `box_thresh=0.45`, `unclip_ratio=1.6`.
- Add `reject_edge_marks()` in `backend/docdigitize/layout.py` rejecting a box/line **only** when all three hold: (1) touches image border (`<= border_px`), (2) height `< 0.35 * median_line_height`, and (3) foreground ink `< 3%` of total page foreground ink.
- Pipeline order: deskew (in `preprocess`) → ONNX DBNet → `reject_edge_marks` → `group_lines` → Sobel `rescue_missing_lines` restricted to ink bands with `< 30%` primary box coverage → `reject_edge_marks` on rescued lines → fallback to `PP-OCRv6_medium_det` only if `validate_lines_fallback_reason` flags significant uncovered/unreliable ink.

### SC-017-02 Beam-constrained near-tie lexicon rescorer
- Add `ctc_prefix_beam_search_raw_top_k()` in `HTRPipeline/htr_pipeline/reader/ctc.py` returning `(text, raw_total_lp, length_norm_lp)` so near-tie margin and OOV penalty operate strictly on **unnormalized** CTC log-probs (never length-normalized scores).
- Add `rescore_beams_near_tie_lexicon()` keeping only beams within `margin` nats of `best_raw_lp`, penalizing each unprotected OOV alphabetic token by `oov_penalty`, and strictly skipping tokens that have `len < 2`, contain digits, `/`, `_`, `@`, or code punctuation, contain inner capitals (`camelCase`/`PascalCase`), are ALL-CAPS acronyms (`len >= 2`), or appear in `lexicon` / `session_lexicon`.
- Tune `(margin, oov_penalty, lexicon)` strictly on `iam_val_a` (488 lines) and validate on `iam_val_b` (488 lines) + `hard_ascii_val` (200 lines). Default ON in `CRNNEngine` only if `iam_val_b` improves cleanly, `hard_ascii_val` regresses `<= +0.05 pp`, and extra latency is `<= 15 ms/line`; otherwise wire behind `BEAM_LEXICON_RESCORE` (OFF by default).

### SC-017-03 Borderless table row-voting column gutters
- Upgrade `_build_borderless_candidate()` in `backend/docdigitize/tables.py` from interval-union clustering to per-row whitespace-occupancy voting: accept a gutter where `>= 70%` of rows are unoccupied and width `>= max(8.0, 0.8 * med_h)` (or `>= 4.0` when `page_w < 200`).
- Detrend gentle vertical skew before row grouping, preserve spanning cells crossing accepted gutters as merged `TableCell(col_span > 1)` instead of collapsing adjacent columns, and keep alignment/fill-ratio guards so prose pages never produce false tables.

### SC-017-04 Reader CPU op profiling diagnostic
- Provide a repeatable CPU profiling diagnostic (`ort.SessionOptions(enable_profiling=True)`) on real `iam_val_a` lines to measure latency distribution and per-op CPU share (`Conv`, `MatMulInteger`, `DynamicQuantizeLinear`, norms, `Softmax`, layout transforms) for `reader_int8.onnx` (`v4.1`) before attempting static QDQ or OpenVINO.
