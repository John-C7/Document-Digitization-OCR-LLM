# 012 — Fast Adaptive Line Detection & Confidence-Gated Engine Cascade

Status: in progress · Tests: `backend/tests/test_fast_detection_routing.py`

## Why
Measured CPU latency on `origin/main` is dominated by unconditional full-resolution `PP-OCRv6_medium_det` + `rec` (`enable_mkldnn=False` on Windows):
- Bundled samples (3 pages): `41,520.0 ms/page` (`detect = 37,197.5 ms`, ~90%).
- IAM (100 single lines): `5,204.5 ms/line` (`detect = 4,487.2 ms`, ~86%).

## What

### SC-012-01 Single-line strip short-circuit (`layout.py`, `pipeline.py`, `paddle.py`)
- `is_single_line_strip(prep)` checks aspect ratio `w / h >= 3.5`, height `<= 240 px`, and multi-slice horizontal ink projection (full strip + left/mid/right thirds) confirming exactly 1 significant contiguous ink band in every slice containing ink (rejecting skewed 2-line banners).
- When matched, emit a single full-strip `Line` (`box=(0, 0, w, h)`, detector tag `"single_line_fastpath"`, empty `seg["text"]`), skipping 2D DBNet completely.
- `PaddleEngine._read()` detects empty `seg["text"]` and invokes `self._rec.predict` (with `split_at_gaps()` fallback if `collapsed()`) plus detokenization instead of returning empty text.

- Applies only with `detector="auto"` and a line-mode, case-aware CRNN that takes part in the run. An explicitly chosen detector is always used, and the v1 word-mode CRNN keeps Paddle's detection because it reads Paddle's word boxes.

### SC-012-02 Decoupled `PaddleEngine.detect_only()` vs `PaddleEngine.read_lines()` (`paddle.py`, `pipeline.py`)
- Split Paddle's coupled `ocr.predict()` into `detect_only(prep) -> list[Line]` (detection without recognition) and `read_lines(prep, lines) -> list[Hypothesis]` (batched recognition only on routed lines, with `split_at_gaps()` retry and `textnorm` gluing/contractions).
- Keep fused `ocr.predict()` when `routing_mode == "all"` and when legacy v1 word-mode `CRNNEngine` (`granularity == "word"`) is active (it consumes `seg["words"]` from `return_word_box=True`).

### SC-012-03 Fast ONNX CPU detector tier with `validate_lines()` fallback (`layout.py`, `config.py`, `pipeline.py`)
- Configurable `FAST_DETECTOR` strategy (`auto | onnx_db | htr_det | projection | paddle`), included in `pipeline.py:_detector_model_sig()` so Tier 1 detection cache never returns stale boxes across detector configs.
- The Tier 1 detection key also holds `detect_only` and `READ_VERSION`, so `cascade` and `all` never share detection results, nor do results from older text handling.
- Quality gate: if a fast detector triggers `validate_lines()` warnings (`merged_line`, `rotated_line`, `extreme_height`) or suspiciously low foreground ink coverage, automatically fall back to `PP-OCRv6_medium_det` for that page and record `detector_fallback_reason`.
- Optional detector dependencies (e.g., `rapidocr-onnxruntime`) fail gracefully to the next tier when absent and must not clash with `opencv-contrib-python>=4.10`.

### SC-012-04 Width-bucketed batched inference in `CRNNEngine._read()` (`crnn.py`)
- Batch only lines whose transformed input has exactly the same shape (up to `CRNN_BATCH_SIZE=8`), run the rest singly, and restore original line order. Never pad: attention, GroupNorm and squeeze-excite see the whole width and the ONNX graph has no padding mask, so padding changes a line's reading. Mixed widths can be batched once the export takes a mask.
- Preserve exact numerical parity (`max_abs_diff < 1e-4` vs `batch_size=1`, identical decoded text/tokens) and check `cancel_check` between batches.

### SC-012-05 HTR-first confidence-gated cascade (`RunOptions.routing_mode`) (`pipeline.py`, `api.py`)
- Add `RunOptions.routing_mode: Literal["all", "cascade"] = "all"` (exposed/validated in API and mirrored in `client/src/api/types.ts`).
- In `"cascade"` mode (requires `crnn` line-mode `case_aware=True`), run batched `CRNNEngine` first; accept a line HTR-only only when calibrated line conf, min word posterior, `beam_margin` (respecting `beam_margin_scale`), lexicon/WriterLexicon check for alphabetic words `len >= 3`, numeric/suspicious-char safety, and `not line.flags` all pass. Route remaining lines to `PaddleEngine.read_lines()` and ROVER.
- If Paddle fails on the routed lines, log it, report `read:paddle` as skipped and keep the CRNN reading. A cancel still stops the run.
- Emit `routed_htr_only`, `routed_ensemble`, `cascade_skip_ratio` in page timings/profile.
- Tier-1 cache safety: do not cache partial/skipped Paddle hypotheses from `"cascade"` mode under the full-page Tier-1 engine cache key.
