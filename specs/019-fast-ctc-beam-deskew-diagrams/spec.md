# 019 — Fast Pruned CTC Beam Search, Wide-Angle Deskew & Architecture/Model Diagrams

Status: complete (0 CU) · Tests: `backend/tests/test_spec_019_beam_deskew_diagrams.py`

## Why

After Wave A (`b0fa079`), three targeted, zero-GPU, zero-dependency improvements remain high-leverage:

1. **Pure-Python CTC beam-20 GIL bottleneck:** On `iam_val_a`, `ctc_prefix_beam_search_raw_top_k()` spends ~36 ms/line in pure Python while holding the GIL — sorting and rebuilding the beam dict on every blank-skip frame (`64.6%` of timesteps have `p_blank >= 0.995`) and converting NumPy scalars one by one. That caps `SC-018-07` single-page concurrent line reading at `1.40–1.46×` end-to-end.
2. **Wide-angle phone photo tilt:** `estimate_skew()` caps its search at `±10°`, missing tilted mobile captures of handwritten notebooks (`15–25°`) that cause downstream line merging.
3. **Outdated application & model architecture diagrams:** `README.md` and the React academic Project Page (`Method.tsx` / `ProjectPage.tsx`) still describe the old v3 uppercase-only CRNN and `PP-OCRv6_medium_det` pipeline, and there are no dedicated Mermaid diagrams documenting the full application flow, 4-tier cache, thread partitioning, or layer-by-layer model architectures (`MaskedConformerHTR`, `PP-OCRv6_small_det`, `router.py`).

## What

### SC-019-01 Fast pruned & blank-run-collapsed CTC prefix beam search
- Refactor `HTRPipeline/htr_pipeline/reader/ctc.py` so `ctc_prefix_beam_search_raw_top_k()` and `ctc_prefix_beam_search_top_k()` share a single internal `_ctc_prefix_beam_search_core()` helper with optional keyword arguments `char_rel_prune` and `beam_rel_prune` (passing `None` disables that pruning for exact unpruned reference checks).
- Avoid redundant `float64` upcasts in `_to_probs()` / `_to_log_probs_fast()` when inputs are already normalized `float32` probabilities; keep raw logits log-softmax fallback intact.
- Collapse every contiguous blank-skip run (`p_blank >= blank_skip_threshold`) into one vector sum update instead of sorting and rebuilding the beam dict per frame.
- Extract sparse active non-blank `(char, log_prob)` entries vectorized with `np.nonzero` across all active frames at once, convert active rows once via `.tolist()`, and prune beams by `beam_rel_prune` before `heapq.nlargest(beam_width)`.
- Tune `(char_rel_prune, beam_rel_prune)` strictly on `iam_val_a` (488 lines); validate once on `iam_val_b` (488 lines, reused split disclosed) and `hard_ascii_val` (200 lines).
- Gates: `>= 8×` faster beam-20 decode median, `<= +0.01 pp` CER/WER regression (preferring `0.000 pp`) on `iam_val_b` and `hard_ascii_val`, and exact parity preserved across `SC-018-07` sequential vs parallel line reading.

### SC-019-02 Wide-angle 3-stage coarse-to-fine projection deskew
- Extend `estimate_skew(gray, max_deg=28.0)` in `backend/docdigitize/imaging.py` to recover tilted pages up to `±28°` using a fast 3-stage projection search:
  1. Coarse `2.0°` scan across `[-max_deg, +max_deg]` on a `600 px` downscaled ink mask, keeping the top 2 well-separated peaks (`>= 4.0°` apart).
  2. Medium `0.5°` scan on a `1000 px` ink mask within `±2.0°` of each coarse peak (clamped to `[-max_deg, +max_deg]`), enforcing the existing peak-ratio safety gate (`best_score / zero_score >= 1.5` and `best_score / median_score >= 2.0`).
  3. Fine `0.1°` scan within `±0.5°` of the winning medium angle.
- Preserve existing single-line strip, blank-page, and ambiguous-input `0.0°` guards and unchanged `rotate(img, deg)` output shape `(w, h)`.
- Gates: recovers synthetic tilts in `[-24°, +24°]` within `±0.8°`, produces `0.0°` on clean upright pages / strips / unstructured dots, and matches or beats the previous `estimate_skew()` wall-clock runtime.

### SC-019-03 Up-to-date Application Flow & Model Architecture Diagrams
- Add `docs/architecture.md` with GitHub-rendered Mermaid diagrams covering:
  1. End-to-end application & system architecture (`client/`, `api.py`, `security.py`, `jobs.py`, `batch.py`, `parallel_pages.py`, `pipeline.py`, `cache.py`, `review.py`, `extract.py`, `search_index.py`, `export.py`).
  2. Per-page OCR pipeline, quality-gated detection, table row-voting, visual 5-feature router, 3-way cascade, ROVER voting, and post-processing flow.
  3. 4-tier local SQLite WAL cache & writer adaptation sequence/flow.
  4. CPU concurrency, thread partitioning (`PAGE_WORKERS=1` + `SC-018-07` vs `PAGE_WORKERS=2` `2×2` isolation), and cooperative cancellation.
- Add `docs/models.md` with GitHub-rendered Mermaid diagrams and code-verified tensor shapes covering:
  1. `HTR v4.1` (`MaskedConformerHTR`, `models/htr_v4.py`) layer-by-layer architecture, `MaskedGroupNorm2d`, self-conditioned CTC feedback after layers 2 & 4, temperature scaling, hybrid dynamic INT8 precision map, and fast pruned beam-20 near-tie lexicon decoder.
  2. `PP-OCRv6_small_det` (`onnx_det.py`) DBNet preprocessing, postprocessing, edge-mark filter, and coverage-gated Sobel rescue.
  3. Visual line router (`router.py`) 5-feature extraction, frozen scaler/linear model, neighborhood smoothing, and strong-line override.
  4. Verified model evolution & benchmark tables (separating `make eval` reproduced baselines from validation-split measurements and disclosing `iam_val_b` reuse).
- Update `README.md` with a concise Mermaid overview diagram, current capabilities/limitations, and links to `docs/architecture.md` and `docs/models.md` while keeping the `make eval` baseline table unaltered and clearly attributed.
- Update the React academic Project Page (`client/src/components/project/Method.tsx`, `client/src/pages/ProjectPage.tsx`, `client/src/styles/page.css`) obeying Spec 006 visual tokens (no gradients/emoji/raster images): updated **Figure 2** (5-stage pipeline diagram), new **Figure 3** (Model & Inference Architecture schematic), and current Stage descriptions / Limitations.
