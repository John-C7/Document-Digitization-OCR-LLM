# 020 — Fast Alias-Free Preprocessing, Detector Tuning & Pruned Word 3-gram + Char 5-gram LM

Status: implemented · Code: `backend/docdigitize/imaging.py`, `backend/docdigitize/onnx_det.py`,
`backend/docdigitize/config.py`, `backend/docdigitize/layout.py`,
`backend/docdigitize/detok.py`, `HTRPipeline/htr_pipeline/reader/lm.py`, `models/build_lm.py` ·
Tests: `backend/tests/test_spec_020_fast_det_preprocess_lm.py`

## Why
After Spec 019 reduced `CRNNEngine.read()` CTC decoding to ~2 ms/line (`55–82 ms/line` end-to-end),
page preprocessing (`estimate_skew`, `normalize_illumination`, `sauvola`), `PP-OCRv6_small_det`, and
`rescue_missing_lines` accounted for the majority of remaining non-recognition latency. In parallel,
the word n-gram LM path in `htr_pipeline/reader/lm.py` lacked pruning/blank-run collapse, missed
modern identifiers/units/domains in `word_class()`, and scored all OOV words with a flat `<unk>` cost.

### SC-020-01 Fast alias-free preprocessing (`backend/docdigitize/imaging.py`)
- `estimate_skew(gray, max_deg=28.0)` keeps backward-mapped `cv2.warpAffine` + `cv2.reduce` on a
  `{0, 1}` ink mask across a 3-stage pyramid (`360 px` coarse → `700 px` medium → `1000 px` fine),
  avoiding rational-slope lattice Moiré aliasing (e.g. `±26.6°`) on dark-bordered photos while
  cutting skew estimation latency.
- `sauvola()` computes box-filter mean/variance in `float32`, matching `float64` output while halving
  memory bandwidth.
- `preprocess()` computes the downscaled gray image and `_background_stats()` once and reuses them
  in `_analyze_image_quality()` and `normalize_illumination()`.
- `normalize_illumination()` runs low-frequency morphological closing at `500 px` on full pages
  (`min(h, w) >= 400` and `max(h, w) >= 600`) while keeping native/1000 px resolution on small crops.

### SC-020-02 Fast ONNX DBNet preprocessing/postprocessing & zone-sliced line rescue (`onnx_det.py`, `config.py`, `layout.py`)
- `onnx_det._get_session()` sets `session.intra_op.allow_spinning = "0"` to avoid CPU spin overhead.
- `onnx_det.preprocess_dbnet()` performs single-pass per-channel affine normalization straight into
  the output NCHW `float32` tensor (`max_abs_diff < 1e-5` vs the 3-copy baseline).
- `onnx_det.db_postprocess()` checks sigmoid range in one `cv2.minMaxLoc()` pass and passes the
  boolean bitmap view directly to `cv2.findContours()`.
- `ONNX_DET_MAX_SIDE_LEN` is exposed via `config.py` / `onnx_det.default_max_side_len()`, clamped to
  `[1600, 2048]` px, defaulting to `2048` to preserve exact crop boundaries and accuracy.
- `layout.rescue_missing_lines()` finds candidate margin/gap zones first, returns immediately when
  none exist, fast-skips blank zones below `min_zone_dark`, and computes vertical-rule masking and
  `detect_ruling_blind_bands()` only on active zone slices.

### SC-020-03 Extended `word_class()` & linear-time `split_punctuation()` (`htr_pipeline/reader/lm.py`, `backend/docdigitize/detok.py`)
- Keeps every Spec 014 `<num>` and `<code>` rule intact.
- Replaces the backtracking `_SPLIT_RE` in `detok.split_punctuation()` with an exact-equivalent
  linear two-pointer scan so long dot leaders (e.g. `Boards........` in books or dotted forms)
  cannot trigger exponential ReDoS stalls.
- Maps the following non-digit tokens to `<code>`:
  - mixed-case identifiers with an inner uppercase character (e.g. `AngularJS`, `camelCase`, `macOS`,
    leaving normal capitalized words like `Bhutan` and ALL-CAPS acronyms like `API` as regular words);
  - slash-joined units/ratios and underscore identifiers with alphanumerics on both sides
    (e.g. `m/s`, `km/h`, `b/w`, `snake_case`);
  - dot-joined lowercase-containing domain/code tokens with a 2+ character final label
    (e.g. `Node.js`, `booking.com`, `yec.co`), leaving short abbreviations like `U.S`, `e.g`, `i.e`
    as regular tokens.

### SC-020-04 Fast pruned & blank-run-collapsed LM beam search & near-tie N-best rescoring (`htr_pipeline/reader/lm.py`)
- `ctc_lm_beam_search()` collapses contiguous blank-skip runs in `O(len(beams))`, uses `float32`
  tensors, applies relative character pruning (`DEFAULT_CHAR_REL_PRUNE`) with `heapq.nlargest`, and
  applies relative beam pruning (`DEFAULT_BEAM_REL_PRUNE`) against **both** `best_fused` and
  `best_acoustic` so acoustic runner-ups survive for cascade margin checks (`SC-014-05`).
- Setting `char_rel_prune=None, beam_rel_prune=None` disables relative pruning.
- `rescore_beams_with_lm()` re-ranks near-tie acoustic beams `(text, raw_lp, norm_lp)` within
  `margin` nats using the ARPA model while preserving original acoustic scores.

### SC-020-05 Character 5-gram OOV scorer (`models/build_lm.py`, `htr_pipeline/reader/lm.py`)
- `models/build_lm.py --char-out <path.json.gz>` builds a compact back-off character n-gram model
  (default order 5, case-folded word types) for scoring OOV alphabetic tokens.
- `ArpaModel` accepts an optional `char_lm_path` or auto-loads a `<stem>.char5.json.gz` sidecar
  when present, replacing the flat `<unk>` cost with a bounded log10 adjustment so plausible unseen
  words/names score above impossible typos while remaining below common in-vocabulary words.
- When a `CharNgramModel` sidecar is active, its SHA-256 is folded into `ArpaModel.sha256` so Tier-1
  cache keys invalidate whenever the sidecar changes. Without a sidecar, `ArpaModel` behaves
  identically to Spec 014.
