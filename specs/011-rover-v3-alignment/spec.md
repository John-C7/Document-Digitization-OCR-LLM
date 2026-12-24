# 011 — ROVER v3/v4 Alignment, Punctuation Normalization & Beam-Corroborated Fusion

Status: in progress · Tests: `backend/tests/test_crnn_v3_alignment.py`, `backend/tests/test_rover_v3.py`

## Why
With local HTR v3 FP32 (`conformer_ctc`, line-level, case-aware), `eval/run_eval.py` showed ROVER losing to HTR v3 alone on IAM (n=100):
- PP-OCRv6: `9.0% / 34.4%` raw (`7.8% / 28.4%` norm)
- CRNN v3 raw: `7.4% / 41.7%` raw (`4.6% / 19.2%` norm; despaced diagnostic `5.15% / 21.36%`)
- ROVER default (`paddle=1.0, crnn=0.59`): `8.3% / 30.3%` raw (`6.7% / 22.7%` norm)

Root causes: IAM spaced-punctuation mismatch vs detokenized GT/Paddle, legacy v1 weights inverting dominance, `CRNNEngine` defaulting to `best_path` and falling back to `_proportional_tokens()` in `prefix_beam_search`, uncalibrated engine confidences, and 2-engine flag recall collapse starving Spec 1 `coherence.py`.

## What

### SC-011-01 Metadata-gated idempotent punctuation & contraction detokenizer (`CRNNEngine`)
- Extract a shared, pure, idempotent token-level detokenizer (`backend/docdigitize/engines/textnorm.py`, reusing and hardening `paddle.py:glue_punctuation()` / `join_contractions()`) applied in `CRNNEngine._infer_line_with_alts()` when `self.granularity == "line"` and model metadata enables `spaced_punctuation` (default `True` when parsed semver major `< 4`, default `False` for major `>= 4` unless explicitly set in `reader.json`; never compare versions lexicographically).
- Joins space-before closing punctuation (`.,;:!?)]}\u201d\u2019`), space-after opening punctuation (`([{\u201c\u2018`), spaced contractions (`"don ' t" → "don't"`, `"we ' ve" → "we've"`, `"can' t" → "can't"`), and balanced straight quotes (`"`/`'`), aligned with `eval/fetch_iam_lines.py:detokenize()`.
- Glues only closing punctuation, quotes, `%` and `…` to the previous word. Other symbols (`&`, `+`, `=`, `/`, `*`, `<`, `>`, `|`, `$`, `#`) stay words of their own: `"Smith & Sons"`, `"a + b = c"`.
- Preserves decimals (`3.14`), currency (`$1,000.50`), ratios/times (`12:30`), URLs/emails, ellipses (`...`), hyphens (`mid-way`), standalone dashes (`"yes --- no"` and `"a - b"` stay 3 tokens), possessive apostrophes (`Peasants'`), and Unicode NFC normalization.
- Box merging invariant: union bbox across merged tokens; arithmetic mean of finite confidences across merged tokens (`None` if all `None`).
- Idempotency invariant: `detokenize_tokens(detokenize_tokens(toks)) == detokenize_tokens(toks)`.

### SC-011-02 Per-word frame-aligned posteriors, beam margin & default decoder (`ctc.py`, `crnn.py`)
- Do **not** double-normalize `top_lp`: `ctc_prefix_beam_search_top_k()` and `ctc_kenlm_beam_search()` already divide `total_lp` by `max(1, len(text))`. Compute `line_conf = min(1.0, max(0.0, math.exp(top_lp)))` directly from `norm_lp`.
- Compute `beam_margin = max(0.0, top1_norm_lp - top2_norm_lp)` against the first alternative beam whose whitespace-collapsed text differs from `top1` (`" ".join(t2.split()) != " ".join(t1.split())`); `None` when fewer than 2 distinct beams exist. Record `beam_margin_scale` (`"kenlm_fused"` when KenLM is active, else `"acoustic"`). Round-trip both fields on `Hypothesis` and `cache.py`.
- Default `CRNNEngine` decoder when `granularity == "line"` and `case_aware == True` (and caller did not override) to `prefix_beam_search` (`beam_width=10`, `top_k_beams=5`). Legacy v1 word mode stays `best_path`, `top_k_beams=1`.
- Token-box fidelity: in `prefix_beam_search`, when whitespace-collapsed top beam text equals `ctc_best_path_with_spans()` text, reuse exact CTC frame-span token boxes and per-word confidences instead of `_proportional_tokens()`; fall back to proportional boxes with normalized beam confidence only when top beam differs from greedy best-path.

### SC-011-03 Model-capability-aware default weights (`config.py`, `api.py`, `pipeline.py`, `eval/run_eval.py`)
- Keep `DEFAULT_WEIGHTS = {"paddle": 1.0, "crnn": 0.59, "tesseract": 0.0, "easyocr": 0.0}` unchanged for v1 uppercase models (`case_aware=False`) and fresh clones.
- Change `RunOptions.weights` to `dict[str, float] | None = None` and update `api.py:_options()` so omitted `"weights"` in `POST /api/runs` passes `None` instead of stamping `dict(DEFAULT_WEIGHTS)`.
- Add `V3_DEFAULT_WEIGHTS` and `resolve_default_weights(crnn_engine)` selecting `V3_DEFAULT_WEIGHTS` when `opts.weights is None` and `crnn` is loaded with `case_aware=True` and `granularity="line"` (explicit caller-supplied `opts.weights` always win; engines missing from a partial map take their default).
- `run_page()` loads a requested CRNN before resolving weights and detector, so a run started before warm-up finishes behaves like a warm one. A run that does not use the CRNN (not requested, or weight 0) does not load it and is not affected by whether it is loaded.
- The studio sends only the weights the reader moved (`custom_weights`). Weights stored before that field existed are dropped.
- Values in `V3_DEFAULT_WEIGHTS` are determined strictly by grid search on the 50-line IAM dev half (never held-out 50).

### SC-011-04 Per-engine confidence calibration & beam-corroborated voting (`rover.py`, `eval/run_eval.py`)
- Add optional per-engine scalar calibration map `engine_calibrators` (fitted strictly on IAM dev-50) mapping raw engine confidence onto an honest error-probability scale before `ALPHA + (1 - ALPHA) * cal_conf`.
- Beam-corroborated tie-breaking: in disagreeing slots (`len(scores) > 1`), when `crnn` provides `alternatives`, check whether a competing non-null candidate key appears in aligned top-K beams within `beam_corrob_delta` of top-1; if corroborated, apply bounded multiplier `beam_corrob_bonus >= 1.0` (default `1.0` disabled until ablation confirms gain). Never apply beam corroboration against `"no word here"` null votes.
- Persist `alternatives`, `beam_margin`, and `beam_margin_scale` in `eval/run_eval.py:ocr()` cache.

### SC-011-05 Unblocking Spec 1 `coherence.py` without violating `SC-002-04`
- Preserve `Word.conf` (unclamped vote share) and `FLAG_BELOW = 0.6` verbatim so all `SC-002-04` tests stay green.
- Add `trigger_mode: Literal["conf_only", "reasons_or_risk"] = "reasons_or_risk"` to `coherence.rescore_lines()` (`coherence_rescore` remains opt-in `False` default until ablation proves net gain).
- Under `"reasons_or_risk"`, unlocked words with `w.conf < lock_threshold` (`0.85`) are eligible if `w.flagged` or `"engine_disagreement"` or `"suspicious_chars"` is in `w.flag_reasons`, or `"oov"` when `w.risk_score >= min_risk`. All 5 hard locks remain enforced.

### SC-011-06 Safe horizontal crop-margin expansion for `CRNNEngine` (`imaging.py`, `layout.py`, `crnn.py`)
- Extend `safe_crop_box()` and `crop_quad()` with optional separate `pad_x` / `pad_y` (defaulting both to `pad`).
- In `CRNNEngine._read()` line mode, expand horizontal margin (`pad_x = min(10, max(6, int(0.08 * line_h)))`) clamped against neighboring boxes / page bounds without bleeding adjacent columns or vertical margin rules or altering vertical bounds shared with other engines.
