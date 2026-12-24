# Post-A100 Implementation Specifications (Backlog)

> **Status:** `BACKLOG — queued to start after T4 HTR v2 baseline finishes and A100 HTR v3 training + benchmarking completes.`
>
> This document defines the engineering specs for post-ROVER **line/sentence coherence rescoring** and **3-tier persistent local caching** for large handwritten document scans. Nothing in this document alters the active T4 v2 Colab run, the A100 v3 Colab notebook, or existing `specs/` scenario suites. All expected gains are research targets only — **every claimed accuracy or latency improvement must be measured via `eval/run_eval.py` on held-out splits before enabling by default.**

---

## Sequencing Gate & Prerequisites

Complete these gates before starting Spec 1 or Spec 2:

- [ ] Lock in the live T4 HTR v2 baseline report (`/MyDrive/OCR-LLM-Models/htr_v2/benchmark_report.json` + `htr_v2_bundle.zip`).
- [ ] Complete A100 HTR v3 runs (`v3-iam-only` ablation, `v3-multi-stage1`, `v3-multi-stage2`, optional Track B TrOCR) and lock in `/MyDrive/OCR-LLM-Models/htr_v3/benchmark_report_v3.json` + `htr_v3_bundle.zip`.
- [ ] Install the winning `reader.onnx` (or `reader_int8.onnx`) + `reader.json` locally under `models/` (binaries stay gitignored), run `make eval`, and record real measured v1 vs. v2 (T4) vs. v3 (A100) metrics in `docs/findings.md`.
- [ ] Recalibrate `DEFAULT_WEIGHTS` (`backend/docdigitize/config.py`) and `LEXICON_BONUS` (`backend/docdigitize/rover.py`) on the **validation split only** (never tune on held-out test data) once HTR v3 Conformer-CTC + optional TrOCR are active.

---

## Spec 1 — Optional Local Line/Sentence Coherence Rescorer & CTC LM Fusion (Phase A) {#spec-1-local-line-coherence-rescorer}

### Goal & Pipeline Position

Add an **optional, toggleable, 100% local/offline** line/sentence coherence stage sitting strictly **between** `rover.vote()` (`backend/docdigitize/pipeline.py`) and optional `correct.py` (cloud or Ollama LLM correction):

```text
Preprocess -> Detect Lines -> Multi-Engine OCR (incl. CTC top-K beams)
  -> ROVER Consensus (rover.py)
  -> [OPTIONAL] Local Line/Sentence Coherence Rescorer (coherence.py)   <-- Spec 1
  -> [OPTIONAL] Constrained LLM Post-Correction (correct.py)
  -> Human Proofreading / Export
```

- Default: `coherence_rescore: bool = False` until held-out IAM + GNHK ablations demonstrate reproducible net CER/WER reduction without damaging proper nouns or numbers.
- Deterministic, zero external network calls, safe to run with `local_only=True`.

### Research Basis & Anti-Overcorrection Contract

Literature on HTR post-correction (ICDAR Post-OCR Correction, HIPE-OCRepair, NIST ROVER + LM rescoring, KenLM/Kaldi, DeBERTa/GPT-2/ByT5) establishes a sharp trade-off:

- **Why naive grammar/spell checkers often hurt CER/WER:** Free-form rewriting suffers from *hyper-normalization / overcorrection* — silently replacing valid surnames, locations, archaic spellings, dates, or abbreviations with high-frequency dictionary words (e.g., `"Münster"` -> `"Minister"`). Once OCR collapses to a single string, the checker loses optical evidence of what ink was actually written.
- **Why constrained confusion-network / lattice rescoring works:** Restricting choices to visually grounded alternatives (`engine votes`, `top-K CTC beams`, and `visual-confusion edit-1 neighbors` like `rn↔m`, `cl↔d`, `a↔o`, `e↔c`, `u↔n`, `l↔I↔1`, `0↔O`) and combining optical scores with bidirectional sentence context typically addresses the dominant IAM gap between single-digit CER and high WER while preventing hallucinated rewrites.

### Sub-spec 1A — CTC Shallow Fusion & Top-K Beam Export

**Target modules:**
- `HTRPipeline/htr_pipeline/reader/ctc.py`
- `HTRPipeline/htr_pipeline/reader/__init__.py`
- `backend/docdigitize/engines/crnn.py`
- `backend/docdigitize/model.py`

**Requirements:**
1. **Optional `pyctcdecode` + KenLM shallow fusion:**
   - Support an optional KenLM n-gram file path (`CRNN_KENLM_PATH` or `reader.json` metadata).
   - Keep `pyctcdecode` / `kenlm` as optional dependencies with graceful fallback to the existing pure-Python `ctc_prefix_beam_search` when absent.
   - Expose tunable fusion parameters (`alpha` LM weight, `beta` word insertion bonus) loaded from config/metadata and calibrated only on validation data.
2. **Top-K beam candidate export:**
   - Extend `ctc_prefix_beam_search` and `CRNNEngine` to optionally emit top-`K` (`k=3..5`) line or word hypotheses with length-normalized log-probabilities.
   - Attach optional `alternatives: list[tuple[str, float]]` (or compact dict metadata) on `Hypothesis` in `backend/docdigitize/model.py` in a backwards-compatible way (default empty, preserving existing JSON schemas and tests).
   - Ensure ROVER and the downstream coherence rescorer can rescue a rank-2 visually valid candidate when sentence context or another engine supports it.

### Sub-spec 1B — Constrained Bidirectional Line/Sentence Rescorer

**New module:** `backend/docdigitize/coherence.py`

**Inputs:**
- `lines: list[ConsensusLine]` (including each word's `text`, `votes`, `conf`, `flagged`, `flag_reasons`, and optional top-K CTC candidates).
- Optional document-scoped session lexicon (see Spec 2, Tier 3) providing soft boosts for recurring names/terms seen at high confidence on earlier pages of the same document.

**Candidate Generation (flagged slots ONLY):**
- Never generate candidates for unflagged/locked words.
- For each flagged word slot `w_i`, build a deduplicated candidate set from:
  1. Current ROVER winner (`w_i.text`).
  2. Competing OCR engine votes (`w_i.votes.values()`).
  3. Top-K CTC beam candidates mapped to that slot (when available).
  4. Visual-confusion edit-1 neighbors restricted to known HTR confusions:
     `rn↔m`, `cl↔d`, `vv↔w`, `l↔I↔1`, `0↔O`, `a↔o`, `e↔c`, `u↔n`, `i↔j`, `S↔5`, `B↔8`.
- Cap candidate list at `max_candidates=8` (preserving the ROVER winner and engine votes first).

**Hard Protection Locks (Anti-Overcorrection):**
1. **Unanimous high-confidence lock:** Skip words with `not w.flagged` and `w.conf >= lock_threshold` (default `0.85`).
2. **Numbers, dates, codes, and IDs:** Skip tokens matching numeric/date/currency/alphanumeric-code patterns unless an OCR engine explicitly proposed the alternate token.
3. **Proper-noun guard:** Skip mid-sentence capitalized tokens unless another OCR engine explicitly voted for the alternative spelling or the candidate appears in the document-scoped session lexicon.
4. **No silent line restructuring:** Word count per line may only change when aligning an explicit engine split/merge vote (never invent or delete words purely from the LM).
5. **Human review protection:** Never overwrite human-reviewed words (`review.py` locks).

**Pluggable Offline Scoring Backends:**
1. **`ngram` / KenLM backend (default lightweight tier):**
   - Fast CPU contextual scorer (`<5 ms/line` target), zero PyTorch runtime requirement, minimal disk footprint.
2. **`mlm_onnx` backend (optional high-accuracy tier):**
   - Quantized ONNX Masked LM (e.g., `distilroberta-base` or `deberta-v3-small`) downloaded/configured explicitly for offline inference.
   - Scores bidirectional sentence plausibility `[w_<i, candidate, w_>i]` combined with OCR/ROVER evidence:
     ```text
     Score(w_i) = log P_OCR(w_i) + lambda * log P_LM(w_i | w_<i, w_>i)
     ```
   - `lambda` (and minimum swap margin `min_delta`) are tuned **strictly on the validation split** and serialized with the config.

**Optional Targeted Multi-View Retry:**
- Before rescoring, allow an opt-in retry (`multiview_retry_below: float | None = None`, e.g., `0.60`) that re-runs an alternate preprocessed view (adaptive contrast / normalized grayscale) **only** on low-confidence lines rather than the entire page, feeding the extra view hypothesis into ROVER/rescoring.

**Traceable Provenance:**
- Record every evaluated swap as a `CoherenceEdit` object in run JSON:
  ```json
  {
    "line_id": 12,
    "word_idx": 4,
    "original": "rnornmg",
    "replacement": "morning",
    "candidates_scored": 5,
    "ocr_score": -0.62,
    "lm_score": -1.41,
    "margin": 0.84,
    "backend": "mlm_onnx",
    "reason": "visual_confusion_rn_m"
  }
  ```
- Unaccepted candidates and locked skips keep full original OCR predictions intact.

### API, UI & Evaluation Acceptance Criteria

- **Config & Pipeline:** Add `coherence_rescore: bool = False`, `coherence_backend: str = "ngram"`, `coherence_lambda: float`, and `coherence_lock_threshold: float` to `RunOptions` (`backend/docdigitize/pipeline.py`) and request payloads in `backend/docdigitize/api.py`.
- **Studio UI:** Add an optional toggle + backend selector clearly positioned between **Ensemble (ROVER)** and **LLM Correction**, with provenance badges/diffs on words changed by the coherence checker.
- **Evaluation (`eval/run_eval.py`) Ablation Matrix:**
  1. `ROVER` (baseline)
  2. `ROVER + CTC-KenLM`
  3. `ROVER + Line Coherence (ngram)`
  4. `ROVER + Line Coherence (mlm_onnx)`
  5. `ROVER + Line Coherence + Constrained LLM`
- **Required Metrics:**
  - CER & WER on held-out IAM and GNHK splits (with sample counts and config hashes).
  - Proper-noun / numeric preservation rate.
  - Clean-word overcorrection rate (edits applied to already-correct words).
  - Latency overhead (`ms/line`, CPU) and peak memory delta.
- **Promotion Gate:** Do not flip `coherence_rescore` to `True` by default unless improvements are reproducible on held-out data without degrading proper-noun/numeric preservation.

---

## Spec 2 — 3-Tier Persistent Local Cache for Large Handwritten Document Scans (Phase B) {#spec-2-three-tier-local-scan-cache}

### Goal & Explicit Safety Boundaries

Dramatically cut processing latency on **large multi-page handwritten scans, batch jobs, and iterative re-runs** (re-tuning ROVER weights, toggling coherence rescoring, changing LLM prompts, re-scanning duplicate pages) while guaranteeing zero cross-document contamination.

**Explicitly banned unsafe caching patterns:**
- **NO global page-level perceptual hashing (pHash) on forms or lined paper:** Two different writers filling out the same printed form share nearly identical global hashes -> catastrophic **cross-form cache poisoning**.
- **NO loose visual-similarity caching on handwritten word crops:** Visually similar cursive words (`cat↔cut`, `1984↔1989`, `bill↔ball`) collide easily and silently corrupt names, dates, and amounts.

### Storage Architecture & Lifecycle

**New module:** `backend/docdigitize/cache.py` (extends existing `make_cache_key` and `BoundedResultCache` concepts in `backend/docdigitize/profiling.py`).

- **Store:** Persistent SQLite database in **WAL mode** at `backend/.cache/ocr_cache.db` (must remain gitignored).
- **Environment Configuration (`backend/docdigitize/config.py`):**
  - `OCR_CACHE_ENABLED` (default `true`)
  - `OCR_CACHE_DIR` (default `backend/.cache`)
  - `OCR_CACHE_MAX_MB` (default `512`)
  - `OCR_CACHE_TTL_DAYS` (default `30`)
- **Safety & Eviction:**
  - Thread-safe connection handling and atomic upserts for concurrent `ThreadPoolExecutor` OCR workers.
  - Byte-budget enforcement with LRU eviction via `last_accessed_at` and periodic TTL pruning.
  - Automatic key-space invalidation whenever an engine's version string, `reader.onnx` SHA-256, or `reader.json` SHA-256 changes.

### Tier 1 — Exact Per-Engine Page & Line-Crop Cache (0% Error Risk)

- **Key:** `SHA-256(normalized_crop_or_page_bytes || canonical_preprocess_opts || engine_name || model_artifact_sha256 || canonical_decode_opts)`.
- **Hook Points (`backend/docdigitize/pipeline.py`):**
  - Around `detect_lines(prep, detector=...)` keyed by preprocessed page bytes + detector config/version.
  - Around each engine's `eng.read(prep, lines)` (per-line crop key when supported, fallback to page-level key) so unchanged lines hit cache at 100% even if a single region is re-cropped or edited.
- **Effect:** Re-running a 50-page scan after changing ROVER weights, toggling Spec 1 coherence rescoring, modifying LLM prompts, or re-uploading duplicate pages skips heavy OCR inference completely with byte-for-byte identical hypotheses.

### Tier 2 — Verified Static-Template & Boilerplate Region Cache

- **Scope:** Strictly for repeated **static structural regions** across pages of a large scan/batch (printed form labels, headers, footers, letterheads, rubber stamps, table grid lines).
- **Mandatory Two-Stage Verification Gate:**
  1. **Candidate lookup:** Region-level dHash/pHash match with strict `hamming_distance <= 2`.
  2. **Deterministic pixel verification:** **ALL** must pass before accepting a cache hit:
     - `SSIM >= 0.96`
     - Aspect ratio difference `<= 2%`
     - Normalized page-position bucket match (prevents swapping top/bottom headers)
     - Ink-density parity check (blocks matching a blank box to a filled box)
- **Hard Routing Rule:** Regions failing either gate (or classified as handwritten fill-in areas) **always miss Tier 2** and route directly to the OCR engines (unless they exact-match Tier 1). Rejected candidates increment `tier2_rejects` for monitoring.

### Tier 3 — Document-Scoped Decision & Session Vocabulary Cache (Speed + Accuracy)

1. **Exact Rescorer & LLM Decision Cache:**
   - Cache Spec 1 `coherence.py` outputs and `correct.py` LLM outputs keyed by `SHA-256(marked_line_signature || candidates_json || model_id || preset || mode || prompt_version)`.
   - Never cache raw API keys, auth headers, or unredacted cloud secrets.
2. **Ephemeral Per-Job Session Lexicon Collector:**
   - As pages `1..N` of a single multi-page document/batch complete, collect high-confidence recurring proper nouns, domain terms, reference formats, and dates (`conf >= 0.90`, seen `>= 2` times).
   - Pass this set as a soft lexical prior to Spec 1's coherence rescorer on later pages of the **same job only** — scoped strictly to the job lifecycle so vocabulary never leaks across unrelated documents or users.

### Observability, Security & Acceptance Criteria

- **Profiler Integration:** Emit `cache_stats` inside `StageProfiler` / `PageResult.profile`:
  - `tier1_hits`, `tier1_misses`
  - `tier2_hits`, `tier2_rejects`
  - `tier3_hits`, `tier3_misses`
  - `saved_ms` (estimated wall time avoided based on recorded miss timings)
- **Controls & API:**
  - `bypass_cache: bool = False` in `RunOptions`, `api.py`, and Studio UI (forces fresh computation while optionally refreshing entries).
  - `GET /api/cache/stats` (entry count, DB size MB, hit rates) and `DELETE /api/cache` (clear local cache safely).
- **Security & Retention:**
  - Add `backend/.cache/` to `.gitignore`.
  - Respect zero-retention deployments: setting `OCR_CACHE_ENABLED=false` disables all disk reads/writes cleanly.
  - Never persist API keys, session tokens, or cloud credentials in cache payloads.
- **Automated Test Requirements:**
  1. **Zero drift:** Tier 1 cache hit produces identical `Hypothesis` text, confidence, and tokens as a cold miss.
  2. **Zero cross-form poisoning:** Two different handwritten fills on the exact same printed form template produce distinct cache misses/outputs (Tier 2 rejects filled regions and only reuses identical static template boilerplate).
  3. **Model invalidation:** Modifying the simulated model artifact SHA-256 or engine version invalidates prior Tier 1 entries automatically.
  4. **Concurrency & bounds:** Concurrent worker reads/writes under `ThreadPoolExecutor` stay SQLite-error-free and enforce `OCR_CACHE_MAX_MB` LRU eviction.
  5. **Measured speedup:** Report cold-run vs. warm-run latency on a multi-page handwritten PDF/batch fixture.

---

## Suggested Execution Order & Milestones

| Milestone | Scope | Primary Files | Risk | Verification Gate |
|---|---|---|---|---|
| **M0** | Finish T4 v2 + run A100 v3; install winning ONNX locally | `models/`, `docs/findings.md` | Low | Real v1 vs. v2 vs. v3 metrics recorded via `make eval` |
| **M1** | Validation-only ROVER weight & `LEXICON_BONUS` recalibration | `backend/docdigitize/config.py`, `rover.py` | Low | Ablation proves lower val/test CER & WER vs. v1 defaults |
| **M2** | **Spec 1 (Phase A):** CTC top-K + optional KenLM + `coherence.py` | `ctc.py`, `crnn.py`, `coherence.py`, `pipeline.py`, `api.py`, UI | Medium | Held-out ablation matrix + proper-noun/overcorrection report |
| **M3** | **Spec 2 (Phase B):** 3-tier SQLite WAL local scan cache | `cache.py`, `profiling.py`, `pipeline.py`, `config.py`, `api.py`, UI | Low–Medium | Zero-drift, zero-poisoning, invalidation, and speedup tests |
