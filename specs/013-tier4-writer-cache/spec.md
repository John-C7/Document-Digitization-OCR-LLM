# 013 — Tier-4 Writer-Adaptive Bulk Cache (Books & Personal Notebooks)

Status: in progress · Tests: `backend/tests/test_tier4_writer_cache.py`

## Why
Existing Tier 1 (exact SHA-256) and Tier 2 (static boilerplate pHash/SSIM) caches miss handwritten lines that vary pixel-for-pixel across pages of a multi-page book or personal notebook by the same writer.

## What

### SC-013-01 Strict writer/book scoping & privacy defaults (`cache.py`, `config.py`, `api.py`)
- Ephemeral per-batch mode (default): in-memory `WriterProfile` scoped to `batch_id`, zero SQLite writes, zero cross-job leakage.
- Named persistent mode (opt-in): activated only when caller supplies `writer_id` matching `^[A-Za-z0-9_-]{1,64}$`. Stored in SQLite WAL tables `tier4_writer_profiles` and `tier4_word_prototypes` inside `ocr_cache.db`.
- Saving merges what was learned since the last load or save into the stored profile inside one transaction, so a run and a review of the same writer keep each other's changes.
- A profile deleted while a run holds it stays deleted: the run goes on in memory only. An evicted one is written again in full. If the profile cannot be loaded, the run goes on without it.
- Profiles expire `OCR_CACHE_TTL_DAYS` after their last use (load or save), and their prototypes expire with them.
- Respects `OCR_CACHE_ENABLED=false` and `_contains_secret()`.
- Update all four hardcoded `("tier1_entries", "tier2_regions", "tier3_entries")` spots in `cache.py` (`_prune_expired_locked`, `_total_size_locked`, LRU eviction query, `clear()`) plus `size_bytes` accounting.
- Management endpoints: `GET /api/cache/writers`, `DELETE /api/cache/writers/{writer_id}`, and `DELETE /api/cache` clears all tiers including Tier 4.
- Wire shared batch-scoped `WriterProfile` across `api.py:create_batch` / `_process_batch_file`.
- Prototypes store `embedding_space_id` (`"classical-hog-proj-v1"` in Phase 1, `"htr-v4-emb64:<sha8>"` in Phase 2); mismatched spaces are never compared.

### SC-013-02 Dynamic `WriterLexicon`, bigrams & confusion memory (`cache.py`, `ctc.py`, `rover.py`, `coherence.py`)
- Verified non-numeric words (`conf >= 0.92`, zero disagreement, `count >= 2`, OR human ReviewTab edit immediately), verified bigrams (`count >= 2`), and confusion pairs (`count >= 2`).
- Exclude `_DATE_RE` / `_REF_CODE_RE` / `is_protected_numeric_token()` tokens from CTC beam bonuses and prototype rescue.
- Wired into CTC prefix beam search (bounded soft bonus `writer_bonus`), ROVER voting (a writer word gets the same bonus as a dictionary word, in `all` and `cascade` mode alike), and `coherence.rescore_lines()`.
- `api.py:review_run()` reads `writer_id` from `run["options"]`; updates text stats immediately and updates visual prototypes only when saved page image and clean word box exist. A failure here is logged and never fails the saved review.

### SC-013-03 Bounded frequent-word prototype cache (`cache.py`)
- Max `1,000` prototypes per `writer_id` (LRU + frequency retention, human-verified pinned longest).
- Stores `word_text`, `embedding_space_id`, L2-normalized `float32` `centroid` BLOB, `running_var`, `aspect_ratio`, `sample_count`, `human_verified`, `size_bytes`, `last_accessed_at`.
- Phase 1 classical descriptor: aspect-preserving grayscale crop → L2-normalized horizontal/vertical ink projections + coarse HOG (`"classical-hog-proj-v1"`).
- Vectorized NumPy cosine lookup (`< 0.2 ms` for 1,000 prototypes).
- Insertion gate: `conf >= 0.92`, clean box; drift guard rejects centroid update if incoming cosine `< 0.70`.

### SC-013-04 Strict anti-poisoning safety gate (`cache.py`, `pipeline.py`, `rover.py`)
- Never blindly replace full-line HTR or overwrite high-confidence readings.
- Phase 1 classical descriptors require `len(word) >= 4` and crop width `>= 20 px`.
- Prototype hit (`cosine >= threshold`, aspect diff `<= 12%`, matching `embedding_space_id`) may only: (1) rescue/rerank a flagged/low-conf word when candidate is in CTC top-K beams or Levenshtein `<= 2` of an OCR vote, or (2) confirm HTR agreement for cascade acceleration.
- Never rescue protected numeric/date/currency/ref-code tokens. Track `tier4_proto_rejects`.

### SC-013-05 Writer-adaptive cascade calibration (`cache.py`, `pipeline.py`)
- Warm-up pages `1..3`: run full ensemble to seed profile and measure rolling HTR-vs-Paddle agreement.
- Steady-state pages `4..N`: tighten cascade thresholds when rolling agreement `>= 95%` over `>= 20` evaluated lines; revert to full ensemble if rolling agreement drops `< 85%` OR immediately on a single-page drop `< 80%`, with a 2-page cooldown before re-tightening.

### SC-013-06 Tier-4 observability (`cache.py`, `profiling.py`)
- Extend `CacheStats`, `GET /api/cache/stats`, `PageResult.cache_stats`, and `client/src/api/types.ts` with `tier4_lexicon_boosts`, `tier4_proto_hits`, `tier4_proto_rejects`, `tier4_cascade_skips`, `tier4_saved_ms`, `writer_profile_words`.
