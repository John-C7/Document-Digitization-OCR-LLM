# ADR-0002: ROVER with null votes, case-insensitive keys and a lexicon bonus

Status: accepted (v3)

**Decision.**
- Hypotheses are aligned with Needleman-Wunsch using Levenshtein similarity.
- Each engine votes `weight × (0.5 + 0.5·conf)` for its word, or `weight × 0.6` for "no word here".
- Votes are keyed case-insensitively, without edge punctuation. The spelling, case and punctuation
  come from the best case-aware engine.
- Dictionary words get ×1.5 when spellings disagree, but never against null.
- Weights and the bonus are searched on IAM dev lines.

**Why.** Without null votes, insertions survive. Without case-folding, the CRNN's capitals never agree with anyone.
Without the lexicon, ROVER is no better than PP-OCRv6 alone (IAM CER 9.3 vs 9.0); with it, CER is 8.3 and WER 29.6 vs 34.2.

**Rejected.**
- Equal weights (worse).
- Pivot gating (no gain).
- Dictionary re-spacing (WER worse).

All three are measured in `docs/findings.md`.
