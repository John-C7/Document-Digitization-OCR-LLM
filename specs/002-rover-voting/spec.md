# 002 — ROVER voting that helps instead of hurts

Status: built · Tests: `backend/tests/test_rover.py`; measured by `eval/run_eval.py`

## Why
v2 had two flaws that made its ensemble worse than every single engine:
- **It ignored "no word here" votes.** Any word one engine inserted survived, which is how
  "haul wert hen tuk" got into the output.
- **It compared words by sets of characters** (Jaccard), so "on" and "no" matched.

Its confidence was also clamped to the 68–99% range and reported 86% for a single engine,
whatever the text.

## What (per detected line; `backend/docdigitize/rover.py`)

### SC-002-01 Alignment
Hypotheses are aligned progressively, strongest engine first, into slots using Needleman-Wunsch.
- Word similarity is the normalised Levenshtein similarity of case-folded words with their edge
  punctuation stripped.
- The gap penalty is -0.7.
- "dark;" and "DARK" share one voting key.

### SC-002-02 Null votes
In each slot, every engine adds `weight × (0.5 + 0.5 × conf)` to its word, or `weight × 0.6` to
"no word here". If "no word here" wins, the slot is dropped. A word that only one engine saw
therefore needs real weight to survive.

### SC-002-03 Case and punctuation
Votes are case-insensitive. The spelling is taken from the best case-aware engine that wrote the
winning word. If only the CRNN wrote it, the word copies the case pattern of the slot's best
case-aware token, or is lower case. Edge punctuation that the winner lacks is copied from that
token, which keeps the comma PP-OCRv6 saw when the CRNN's spelling wins.

### SC-002-04 Honest confidence
A word's confidence is the winning share of all vote mass in its slot, null votes included,
with no clamping. Words under 0.6 are `flagged`. eval/ reports calibration (ECE, accuracy per bin)
and what share of errors the flags catch. On the IAM subset, flagged words were wrong 45% of the
time and unflagged words 5%, and the flags held 85% of all word errors.

### SC-002-05 Weights
The defaults (`config.DEFAULT_WEIGHTS`) come from a grid search on the first 50 IAM lines and are
scored on the other 50: paddle 1.0, crnn 0.9, tesseract 0.7, easyocr 0.0. The studio can override
them per run, from 0 to 5.

### SC-002-06 Sentence case
A word backed only by the CRNN that follows ".", "!" or "?" is capitalised.

### SC-002-07 Lexicon assistance
When the engines disagree on a spelling, a candidate that is a dictionary word (`data/words_alpha.txt`)
or a contraction of one has its score multiplied by `LEXICON_BONUS` (1.5, searched with the weights).
The bonus never applies against "no word here".

## Results (eval/RESULTS.md, 2026-10-02)

| | IAM 100 lines CER / WER | held-out 50 CER | samples CER / WER |
|---|---|---|---|
| PP-OCRv6 alone | 9.0 / 34.2 | 11.0 | 4.6 / 24.0 |
| ROVER, no lexicon bonus | 9.3 / 34.2 | — | 5.2 / 24.0 |
| **ROVER (default)** | **8.3 / 29.6** | **10.3** | **4.2 / 20.2** |

Negative results kept on purpose (see `docs/findings.md`):
- Equal weights hurt.
- "Pivot keeps its word unless two engines agree" gating didn't help.
- Dictionary re-spacing of run-together words made WER worse.
