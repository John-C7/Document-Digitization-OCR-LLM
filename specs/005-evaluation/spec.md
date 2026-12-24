# 005 — Reproducible evaluation

Status: built · Code: `eval/fetch_iam_lines.py`, `eval/run_eval.py`, `eval/make_teaser.py` · Tests: `test_metrics.py`

## Why
The README's benchmark table (CER 5.1% after the LLM, and so on) and the hero's "CER 5% | WER 8%"
could not be reproduced from the repository: there was no evaluation script, no fixed data
split, and the v2 code produced nothing like those numbers (`eval/v2_baseline.json`). A research
project's numbers must come from a command anyone can run.

### SC-005-01 Fixed IAM subset, never committed
`make iam` fetches every 29th line of the IAM test split (Teklia/IAM-line on Hugging Face, 100
lines) into `eval/data/` (gitignored). IAM's terms allow research use but forbid redistribution.
Transcriptions are de-tokenised the way they were written ("affairs. The", "don't"). The download
backs off on HTTP 429 and resumes.

### SC-005-02 OCR once, score many times
Each item's per-line hypotheses for every engine are cached in `eval/cache/`. `--fresh` re-runs OCR.

### SC-005-03 Metrics
CER and WER are pooled over the set (total edits divided by total reference length). Both are
reported raw and normalised (case-folded, punctuation removed). Curly quotes and dashes are
unified, and line breaks count as spaces.

### SC-005-04 Systems and ablations
The evaluation scores:
- each engine alone;
- ROVER with the default weights, with equal weights and without the lexicon bonus;
- ROVER without each engine in turn;
- everything with preprocessing off.

### SC-005-05 No tuning on the test lines
Weights and the lexicon bonus are searched on IAM validation half B (`make iam-val`, SC-014-04) and
reported on the test subset, next to PP-OCRv6 alone. Without validation lines the search is skipped.

### SC-005-06 Calibration
The evaluation reports:
- accuracy per 0.1 confidence bin;
- ECE;
- the error rate of flagged and of unflagged words;
- the share of all word errors that fall inside flagged words.

### SC-005-07 Outputs
`eval/results.json`, `eval/RESULTS.md` and `client/src/data/results.json` (the project page).
`make teaser` writes `client/src/data/teaser.json` from a real run.

### SC-005-08 Quality floor (with the models)
`pytest -m models` fails if full-page CER on `sample_2` goes above 8% (normalised above 6%).

## [HAND] for the write-up
- Run `make eval-fresh` on your own machine and quote those numbers, with the date and machine.
- Optionally grow the subset (`--n 300`), and report a 95% bootstrap confidence interval if you
  compare small differences. On 50 lines, a CER difference of 0.5 points is within noise.
- Optionally add 10–20 of your own handwritten pages to `data/` with ground truth. The current
  samples are the upstream HTRPipeline demos.
