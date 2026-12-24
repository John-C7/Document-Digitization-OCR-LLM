# 014 — HTR v4 foundations: honest measurement, a language model, and v4 code

Status: in progress · Code: `models/`, `HTRPipeline/htr_pipeline/reader/`, `backend/docdigitize/`, `eval/` ·
Tests: `backend/tests/test_spec_014_*.py`

## Why
v3 reads IAM test lines at 4.84% CER but 16.37% WER. Before spending GPU time on a v4, three things had
to be fixed: the trainer could overwrite its best checkpoint after a resume, settings were tuned on test
lines, and training, runtime and evaluation joined punctuation with different rules.

## Part 1: foundations

### SC-014-01 Checkpoints keep their own best score, patience and temperature (`models/train_htr.py`)
- `last_*.pt` is written after the best score is updated, so a run resumed after an improving epoch keeps
  the best checkpoint when the next epoch is worse. `bad_epochs` is saved and restored.
- A temperature fitted after training is written into the best checkpoint; `--export-only` uses it.
- Checkpoints from before this change still load.

### SC-014-02 The leakage check does not claim what it cannot see (`models/htr_datasets.py`)
Records whose writer ID was made up from the row number carry `writer_id_known: False`.
`verify_zero_leakage` then reports `writer_check: "unverifiable"` and `ok: None`, not a pass. A real
overlap of writers or images still raises.

### SC-014-03 One detokenizer (`backend/docdigitize/detok.py`)
Training labels, engine output and evaluation references all go through `detok.detokenize`. It only
removes spaces, is idempotent, and leaves `&`, `+`, `=`, dashes, decimals, times and addresses alone.

### SC-014-04 Validation split and two text views (`eval/splits.py`, `eval/score_reader.py`)
- IAM validation is split by a fixed seed into A (checkpoints, temperature) and B (every other setting),
  488 lines each, in blocks of 8 neighbouring rows. Only row numbers are committed.
- Code that chooses settings calls `require_tuning_items`, which refuses anything not marked as tuning data.
- `score_reader.py` reports IAM's spaced text and joined punctuation separately.
- Hard-ASCII has a separate validation set with another seed.
