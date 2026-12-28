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

## Part 2: a word language model for the line reader

Off unless a model file is configured (`CRNN_KENLM_PATH`, or `kenlm_path` in `reader.json`). The reader and
the builder are plain Python and numpy: `pyctcdecode` and `kenlm` are not needed, and an ARPA text file
(also gzipped) from any tool can be used.

### SC-014-05 Beams keep acoustic and fused scores apart (`htr_pipeline/reader/lm.py`)
The fused score only decides the order. `alternatives`, `beam_margin` and its scale stay acoustic, so the
cascade margin check runs with a language model too. When the model overrules the network, the margin is 0
and the line goes to the full ensemble.

### SC-014-06 Confidence belongs to the text that was chosen
With a language model, line confidence is the acoustic score of the chosen text and word confidences and
boxes come from aligning that text to the network output. A line the model changed never has an empty
confidence, and the changed word is not reported with the confidence of the word it replaced.

### SC-014-07 A missing model is reported, not hidden (`engines/crnn.py`)
If the file is missing or is not a complete ARPA file, the reader gives exactly the plain beam result, says
`active: false` with the reason, and caches the reading as one made without a language model.

### SC-014-08 Punctuation is split for scoring only (`models/build_lm.py`)
The builder and the decoder split words the same way (`word,` is scored as `word` `,`, and both `don't` and IAM's
`don ' t` as `don` `'` `t`). The word bonus beta is not given for punctuation, which would reward stray marks. The text that is
returned is the text of the beam. Sentences that share eight words in a row with a held-out transcript are
left out of the training text, and every context of a pruned model still sums to one.

### SC-014-09 Numbers, codes and addresses are not punished for being unknown
They are scored as the classes `<num>` and `<code>`, so the model has no preference between `1950` and
`1958`. A model without these classes gets a fixed cost, not its unknown-word cost.

### Gate 1 (`eval/tune_lm.py`)
Weights are swept on validation half B and the Hard-ASCII validation set only. Fusion is worth turning on
only if the 95% interval of the WER change on half B is entirely below zero, CER does not rise there, and
Hard-ASCII CER rises by at most 0.05 points. Otherwise it stays off and the result goes in `docs/findings.md`.

## Part 3: v4 model and training code

`models/htr_v4.py` holds the model and the sampler, `models/train_htr.py --arch masked_conformer_ctc` trains it.
GPU training needs review first (Gate 2) and, since runs B to D collapsed, a passed learning gate (SC-014-19).

### SC-014-10 Padding does not change a line (`models/htr_v4.py`)
Every normalisation sees one position or valid positions only, squeeze-excite averages valid pixels, and the mask
is applied before every convolution. The ResNet stem uses GroupNorm over valid pixels, as v3 does over all pixels. A line read alone and in a padded batch differs by less than 1e-4, in PyTorch and in
ONNX Runtime.

### SC-014-11 The mask is part of the model's contract
A model says that it takes a mask (`takes_padding_mask`); the trainer does not guess from layer names.
Training v4 without a mask is an error.

### SC-014-12 Self-conditioning is the same in training, evaluation and export
The intermediate predictions are always computed and fed back. Asking for the auxiliary outputs does not
change the main output.

### SC-014-13 v4 trains as a line model with its own files
Height 64, masked batches, `best_htr_v4.pt` and `last_htr_v4.pt`, labels joined by `join_label`, checkpoints
chosen on half A of IAM validation. The trainer never reads a test line for v4.

### SC-014-14 Dataset shares and epoch length are given, not implied
`--dataset-shares` and `--steps-per-epoch` fix how many lines of each dataset an epoch has. The same seed
gives the same order, also after a resume. A dataset without lines or without a share is an error. Synthetic
lines for v4 use random streams that the Hard-ASCII sets cannot share.

### SC-014-15 The app reads models with one and with two inputs
v1 to v3 have one input. v4 has `input` and `key_padding_mask`, and `spaced_punctuation: false` in its
metadata. `htr_pipeline.reader.run_model` handles both.

## Part 4: short ablations

`notebooks/ablate_htr_v4_l4_colab.ipynb` trains runs A to D on an L4 with a cap of 12 compute units; the logic is in
`eval/ablate_v4.py`. Runs A to D were trained on 2026-12-26; B, C and D collapsed (`docs/findings.md`). The notebook now
repeats B and C with the corrected stem, under a cap of 11 units (SC-014-20).

### SC-014-16 The runs differ only in the model (`models/train_htr.py`, `eval/ablate_v4.py`)
A is v3's architecture trained with `--v4-data`; B is v4 with `--no-self-condition`; C is v4; D is v4 with
`--stem convnext`. Lines, their order, their augmentation, the recipe and the number of steps are the same for
one seed, also after a resume. Every variant ignores padding except A.

### SC-014-17 Gate 3 is applied by code
On half B of IAM validation (half A already chose the checkpoints), in joined punctuation: B stays unless the 95% interval of its CER change is wholly
above zero. If B goes, so do C and D, which contain it. Otherwise C, then D, stay only with at least 0.10 pp less CER and at most 15% more CPU time than the best kept
so far. A gain within 0.05 pp of that limit asks for a second seed.

### SC-014-18 The notebook cannot plan beyond its budget
The steps per run follow from measured speed, the measured rate and the units already used, with 15% kept in
reserve. If fewer than 3,000 steps per run fit, planning is refused. One count of units covers setup,
smoke test, every seed, Gate 3 and idle time, also across sessions; it is never lower than the drop in Colab's
balance. The running command is killed and the GPU released when 0.5 unit is left, after a failed cell, and after
20 minutes without a running command. A second seed is refused if its forecast does not fit in what is left.
The repeat (SC-014-20) takes its steps from the first plan instead and has one seed.

### SC-014-19 v4 must learn as fast as v3 before GPU time is spent (`eval/learning_gate.py`)
v3, v4 and a control are trained on the same rendered lines on the CPU, for 400 steps and two seeds. The control is v4 with
the stem normalisation of version 4.0, which collapsed. v4 passes if, for every seed, its validation loss is at most 0.15 above v3's.
The gate counts only if the control fails it for every seed; otherwise it proves nothing and the script says so.
Fewer than 400 steps are refused: at 100 steps the control still looks like v3.

### SC-014-20 The repeat reuses run A and stops early
B and C train with the first plan's seed, epochs and steps per epoch, so that run A stays comparable; its exported model
is copied, not trained again. A run is stopped and the GPU released if validation CER is above 65% after epoch 3 (A had 51%).
C starts only if Gate 3 keeps B. Each run starts only if its forecast, Gate 3 and the reserve fit in what is left of 11 units (6 at first, which left no room for C).
There is one seed: if C is too close to call, it is not kept and the notebook says so. A run whose export was interrupted is not judged.

### SC-014-21 The INT8 export is faster than FP32 on a CPU (`models/train_htr.py`)
`--quantize` converts the matrix products only. Convolutions stay in floating point, because their integer versions are slower.

## Part 5: the main run

`notebooks/train_htr_v4_main_l4_colab.ipynb` trains the model Gate 3 kept, at full length; the logic is in `eval/main_v4.py`.

### SC-014-22 The main run has two stages and a cap (`eval/main_v4.py`)
Stage 1: 25 epochs of 2,000 steps on IAM, Bentham, RIMES and 60,000 rendered lines. Stage 2: 20 epochs of 1,000 steps on English
lines only, from stage 1's best checkpoint; without that checkpoint it does not start. An interrupted stage continues from its own last epoch.
A stage starts only if the forecast for everything still to do fits in what is left of 35 units.

### SC-014-23 v4 replaces v3 only if it is clearly better (`eval/main_v4.py`)
On half B of IAM validation, greedy, joined punctuation, all three must hold: the 95% interval of the CER change is wholly below zero,
CPU time per line rises by at most 25%, and Hard-ASCII validation CER rises by at most 0.5 pp. The interval resamples
blocks of 8 neighbouring rows. v3 chose its checkpoint on both halves, which favours v3 slightly, and trained on 2.9 million lines against v4's
2.2 million: a "no" does not show that v4 is worse at equal training. The test sets are read once, after this decision.

### SC-014-24 CPU inference uses `int8_model` by default when present (`htr_pipeline/reader`, `engines/crnn.py`)

When `reader.json` names an `"int8_model"` file (such as `"reader_int8.onnx"`) that exists beside `reader.json` (or in the model search path),
CPU-only execution (`providers == ("CPUExecutionProvider",)`) with `DOCDIGITIZE_READER_PRECISION` unset or `"auto"` loads that INT8 model instead of `reader.onnx`.
- Setting `DOCDIGITIZE_READER_PRECISION="fp32"` forces `reader.onnx`; setting `"int8"` prefers `int8_model` and falls back to `reader.onnx` if missing.
- GPU provider tuples always load `reader.onnx` in `"auto"` mode.
- Missing, invalid, or path-traversing `int8_model` entries fall back to `reader.onnx`.
- Invalid `DOCDIGITIZE_READER_PRECISION` values fall back to `"auto"`.
- `CRNNEngine` reports the actually loaded filename and its SHA-256 in `engine.model` and `vocab_summary()["model_file"]`.
