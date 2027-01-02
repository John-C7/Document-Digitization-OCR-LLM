# Spec 026: MWER fine-tuning of the CTC line reader

Fine-tune a trained line model towards the scored metric: take an N-best list of readings of each line, and
lower the expected error over it. `models/rl_ctc.py` holds the losses and the per-run state;
`models/train_htr.py` runs them with `--post-train`. Blank is class 0 and class `i` is `chars[i - 1]`, as in `models/train_htr.py`. No accuracy
gain is claimed: that needs a trained checkpoint, data and a GPU, against a CTC-only control of equal steps.

### SC-026-01 The N-best list is ranked label sequences
`nbest(log_probs, length, k, beam)` runs CTC prefix beam search over the first `length` frames of one line
and returns at most `k` different label tuples, most probable first. With a beam that holds every prefix it
equals the ranking by full enumeration. It never returns a sequence that needs more than `length` frames.

### SC-026-02 The MWER gradient is the gradient of the expected risk
`sequence_log_probs(log_probs, lengths, candidates)` gives each candidate's exact log probability (through
the CTC loss) as a `(B, K)` tensor. `mwer_loss` is `sum(p * (risk - mean_risk))` over a softmax of those
scores, averaged over the batch. When the candidates are every possible string, its gradient with respect to
the logits equals the gradient of the expected risk computed by full enumeration of frame paths.

### SC-026-03 Duplicate and infeasible candidates are removed
A candidate listed twice counts once. One that needs more frames than the line has (labels plus adjacent
repeats) gets `-inf` from `sequence_log_probs`, takes no part in the softmax and gives no `nan`.

### SC-026-04 Equal risks give no gradient
A line whose candidates all have the same risk, or that has fewer than two candidates, adds zero loss and
zero gradient.

### SC-026-05 The expected risk falls on a toy problem
Gradient steps on `mwer_loss` with a fixed candidate list lower the expected risk.

### SC-026-06 The risk is the character error rate
`risk(hyp, ref, wer_weight)` is the edit distance over the reference length, plus `wer_weight` times the word
error rate (zero by default). There is no separate case or punctuation term.

### SC-026-07 The share of lines with differing risks is logged, and can stop a run
Every step reports how many lines had candidates with different risks, and logs it. `PostTrainer` keeps the
running share; `should_stop(min_share, after_lines)` is true once `after_lines` lines have been seen and the
share is below `min_share`. The threshold is the caller's: no default is claimed to be right.

### SC-026-08 The loss keeps CTC and stays near the frozen start model
The loss is MWER plus `ctc_coef` times the CTC loss of the reference plus `kl_coef` times `KL(start || current)`,
averaged over valid frames only: padding frames change nothing.

### SC-026-09 Dropout, DropPath and SpecAugment are off
`PostTrainer.prepare(model)` leaves the model in training mode but switches off dropout (including the
attention's own), stochastic depth and SpecAugment, so two forward passes of one batch agree and the start
model and the model being trained agree before the first step.

### SC-026-10 A resumed run continues the same run
`PostTrainer.state_dict()` holds the frozen start weights, the settings, the step count and the risk counts.
A run saved and loaded half-way ends with the same weights as one that was not interrupted, for both modes.
Loading state saved with other settings is refused.

### SC-026-11 SCST samples paths at temperature 1
`scst_loss` samples frame paths from the model's own probabilities, collapses them, scores each string by its
exact probability and uses the greedy reading's risk as the baseline. Averaged over many samples its gradient
approaches the gradient of the expected risk.

## Trainer hook

`models/train_htr.py --post-train mwer|scst` replaces the training loss with the one above. It is off by
default, and a run without it is unchanged.

### SC-026-12 The flags are checked
`--ctc-coef` (default 0.2), `--kl-coef` (0.05), `--nbest` (8, at least 2), `--min-differing-share` and
`--min-differing-after` need `--post-train`. `--post-train` needs `--init-weights` or `--resume` naming an
existing file, a line model, and no `--teacher-checkpoint` or `--export-only`.

### SC-026-13 Post-training starts from the given weights
The frozen start model is the one given by `--init-weights`. Every epoch runs with dropout, DropPath and
SpecAugment off, and the batch loss is `PostTrainer.loss`. Its CTC term covers the main output only, so
`--interctc-weight` does not apply. The checkpoint holds the run's state under `post_train`.

### SC-026-14 A resumed trainer run continues the same run
`--resume` of a post-training checkpoint ends with the same weights as the uninterrupted run, and does not
need `--init-weights`.

### SC-026-15 A mismatched resume is refused
Refused: `--post-train` with a checkpoint that has no `post_train` state, that state without `--post-train`,
and other settings (mode, coefficients, N-best size) than the saved ones.

### SC-026-16 The differing share is printed, and can stop the run
Each epoch prints the share of lines whose readings had different risks and records it in `history.json`.
With `--min-differing-share S --min-differing-after N` the run stops with a non-zero exit code as soon as `N`
lines have been seen and the share so far is below `S`; the unfinished epoch is not saved. Both flags go
together, and neither has a default.

### SC-026-17 A dry run uses the post-training loss
`--dry-run` with `--post-train` checks one `PostTrainer.loss` step and writes nothing.

### SC-026-18 The references are the labels CTC learns
Characters outside the model's set are dropped from the post-training references, as the CTC labels drop them.

### SC-026-19 The start weights are the initial best
Before the first epoch of a run that is not resumed, the start weights are scored on validation, the score is
printed, and they are saved as the best checkpoint. An epoch replaces it only with a lower CER. Without
validation lines the run stops.

### SC-026-20 The start file is not overwritten
A run whose output folder would write over the `--init-weights` file is refused.

### SC-026-21 Start weights of another variant are refused
`--init-weights` of another Spec 025 variant than the command line builds is refused. Without `--post-train`
loading is as before.
