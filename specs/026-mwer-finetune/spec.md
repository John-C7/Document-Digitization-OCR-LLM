# Spec 026: MWER fine-tuning of the CTC line reader

Fine-tune a trained line model towards the scored metric: take an N-best list of readings of each line, and
lower the expected error over it. `models/rl_ctc.py` holds the losses and the per-run state; it has no
trainer of its own. Blank is class 0 and class `i` is `chars[i - 1]`, as in `models/train_htr.py`. No accuracy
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

## Trainer hook (not in this spec)

`models/train_htr.py` is not changed here. The hook will need:
- flags `--post-train mwer|scst`, `--ctc-coef 0.2`, `--kl-coef 0.05`, `--nbest 8`, refused without
  `--init-weights` or `--resume`, and for models that are not line models;
- a `PostTrainer` built after the start weights are loaded, and `prepare(model)` after every `model.train()`;
- `PostTrainer.loss(model, images, input_lengths, key_padding_mask, texts)` in place of `_ctc_batch_loss`;
  its CTC term covers the main output only, so the auxiliary outputs of `--interctc-weight` are not in it;
- `state_dict()` saved in the checkpoint under one key and loaded on `--resume`;
- the differing share printed per epoch and a stop flag using `should_stop`.
