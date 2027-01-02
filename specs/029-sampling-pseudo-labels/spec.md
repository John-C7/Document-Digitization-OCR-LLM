# Spec 029: hard-example sampling and text pseudo-labels

Two ways to change which lines the v4 reader trains on. Both are off by default. No accuracy gain is claimed:
that needs a trained checkpoint, data, a GPU and validation half B and hard-ASCII.

## Sampling weights

`ShareBatchSampler(..., weights=None)` takes one positive number per line. `--hard-weight W` gives the lines a
synthetic bundle marks `is_hard_example` the weight `W` and every other line 1. A cooldown stage is still made
by changing `--dataset-shares` on the resumed run; there is no second schedule.

### SC-029-01 No weights keep the order
With `weights=None`, or the same weight for all lines of a dataset, batches are exactly those of the sampler
without weights.

### SC-029-02 A weight changes draws inside a dataset only
A line of weight 2 is drawn about twice as often as a line of weight 1 of the same dataset. The number of
lines each dataset gives per epoch does not change. With positive weights every line is still used.

### SC-029-03 A resumed run continues the weighted order
Epoch `N` depends only on the data, weights, seed and `N`.

### SC-029-04 Bad weights are refused
A wrong number of weights, or one that is not finite and positive.

## Pseudo-labels

A manifest is a JSON file `{"name": "pseudo_labels", "lines": [...]}` beside its images. Each line has `id`,
`image` (a relative path inside the manifest's folder), `text`, `writer`, `page` and `agreement` (0 to 1, how far
the readers that wrote the label agreed; whoever writes the manifest defines it). This repository has no tool
that writes one.

### SC-029-05 The loader keeps lines with enough agreement
`load_pseudo_labels(manifest, min_agreement)` returns training records (dataset `pseudo`, grayscale pixels) of
the lines with `agreement >= min_agreement`. It refuses a manifest of another shape, a repeated id, an image
outside the folder or unreadable, a text that is empty or not printable ASCII, and a threshold or agreement
outside 0 to 1. A threshold no line reaches is refused.

### SC-029-06 Frozen-set lines are refused
A kept line with the pixels or ink of a line of a `real_notes_val` or `personal_test` manifest, or on one of
its pages, stops the load. The manifests in `eval/data/real/` are always checked; `--frozen-manifest` adds
others. With none to check, the trainer stops unless `--no-frozen-sets` says there are none, and that flag is
refused when one exists.

### SC-029-07 Pseudo-labels are only ever trained on
They join the training split only, after `--max-samples`. A pseudo-label whose pixels equal those of a held row
stops the run. Held rows are every validation and test row of the datasets in `--datasets`: those the run
uses, those `--max-samples` cuts off, and for v4 those it loads and discards (IAM validation half B, IAM test,
and the validation and test rows of the other datasets). The comparison is of exact grayscale pixels, so a
re-saved copy passes. Datasets not in `--datasets` are not loaded and so not checked: do not make pseudo-labels
from their held-out rows.

## Trainer

### SC-029-08 The flags are checked
`--hard-weight` (positive) needs `--dataset-shares`. `--pseudo-labels` (repeatable) needs `--datasets` and
`--min-agreement`, which has no default. `--min-agreement`, `--frozen-manifest` and `--no-frozen-sets` need
`--pseudo-labels`. With shares, pseudo-labels have the share name `pseudo`.

### SC-029-09 The settings are recorded and compared on resume
A run using either option saves `sampling` in its checkpoint (the hard weight, the manifests' SHA-256 and the
threshold). A resume with other settings prints a warning and continues, because a cooldown stage may change
them on purpose. A run without them saves no such key.

### SC-029-10 The hard weight needs hard examples
`--hard-weight` with no training line marked hard stops the run.
