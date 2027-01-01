# Spec 021: Synthetic bundles from HTR-Data-Pipeline

Training data made outside this repo arrives as a versioned, immutable bundle: `manifest.json`,
`samples.jsonl` and `images/*.png` (schema 2.0.0, written by `John-C7/HTR-Data-Pipeline`). This spec covers
reading a bundle and checking, without training, that the trainer accepts it.

### SC-021-01 A valid bundle loads as training records
`load_synth_bundle(folder)` returns one record per line of `samples.jsonl`: `id`, grayscale `image`, `text`
exactly as stored (not detokenised), `writer_id`, `writer_id_known`, `dataset="bundle"`, `width`, `height`,
`generator`, `is_hard_example`.

### SC-021-02 A bundle that does not match its own description is refused
`ValueError` for: another schema version, charset or height; a sample count that differs from the manifest; no
samples; a repeated id; an image path that leaves the bundle; a missing image; pixels whose size or SHA-256
differ from the record; text outside printable ASCII or too long for the image's CTC steps.

### SC-021-03 `--synth-bundle` adds bundle lines to training only
`train_htr.py --synth-bundle DIR` (repeatable) appends the bundle's lines to the training split, after
`--max-samples`. Validation and test splits never receive them. With `--dataset-shares`, they are the
`bundle` share. Two bundles with a sample id in common are refused.

### SC-021-04 `--dry-run` checks the data path and changes nothing
`train_htr.py --dry-run` loads the data, passes every bundle line through the training dataset, and runs one
forward and backward pass on one batch. It is stricter than training: a loss that is not finite fails it rather than being zeroed. It takes no optimizer step, writes no file and does not export, and starts no
loader workers. It
fails if a bundle line would be dropped as CTC-infeasible or the loss is not finite. With `--synth-bundle`
and no `--datasets`, it downloads nothing, and `--arch masked_conformer_ctc` does not demand dataset shares.
