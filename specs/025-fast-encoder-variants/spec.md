# Spec 025: Fast encoder variants

Options of the v4 reader that make it cheaper to run. Each needs training: none of them is the default, and
the default model, checkpoint and `reader.json` are as before. `--stem {resnet,convnext,slim}`,
`--stem-channels A,B,C,D` (resnet and slim; default `32,64,96,128`) and `--mid-stride {1,2}`.

- `slim` is the ResNet stem with ReLU and a batch norm whose statistics come from valid columns only. The norm
  is folded into the convolutions at export.
- `--mid-stride 2` runs every Conformer block except the first and the last at half rate (blocks 2-5 of 6),
  then repeats each step twice and adds the full-rate input of block 2. Intermediate CTC outputs are repeated
  to full rate. It adds no weights, so `--init-weights` can start it from a full-rate checkpoint.

A variant is kept only if it passes the learning gate (`eval/learning_gate.py`) and is at least 20% faster end
to end at 600, 1200 and 1800 px. The gate shows that it can learn, not that it matches v4.1.

### SC-025-01 The output length does not change
Every variant gives W/4 output steps for a line of width W, for odd and even W/4.

### SC-025-02 Padding does not change valid outputs
For every variant, a line in a padded batch gives the output it gives alone, whatever the padding holds. In
training the slim stem's batch statistics, and so its outputs and running statistics, do not depend on the
amount or content of the padding.

### SC-025-03 Folding the batch norm does not change the output
`fuse_for_export(model)` returns a copy without batch norms whose output is within 1e-5 of the source's, for
padded batches and in line mode. The source model is unchanged.

### SC-025-04 Old checkpoints load and the default is unchanged
A model with the default options has the weights it had before (same names, shapes and initial values for a
seed) and no variant. A checkpoint without a variant resumes and exports as before. A checkpoint whose variant
differs from the command line is refused on `--resume` and `--export-only`.

### SC-025-05 The variant is written to the checkpoint and `reader.json`
A non-default variant is stored as `variant` in the checkpoint and in `reader.json`, and its ONNX export
matches PyTorch at a width with an odd number of steps.

### SC-025-06 Settings that cannot be built are refused
The options are v4 options. `--stem-channels` needs four positive numbers and is not an option of `convnext`.
`--mid-stride 2` needs at least three blocks.

### SC-025-07 The learning gate covers every variant
The gate trains each variant next to v3, v4 and the control, and fails if any variant does clearly worse than v3 (the gate's margin), so a pass does not by itself show
that a variant learned well. A gate
run is done by hand and needs handwriting fonts.
