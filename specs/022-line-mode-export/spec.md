# Spec 022: Line-mode export

The v4 reader normalises its image stem over valid columns only, so that batch padding cannot change a line.
A line read alone has no padding, so the same numbers come out of ONNX Runtime's native GroupNorm. This spec
covers exporting a v4 model for reading one line at a time, with the same weights and no retraining. The
default export is unchanged until the text of real lines has been compared with a trained checkpoint.

### SC-022-01 The line-mode model gives the masked model's output
`to_line_mode(model)` returns a copy with each `MaskedGroupNorm2d` replaced by an `nn.GroupNorm` with the same
groups, eps, weights and biases, and no padding mask in its attention. For a single line without padding its FP32 output is within 1e-5 of the
source model's at several widths, with norm weights and biases that are not 1 and 0.

### SC-022-02 The source model is unchanged
`to_line_mode` does not change the source model's modules, weights or training mode, and the copy shares no
parameter with it.

### SC-022-03 A single-line reader takes one line at a time
`--export-line-mode` (v4 only) writes `"input_mode": "single_line"` to `reader.json` and into both ONNX files,
FP32 and INT8. `run_model` refuses a batch of more than one line, or a mask with padding, for such a file. The
app's engine reads such a model one line per batch.

### SC-022-04 Old readers behave as before
A v4 export without the flag says `"input_mode": "masked_batch"` and takes padded batches. A reader without
`input_mode` (older exports, v3) is read as before, including batches of equal-width lines.
