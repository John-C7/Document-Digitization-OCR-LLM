# Spec 027: A LoRA adapter for one writer

Adapt a trained v4 line model to one writer by training low-rank updates of its attention and feed-forward
layers (`models/lora.py`, `models/adapt_writer.py`). Everything else stays as it was. No gain is claimed: it
has to be measured on held-out personal lines.

    uv --directory backend run python ../models/adapt_writer.py --base <v4.pt> --writer-data <folder> \
        --replay <folder> --steps <n> --out <folder>

`--writer-data` and `--replay` are folders in the format of spec 024 (`lines.jsonl` with `id`, `image`,
`text`, `writer`, `page`). Use absolute paths. Personal data and adapters must never be committable: data and
output folders inside a git work tree are refused, except under this repository's gitignored `eval/data/`.

### SC-027-01 A new adapter changes nothing
`add_lora(model, rank, alpha, targets)` wraps every linear layer matching `attn.qkv`, `attn.proj`, `ffn1` or
`ffn2` in `LoRALinear` and returns their names. Right after, the output is exactly the base model's. No match,
or a second call on the same model, is an error.

### SC-027-02 Only the LoRA weights train
After optimizer steps every other parameter and buffer, the stem and the norms among them, is byte-identical.

### SC-027-03 Merging keeps the output
`merge_lora(model)` returns a copy with plain linear layers whose output matches the adapted model within
1e-5. The adapted model is not changed.

### SC-027-04 An adapter belongs to one base checkpoint
`save_adapter(model, path, base_sha256)` writes only the LoRA weights, their shape settings and the base
checkpoint's SHA-256. `load_adapter(model, path, base_sha256)` restores them, and refuses another hash.

### SC-027-05 `personal_test` lines are never trained on
A writer or replay line whose pixels or ink match a line of the `personal_test` manifest, or that is on one of
its pages, is refused before training. The default manifest is `eval/data/real/personal_test.json`; without a
manifest the run stops unless `--no-personal-test` says there is no such set. The flag is refused when a
manifest exists, and a default manifest is checked even when another is named. A manifest must be named
`personal_test` and list lines. `report.json` records whether the check ran.

### SC-027-06 Training mixes writer and replay lines, and validation lines are held out
Batches are drawn with a share of 80% writer lines and 20% replay lines. Before training, whole pages of both
sets are held out (`--val-fraction`, at least one page, and at least one left to train on). The writer data
must be of exactly one writer. A replay line that shares a page, an image or a near image with any writer line
is refused, and so is a training line that shares one with a held-out line of its own set.

### SC-027-07 The general model is kept if the writer does not gain
The adapter is saved only if the character error rate on the writer's held-out lines is strictly lower than
the base model's. `report.json` says which model was kept and gives the error rates before and after on the
writer lines and on the held-out replay lines (the forgetting check, reported and not gated). An output folder
that already holds an adapter is refused. The adapter and report are written before any export.

### SC-027-08 Private paths only
Writer data, replay data, an output folder or any file or folder written under it that git could see is
refused, by the same check as SC-024-08. The path as typed (made absolute), every link or junction target on the
way and the resolved path must all be outside every git work tree. The one exception is a form under this
repository's `eval/data/` with no repository nested in it. A typed path with `..` is refused.

One case cannot be detected: a plain folder that some repository elsewhere links to. `git add` in that
repository would stage what is in it, so do not link repositories to folders that hold personal data or adapters.

### SC-027-09 A merged reader can be exported locally
With `--export`, a kept adapter is merged and written as `reader.onnx` and `reader.json` under `<out>/export/`.
Use it by setting the existing `HTR_MODELS_DIR` to that folder; no new model-path setting is added.

### SC-027-10 Loading the base checkpoint runs no code
The base checkpoint is read with `weights_only=True`. One holding anything but tensors and plain values is
refused; the trainer's own checkpoints load.

### SC-027-11 An encoder variant is refused
A base checkpoint that records a Spec 025 variant is refused: writer adaptation reads only the default encoder.

## Limits
- The near-image hash can match two different lines that look alike, such as one short word written twice.
  Such a run is refused; remove one of the lines.
- Only v4 checkpoints. The number of attention heads is not stored in them (`--nhead`, default 8).
- Filling the Tier-4 writer cache (spec 013) is separate work, and there is no RL step (spec 026) here.
