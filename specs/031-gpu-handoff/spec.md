# Spec 031: GPU handoff

One command that runs the next round of v4 experiments on a Colab GPU inside a compute-unit cap, so that a
person only has to start it. `eval/next_run.py` holds it; `notebooks/train_htr_next_l4_colab.ipynb` calls it.
It has only been exercised with fake commands and tiny random models: no arm has run on a GPU, and no result
is claimed.

    uv --directory backend run python ../eval/next_run.py run --base <v4.1.pt> --bundles <dir> \
        --fonts-dir <dir> --out <drive dir> --cu-per-hour <rate> --max-cu <cap> [--arms 1,2,3] [--dry-run]
    uv --directory backend run python ../eval/next_run.py final-score --model-dir <dir> --fonts-dir <dir>

Arms, in this order (`--arms`, default `1,2,3`: all six are not expected to fit one cap):

1. `v41`: the given checkpoint, exported normally and in line mode, and scored again.
2. `student`: the fast student (`--stem slim --mid-stride 2`) without distillation.
3. `student-kd`: the same student, distilled from the given checkpoint.
4. `control`: the best model so far plus CTC-only steps.
5. `mwer`: the best model so far plus MWER steps, as many as the control's.
6. Bundles: no bundle (the control), `font` (`<bundles>/font`) and `neural` (`<bundles>/neural`).

The best model is the one of arms 1 to 3 with the lowest character error rate on IAM validation B among those
scored; without scores it is the given checkpoint. It is chosen once and kept for later sessions.

### SC-031-01 A dry run prints every command and does nothing
`--dry-run` prints, in order, every command of the selected arms (fetching validation lines, smoke tests,
training, exports, scoring, profile and report) without a GPU. It runs nothing, writes nothing and does not
need the checkpoint, bundles or fonts to exist.

### SC-031-02 Every printed command is accepted by its script
Each command of `run` and `final-score` parses with the argument parser of the script it names.

### SC-031-03 Test lines are never scored by `run`
`run` fetches and scores only IAM validation and the Hard-ASCII validation set. Test sets appear only in the
separate `final-score` command, which `run` never calls. (The v4 trainer's dataset loader reads the IAM
mirror's test split and drops it unused, as in every v4 run.)

### SC-031-04 The run refuses to start above the cap
With the cap already used up, nothing runs. Otherwise a short smoke test of every selected training arm gives
its timing, and if the forecast of the selected arms does not fit in what is left of `--max-cu`, no arm is
trained; the message gives both numbers. Before each later arm the forecast is checked again, and an arm that
no longer fits is reported as not run. With `--balance`, the forecast must fit both the cap and that balance
less the units used since it was read.

### SC-031-05 A half-finished arm is resumed
A later session continues an interrupted training from its `last_htr_v4.pt`, skips smoke tests, exports and
scores that are finished, and keeps the units used. Different step counts, a different base checkpoint or
another rate of fine-tuning for the same `--out` are refused.

### SC-031-06 A failed arm is reported
A failing command marks its arm `failed` in `report.json`, with the end of the error. Other arms still run,
the exit code is not zero and the summary names the failed arm. A student ended by the runaway check (validation
CER too high after the third epoch) is marked `stopped early` instead, with the figure and a note that it may only
be slow to start; a later session does not train it again.

### SC-031-07 The GPU is released
The GPU is released exactly once: after the last arm, after a refusal, after an error, or as soon as the units
are used up, in which case nothing else is started.

### SC-031-08 Preflight refuses a run that cannot work
Before any training: a GPU must be there; the checkpoint must load into the model the commands build; the
fonts, and for arm 6 both bundles (with their image hashes), must be valid; at least 25 GB must be free for `--out` (the message says to empty the Drive bin);
and no bundle image may be an image of a validation line or of a frozen real set (compared by exact pixel hash
only).

### SC-031-09 The arms compare like with like
The two students differ only in distillation. The control and MWER arms start from the same weights with the
same data, steps and learning rate, and differ only in the loss (`--post-train`, which also turns dropout,
DropPath and SpecAugment off; the control turns off dropout and DropPath but keeps SpecAugment). The bundle
arms use the control's settings plus one bundle and its share.

### SC-031-10 The results are written down
Every model is scored in normal and line-mode export on IAM validation B and Hard-ASCII validation (greedy,
joined view). `comparison.json` gives each model's error rates and, on validation B, the interval of the
change against v4.1. The models are profiled and `pareto.md` is written.

### SC-031-11 The notebook starts this command
The notebook calls `next_run.main` with the Colab release function and names no test set. Its 30-minute fallback
timer runs until `next_run`'s budget is watching the GPU, and is cancelled then; the time since the first cell
started is counted in that budget.

### SC-031-12 The whole chain works on a tiny model
A tiny random model goes through CTC training, distillation, MWER post-training, a LoRA update and merge,
line-mode export and ONNX inference.
