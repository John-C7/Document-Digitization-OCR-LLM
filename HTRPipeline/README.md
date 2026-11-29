# htr_pipeline (vendored)

The word detector and CRNN-CTC reader used as the "Custom CRNN-CTC" engine. Adapted from
[githubharald/HTRPipeline](https://github.com/githubharald/HTRPipeline) by Harald Scheidl.

Changes here: weights are loaded from `models/` (or `$HTR_MODELS_DIR`) via `model_files.py` instead
of `pkg_resources` (removed in setuptools 81), ONNX providers are chosen explicitly, and the package
has a `pyproject.toml` so `uv` can install it as a path dependency.

Weights: `make models` downloads the upstream zip and checks SHA-256 (see `scripts/download_models.py`).

Licence note: the upstream repository has no licence file. Check with its author before
redistributing this folder or the weights.
