"""Where the ONNX weights live.

The weights are not in git (they are 80 MB). `make models` downloads them into <repo>/models/.
Search order: $HTR_MODELS_DIR, <repo>/models/, then this package's models/ folder (the upstream layout).
"""
import os
from pathlib import Path

_PACKAGE_MODELS = Path(__file__).resolve().parent / "models"
_REPO_MODELS = Path(__file__).resolve().parents[2] / "models"


def model_path(name: str) -> Path:
    candidates = [Path(os.environ["HTR_MODELS_DIR"]) / name] if os.environ.get("HTR_MODELS_DIR") else []
    candidates += [_REPO_MODELS / name, _PACKAGE_MODELS / name]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"{name} not found (looked in {', '.join(str(c.parent) for c in candidates)}). "
                            "Run `make models` to download the CRNN weights.")


def providers() -> list[str]:
    """CUDA when present, else CPU. (CoreML is skipped: it is slower than CPU for this small CRNN.)"""
    import onnxruntime as ort
    available = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
