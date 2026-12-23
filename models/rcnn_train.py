"""DEPRECATED: legacy VGG+BiLSTM training script.

Use `models/train_htr.py` (Hybrid Residual-CNN + SE + Pre-Norm Transformer-CTC,
95-char full ASCII vocabulary, writer-disjoint split, AMP, EMA, ONNX opset 17 + INT8).
This wrapper stays in place for backwards compatibility and delegates to `train_htr.main()`.
"""
from __future__ import annotations

import sys
import warnings

try:
    from . import train_htr
except ImportError:
    import train_htr  # type: ignore[no-redef]


def main() -> int:
    warnings.warn(
        "models/rcnn_train.py is deprecated; please run models/train_htr.py instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print(
        "[DEPRECATED] rcnn_train.py delegates to train_htr.py (Hybrid CNN + Transformer-CTC).",
        file=sys.stderr,
    )
    return train_htr.main()


if __name__ == "__main__":
    raise SystemExit(main())
