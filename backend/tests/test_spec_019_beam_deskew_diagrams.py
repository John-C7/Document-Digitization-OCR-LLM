"""Tests for Spec 019: fast pruned CTC beam search, wide-angle deskew, and architecture/model diagrams."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from docdigitize.imaging import estimate_skew, rotate
from htr_pipeline.reader.ctc import (
    ctc_prefix_beam_search_raw_top_k,
    ctc_prefix_beam_search_top_k,
    rescore_beams_near_tie_lexicon,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_probs_with_blank_runs(chars: list[str], script: list[tuple[int, dict[str, float]]]) -> np.ndarray:
    """Build (T, 1, C) probability tensor with explicit blank runs and sparse character peaks."""
    c_idx = {c: i + 1 for i, c in enumerate(chars)}
    num_classes = len(chars) + 1
    rows: list[np.ndarray] = []
    for count, dist in script:
        vec = np.zeros(num_classes, dtype=np.float32)
        used = 0.0
        for ch, p in dist.items():
            vec[c_idx[ch]] = p
            used += p
        vec[0] = max(0.0, 1.0 - used)
        vec /= max(1e-8, float(vec.sum()))
        for _ in range(count):
            rows.append(vec.copy())
    return np.stack(rows, axis=0)[:, None, :]


def _make_tilted_page(angle: float) -> np.ndarray:
    img = np.full((700, 1000, 3), 250, np.uint8)
    for i, y in enumerate(range(120, 600, 58)):
        cv2.putText(
            img,
            f"wide angle handwriting line {i} check",
            (130, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
    # Expand canvas slightly when rotating wide angles so lines are not clipped off-page.
    if abs(angle) >= 12.0:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 0.82)
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(250, 250, 250))
    return rotate(img, angle) if angle else img


def test_SC_019_01_fast_beam_matches_unpruned_and_collapses_blank_runs():
    chars = list("abcehilot ")
    # Long leading/middle/trailing blank runs (p_blank >= 0.995) plus an ambiguous near-tie (c vs o).
    probs = _make_probs_with_blank_runs(
        chars,
        [
            (12, {}),
            (1, {"c": 0.94, "e": 0.04}),
            (1, {}),
            (1, {"a": 0.51, "o": 0.45}),
            (1, {}),
            (1, {"t": 0.96, "l": 0.02}),
            (15, {}),
            (1, {" ": 0.98}),
            (1, {"h": 0.92, "b": 0.05}),
            (1, {}),
            (1, {"i": 0.97}),
            (10, {}),
        ],
    )

    unpruned = ctc_prefix_beam_search_raw_top_k(
        probs,
        chars,
        beam_width=12,
        top_k=10,
        char_rel_prune=None,
        beam_rel_prune=None,
    )[0]
    fast = ctc_prefix_beam_search_raw_top_k(probs, chars, beam_width=12, top_k=10)[0]

    assert fast[0][0] == unpruned[0][0] == "cat hi"
    assert abs(fast[0][1] - unpruned[0][1]) < 1e-4
    # Confirm raw_lp ordering is non-increasing.
    raw_lps = [item[1] for item in fast]
    assert raw_lps == sorted(raw_lps, reverse=True)

    # Also verify logits input path and ctc_prefix_beam_search_top_k parity.
    logits = np.log(np.clip(probs, 1e-7, 1.0))
    from_logits = ctc_prefix_beam_search_top_k(logits, chars, beam_width=12, top_k=5)[0]
    assert from_logits[0][0] == "cat hi"

    # Confirm near-tie lexicon rescoring still works directly on fast beam output.
    rescored = rescore_beams_near_tie_lexicon(fast, frozenset({"cot", "hi"}), margin=4.0, oov_penalty=5.0)
    assert rescored[0][0] == "cot hi"


@pytest.mark.parametrize("angle", [-24.0, -16.0, 0.0, 15.0, 23.0])
def test_SC_019_02_wide_angle_deskew_recovers_tilted_pages_and_guards_upright(angle: float):
    page = _make_tilted_page(angle)
    found = estimate_skew(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY))
    if angle == 0.0:
        assert found == 0.0
    else:
        assert abs(found + angle) <= 0.8


def test_SC_019_02_wide_angle_deskew_rejects_strip_and_unstructured_noise():
    strip = np.full((120, 900), 250, np.uint8)
    cv2.putText(strip, "single upright strip 123", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 20, 3, cv2.LINE_AA)
    assert estimate_skew(strip) == 0.0

    rng = np.random.default_rng(19)
    dots = np.full((480, 640), 250, np.uint8)
    for _ in range(120):
        cv2.circle(dots, (int(rng.integers(30, 610)), int(rng.integers(30, 450))), 4, 25, -1)
    assert estimate_skew(dots) == 0.0


def test_SC_019_03_architecture_and_model_diagrams_present_and_valid():
    arch_path = REPO_ROOT / "docs" / "architecture.md"
    models_path = REPO_ROOT / "docs" / "models.md"
    readme_path = REPO_ROOT / "README.md"
    method_path = REPO_ROOT / "client" / "src" / "components" / "project" / "Method.tsx"

    assert arch_path.is_file()
    assert models_path.is_file()

    arch_text = arch_path.read_text(encoding="utf-8")
    models_text = models_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")
    method_text = method_path.read_text(encoding="utf-8")

    # Every doc must contain at least one fenced Mermaid block using supported diagram types.
    mermaid_re = re.compile(r"```mermaid\s+(flowchart|sequenceDiagram)\b", re.MULTILINE)
    assert len(mermaid_re.findall(arch_text)) >= 4
    assert len(mermaid_re.findall(models_text)) >= 3
    assert len(mermaid_re.findall(readme_text)) >= 1

    # Key implemented modules and architectural invariants must be documented accurately.
    for token in ("parallel_pages.py", "pipeline.py", "cache.py", "router.py", "review.py", "PP-OCRv6_small_det"):
        assert token in arch_text, f"missing {token} in docs/architecture.md"
    for token in ("MaskedConformerHTR", "MaskedGroupNorm2d", "PP-OCRv6_small_det", "router.py", "15.9 MB"):
        assert token in models_text, f"missing {token} in docs/models.md"

    # Project page Method component must expose both Figure 2 (pipeline) and Figure 3 (models).
    assert "Figure 2." in method_text
    assert "Figure 3." in method_text
    assert "MaskedConformerHTR" in method_text
    assert "PP-OCRv6_small_det" in method_text
