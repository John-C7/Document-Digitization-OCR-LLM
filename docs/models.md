# Model Architectures & Benchmarks

This document details the neural network architectures, signal-processing stages, quantization precision maps, decoders, and verified evaluation numbers used by **docdigitize**.

See also: [docs/architecture.md](architecture.md) for the application flow, caching, and CPU concurrency diagrams.

---

## 1. HTR v4.1 — `MaskedConformerHTR` (`models/htr_v4.py`)

`MaskedConformerHTR` (`architecture: "masked_conformer_ctc"`, `version: "4.1"`) is a padding-invariant, line-level, mixed-case (blank + 95 printable ASCII symbols) handwriting reader trained with **self-conditioned CTC** (Nozaki & Komatsu, 2021). Unlike v3 (`GroupNorm` / global `SE` over padded batches), every normalization and attention step masks out padding columns using `key_padding_mask` so a line's output never depends on batch padding.

```mermaid
flowchart TD
    Img["Input Line Image\n(B, 1, 64, W) float32\nnormalized grayscale"] --> Stem
    Mask["key_padding_mask\n(B, W/4) bool\n(True = padding)"] --> Stem

    subgraph Stem["MaskedStem (ResNet variant, stride 4x horizontal)"]
        C1["Conv2d(1 -> 32, k=3, pad=1)\nMaskedGroupNorm2d(8g) + GELU\nMaxPool2d(2, 2) -> (B, 32, 32, W/2)"]
        B1["MaskedResBlock(32 -> 64, MaskedSE r=8)\nMaxPool2d(2, 2) -> (B, 64, 16, W/4)"]
        B2["MaskedResBlock(64 -> 96, MaskedSE r=8)\nMaxPool2d(2, 1) -> (B, 96, 8, W/4)"]
        B3["MaskedResBlock(96 -> 128, MaskedSE r=8)\nMaxPool2d(2, 1) -> (B, 128, 4, W/4)"]
        C1 --> B1 --> B2 --> B3
    end

    Stem --> Proj["Flatten height & project\n(B, W/4, 512) -> Linear(512 -> 320)\n+ LayerNorm + SpecAugment (train only)"]

    Proj --> L12["MaskedConformerBlocks 1-2\nd=320, 8 heads, RoPE, FFN=1280,\nDWConv k=15, Macaron 0.5*FFN, GLU"]

    L12 --> Aux1["Self-Conditioning Head 1 (Layer 2)\naux_logits_1 = Linear(320 -> 96)\nseq += Linear(96 -> 320)(Softmax(aux_logits_1)) * valid"]
    Aux1 --> L34["MaskedConformerBlocks 3-4\n(masked RoPE attention + masked DWConv)"]

    L34 --> Aux2["Self-Conditioning Head 2 (Layer 4)\naux_logits_2 = Linear(320 -> 96)\nseq += Linear(96 -> 320)(Softmax(aux_logits_2)) * valid"]
    Aux2 --> L56["MaskedConformerBlocks 5-6\n(stochastic depth ramp up to 0.15)"]

    L56 --> Head["Final CTC Head\nLinear(320 -> 96) -> Permute (T, B, 96)\nLoss: CTC + 0.2*(aux1 + aux2)"]
    Head --> Temp["ONNX Export Wrapper (MaskedConformerForONNX)\nSoftmax(logits / T=1.3866) -> (T, B, 96)"]
    Temp --> Dec["SC-019-01 Fast Pruned Beam-20\nBlank-run collapse + vectorized np.nonzero\n+ near-tie lexicon (margin=4.0, penalty=5.0)"]
```

### Why `MaskedGroupNorm2d` mattered (v4.0 → v4.1)
v4.0 used per-pixel `ChannelNorm` inside the ResNet stem, which erased relative stroke contrast between ink and paper across a line and stalled at **11.82% CER** in Ablation A. Replacing it with `MaskedGroupNorm2d` (computing mean and variance strictly over valid non-padded columns in FP32) restored learning immediately (**5.03% CER** in Ablation B).

### Hybrid Dynamic INT8 Precision Map (`reader_int8.onnx`)
- **Quantized to INT8 (dynamic):** `Linear` / `MatMul` layers across projections, attention Q/K/V/O, and Conformer FFNs (**15.9 MB** ONNX vs **60.4 MB** FP32).
- **Kept in FP32:** `Conv2d` / `DWConv1d`, `MaskedGroupNorm2d`, `LayerNorm`, `RoPE` sin/cos, `SiLU` / `GELU`, `MaskedSE`, `Softmax`, and the final classification head.
- **FP32 ONNX export fidelity:** `onnx_max_abs_diff = 1.36e-5` (temperature `1.386607`, `metrics_split: "iam_validation_a"`).
- **Why Static QDQ Conv-only was skipped:** On-device profiling (`SC-017-04`) showed convolutions account for `< 9%` ceiling improvement on `reader_int8.onnx`, below the `>= 20%` speedup gate.
- **Why OpenVINO CPU was dropped:** Isolated benchmark (`SC-018-04`, `openvino 2026.5.1`) ran **43% slower (FP32)** and **139% slower (INT8)** than ORT INT8 and failed batch-1 vs batch-8 parity on INT8.

### Fast Pruned Beam-20 + Near-Tie Lexicon (`HTRPipeline/htr_pipeline/reader/ctc.py`)
1. **Consecutive blank-run collapse:** Timesteps with `p_blank >= 0.995` (~64.6% of frames on `iam_val_a`) are summed in one vector operation per contiguous run instead of sorting/rebuilding the beam dict per frame.
2. **Vectorized relative pruning:** Active frames extract non-blank `(char, log_prob)` entries via `np.nonzero` above `row_max - char_rel_prune`; beams below `best_tot - beam_rel_prune` are pruned before `heapq.nlargest(beam_width)`.
3. **Near-tie lexicon rescoring (`SC-017-02`):** Operates strictly on **unnormalized** `raw_total_lp` within `margin = 4.0` nats of the acoustic winner, penalizing unprotected OOV alphabetic words by `oov_penalty = 5.0`. Skips digits, units/code symbols (`/_@`), ALL-CAPS acronyms, inner-capital tokens (`AngularJS`), and confirmed session terms — and guards against OOV-evasion mutations (`Klondykes` → `KIondykes`).

---

## 2. Line Detector — `PP-OCRv6_small_det` (`backend/docdigitize/onnx_det.py`)

```mermaid
flowchart LR
    Page["Deskewed BGR Page\n(H, W, 3)"] --> Resize["Aspect-Preserving Resize\nlong side <= 2048 px,\nrounded to mult of 32,\nno upscaling of small pages"]
    Resize --> Norm["ImageNet Normalize\nmean=(0.485,0.456,0.406)\nstd=(0.229,0.224,0.225)\n(1, 3, H32, W32) float32"]
    Norm --> ORT["Cached Singleton ORT Session\nPP-OCRv6_small_det (allow_spinning=0)\nORT_ENABLE_ALL, ORT_SEQUENTIAL"]
    ORT --> DB["db_postprocess()\nthresh=0.2, box_thresh=0.45,\nunclip_ratio=1.6, pyclipper"]
    DB --> Edge["reject_edge_marks()\nReject ONLY if ALL 3 hold:\ntouches border + h<0.35*med + ink<3%"]
    Edge --> Group["group_lines()\n+ zone-sliced Sobel rescue\n(< 30% ink band coverage)"]
```

- **Measured CPU speedup (`bench_onnx_det_results.json`):** Session load **8,617 ms → 252.0 ms (`34.2×`)**; median page detect **8,647 ms → 908.2 ms (`9.5×`, p95 1,473.8 ms)**; `iam_val_b` false multi-lines **13/488 → 0/488**.
- **Small vs Tiny vs Medium (ONNX):** `small` (908.2 ms median, 0 rescued lines on `python_notes`) beats `medium` (3,759.8 ms median, 4.1× slower) and keeps cleaner recall than `tiny` (489.1 ms median, needed 1 Sobel rescue on `python_notes`).

---

## 3. Visual Printed-vs-Handwritten Line Router (`backend/docdigitize/router.py`)

Pure OpenCV + NumPy (zero sklearn import at runtime). Runs at normalized height `_NORM_H = 48` (~2–3 ms/line).

```mermaid
flowchart LR
    Crop["Line Gray Crop"] --> Norm48["Resize to H=48\nOtsu Ink Binarization"]
    Norm48 --> F1["1. stroke_width_cv\n(distance transform ridges)"]
    Norm48 --> F2["2. component_height_cv\n(8-connected components)"]
    Norm48 --> F3["3. baseline_wobble\n(linear fit residual std)"]
    Norm48 --> F4["4. spacing_regularity\n(intra-word gap CV)"]
    Norm48 --> F5["5. slant_spread\n(Sobel double-angle 1-R)"]
    F1 & F2 & F3 & F4 & F5 --> LogReg["Z-Score + Frozen Logistic Reg\n(fit strictly on iam_val_a\n+ synthetic printed train fonts)"]
    LogReg --> Smooth["Neighborhood Smoothing\n0.70 / 0.15 / 0.15 (edge 0.80/0.20)\nStrong-line override: <=0.04 or >=0.99"]
    Smooth --> Dec{"3-Way Route"}
    Dec -->|"p_printed >= 0.98"| P["printed_only\n(PP-OCRv6)"]
    Dec -->|"p_hw >= 0.90"| H["htr_first\n(skip 2nd read if conf & margin high)"]
    Dec -->|"else"| E["ensemble\n(both + ROVER)"]
```

- **Why not route on raw Paddle confidence?** Paddle averaged `0.934` confidence while `32.7%` of its handwritten words were wrong.
- **Measured `iam_val_b` result (`cascade_3way_eval.json`, reused split):** `0/488` handwritten lines misrouted to `printed_only`, `34.63%` second reads skipped (`169/488` `htr_only`), **2.575% CER / 10.794% WER** (vs `2.585% / 10.821%` full ensemble).

---

## 4. Measured Model Evolution & Validation Benchmarks

> **Evaluation discipline (`CLAUDE.md`):**
> - The reproduced `make eval` pipeline table lives in [eval/RESULTS.md](../eval/RESULTS.md) and drives the Project Page (`client/src/data/results.json`).
> - Tables below report separate standalone reader / validation benchmarks from `docs/findings.md` and `scratch/*.json`. **`iam_val_b` has been reused across multiple Wave A decisions** — treat it as a development validation split, not a final untouched test set.

### Standalone Reader Comparison (IAM Test, 2,915 lines — `full_test_paired_ci.json`)

| Model | Mode | Joined CER | Joined WER | Spaced CER | Spaced WER | Notes |
|---|---|---:|---:|---:|---:|---|
| HTR v3 FP32 (60.4 MB) | Greedy | 4.821% | 17.887% | 4.895% | 16.602% | Previous baseline |
| HTR v3 FP32 (60.4 MB) | Beam-10 | 4.778% | 17.766% | 4.835% | 16.355% | Previous baseline |
| **HTR v4.1 INT8 (15.9 MB)** | Greedy | **4.237%** | **15.981%** | **4.304%** | **14.940%** | ΔCER **−0.584 pp** [−0.755, −0.425] |
| **HTR v4.1 INT8 (15.9 MB)** | Beam-10 | **4.255%** | **16.030%** | **4.317%** | **14.951%** | ΔCER **−0.522 pp** [−0.682, −0.371] |

### Wave A Near-Tie Lexicon (`SC-017-02`, `reader_int8.onnx` beam-20, tuned on `iam_val_a`)

| Split | Base Beam-20 CER / WER | + Near-Tie Lexicon (margin=4.0, pen=5.0) | ΔCER (95% CI) | Better / Worse Lines |
|---|---:|---:|---:|---:|
| `iam_val_a` (488, tuning) | 2.67% / 11.69% | **2.22% / 9.40%** | −0.45 pp | — |
| `iam_val_b` (488, reused val) | 3.02% / 13.14% | **2.61% / 10.85%** | −0.415 pp [−0.513, −0.317] | 86 / 11 |
| `hard_ascii_val` (200, val) | 0.22% / 1.55% | **0.22% / 1.55%** | 0.000 pp [0.000, 0.000] | 0 / 0 |

### Spec 019 Fast Pruned Beam-20 (`SC-019-01`, `char_rel_prune=6.0`, `beam_rel_prune=7.0`)

- **Decoder-only parity & latency:** **1,176 / 1,176 exact line matches** (`d_cer = 0.0000 pp [0.0, 0.0]`, `d_wer = 0.0000 pp`) across `iam_val_a` (488, `20.690 → 2.082 ms`, **`9.94×`** vs `b0fa079`), `iam_val_b` (488 reused val, **`2.234 ms`** median), and `hard_ascii_val` (200, **`0.595 ms`** median).
- **End-to-end `CRNNEngine.read()` (`reader_int8.onnx` + beam-20 lexicon, `all_exact_parity: true`):**
  - `sample_1` (5 lines): Wave A `451.3 ms` (`90.3 ms/l`) → **`275.1 ms` (`55.0 ms/l`, `1.64×` vs Wave A par / `2.36×` vs Wave A seq)**
  - `sample_2` (11 lines): Wave A `1,439.3 ms` (`130.8 ms/l`) → **`888.5 ms` (`80.8 ms/l`, `1.62×` vs Wave A par / `2.28×` vs Wave A seq)**
  - `python_notes` (26 lines): Wave A `3,645.5 ms` (`140.2 ms/l`) → **`2,129.9 ms` (`81.9 ms/l`, `1.71×` vs Wave A par / `2.50×` vs Wave A seq)**

### Spec 020 Fast Preprocessing, Detector Tuning & Opt-In 3-gram + Char 5-gram LM

- **Lossless CPU speedups (7 pages, `177/177` exact line counts & GT parity):** `preprocess` `2,646.8 → 1,094.4 ms` (**`2.42×`**), `db_total` `4,361.0 → 3,453.0 ms` (**`1.26×`**, `db_preprocess` **`4.42×`**, `allow_spinning=0`), `rescue_missing_lines` `443.1 → 143.0 ms` (**`3.10×`**), total `23.74 s → 17.33 s` (**`1.37×`**, `17.69 → 24.24 ppm`). `ONNX_DET_MAX_SIDE_LEN` defaults to `2048` (clamped `[1600, 2048]`).
- **Opt-in word 3-gram + char 5-gram LM (`24.8M` open-licence words, `vocab=86,698`):** Pruned `ctc_lm_beam_search` runs **`4.62×` faster** at `beam_width=10` (`12.15 → 2.63 ms`) and **`7.56×` faster** at `beam_width=25` (`25.64 → 3.39 ms`). N-best rescoring + char 5-gram lowered `iam_val_b` CER (`2.610% → 2.456%`, `−0.153 pp [−0.283, −0.029]`, `+0.27 ms/line`), but **Gate 1 failed** on `hard_ascii_val` (`+0.499 pp CER / +5.987 pp WER`), `stress_200` (`+0.174 pp / +0.746 pp`), and `iam_val_b` WER CI (`[−1.086, +0.109]`) — so the LM stays **off by default** (`CRNN_KENLM_PATH` unset). See [docs/findings.md](findings.md).

### Planned Next Training Wave (Wave B — 0 CU spent, strictly held)
Wave B (`v4.2`, ~35 CU L4 / hard stop 50 CU) is **held** until a fresh 300+ line hand-checked real-notes set is frozen and GPU spend is explicitly approved. Zero-GPU prep already merged in `SC-018-06`:
- `augment_handwriting_v3(..., target_height=...)` pre-resize (`3.34×` loader speedup).
- `build_gnhk_line_crops()` baseline-aligned polygon line crops.
- `_add_paper_lines_v2()` (35% ruled, 15% grid, 50% plain) + `v42_mix=True` with `HOLDOUT_TECH_TOKENS = {"AngularJS", "m/s"}`.
- Planned training-only helper: bidirectional context head (5 chars left/right cross-attention, stripped at ONNX export).
