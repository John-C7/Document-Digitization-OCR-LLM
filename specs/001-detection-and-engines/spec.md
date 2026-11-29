# 001 — Detection once, four readers, latest Paddle models

Status: built in the reference implementation · Tests: `backend/tests/test_layout.py`,
`test_paddle_helpers.py`, `test_imaging.py`, `test_models.py` (`-m models`)

## Why (measured on the v2 branch, `eval/v2_baseline.json`)

- **PaddleOCR never ran.** `requirements.txt` says `paddleocr>=2.7`, which now installs 3.x, and
  3.x removed `show_log`, so `PaddleOCR(use_angle_cls=False, lang='en', show_log=False)` raised.
  `app.py` caught the error, logged a warning and carried on with three engines.
- **Engines were compared by line number.** Each engine ran its own detection, and the outputs
  were split on `\n` and aligned by index. EasyOCR returns one box per word or phrase, so its
  "line 3" was some other line's word. On the bundled samples the v2 ensemble's CER was ~160%,
  worse than every engine on its own.
- **Tesseract read nothing on most handwritten lines.** It got the page, or a line 130 px tall,
  while its LSTM expects print-sized text.
- **The CRNN looked broken (CER 84%), but it reads mostly the right words in capitals.** Its
  alphabet is A–Z, digits, `'` and `-`, and CER is case-sensitive.
- **`pkg_resources` is gone** (setuptools ≥ 81), so `htr_pipeline` no longer imports. Its README
  says `pip install -e HTRPipeline/`, but that folder had no `setup.py` or `pyproject.toml`.

## What

Find the text lines **once**, with PP-OCRv6. Then every engine reads the same line crops, so the
vote compares readings of the same ink.

### SC-001-01 PaddleOCR 3.7 with PP-OCRv6
`PaddleOCR(text_detection_model_name=PADDLE_DET_MODEL, text_recognition_model_name=PADDLE_REC_MODEL,
use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
return_word_box=True)` is called through `.predict()`, and the defaults are `PP-OCRv6_medium_det` and
`PP-OCRv6_medium_rec`. Both names come from config (small or tiny for weak CPUs). Versions are pinned:
`paddleocr==3.7.0` and `paddlepaddle==3.3.1`. On `sample_2.png` it finds all 11 lines.

### SC-001-02 Lines are grouped and ordered
Detector segments that sit on one baseline are merged into one line. They must overlap vertically
by more than half the smaller height, and the gap must be under 4 line heights; a wider gap is a
column break. Lines are ordered top to bottom and segments left to right. Each line has a `box`
and a minimum-area `quad`.

### SC-001-03 Collapsed lines are re-read
When the recogniser returns much too little text for the line's width (fewer than 0.6 characters
per line-height of width, on lines wider than 3 heights), the line is cut at its widest inter-word
gaps into chunks of at most 6 heights. The chunks are recognised separately and joined with
spaces, and the longer reading wins. (PP-OCRv6 read 11 of the 100 IAM test lines as "[" or "T".
Re-reading took its IAM CER from 20.3% to 9.0%.)

### SC-001-04 A missed single line is still read
If nothing is detected on an image wider than 3:1 that has ink, the whole strip is read in chunks.

### SC-001-05 Contractions are joined
The tokens "can'" + "t" become "can't" (likewise 's, 'd, 'm, 'll, 're, 've). This took WER on the
samples from 34.6% to 24.0%.

### SC-001-06 Engines fail independently
Engines load lazily, each behind its own lock. A failed import, a missing binary or a missing
weight file marks only that engine `unavailable`, and `/api/health` shows the reason. The
pipeline runs with whatever is ready. If no detector is ready at all, the run fails with a clear
422. Engines with weight 0 still read, so the studio shows them, but they get no vote.

### SC-001-07 Tesseract reads scaled line crops
Line crops of the binarised page are scaled to 40 px high, padded by 10 px and read with
`--psm 7 --oem 1`. Word confidences come from `image_to_data`. (On sample_2 this took CER from
0.70 to 0.34.)

### SC-001-08 The CRNN reads word boxes, case-unaware
The CRNN reads each word region from PP-OCRv6 on the CLAHE-enhanced page, using best-path
decoding. Without word regions it falls back to the HTR word detector on the line crop. It is
marked `case_aware = False` (see 002).

### SC-001-09 Model files
`htr_pipeline` finds its weights in `$HTR_MODELS_DIR`, then `models/`, then its package folder,
using `importlib`/`pathlib` (no `pkg_resources`). `make models` downloads the upstream zip and checks
SHA-256. A missing weight file disables only the CRNN engine, with the hint "Run `make models`".

### SC-001-10 Preprocessing stages
- Projection-profile deskew searches ±10° (0.5° coarse steps, then 0.1°) and rotates only when the
  skew is at least 1°. Below that, resampling softens the strokes for no gain.
- Illumination normalisation divides by a closed and blurred background.
- CLAHE, then Sauvola (default) or Otsu.

All five stages are kept for the studio. EXIF orientation is applied on decode, and PDFs are
rendered at 200 dpi (up to `MAX_PDF_PAGES`).

## Not in scope (ideas for later, see `docs/roadmap.md`)
- PaddleOCR-VL-1.6 (0.9B VLM) as a fifth reader, or as the corrector instead of an LLM.
- Layout analysis for multi-column pages (PP-StructureV3).
- Fine-tuning PP-OCRv6_rec on IAM train.
