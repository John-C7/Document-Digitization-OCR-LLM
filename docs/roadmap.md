# Roadmap (ideas, measured before adopting)

1. **PaddleOCR-VL-1.6 (0.9B) as a fifth reader or as the corrector.** It's a document VLM that runs locally,
   and probably the largest single gain on hard handwriting. Measure it with `make eval`.
2. **LLM correction results:** run `eval/run_eval.py --llm` (constrained vs free) and report both.
3. **A phone-photo test set** (shadows, skew, curved pages) with ground truth. Without it, preprocessing
   stays unproven.
4. **CRNN word boxes:** compare the HTR word detector with PP-OCRv6's word regions.
5. **Fine-tune PP-OCRv6_medium_rec** on IAM train (PaddleOCR 3.x training docs) and report it on the same subset.
6. **Character-level voting** inside disagreeing slots, plus calibrated per-engine confidence (temperature scaling).
7. **Bootstrap confidence intervals** in `run_eval.py`, and a larger subset (`--n 300`).
8. **Layout:** PP-StructureV3 for multi-column pages and tables (the "tabular" preset).
9. **Languages:** PP-OCRv6 covers 50 languages in one model; Indic scripts need PP-OCRv5 language models.

## Built in v3.1 (2026-10-03)

- Proofreading of flagged words (`specs/008`), batch runs with server-side cancel (`specs/009`), find in a run and
  across runs (`specs/010`), PAGE XML export.

## Next, building on v3.1

10. **Measure review effort.** On the IAM subset, simulate a reviewer who fixes every flagged word that is wrong
    (using the ground truth). Report CER after review, and the number of decisions per 100 words. This is the
    honest version of "human in the loop".
11. **Review → training data.** Export reviewed words (crop + final text) as a fine-tuning set for the CRNN or
    PP-OCRv6 rec. Keep it out of git, like IAM.
12. **Calibrated flagging.** Choose `FLAG_BELOW` so the review queue catches a target share of errors (e.g. 90%)
    with the fewest words, using the dev half only.
