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

## Queued Backlog (Post-T4 & Post-A100 HTR v3)

> Start these items after the live T4 HTR v2 baseline finishes and the A100 HTR v3 training + benchmarking run completes.

13. **Post-A100 HTR v3 + TrOCR local integration & validation-only ROVER recalibration.** Install the winning
    `reader.onnx` / `reader.json` locally, record measured v1 vs. v2 (T4) vs. v3 (A100) results in `docs/findings.md`,
    and retune `DEFAULT_WEIGHTS` and `LEXICON_BONUS` strictly on the validation split.
14. **Optional local line/sentence coherence rescorer & CTC LM shallow fusion.** Toggleable stage between ROVER and
    optional LLM correction with top-K CTC beams, optional `pyctcdecode`/KenLM fusion, constrained bidirectional
    rescoring, and hard proper-noun/number locks. See [implementation-specs.md](implementation-specs.md#spec-1-local-line-coherence-rescorer) (Spec 1, Phase A).
15. **3-tier persistent local cache for large handwritten document scans.** SQLite WAL cache with exact per-engine
    page/crop caching (Tier 1), strictly verified static-template/boilerplate region caching (Tier 2), and
    document-scoped decision & session vocabulary caching (Tier 3). See [implementation-specs.md](implementation-specs.md#spec-2-three-tier-local-scan-cache) (Spec 2, Phase B).
