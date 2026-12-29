# 016 — Digitized PDF, Ruling-Blind Line Rescue, Table Cell OCR & Dictionary Post-Processor

Status: in progress · Tests: `backend/tests/test_spec_016_studio_upgrades.py`, `client/src/studio/settings.test.ts`

## What

### SC-016-01 Digitized PDF export (default) and Searchable Scan PDF
- `GET /api/runs/{id}/export/pdf` defaults to `mode=digitized`, returning a clean typeset ReportLab PDF containing visible text from `review.final_lines`, headings, paragraph flow, and rendered vector tables in reading order — with **no** embedded scanned background image.
- `GET /api/runs/{id}/export/pdf?mode=searchable` preserves the existing scanned-image + invisible-text-layer PDF (`export.to_pdf`).
- Any other `mode` returns HTTP 422 `{error}`.
- Text uses an installed Unicode font (DejaVu Sans or Arial), so Greek and maths signs survive; without one, built-in Helvetica draws the Windows-1252 set. A character the font lacks prints as `?`.
- A table with a row (or rows joined by a span) taller than the page is written as `a | b` text lines, never an error.

### SC-016-02 Ruling-blind missing-line rescue
- After line detection (and only on full pages, never on single-line strips via `is_single_line_strip`), inspect uncovered vertical zones (top margin `[0, first_y0]`, interior vertical gaps `>= 0.85 * med_h`, bottom margin `[last_y1, page_h]`) using horizontal-gradient (`|Sobel_x|`) stroke energy gated by dark foreground ink.
- Suppress vertical margin rules and outer horizontal edge margins; reject faint reverse-side bleed-through and pale notebook rulings.
- Split tall bands (including slightly arched double-line bands via central-50% projection) cleanly, merge rescued boxes with detected lines, sort top-to-bottom, and renumber `line.id`.
- `validate_lines()` also flags top/bottom margin ink gaps when `gap > 2.0 * median_height` and ink is present.

### SC-016-03 Bordered table cell-level OCR and end-to-end preservation
- When `detect_tables=True`, detect bordered tables (`tables.detect_bordered_tables`) before line OCR, exclude raw full-line crops overlapping bordered tables, crop & border-inset each cell with paper-median padding, run active engines + ROVER per non-empty cell, and populate `cell.text` / `cell.conf` / `table.reading_order`.
- A cell with several text rows is split into rows and each is read as its own line.
- Every cell row is also a normal page line (`cell.line_ids` points to it), placed where the table sits, so review, scores, ALTO, PAGE XML and the scan PDF keep the table's words. A review edit on such a line updates the cell.
- If every engine fails on the cells, the page fails; it never returns a silently empty table.
- Squared (graph) paper is not a table: a grid of 12 or more cells whose writing crosses at least half of the vertical dividers it touches, or a grid of 100 or more near-square cells that is at least 80% blank, is dropped, and its lines are read as usual.
- Preserve tables inline in reading order across plain text (`to_text`), Markdown (`to_markdown`), CSV (`to_tables_csv`), Digitized PDF (`to_digitized_pdf`), and the Studio Transcript UI (rendered HTML `<table>` with `row_span`/`col_span`).
- Studio enables `detect_tables: true` by default with a toggle in `SettingsPanel.tsx`; backend `RunOptions.detect_tables` remains `False` by default for backward compatibility.

### SC-016-04 Coherence OCR-score scale fix and technical/unit token protection
- Competing `engine_vote` OCR scores in `coherence.py` are kept strictly on the same ROVER vote-share scale as `rover_winner` (capped below `winner_ocr`) so a losing engine's uncalibrated `raw_conf` never blindly overturns the ROVER winner.
- `is_protected_technical_token()` protects unit slash expressions (`m/s`, `km/h`), single-letter variables/units (except `a`/`I`), `camelCase`/`PascalCase`, `snake_case`/`kebab-case`, dotted domains/filenames/versions, ALL-CAPS acronyms (`len >= 2`), and code syntax tokens.

### SC-016-05 Optional English dictionary and context post-processor toggle
- Add `dictionary_postprocess: bool = False` and `dictionary_scope: Literal["uncertain", "all"] = "uncertain"` to `RunOptions`, `api.py`, `runs.py`, `client/src/api/types.ts`, `settings.ts`, and `SettingsPanel.tsx`.
- Implement a fast, zero-dependency SymSpell 1/2-delete + OCR visual-confusion weighted Damerau-Levenshtein post-processor (`backend/docdigitize/lexicon_post.py` + `data/en_common_words.txt`).
- In `uncertain` mode, consider only flagged / low-confidence / OOV / disagreeing words. In `all` mode, evaluate non-protected alphabetic words (`len >= 3`), fixing OOV errors and rare-non-core words with high-frequency visual-confusion neighbors while never altering common core words, numbers, technical tokens, mid-sentence proper nouns, repeated in-document terms, or human-reviewed words.
- In both modes a TitleCase word of 4+ letters (`Hevery`) changes only for a close visual slip (distance `< 0.75`).
- Measured on the saved v3 readings of `iam_val_b` (488 lines, best beam, no engine votes): `uncertain` CER 3.33 → 3.28 (95% interval of the change −0.13 to +0.04), WER 14.24 → 13.22. The CER gain is not significant, so it stays off by default.
- Log all edits as `CoherenceEdit` entries with `backend="dictionary"` for auditability and tooltip display in Studio.
