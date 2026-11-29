# Digitizing Handwritten Documents with Ensemble OCR and LLM Post-Correction

Final-year research project. Four OCR engines read every line of a handwritten page. A ROVER vote
combines their readings into one transcription, with a confidence for every word, and an LLM may
then correct only the words the vote was unsure about. A person can then proofread the flagged words
in the studio, one keystroke each. The result exports to text, Markdown, JSON, ALTO XML, PAGE XML and
searchable PDF.

**Papers**
1. P. Nandihal, J. C. JT, A. Albuquerque, A. Pendyala, C. BR. *Comprehensive Study on Digitization of
   Handwritten Documents using OCR and LLM.* Journal of Information Technology and Sciences (JOITS)
   11(1), 17–23, 2025. [Article](https://matjournals.net/engineering/index.php/JOITS/article/view/1367) ·
   [PDF](https://matjournals.net/engineering/index.php/JOITS/article/download/1367/2082)
2. *Implementation of a Handwritten Document Digitization System Using Ensemble OCR and LLM Enhancement.*
   DigitalXplore Proceedings. [Proceedings](https://digitalxplore.org/proceeding.php?pid=3076) ·
   [Abstract](https://digitalxplore.org/abstract.php?pdf_id=11461)

![The studio: confidence-tinted words on the page, the transcript beside it](docs/screenshots/studio-1440-light-full-page-run.png)

## How it works (v3)

```
image / PDF ─► preprocess ─► detect lines once ─► 4 readers on the same line crops ─► ROVER vote ─► constrained LLM ─► export
               deskew,        PP-OCRv6_medium_det    PP-OCRv6 rec · CRNN-CTC (ours,     null votes,     only flagged       TXT · MD · JSON
               illumination,  (PaddleOCR 3.7)        IAM) · Tesseract 5 · EasyOCR        lexicon,        words may change   ALTO XML ·
               CLAHE, Sauvola                                                            confidence                         searchable PDF
```

- **Detection once.** v2 let each engine find its own lines and then compared "line 3" with "line 3".
  Now PP-OCRv6 finds the lines and every engine reads the same crops (`specs/001`).
- **ROVER that counts "no word here".** A word only one engine saw no longer survives the vote. Words are
  compared case-insensitively, so the all-caps CRNN can vote, and a small dictionary bonus settles
  disagreements over spelling (`specs/002`).
- **Honest confidence.** A word's confidence is its share of the vote, with nothing clamped. Words under
  0.6 are flagged (`specs/002`).
- **Constrained correction.** Gemini, or a local model through Ollama, sees the flagged words with each
  engine's alternatives and may change only those. Any other edit is undone and counted (`specs/003`).

## In the studio (v3.1)

- **Proofreading** (`specs/008`). The Review tab steps through the flagged words in reading order. For
  each one it shows the word cut from the page, the line around it, and every engine's reading (and the
  LLM's) as numbered options. Enter confirms, a number picks an option, E types the word, Backspace removes
  it, J/K move on. Each decision is saved on the run. Exports and scores use the reviewed text, and the
  Metrics tab adds a "Reviewed" row when there is ground truth.
- **Batch runs and a real Stop** (`specs/009`). Drop several images or PDFs and they are read one after
  another, each becoming its own run. Stop cancels the run on the server at the next step, and
  Resume carries on with the files left. History lists runs still in progress.
- **Find** (`specs/010`). Press `/` to find words in a run: the matches are highlighted on the page and in
  the transcript, with "3 of 11" and Enter to step through them. History searches the text of every run
  and shows a snippet. Matching ignores case, accents and curly quotes.
- **PAGE XML export** for Transkribus and eScriptorium, alongside ALTO XML (`specs/004`).
- Press `?` for the keyboard shortcuts.

| Proofreading a flagged word | Find in a run |
|---|---|
| ![Review tab](docs/screenshots/studio-1440-light-review.png) | ![Find bar](docs/screenshots/studio-1440-light-find.png) |
| **Batch queue with Stop** | **History search** |
| ![Batch queue](docs/screenshots/studio-1440-light-batch.png) | ![History search](docs/screenshots/studio-1440-light-history-search.png) |

## Results

Reproduced by `make eval` on 2026-10-02 (Apple M4 Pro, CPU only); full tables are in `eval/RESULTS.md`, and
what changed and why is in `docs/findings.md`. CER/WER are in %, pooled.

| System | IAM test subset, 100 lines: CER | WER | Bundled samples, 3 pages: CER | WER |
|---|---:|---:|---:|---:|
| v2 ensemble, as shipped | 144.1 | 208.2 | 157.5 | 225.0 |
| PP-OCRv6 alone | 9.0 | 34.2 | 4.6 | 24.0 |
| Custom CRNN-CTC alone (case-folded) | 12.9 | 46.5 | 13.4 | 49.5 |
| **ROVER, 4 engines (v3 default)** | **8.3** | **29.6** | **4.2** | **20.2** |

The weights were tuned on 50 of the IAM lines. On the other 50, ROVER scores CER 10.3 against 11.0 for
PP-OCRv6 alone, and WER 31.9 against 37.0. LLM correction isn't in this table yet, because it needs an API
key: run `make eval` with `--llm`.

**Reported in the papers** (v1 system and test set, not reproduced here): the ensemble lowers CER from
15% (individual OCR) to 7%, and LLM enhancement lowers it to 5%; WER falls from 25% to 8%.

## Quick start

Requirements: Python 3.12 via [uv](https://docs.astral.sh/uv/), Node 20.19+ (22 LTS recommended), and
Tesseract 5 (`brew install tesseract`, or `apt install tesseract-ocr`).

```bash
make install     # Python env + web dependencies
make models      # CRNN weights (PP-OCRv6 and EasyOCR download their own on first run, ~250 MB)
make api         # backend on :8000, API docs at /docs
make web         # studio on http://localhost:5173
# or, as a single process:  make serve  → http://localhost:8000
```

Optional: copy `backend/.env.example` to `backend/.env` and set `GEMINI_API_KEY` for LLM correction,
or `LLM_PROVIDER=openai` with a local Ollama model to run fully offline.

Command line: `uv --directory backend run python -m docdigitize page.jpg --format md` (or `txt`, `json`,
`alto`, `page`).

Tests: `make test` runs pytest (72 tests with fake engines, no models) and vitest (8 tests for the studio's
pure functions). `make test-models` runs the real engines on the samples, and `make check` runs everything CI does.

Evaluation: `make iam` fetches the IAM test subset (research use only, never committed), then run `make eval`.

## Repository

| Path | What |
|---|---|
| `backend/docdigitize/` | FastAPI app, pipeline, engines, ROVER, correction, exports (`api.py` is the entry point) |
| `HTRPipeline/` | Vendored word detector + CRNN-CTC reader (adapted from githubharald/HTRPipeline) |
| `models/` | CRNN weights (`make models`), `rcnn_train.py`, the IAM training script |
| `client/` | Project page (`/`) and studio (`/studio`): React 19 + TypeScript + Vite |
| `eval/` | Ground truth for the samples, the IAM fetcher, the evaluation, results |
| `specs/` | What each part must do, with scenario ids that the tests reference |
| `docs/` | Findings, decisions (ADRs 0001–0005), screenshots |

## Limitations

- English only. Pages are read as one column: multi-column layouts interleave.
- The CRNN knows capitals, digits, `'` and `-` only.
- Even constrained correction can choose a wrong alternative. Check the flagged words (the Review tab).
- The IAM subset is 100 lines and the samples are 3 pages, so differences under about half a CER point are noise.
- The preprocessing stages are untested on phone photos (the evaluation sets are flat scans).

## Authors

Priya Nandihal · John Charles J T · Alan Albuquerque · Akhil Pendyala · Chathur BR

The word detector and CRNN reader build on [HTRPipeline](https://github.com/githubharald/HTRPipeline) by
Harald Scheidl. PP-OCRv6 is from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0).
