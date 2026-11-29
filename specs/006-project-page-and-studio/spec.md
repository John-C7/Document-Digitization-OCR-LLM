# 006 — Project page and studio (UI v3)

Status: built in the reference implementation · Owner: John Charles J T

## Why

The v2 landing page reads like a SaaS product: pricing tiers ("Community / Research Studio /
Archival Enterprise"), invented testimonials with stock profile photos, a ".AI" wordmark and
three gradient call-to-action buttons. This is a final-year research project with two published
papers. The page should read like an academic **project page** (the kind that accompanies a CVPR or
ACL paper): title, authors, links to the papers and code, a figure, the abstract, the method, the
measured results and a citation. The studio should feel like a research instrument: show what each
engine read, how the vote went, how sure it is, and what the LLM changed.

Also remove the pages that depend on servers that don't exist: `Poly.jsx` and `MappingPage.jsx`
call hard-coded LAN addresses (192.168.x.x), and `OCR.jsx` and `recognition.jsx` call Gemini from
the browser with the key in the URL.

## Stack

- React 19 + TypeScript + Vite 7, react-router 7. No Tailwind: one `styles/` folder of CSS with
  design tokens as custom properties (light and dark), so the look is one coherent system.
- Fonts are self-hosted with `@fontsource` packages, so the page works offline in a viva or lab:
  **Source Serif 4** for headings and the paper text, **IBM Plex Sans** for the UI, **IBM Plex Mono**
  for tokens, numbers and code.
- `src/api/types.ts` is the contract. `src/api/client.ts`
  wraps fetch, including the NDJSON progress stream.
- Dev: `npm run dev` on :5173 with `/api` proxied to the backend on :8000. Prod: `npm run build`
  → `client/dist`, which the FastAPI app serves at `/`.

## Visual system

| Token | Light | Dark | Use |
|---|---|---|---|
| `--paper` | `#FBFBF8` | `#111418` | page ground |
| `--surface` | `#FFFFFF` | `#181C22` | panels, figures |
| `--ink` | `#1B2130` | `#E7E9EE` | text |
| `--muted` | `#5D6575` | `#A2A9B6` | secondary text, captions |
| `--rule` | `#DFE2E8` | `#2B313B` | hairlines, table rules |
| `--accent` | `#2C4F9E` ("iron-gall blue") | `#91A9EE` | links, primary button, selection |
| `--conf-low` | `#C2410C` | `#FB8A5B` | confidence < 0.6 |
| `--conf-mid` | `#B7791F` | `#E2B04A` | 0.6–0.8 |
| `--conf-high` | `#2F7D5B` | `#6CC79B` | > 0.8 |
| `--mark` | `#FFF1B8` | `#4A3F12` | highlighted (flagged) words |

Engine colours (charts, lattice rows): paddle `#2C4F9E`, crnn `#7A4FA0`, tesseract `#5E7A2E`,
easyocr `#A0522D`, with lighter variants for dark mode. Semantic colours are separate from the accent.

Not allowed (they read as template or product): gradients on text or buttons, emoji, glassmorphism,
"AI" sparkle icons, stock photos, pricing, testimonials, fake logos, big-number vanity tiles.

Type scale (rem): 0.8125 / 0.875 / 1 / 1.125 / 1.375 / 1.75 / 2.5. Running text max 68ch. Tables
use tabular numbers and booktabs-style rules (a heavy top and bottom rule, a light one under the
header, no vertical lines). Every interactive control has a visible focus ring; targets are at least
40 px; `prefers-reduced-motion` turns transitions off. Works from 360 px wide with no horizontal scroll.

## Project page (`/`)

### SC-006-01 Title block
The page opens with: a venue line ("Journal of Information Technology and Sciences, 11(1), 2025 ·
DigitalXplore Proceedings"); the title "Digitizing Handwritten Documents with Ensemble OCR and LLM
Post-Correction"; the five authors in the papers' order (Priya Nandihal, John Charles J T, Alan
Albuquerque, Akhil Pendyala, Chathur BR); the affiliation from `src/site.ts` (hidden when empty); and
link buttons for **Paper** (the JOITS PDF), **Implementation paper** (DigitalXplore), **Code**
(GitHub) and **Open the studio**. No hero image and no gradient; the title is set in Source Serif.

### SC-006-02 Teaser figure is a real result
Figure 1 shows the single-line sample with the detected word boxes tinted by ROVER confidence,
and below it each engine's reading next to the consensus, from `src/data/teaser.json` (a real run
exported by `make teaser`, not typed by hand). Hovering a word shows its votes. Caption: "Figure 1.
One line, four readers, one vote…".

### SC-006-03 Abstract and method
An abstract (about 150 words) and a Method section with the five stages in order (preprocessing,
line detection, recognition by four engines, ROVER voting, constrained LLM correction) as a
diagram (HTML/SVG, no images) plus one paragraph per stage. Numbering is used because the stages
are a sequence.

### SC-006-04 Results come from the evaluation, never typed in
Results tables are rendered from `src/data/results.json` (written by `eval/run_eval.py`): per-engine
and ROVER CER/WER (raw and normalised) on the IAM subset and on the bundled samples, the ablation
(ROVER without each engine), the effect of preprocessing, and a reliability chart of word
confidence (accuracy per confidence bin against the diagonal, with the ECE). Each table shows the
date, machine and commit the numbers came from and the command that regenerates them. The numbers
**reported in the original papers** (CER 15% → 7% → 5%) appear in a separate, labelled table, never
mixed with reproduced ones.

### SC-006-05 Examples, limitations, citation
- **Try a sample:** the three bundled samples as cards linking to `/studio?sample=<id>`.
- **Limitations:** English only; one column (multi-column pages interleave); the CRNN only knows capitals.
  LLM correction can still invent words, which is why constrained mode exists and is the default;
  the IAM subset is 100 lines.
- **Citation:** BibTeX for both papers, each with a copy button.
- **Footer:** authors, MIT licence, version, repository link.

### SC-006-06 Removed
The pricing section, the testimonials, `assets/profile-pictures/`, the `/poly`, `/mapping`, `/test`
and `/single-ocr` routes and their components are gone. No component calls a LAN address, and no
component sends an API key from the browser to Google.

## Studio (`/studio`, `/studio/runs/:id`)

Layout at 1100 px and up: a top bar, a left panel (320 px) for input and pipeline settings, the
document viewer in the middle, and a right panel (440 px) with result tabs. Under 1100 px the panels
stack: input, then viewer, then results, with the tab bar sticky.

### SC-006-07 Opens ready to use
With no run in the URL, the studio preselects the single-line sample, so **Digitize** works with one
click. The left panel lists the three samples as thumbnails, a drop zone ("Drop an image or PDF, or
browse", with the size and page limits from `/api/health`), and **Use camera** (getUserMedia
capture, then the same upload path). A **History** drawer lists recent runs (`GET /api/runs`) and
can open or delete them.

### SC-006-08 Pipeline settings
- **Preprocessing:** deskew, illumination normalisation, binarisation (Sauvola or Otsu).
- **Engines:** one row each with a status dot from `/api/health` (ready, loading, unavailable with
  the reason on hover), an on/off switch and a weight slider (0–2, step 0.05), plus **Reset to defaults**.
- **Ground truth:** optional, auto-filled for samples.

Settings persist in localStorage and are sent as `options` on the run.

### SC-006-09 Live progress
While a run streams, the button becomes a progress list with one row per stage (preprocess, detect,
one per engine, ROVER): spinner, then a tick and the milliseconds, or "skipped" and the reason.
The detector's line count shows as soon as it is known. Errors show the server's message in place
with a **Try again** button.

### SC-006-10 Document viewer
The page image with a stage switcher (Original, Deskewed, Normalised, Enhanced, Binary) and overlay
toggles (Lines, Words, Confidence). Zoom in and out, Fit and 100%, plus drag to pan; wheel or pinch
zooms around the cursor. PDF runs get a page picker. Line boxes are drawn from `quad`, and word boxes
are tinted by confidence. Hovering a word shows a popover with its consensus, confidence and each
engine's vote. Clicking selects the line, and the selection syncs with the right panel and scrolls
it into view.

### SC-006-11 Transcript tab
The consensus text, line by line. Each word is tinted by confidence (flagged words get the `--mark`
background and a dotted underline), and hover and click sync with the viewer. A toggle switches
between **Consensus** and **Corrected** when a correction exists. Buttons: Copy and Download
(TXT, Markdown, JSON, ALTO XML, searchable PDF). A legend explains the colours. Summary chips
show lines, words, flagged words, mean confidence and seconds.

### SC-006-12 Engines tab (the ROVER lattice)
For the selected line (default: the line with the lowest confidence) a grid shows one column per
alignment slot and one row per engine plus a bold **Consensus** row. Cells show the engine's word,
or "—" for "no word here". Cells that agree with the winner are tinted with the engine colour; a
winning slot whose confidence is under 0.6 gets a warning outline. A line list beside it (or above
it on narrow screens) shows every line's confidence as a small bar and selects lines. Under the grid,
each engine's full reading for the line, with its own confidence.

### SC-006-13 Correction tab
Controls:
- provider (Gemini, or a local OpenAI-compatible server such as Ollama);
- model (pre-filled from `/api/health`);
- mode: **Constrained** (default, "may change only flagged words") or **Free** ("may rewrite anything; for comparison");
- preset (standard, historical, form, tabular);
- "Send the page image" (vision);
- an optional Gemini key field, sent as the `X-Gemini-Key` header for this request only and never stored. Its hint says so.

The result shows an inline word diff (deleted struck through, inserted underlined, replaced as
before → after) and stat chips: words changed, flagged, reverted (constrained edits to unflagged
words that were undone). It also shows any note, such as a line-count mismatch. **Clear correction**
removes it.

### SC-006-14 Metrics tab
With ground truth: a table of CER, WER, CER (normalised) and WER (normalised) for each engine,
ROVER and the corrected text, best per column in bold, plus a horizontal bar chart of CER. Without
ground truth: a text area and a **Score** button (`POST /api/runs/{id}/score`).

### SC-006-15 Details tab (reproducibility)
- a timing bar per stage;
- the detector name, the skew angle and the image size;
- each engine's version, model and weight;
- the options used, the run id and the creation time;
- a "Copy as JSON" button.

### SC-006-16 States and errors
The page handles four states:
- **Backend down:** a banner says "Can't reach the backend on :8000. Start it with `make api`."
- **No engines ready:** the Digitize button is disabled with the reason.
- **Upload too big or the wrong type:** the error says the limit.
- **Empty result:** "No text lines were found. Try turning off binarisation or use a clearer photo."

## Done when

- `npm run build` and `npm run typecheck` (tsc) pass and `npm run lint` is clean.
- Every SC above can be checked by hand at 1440 px and at 390 px, in both themes. Screenshots of
  each are in `docs/screenshots/`.
- Lighthouse accessibility is at least 95 on `/` and on `/studio`.
