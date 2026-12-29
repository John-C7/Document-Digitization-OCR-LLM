# 004 — API, runs and exports

Status: built · Tests: `backend/tests/test_api.py` (fake engines), `test_imaging.py`

FastAPI replaces Flask: typed bodies, OpenAPI docs at `/docs`, streaming responses and a test client.
The contract for the studio is `client/src/api/types.ts`.

### SC-004-01 Health
`GET /api/health` returns:
- the version;
- each engine's state, version, model, case-awareness and load time;
- the default weights and the presets;
- the LLM configuration, with only a boolean for whether a key is set;
- the upload limits.

Models load in a background thread at startup (`WARM_UP`).

### SC-004-02 Samples
`GET /api/samples` lists the bundled pages with a title, a description, an image URL and their
ground truth. `GET /api/samples/{id}/image` serves the image.

### SC-004-03 Streamed runs
`POST /api/runs?stream=1` takes multipart fields: `file` or `sample_id`, `options` (JSON) and an
optional `ground_truth`. It answers NDJSON:
- `queued`;
- `preprocess`, `detect` (with the line count and the detector), one `read:<engine>` per engine
  (start, then done with ms, or skip with the reason) and `rover`, for every page;
- then `{"type": "result", "run": …}`, or `{"type": "error", "status", "error"}`.

Only one run uses the CPU at a time; others wait in the queue.

### SC-004-04 Plain runs and history
Without `stream`, the same request returns the run JSON. Runs are saved as
`RUNS_DIR/<id>/run.json` (written atomically) together with the stage JPEGs. The endpoints are:
- `GET /api/runs` lists recent runs;
- `GET /api/runs/{id}` returns one run;
- `DELETE /api/runs/{id}` removes it.

Samples are scored automatically against their ground truth.

### SC-004-05 Input checks
- Uploads over `MAX_UPLOAD_MB` are refused.
- Files that are neither an image nor a PDF are refused, with a message that says what to do.
- A PDF contributes at most `MAX_PDF_PAGES` pages.
- The longest side of an image is capped at `MAX_SIDE_PX`.
- Weights must be between 0 and 5, binarisation must be sauvola or otsu, and at least one engine
  must be chosen.

Every one of these returns 422 with `{error}`.

### SC-004-06 Score and correct
- `POST /api/runs/{id}/score {ground_truth}` stores metrics for each engine, for ROVER and for the
  correction.
- `POST /api/runs/{id}/correct` stores the correction for each page, with a diff and stats, and
  rescores. `DELETE` on the same path removes it.

### SC-004-07 Exports
`GET /api/runs/{id}/export/{fmt}`:
- `txt`;
- `md` (with a metadata header);
- `json` (the whole run);
- `alto` (ALTO v4 XML with a TextLine per line and a String per word, with position and `WC`
  confidence);
- `pdf` (defaults to `mode=digitized`: clean typeset PDF with visible final text and vector tables; `?mode=searchable` returns the scanned page image under invisible text stretched over each line box — see `SC-016-01`).

The final text (008: the review, then the correction, then the consensus) is used. Downloads get a safe file name.

### SC-004-08 Safe paths
Run ids must be 12 hex characters and stage names come from a fixed list, so nothing reaches the
file system from user input.

### SC-004-09 One process in production
When `client/dist` exists, `/` serves the studio and `/assets` its files, and unknown paths fall
back to `index.html`.

### SC-004-10 CLI
`python -m docdigitize page.jpg [--format txt|md|json|alto] [--out DIR] [--engines …] [--correct constrained]`
does the same work without the web UI.

### SC-004-11 PAGE XML export
`GET /api/runs/{id}/export/page` returns PAGE XML (2019-07-15 schema), the format that Transkribus
and eScriptorium import:
- one `Page` per page, with its image size;
- one `TextRegion` holding a `TextLine` per line, with `Coords` taken from the line's quad and a
  `TextEquiv` that holds the line's final text;
- a `Word` per final word, with its box as `Coords` and a `TextEquiv` that carries the vote
  confidence as `conf`.

A word that was removed in review is left out. A multi-page run comes back as a zip with one XML
file per page, because PAGE XML holds one page per file.
