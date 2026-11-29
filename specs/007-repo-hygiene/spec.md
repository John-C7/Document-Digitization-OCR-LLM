# 007 — Repository hygiene and documentation

Status: partly built · Owner decisions marked [HAND]

### SC-007-01 One way to run it
- `make install`, then `make models`, `make api` and `make web` (dev).
- `make serve` runs one process for a demo.
- `make test` and `make test-models`, `make eval`, and `make check` (what CI runs).
- `backend/.env.example` lists every setting.

Python is 3.12 via uv with a committed `backend/uv.lock`. Node is 20.19 or later (22 LTS recommended).

### SC-007-02 Removed
The Flask app and its modules (`backend/app.py`, `ensemble_engine.py`, `llm_enhancer.py`,
`preprocessor.py`, `metrics.py`, `pdf_generator.py`, `requirements.txt`) are removed. So are
`HTRPipeline/scripts/` (tkinter CLIs and a generated PDF), the duplicate `HTRPipeline/data/`, and,
in the client, Pricing, Testimonials, the profile pictures, Poly, MappingPage, OCR and recognition.
Git history keeps all of them.

### SC-007-03 README tells the truth
- It uses the correct venue name: **Journal of Information Technology and Sciences** (JOITS) 11(1),
  pp. 17–23, 2025. v2's README said "Journal of Open Source Software and Technology".
- It lists the authors in the papers' order.
- It has separate tables for the numbers *reported in the papers* and the numbers *reproduced by
  `make eval`* (with date and machine).
- It has architecture and quick-start sections, plus limitations.
- The v2 "Model Performance (IAM Dataset)" table has no source in the repo. Move it under
  "Reported in v1/v2", or remove it.

### SC-007-04 CI
`.github/workflows/ci.yml` runs on push and PR:
- `uv sync` and `ruff` and `pytest` (no models);
- `npm ci`, `lint`, `typecheck` and `build`.

The model tests stay manual.

### SC-007-05 Credits and licences [HAND]
- The README says MIT, but the repo has no `LICENSE` file. Add one if you and your co-authors
  agree: "Copyright (c) 2025 Priya Nandihal, John Charles J T, Alan Albuquerque, Akhil
  Pendyala, Chathur BR".
- `HTRPipeline/` and its weights come from githubharald/HTRPipeline, **which has no licence**.
  `HTRPipeline/README.md` credits it. Ask the author before relicensing that folder, or keep it
  out of the MIT grant.
- Third-party models: PP-OCRv6 is Apache-2.0, EasyOCR Apache-2.0 and Tesseract Apache-2.0. IAM is
  research use only, and it is never committed.

### SC-007-06 CHANGELOG
Add a `3.0.0` entry. It says what changed, why, and the measured effect. Link `eval/RESULTS.md`
and `docs/findings.md`.
