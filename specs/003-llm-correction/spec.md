# 003 — Constrained LLM correction

Status: built (not evaluated end-to-end: needs a Gemini key or a local model) · Tests: `backend/tests/test_correct.py`

## Why
v2 asked Gemini to "logically restore fragmented words". A fluent rewrite reads well but may not
be what is on the page, and for archival transcription faithfulness matters more than fluency.
v2 also had other problems:
- It put the API key in the URL query string, where proxies and server logs keep it.
- It fell back through retired model names (1.5 Flash, 1.5 Pro).
- The browser pages `OCR.jsx` and `recognition.jsx` called Gemini directly with a `VITE_` key,
  which ships the key to every visitor.

## What (`backend/docdigitize/correct.py`, `POST /api/runs/{id}/correct`)

### SC-003-01 Marked input
In constrained mode (the default), each flagged word (002) is sent as `⟦choice|alt1|alt2⟧`. The
alternatives are the other engines' distinct readings, up to 3. Unflagged words are sent as they
are. With no flagged words the LLM is not called and a note says so. A model that echoes a
marker back unresolved gets its first option.

### SC-003-02 Only flagged words may change
The reply must be JSON `{"lines": [...]}`. Each line is diffed against the consensus (difflib on
words). Replacements and deletions of flagged words are kept. Every other change (an insertion, or
an edit to an unflagged word) is reverted and counted in `reverted`.

### SC-003-03 Line count must match
If the model returns a different number of lines, no change is applied (constrained mode) and
`note` explains why.

### SC-003-04 Keys stay secret
- The Gemini key comes from `GEMINI_API_KEY` or from the per-request `X-Gemini-Key` header.
- It is sent to Google in the `x-goog-api-key` header, never in the URL.
- It is never stored in a run, never logged and never returned.

### SC-003-05 Works offline
`LLM_PROVIDER=openai` uses any OpenAI-compatible `/chat/completions` endpoint (Ollama by default on
:11434) with `OPENAI_MODEL`. Vision sends the deskewed page as a data URL to multimodal models.

### SC-003-06 Free mode for comparison
Free mode is v2's behaviour (the model may rewrite anything), kept so `eval/run_eval.py --llm` can
compare the two modes on the same lines.

### SC-003-07 Clear failures
These are 422 responses with a message the studio shows as it is:
- no key;
- an HTTP error from the provider (with its message);
- a server that can't be reached ("Is Ollama running?");
- a reply that isn't JSON;
- a missing model name.

### SC-003-08 Presets
standard, historical (keep archaic spellings), form (labels with their values) and tabular
(one row per line, keep numbers exactly) only change the description of the document. The
constraints stay the same.

## To do by hand [HAND]
- Run `make eval` with `--llm` once you have a Gemini key (the free tier is enough for 103 items),
  and copy the constrained vs free table into the README.
  The hypothesis to test: constrained correction lowers CER while free correction sometimes raises it.
- Decide the default `GEMINI_MODEL` once you have listed the models your key can use
  (`GET https://generativelanguage.googleapis.com/v1beta/models`).
