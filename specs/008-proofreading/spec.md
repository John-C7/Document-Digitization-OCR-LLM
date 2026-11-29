# 008 — Proofreading: a human checks the flagged words

Status: built · Tests: `backend/tests/test_review.py`, `client/src/lib/review.test.ts`

## Why
ROVER's confidence is informative (findings: words under 0.6 are wrong 45% of the time, and the
flagged words hold 85% of all word errors), but until now the studio could only *show* the flags.
To get a faithful transcript, someone still had to copy the text out and fix it somewhere else,
which loses the link between each word and its ink and the record of what was changed.

Proofreading closes that loop. The reviewer steps through the flagged words in reading order. For
each one they see the word's crop and what every engine read, and either confirm it, pick another
reading, type the word, or remove it. Each decision is saved on the run. The exports then carry
the reviewed text. The record also gives a number the papers could not report: how much human
effort a page needs after the ensemble.

## The model (`backend/docdigitize/review.py`)

A review is a word-level layer on top of the consensus. A word is addressed by
`(page index, line id, word index)` in the consensus. The **final** text of a word is:
1. the reviewer's decision, if there is one;
2. else the LLM correction's reading of that word, if a correction exists;
3. else the consensus word.

The correction is a list of line strings. It is mapped back onto the consensus words with the
same word diff that constrained correction uses, so that joining the mapped words reproduces the
corrected line exactly:
- equal and 1:1 replacements map word to word;
- an n:m replacement goes to the first word, and the others become empty;
- deletions become empty;
- insertions join the word before them, or the first word when there is no word before.

A line with no decisions therefore reads exactly as the corrected line, or as the consensus when
there is no correction. Nothing about correction or exports changes for runs that are never
reviewed.

### SC-008-01 Decisions are saved on the run
`POST /api/runs/{id}/review` takes `{"ops": [{"page", "line", "word", "action", "text"?}]}`, where
`action` is one of:
- `accept`: the current final text is right;
- `edit`: replace the word with `text`; an empty `text` removes the word;
- `clear`: forget the decision.

The ops are applied in order and stored in `run["review"]`:
- `decisions` maps `"<page>:<line>:<word>"` to `{"action", "text", "at"}`;
- `summary` holds `decided`, `changed`, `flagged` and `flagged_decided`;
- `updated_at`.

The response is the whole run. `DELETE` on the same path discards the review.

### SC-008-02 Ops are checked before anything is written
- An address that doesn't exist in the run returns 422, naming the address.
- An unknown action returns 422.
- Text that is over 100 characters or contains a line break returns 422.

One bad op rejects the whole request, and nothing is saved.

### SC-008-03 Final text follows decision > correction > consensus
`review.final_lines(run, page)` gives each line's final text. A line without decisions equals the
corrected line (or the consensus) character for character, including after an n:m or inserting
correction. An `edit` with empty text removes the word, and the spaces close up.

### SC-008-04 Exports and scores use the reviewed text
- `txt`, `md`, `pdf` and the new `page` export use the final lines.
- `alto` and `page` put the final word text in each word element. A word that was removed is left
  out.
- `md` says how many words were reviewed and changed.
- When the run has ground truth, `metrics.reviewed` scores the final text, next to `consensus` and
  `corrected`.
- `GET /api/runs` gives each run `reviewed`, which is `[flagged_decided, flagged]`.

### SC-008-05 The review queue (studio, `lib/review.ts`)
A pure function orders the words to review: the flagged words in reading order (page, then line,
then word), or every word when "All words" is on. A second function finds the next undecided word
after a given position, wrapping around once. The options for a word are its distinct readings,
compared case-insensitively. They come in this order: the current final text, the LLM's reading,
then each engine's reading by weight. Each option lists the engines (and "LLM") that gave it.

### SC-008-06 The proofreading panel (manual)
The Review tab shows:
- the progress ("12 of 30 flagged words checked") and a bar;
- the current word's crop from the page, with the line's text around it;
- the options as buttons numbered 1–5, a text field, and Remove.

The keys:

| Key | Action |
|---|---|
| Enter | confirm |
| 1–5 | pick an option |
| E | edit |
| Backspace | remove |
| J or → | next word |
| K or ← | previous word |
| U | clear the decision |

The viewer follows the current word: it scrolls to its line and outlines it. Decisions save at
once. If a save fails, the decision is rolled back and the panel says why. Reviewed words get a
solid outline on the page and in the transcript. The transcript gains a "Final" view.
