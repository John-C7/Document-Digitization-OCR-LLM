# 010 — Find: in a run and across runs

Status: built · Tests: `backend/tests/test_find.py`, `client/src/lib/find.test.ts`

## Why
A digitized page is only useful if you can find things in it. The transcript had no search, and
History listed runs only by name and date. So "which of last week's pages mentioned the
station?" meant opening runs one by one.

## What

### SC-010-01 Searching run history
`GET /api/runs?q=station` returns only the runs whose final text (008) contains the query.
- The match ignores case, accents and curly quotes.
- Each hit has `match`: a snippet of up to 120 characters around the first hit, with the hit
  marked as `{"before", "hit", "after"}`. It also has `hits`, the number of hits.
- An empty `q` lists every run, as before.
- A `q` over 100 characters returns 422.

### SC-010-02 Finding in a run (studio, `lib/find.ts`)
A pure function returns every match of a query in a run's final words. Each match is
`{page, line, li, word, last}` in reading order, where `word` and `last` are the first and last
words it covers.
- A query can span words ("the station"), and then matches the run of words it covers.
- Matching ignores case and accents, and treats curly and straight quotes as the same.
- Queries shorter than 2 characters match nothing.

### SC-010-03 The find bar (manual)
- `/` or Ctrl/Cmd+Shift+F in the studio opens a find bar above the transcript.
- It shows "3 of 11". Enter goes to the next match, and Shift+Enter to the previous one.
- Matches are highlighted in the transcript and, as boxes, on the page. The current match is
  stronger.
- Going to a match on another page switches the page. Escape closes the bar.
- The History drawer has a search field. Its results show the snippet with the hit in bold.
